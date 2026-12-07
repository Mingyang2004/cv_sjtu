"""PACS: Photo / Art painting / Cartoon / Sketch — 7 classes, 4 domains.

Canonical layout on disk (what the official PACS.zip contains)::

    <root>/<domain>/<class>/<image>.jpg

``prepare_main`` materialises exactly that layout from the ``flwrlabs/pacs``
parquet mirror on HuggingFace, so the training code only ever needs the folders.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from PIL import Image
from torch.utils.data import Dataset

PACS_DOMAINS = ("art_painting", "cartoon", "photo", "sketch")
PACS_CLASSES = ("dog", "elephant", "giraffe", "guitar", "horse", "house", "person")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
HF_PARQUET_URL = (
    "https://huggingface.co/datasets/flwrlabs/pacs/resolve/main/data/train-00000-of-00001.parquet"
)


def normalize_domain(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


@dataclass(frozen=True)
class Sample:
    path: Path
    label: str
    domain: str


def scan_pacs(root: str | Path, domains: Iterable[str]) -> tuple[list[Sample], list[str]]:
    """Collect every image under ``root/<domain>/<class>/`` for the given domains."""
    root = Path(root)
    samples: list[Sample] = []
    classes: set[str] = set()
    for domain in domains:
        domain = normalize_domain(domain)
        domain_dir = root / domain
        if not domain_dir.is_dir():
            raise FileNotFoundError(
                f"PACS domain directory not found: {domain_dir} "
                f"(run `uv run cv-prepare-pacs --root {root}` first)"
            )
        for class_dir in sorted(p for p in domain_dir.iterdir() if p.is_dir()):
            files = sorted(f for f in class_dir.iterdir() if f.suffix.lower() in IMAGE_SUFFIXES)
            if not files:
                continue
            classes.add(class_dir.name)
            samples += [Sample(f, class_dir.name, domain) for f in files]
    if not samples:
        raise FileNotFoundError(f"no images found under {root} for domains {list(domains)}")
    return samples, sorted(classes)


def split_by_domain(
    samples: Sequence[Sample], val_fraction: float, seed: int
) -> tuple[list[Sample], list[Sample]]:
    """Hold out ``val_fraction`` of *every* domain, so each source domain appears in val."""
    rng = random.Random(seed)
    by_domain: dict[str, list[Sample]] = {}
    for sample in samples:
        by_domain.setdefault(sample.domain, []).append(sample)

    train: list[Sample] = []
    val: list[Sample] = []
    for _, items in sorted(by_domain.items()):
        items = list(items)
        rng.shuffle(items)
        n_val = min(len(items) - 1, int(round(len(items) * val_fraction)))
        n_val = max(n_val, 1 if len(items) >= 2 else 0)
        val += items[:n_val]
        train += items[n_val:]
    return train, val


def mix_generated(
    train_samples: Sequence[Sample],
    gen_root: str | Path,
    ratio: float,
    seed: int,
) -> tuple[list[Sample], dict[str, int]]:
    """Swap a fraction of the real training images for generated (img2img) ones.

    The generated pool (``gen_root/<class>/<name>.png``) mirrors the photo
    domain layout. Only generated images whose *source* photo is in the
    training split are eligible, so nothing from the val split leaks into
    training. The total training-set size is preserved: ``ratio`` of it is
    generated, the rest real. Sampling is seeded, so a rerun picks the same
    mixture.
    """
    gen_root = Path(gen_root)
    if not gen_root.is_dir():
        raise FileNotFoundError(f"data.gen_root is not a directory: {gen_root}")
    train_ids = {(s.label, s.path.stem) for s in train_samples}
    pool: list[Sample] = []
    for class_dir in sorted(p for p in gen_root.iterdir() if p.is_dir()):
        for f in sorted(class_dir.iterdir()):
            if f.suffix.lower() in IMAGE_SUFFIXES and (class_dir.name, f.stem) in train_ids:
                pool.append(Sample(f, class_dir.name, "generated"))
    if not pool:
        raise FileNotFoundError(
            f"no generated images under {gen_root} match the training split (matched by class/stem)"
        )

    rng = random.Random(seed)
    n_gen = min(len(pool), int(round(len(train_samples) * ratio)))
    n_real = len(train_samples) - n_gen
    gen_pick = list(pool) if n_gen >= len(pool) else rng.sample(pool, n_gen)
    real_pool = list(train_samples)
    real_pick = real_pool if n_real >= len(real_pool) else rng.sample(real_pool, n_real)
    mixed = real_pick + gen_pick
    rng.shuffle(mixed)
    stats = {"real": len(real_pick), "generated": len(gen_pick), "total": len(mixed)}
    return mixed, stats


class PACSDataset(Dataset):
    """Images from one or more PACS domains, labelled by class directory name."""

    def __init__(
        self,
        samples: Sequence[Sample],
        class_names: Sequence[str],
        transform: Callable[[Any], Any] | None = None,
    ) -> None:
        self.samples = list(samples)
        self.class_names = list(class_names)
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        self.transform = transform

    @property
    def domains(self) -> list[str]:
        return sorted({s.domain for s in self.samples})

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, int]:
        sample = self.samples[index]
        with Image.open(sample.path) as img:
            image = img.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, self.class_to_idx[sample.label]


# --------------------------------------------------------------------------- #
# data preparation
# --------------------------------------------------------------------------- #
def download_parquet(dest: str | Path, url: str = HF_PARQUET_URL) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as response, partial.open("wb") as fh:
        shutil.copyfileobj(response, fh, length=1 << 20)
    partial.replace(dest)
    return dest


def _class_names_from_schema(schema: Any) -> list[str]:
    """Read the ClassLabel names stored in the parquet's HuggingFace metadata."""
    metadata = schema.metadata or {}
    raw = metadata.get(b"huggingface")
    if raw:
        features = json.loads(raw.decode()).get("info", {}).get("features", {})
        names = features.get("label", {}).get("names")
        if isinstance(names, dict):
            return [names[key] for key in sorted(names, key=int)]
        if isinstance(names, list):
            return list(names)
    raise ValueError("could not read label names from the parquet metadata")


def materialize_from_parquet(parquet: str | Path, out_root: str | Path) -> dict[str, Counter]:
    """Write the parquet rows out as ``out_root/<domain>/<class>/<index>.jpg``."""
    import pyarrow.parquet as pq

    table = pq.read_table(Path(parquet))
    class_names = _class_names_from_schema(table.schema)
    images = table.column("image").to_pylist()
    domains = [normalize_domain(d) for d in table.column("domain").to_pylist()]
    labels = table.column("label").to_pylist()

    out_root = Path(out_root)
    counts: dict[str, Counter] = {}
    for index, (record, domain, label) in enumerate(zip(images, domains, labels)):
        data = record.get("bytes") if isinstance(record, dict) else None
        if data is None:
            raise ValueError(f"row {index} has no embedded image bytes")
        suffix = Path(record.get("path") or "").suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            suffix = ".jpg"
        class_name = class_names[int(label)]
        target_dir = out_root / domain / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / f"{index:06d}{suffix}").write_bytes(data)
        counts.setdefault(domain, Counter())[class_name] += 1
    return counts


def prepare_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="cv-prepare-pacs",
        description="Download PACS from the HuggingFace mirror and write it as <root>/<domain>/<class>/*.jpg",
    )
    parser.add_argument("--root", type=str, default="data/pacs", help="output directory")
    parser.add_argument(
        "--parquet",
        type=str,
        default=None,
        help="reuse an already downloaded parquet (default: <root>/../pacs.parquet)",
    )
    parser.add_argument("--force", action="store_true", help="overwrite an existing root")
    args = parser.parse_args(argv)

    root = Path(args.root)
    if root.exists() and any(root.iterdir()):
        if not args.force:
            raise SystemExit(f"{root} already exists and is not empty; pass --force to overwrite")
        shutil.rmtree(root)

    parquet = Path(args.parquet) if args.parquet else root.parent / "pacs.parquet"
    if not parquet.exists():
        print(f"downloading {HF_PARQUET_URL} -> {parquet}")
        download_parquet(parquet)
    print(f"materialising {parquet} -> {root}")
    counts = materialize_from_parquet(parquet, root)

    total = 0
    for domain in sorted(counts):
        n = sum(counts[domain].values())
        total += n
        print(f"  {domain:13s} {n:5d}  " + " ".join(f"{k}={v}" for k, v in sorted(counts[domain].items())))
    print(f"total {total} images -> {root}")


if __name__ == "__main__":
    prepare_main()
