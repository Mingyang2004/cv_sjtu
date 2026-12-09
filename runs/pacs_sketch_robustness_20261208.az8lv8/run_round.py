import argparse
import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

from torchvision import transforms as T

from cv_sjtu import data, train
from cv_sjtu.config import load_config
from cv_sjtu.utils import setup_logging

ROOT = Path(__file__).parent
PREVIOUS = Path("runs/pacs_sketch_followup_20261208.cxSuln")
DATA_SEED = 42
B_AUGMENTATION = {"brightness": 0.2, "contrast": 0.2, "saturation": 0.2, "grayscale_p": 0.3}
POOLS = {
    "old_C": PREVIOUS / "matched65_14pct/C_pool",
    "old_D": PREVIOUS / "matched65_14pct/D_pool",
    "class_C": PREVIOUS / "class65_full/matched_C_pool",
    "style": ROOT / "style_pool",
}
GROUPS = ("A", "B", "old_C", "old_D", "class_C", "style")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


def config_for(group, seed, run_path):
    cfg_path = Path("configs/experiment_a/pacs.yaml")
    overrides = [
        "data.pacs_holdout=",
        "train.device=cuda",
        "train.tensorboard=false",
        f"train.seed={seed}",
        f"train.output_dir={run_path}",
    ]
    if group in POOLS:
        cfg_path = Path("configs/experiment_c/strength_0.65_60.yaml")
        overrides += ["data.gen_ratio=0.14", f"data.gen_root={POOLS[group]}"]
    return load_config(["--config", str(cfg_path), "--set", *overrides])


def prepare_style_pool():
    quotas = json.loads((PREVIOUS / "matched65_14pct/policy.json").read_text())["synthetic_quotas"]
    scores = csv_rows(PREVIOUS / "class65_full/clip/clip_scores.csv")
    assert len(scores) == len({row["input"] for row in scores}) == 1503
    assert all(row["strength"] == "0.65" for row in scores)
    by_source = {row["input"]: row for row in scores}
    existing = csv_rows(PREVIOUS / "class65_full/prompt_pair_selection.csv")
    assert len(existing) == 210 and all(by_source[row["input"]]["match"] == "1" for row in existing)
    eligible = defaultdict(list)
    for row in sorted(scores, key=lambda row: row["input"]):
        if row["match"] == "1" and float(row["style_score"]) > 0:
            eligible[row["label"]].append(row)
    picker = random.Random(DATA_SEED)
    choice = []
    for label, quota in sorted(quotas.items()):
        rows = picker.sample(eligible[label], quota)
        choice += rows
        for row in rows:
            source = Path(row["output"])
            link = POOLS["style"] / label / source.name
            assert source.is_file()
            link.parent.mkdir(parents=True, exist_ok=True)
            if not link.is_symlink():
                link.symlink_to(os.path.relpath(source, link.parent))
            assert link.resolve() == source.resolve()
    assert len(choice) == 210
    with (ROOT / "style_selection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(choice[0]))
        writer.writeheader()
        writer.writerows(choice)
    save_json(ROOT / "style_protocol.json", {
        "candidate_pool": str(PREVIOUS / "class65_full/clip/clip_scores.csv"),
        "sampling_seed": DATA_SEED,
        "strength": 0.65,
        "filter": "original label is CLIP top-1 and sketch score minus photo score > 0",
        "per_class_quotas": quotas,
        "eligible_per_class": {label: len(rows) for label, rows in sorted(eligible.items())},
        "random_control_label_agree": 210,
        "random_control_style_positive": sum(float(by_source[row["input"]]["style_score"]) > 0 for row in existing),
    })


def fingerprint(samples):
    text = "\n".join(f"{sample.domain}\t{sample.label}\t{sample.path.as_posix()}" for sample in samples)
    return hashlib.sha256(text.encode()).hexdigest()


def prepare():
    prepare_style_pool()
    expected_train = [row["path"] for row in csv_rows(PREVIOUS / "splits/photo_train.csv")]
    expected_val = [row["path"] for row in csv_rows(PREVIOUS / "splits/photo_val.csv")]
    train_id_by_label = {(Path(path).parent.name, Path(path).stem) for path in expected_train}
    assert len(expected_train) == 1503 and len(expected_val) == 167
    assert not set(expected_train).intersection(expected_val)

    signatures = {}
    for group in GROUPS:
        cfg = config_for(group, DATA_SEED, ROOT)
        training, val, classes, _ = data.build_datasets(cfg.data, DATA_SEED)
        assert len(training) == 1503 and classes == 7
        assert [s.path.as_posix() for s in val.samples] == expected_val
        real = [s.path.as_posix() for s in training.samples if s.domain == "photo"]
        synthetic = [s for s in training.samples if s.domain == "generated"]
        assert set(real) <= set(expected_train)
        assert all((s.label, s.path.stem) in train_id_by_label for s in synthetic)
        if group in POOLS:
            assert len(real) == 1293 and len(synthetic) == 210
        else:
            assert real == expected_train and not synthetic
        signatures[group] = {
            "train_sha256": fingerprint(training.samples),
            "val_sha256": fingerprint(val.samples),
            "real": real,
            "synthetic_class_counts": dict(sorted(Counter(s.label for s in synthetic).items())),
            "synthetic_ids": sorted((s.label, s.path.stem) for s in synthetic),
        }
    assert signatures["A"] == signatures["B"]
    assert {signatures[g]["val_sha256"] for g in GROUPS} == {signatures["A"]["val_sha256"]}
    assert signatures["old_C"]["synthetic_ids"] == signatures["class_C"]["synthetic_ids"]
    for group in ("old_D", "class_C", "style"):
        assert signatures[group]["real"] == signatures["old_C"]["real"]
        assert signatures[group]["synthetic_class_counts"] == signatures["old_C"]["synthetic_class_counts"]
    for signature in signatures.values():
        del signature["real"]
        del signature["synthetic_ids"]
    save_json(ROOT / "fixed_data.json", signatures)
    print("prepared all 6 arms; verified shared Photo split, matched real samples and quotas", flush=True)


def run_group(group, seed):
    out = ROOT / group / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    cfg = config_for(group, seed, out)
    expected = json.loads((ROOT / "fixed_data.json").read_text())[group]
    logger = setup_logging(log_file=out / "train.log")

    def fixed_loaders(cfg, batch_size, seed, pin_memory=None):
        # The stock loaders draw shuffle/worker seeds from torch's RNG, which train.run seeds with train.seed.
        loaders = data.build_dataloaders(cfg, batch_size, seed=DATA_SEED, pin_memory=pin_memory)
        training, validation = loaders[0].dataset, loaders[1].dataset
        assert fingerprint(training.samples) == expected["train_sha256"]
        assert fingerprint(validation.samples) == expected["val_sha256"]
        if group == "B":
            ops = training.transform.transforms
            assert isinstance(ops[-2], T.ToTensor)
            ops[-2:-2] = [
                T.ColorJitter(brightness=B_AUGMENTATION["brightness"], contrast=B_AUGMENTATION["contrast"],
                              saturation=B_AUGMENTATION["saturation"]),
                T.RandomGrayscale(p=B_AUGMENTATION["grayscale_p"]),
            ]
        return loaders

    save_json(out / "protocol.json", {
        "group": group, "training_seed": seed, "split_and_selection_seed": DATA_SEED,
        "augmentation": B_AUGMENTATION if group == "B" else None, **expected,
    })
    with patch.object(train, "build_dataloaders", fixed_loaders):
        train.run(cfg, out, logger)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--seed", type=int, choices=[42, 43, 44])
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        assert args.group and args.seed is not None
        run_group(args.group, args.seed)
