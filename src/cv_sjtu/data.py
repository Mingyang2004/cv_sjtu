"""Datasets, transforms and dataloaders for the torchvision built-in datasets."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms as T
from torchvision.datasets import (
    CIFAR10,
    CIFAR100,
    DTD,
    FER2013,
    FGVCAircraft,
    GTSRB,
    STL10,
    SVHN,
    SUN397,
    Caltech101,
    Country211,
    EuroSAT,
    Flowers102,
    Food101,
    ImageFolder,
    OxfordIIITPet,
    StanfordCars,
)

from .config import DataConfig
from .pacs import PACSDataset, mix_generated, normalize_domain, scan_pacs, split_by_domain


@dataclass(frozen=True)
class DatasetSpec:
    """How to instantiate a torchvision dataset for train / val."""

    cls: type
    num_classes: int | None
    # Constructor kwargs selecting the split; empty for datasets without splits.
    train_kwargs: dict[str, Any] = field(default_factory=dict)
    val_kwargs: dict[str, Any] = field(default_factory=dict)
    # Extra constructor kwargs applied to both splits.
    extra_kwargs: dict[str, Any] = field(default_factory=dict)


# Datasets with an official split use it directly. Datasets without one
# (empty kwargs) get a seeded random split using DataConfig.val_fraction.
DATASETS: dict[str, DatasetSpec] = {
    "cifar10": DatasetSpec(CIFAR10, 10, {"train": True}, {"train": False}),
    "cifar100": DatasetSpec(CIFAR100, 100, {"train": True}, {"train": False}),
    "stl10": DatasetSpec(STL10, 10, {"split": "train"}, {"split": "test"}),
    "svhn": DatasetSpec(SVHN, 10, {"split": "train"}, {"split": "test"}),
    "flowers102": DatasetSpec(Flowers102, 102, {"split": "train"}, {"split": "val"}),
    # Default target_types is "binary-category" (2 classes); we want the 37 breeds.
    "oxford_pets": DatasetSpec(
        OxfordIIITPet, 37, {"split": "trainval"}, {"split": "test"}, {"target_types": "category"}
    ),
    "dtd": DatasetSpec(DTD, 47, {"split": "train"}, {"split": "val"}),
    "fgvc_aircraft": DatasetSpec(FGVCAircraft, 100, {"split": "trainval"}, {"split": "test"}),
    "stanford_cars": DatasetSpec(StanfordCars, 196, {"split": "train"}, {"split": "test"}),
    "food101": DatasetSpec(Food101, 101, {"split": "train"}, {"split": "test"}),
    "country211": DatasetSpec(Country211, 211, {"split": "train"}, {"split": "val"}),
    "fer2013": DatasetSpec(FER2013, 7, {"split": "train"}, {"split": "test"}),
    "gtsrb": DatasetSpec(GTSRB, 43, {"split": "train"}, {"split": "test"}),
    "caltech101": DatasetSpec(Caltech101, 101),
    "eurosat": DatasetSpec(EuroSAT, 10),
    "sun397": DatasetSpec(SUN397, 397),
    # Local data laid out as root/<class_name>/*.jpg
    "imagefolder": DatasetSpec(ImageFolder, None),
}


class ToRGB:
    """Force 3-channel RGB: some datasets ship grayscale or CMYK images."""

    def __call__(self, img: Any) -> Any:
        if isinstance(img, torch.Tensor):
            return img
        return img if img.mode == "RGB" else img.convert("RGB")


def build_transforms(cfg: DataConfig) -> tuple[T.Compose, T.Compose]:
    size = cfg.image_size
    train_ops: list[Any] = [ToRGB()]
    if cfg.random_resized_crop:
        # Milder than the ImageNet default (0.08, 1.0), which is too aggressive
        # for small datasets fine-tuned at 224px.
        train_ops.append(T.RandomResizedCrop(size, scale=(0.6, 1.0)))
    else:
        train_ops += [T.Resize(size), T.RandomCrop(size, padding=size // 8)]
    if cfg.hflip > 0:
        train_ops.append(T.RandomHorizontalFlip(cfg.hflip))
    if cfg.randaugment:
        train_ops.append(T.RandAugment(num_ops=2, magnitude=cfg.randaugment_magnitude))
    train_ops += [T.ToTensor(), T.Normalize(cfg.mean, cfg.std)]

    eval_ops: list[Any] = [
        ToRGB(),
        T.Resize(int(round(size * 1.15))),
        T.CenterCrop(size),
        T.ToTensor(),
        T.Normalize(cfg.mean, cfg.std),
    ]
    return T.Compose(train_ops), T.Compose(eval_ops)


def _instantiate(spec: DatasetSpec, cfg: DataConfig, transform: Any, kwargs: dict[str, Any]) -> Dataset:
    if spec.cls is ImageFolder:
        return ImageFolder(cfg.root, transform=transform)
    return spec.cls(root=cfg.root, download=cfg.download, transform=transform, **kwargs, **spec.extra_kwargs)


def _class_names(dataset: Dataset) -> list[str] | None:
    for attr in ("classes", "categories"):
        names = getattr(dataset, attr, None)
        if names:
            return [str(n) for n in names]
    return None


def _infer_num_classes(dataset: Dataset, spec: DatasetSpec) -> int:
    names = _class_names(dataset)
    if names and spec.num_classes is not None and len(names) != spec.num_classes:
        raise ValueError(
            f"{type(dataset).__name__} exposes {len(names)} classes but the registry says "
            f"{spec.num_classes}; the dataset options in DATASETS need updating"
        )
    if spec.num_classes is not None:
        return spec.num_classes
    if names:
        return len(names)
    labels = getattr(dataset, "_labels", None) or getattr(dataset, "targets", None)
    if labels is not None:
        return len(set(int(v) for v in labels))
    raise ValueError(f"cannot infer the number of classes for {type(dataset).__name__}")


def _split_indices(n: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(n, generator=generator).tolist()
    n_val = max(1, min(n - 1, int(round(n * val_fraction))))
    return perm[n_val:], perm[:n_val]


def _build_pacs(cfg: DataConfig, seed: int) -> tuple[Dataset, Dataset, Dataset | None, list[str]]:
    """Source-domain train/val split plus the held-out target domain, if any."""
    train_transform, eval_transform = build_transforms(cfg)
    domains = [normalize_domain(d) for d in cfg.pacs_domains]
    holdout = normalize_domain(cfg.pacs_holdout) if cfg.pacs_holdout else ""
    if holdout and holdout in domains:
        raise ValueError(f"data.pacs_holdout={holdout!r} must not appear in data.pacs_domains")

    samples, class_names = scan_pacs(cfg.root, domains)
    train_samples, val_samples = split_by_domain(samples, cfg.val_fraction, seed)
    if cfg.gen_ratio > 0:
        train_samples, mix = mix_generated(train_samples, cfg.gen_root, cfg.gen_ratio, seed)
        logging.getLogger("cv_sjtu").info(
            "generated data mixed in: %d real + %d generated = %d (ratio %.2f, root %s)",
            mix["real"], mix["generated"], mix["total"], cfg.gen_ratio, cfg.gen_root,
        )
    train_set = PACSDataset(train_samples, class_names, train_transform)
    val_set = PACSDataset(val_samples, class_names, eval_transform)

    test_set = None
    if holdout:
        holdout_samples, holdout_classes = scan_pacs(cfg.root, [holdout])
        unseen = sorted(set(holdout_classes) - set(class_names))
        if unseen:
            raise ValueError(f"held-out domain {holdout!r} has classes unseen in training: {unseen}")
        test_set = PACSDataset(holdout_samples, class_names, eval_transform)
    return train_set, val_set, test_set, class_names


def build_datasets(cfg: DataConfig, seed: int) -> tuple[Dataset, Dataset, int, list[str] | None]:
    """Return (train_set, val_set, num_classes, class_names)."""
    if cfg.dataset == "pacs":
        train_set, val_set, _, class_names = _build_pacs(cfg, seed)
        return train_set, val_set, len(class_names), class_names
    if cfg.dataset not in DATASETS:
        raise ValueError(
            f"unknown dataset {cfg.dataset!r}; choose from: pacs, {', '.join(sorted(DATASETS))}"
        )
    spec = DATASETS[cfg.dataset]
    train_transform, eval_transform = build_transforms(cfg)

    if spec.train_kwargs or spec.val_kwargs:
        train_set = _instantiate(spec, cfg, train_transform, spec.train_kwargs)
        val_set = _instantiate(spec, cfg, eval_transform, spec.val_kwargs)
        base = train_set
    else:
        # No official split: two views of the same data with identical ordering,
        # then a seeded index split so train and val never overlap.
        train_full = _instantiate(spec, cfg, train_transform, {})
        val_full = _instantiate(spec, cfg, eval_transform, {})
        train_idx, val_idx = _split_indices(len(train_full), cfg.val_fraction, seed)
        train_set = Subset(train_full, train_idx)
        val_set = Subset(val_full, val_idx)
        base = train_full

    num_classes = _infer_num_classes(base, spec)
    return train_set, val_set, num_classes, _class_names(base)


def build_dataloaders(
    cfg: DataConfig,
    batch_size: int,
    seed: int,
    pin_memory: bool | None = None,
) -> tuple[DataLoader, DataLoader, int, list[str] | None]:
    train_set, val_set, num_classes, class_names = build_datasets(cfg, seed)
    pin = cfg.pin_memory if pin_memory is None else pin_memory
    workers = max(0, cfg.num_workers)
    common = {
        "num_workers": workers,
        "pin_memory": pin,
        "persistent_workers": cfg.persistent_workers and workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_set) > batch_size,
        **common,
    )
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **common)
    return train_loader, val_loader, num_classes, class_names


def build_test_loader(
    cfg: DataConfig,
    batch_size: int,
    seed: int,
    pin_memory: bool | None = None,
) -> DataLoader | None:
    """Held-out target domain for PACS; None for datasets that do not have one."""
    test_set = build_test_dataset(cfg, seed)
    if test_set is None:
        return None
    workers = max(0, cfg.num_workers)
    return DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=cfg.pin_memory if pin_memory is None else pin_memory,
        persistent_workers=cfg.persistent_workers and workers > 0,
    )


def build_test_dataset(cfg: DataConfig, seed: int) -> Dataset | None:
    if cfg.dataset != "pacs" or not cfg.pacs_holdout:
        return None
    return _build_pacs(cfg, seed)[2]
