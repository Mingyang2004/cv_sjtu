"""Typed configuration: nested dataclasses + YAML file + dotted CLI overrides.

Precedence, low to high: dataclass defaults < YAML file < ``--a.b VALUE`` < ``--set a.b=VALUE``.
"""

from __future__ import annotations

import argparse
import dataclasses
import types
import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass
class DataConfig:
    dataset: str = "cifar10"
    root: str = "data"
    download: bool = True
    image_size: int = 224
    # Only used for datasets that ship without an official train/val split.
    val_fraction: float = 0.1
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    hflip: float = 0.5
    random_resized_crop: bool = True
    randaugment: bool = False
    randaugment_magnitude: int = 9
    # ImageNet statistics: required when fine-tuning ImageNet-pretrained weights.
    mean: tuple[float, float, float] = IMAGENET_MEAN
    std: tuple[float, float, float] = IMAGENET_STD
    # PACS only: source domains to train on, and the held-out target domain
    # (leave-one-domain-out). `val_fraction` is carved out of the source domains.
    pacs_domains: tuple[str, ...] = ("photo", "art_painting", "cartoon")
    pacs_holdout: str = "sketch"
    # Experiment C: mix generated (SD img2img) images into the training set.
    # gen_root points at one strength dir (e.g. data/pacs_sd15/strength_0.25);
    # gen_ratio is the fraction of the training set replaced by generated images
    # (0 = off). Generated images derived from val-split photos are excluded,
    # so the val split never leaks into training.
    gen_root: str = ""
    gen_ratio: float = 0.0


@dataclass
class ModelConfig:
    arch: str = "resnet18"
    pretrained: bool = True
    # Local weights file. When set, weights are read from here and nothing is
    # downloaded (takes precedence over `pretrained`).
    weights_path: str = ""
    # None -> taken from the dataset.
    num_classes: int | None = None
    dropout: float = 0.0
    # Linear probing: train only the head.
    freeze_backbone: bool = False
    # Train only the head for the first N epochs, then unfreeze everything.
    freeze_epochs: int = 0


@dataclass
class OptimConfig:
    optimizer: str = "sgd"  # sgd | adamw
    lr: float = 0.01
    # Backbone LR = lr * backbone_lr_mult (e.g. 0.1 for conservative fine-tuning).
    backbone_lr_mult: float = 1.0
    momentum: float = 0.9
    weight_decay: float = 5e-4
    label_smoothing: float = 0.0
    scheduler: str = "cosine"  # cosine | step | none
    warmup_epochs: int = 0
    step_size: int = 30
    gamma: float = 0.1
    grad_clip: float = 0.0


@dataclass
class TrainConfig:
    epochs: int = 30
    batch_size: int = 64
    amp: bool = True  # only takes effect on CUDA
    channels_last: bool = False
    seed: int = 42
    device: str = "auto"  # auto | cpu | cuda | cuda:N
    output_dir: str = "runs/exp"
    log_interval: int = 50
    eval_interval: int = 1
    save_last: bool = True
    resume: str = ""  # checkpoint path, or "auto" for <output_dir>/last.pt
    # > 0 caps the batches per epoch: handy for smoke tests.
    max_train_batches: int = 0
    max_eval_batches: int = 0
    tensorboard: bool = True


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    optim: OptimConfig = field(default_factory=OptimConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


# --------------------------------------------------------------------------- #
# parsing helpers
# --------------------------------------------------------------------------- #
def _coerce(text: str, tp: Any) -> Any:
    """Convert a CLI/YAML string to the type declared by a dataclass field."""
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if text.strip().lower() in {"none", "null"}:
            return None
        return _coerce(text, args[0])
    if origin in (tuple, list):
        arg = typing.get_args(tp)[0]
        parts = [p.strip() for p in text.replace(";", ",").split(",") if p.strip()]
        values = tuple(_coerce(p, arg) for p in parts)
        return list(values) if origin is list else values
    if tp is bool:
        low = text.strip().lower()
        if low in {"1", "true", "yes", "y", "on"}:
            return True
        if low in {"0", "false", "no", "n", "off"}:
            return False
        raise ValueError(f"cannot parse {text!r} as bool")
    if tp is int:
        return int(text)
    if tp is float:
        return float(text)
    return text


def _lookup_field(obj: Any, name: str) -> tuple[dataclasses.Field, Any]:
    for f in fields(obj):
        if f.name == name:
            return f, typing.get_type_hints(type(obj))[name]
    raise KeyError(f"unknown config key: {name!r}")


def set_dotted(cfg: Any, key: str, value: Any) -> None:
    """Set ``a.b.c`` on the config; strings are coerced to the declared type."""
    parts = key.split(".")
    obj = cfg
    for part in parts[:-1]:
        if not hasattr(obj, part):
            raise KeyError(f"unknown config section: {part!r} in {key!r}")
        obj = getattr(obj, part)
    _, tp = _lookup_field(obj, parts[-1])
    setattr(obj, parts[-1], _coerce(value, tp) if isinstance(value, str) else value)


def from_dict(obj: Any, data: dict[str, Any]) -> None:
    """Merge a (possibly partial) dict into a dataclass instance."""
    for key, value in data.items():
        if not hasattr(obj, key):
            raise KeyError(f"unknown config key: {key!r}")
        _, tp = _lookup_field(obj, key)
        if is_dataclass(tp) and isinstance(value, dict):
            from_dict(getattr(obj, key), value)
        else:
            setattr(obj, key, _coerce(value, tp) if isinstance(value, str) else value)


def to_dict(cfg: Config) -> dict[str, Any]:
    return asdict(cfg)


def save_config(cfg: Config, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False), encoding="utf-8")


def validate(cfg: Config) -> None:
    if cfg.optim.optimizer not in {"sgd", "adamw"}:
        raise ValueError(f"optim.optimizer must be sgd or adamw, got {cfg.optim.optimizer!r}")
    if cfg.optim.scheduler not in {"cosine", "step", "none"}:
        raise ValueError(f"optim.scheduler must be cosine, step or none, got {cfg.optim.scheduler!r}")
    if cfg.train.epochs < 1:
        raise ValueError("train.epochs must be >= 1")
    if cfg.train.batch_size < 1:
        raise ValueError("train.batch_size must be >= 1")
    if cfg.data.image_size < 16:
        raise ValueError("data.image_size must be >= 16")
    if not 0.0 < cfg.data.val_fraction < 1.0:
        raise ValueError("data.val_fraction must be in (0, 1)")
    if not 0.0 <= cfg.model.dropout < 1.0:
        raise ValueError("model.dropout must be in [0, 1)")
    if cfg.optim.grad_clip < 0.0:
        raise ValueError("optim.grad_clip must be >= 0")
    if cfg.model.freeze_epochs < 0 or cfg.model.freeze_epochs > cfg.train.epochs:
        raise ValueError("model.freeze_epochs must be between 0 and train.epochs")
    if cfg.model.weights_path and not Path(cfg.model.weights_path).expanduser().is_file():
        raise ValueError(f"model.weights_path is not a file: {cfg.model.weights_path}")
    if cfg.data.dataset == "pacs":
        from .pacs import normalize_domain

        domains = [normalize_domain(d) for d in cfg.data.pacs_domains]
        if not domains:
            raise ValueError("data.pacs_domains must list at least one source domain")
        holdout = normalize_domain(cfg.data.pacs_holdout) if cfg.data.pacs_holdout else ""
        if holdout and holdout in domains:
            raise ValueError(f"data.pacs_holdout={holdout!r} must not appear in data.pacs_domains")
    if not 0.0 <= cfg.data.gen_ratio <= 1.0:
        raise ValueError("data.gen_ratio must be in [0, 1]")
    if cfg.data.gen_ratio > 0:
        if cfg.data.dataset != "pacs":
            raise ValueError("data.gen_ratio is only supported for dataset=pacs")
        if not Path(cfg.data.gen_root).is_dir():
            raise ValueError(f"data.gen_root is not a directory: {cfg.data.gen_root}")


def _add_dataclass_args(parser: argparse.ArgumentParser, prefix: str, dc: type) -> None:
    hints = typing.get_type_hints(dc)
    for f in fields(dc):
        name = f"{prefix}{f.name}"
        tp = hints[f.name]
        if is_dataclass(tp):
            _add_dataclass_args(parser, f"{name}.", tp)
            continue
        if f.default is not dataclasses.MISSING:
            default = f.default
        elif f.default_factory is not dataclasses.MISSING:  # type: ignore[misc]
            default = f.default_factory()  # type: ignore[misc]
        else:
            default = None
        parser.add_argument(
            f"--{name}",
            dest=name.replace(".", "__"),
            type=str,
            default=None,
            metavar=tp.__name__ if isinstance(tp, type) else "VALUE",
            help=f"default: {default!r}",
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cv-train",
        description="Fine-tune an ImageNet-pretrained ResNet-18 on a torchvision dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", type=str, default=None, help="YAML config file")
    parser.add_argument(
        "--set",
        nargs="*",
        default=[],
        metavar="KEY=VALUE",
        help="dotted overrides, applied last (e.g. --set optim.lr=0.001 train.epochs=5)",
    )
    _add_dataclass_args(parser, "", Config)
    return parser


def load_config(argv: list[str] | None = None) -> Config:
    parser = build_parser()
    args = parser.parse_args(argv)
    cfg = Config()

    if args.config:
        raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{args.config}: top level must be a mapping")
        from_dict(cfg, raw)

    for dest, value in vars(args).items():
        if dest in {"config", "set"} or value is None:
            continue
        set_dotted(cfg, dest.replace("__", "."), value)

    for item in args.set:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, value = item.split("=", 1)
        set_dotted(cfg, key.strip(), value.strip())

    validate(cfg)
    return cfg
