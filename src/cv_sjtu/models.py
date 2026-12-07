"""Backbone construction: ImageNet-pretrained ResNet with a fresh classification head."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
from torchvision.models import get_model, get_model_weights

from .config import ModelConfig, OptimConfig

HEAD_PREFIX = "fc."


def _extract_state_dict(obj: Any) -> dict[str, Any]:
    """Accept a bare state dict, or one wrapped as {"model": ...} / {"state_dict": ...}."""
    if isinstance(obj, dict):
        for key in ("model", "state_dict"):
            inner = obj.get(key)
            if isinstance(inner, dict):
                return inner
    return obj


def load_local_weights(model: nn.Module, path: str | Path) -> dict[str, Any]:
    """Load weights from a local file (no download).

    Keys that do not fit the model are skipped and reported: unknown names, and
    shape mismatches such as an ImageNet 1000-way ``fc`` loading into a 7-way head.
    """
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"model.weights_path is not a file: {path}")

    logger = logging.getLogger("cv_sjtu")
    try:
        obj = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        # Not a plain state dict (e.g. one of our own checkpoints, which also carry
        # the config); only do this for files you trust.
        logger.warning("%s is not a plain state dict; loading it with weights_only=False", path)
        obj = torch.load(path, map_location="cpu", weights_only=False)

    state = _extract_state_dict(obj)
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{path} does not contain a state dict")
    state = {k.removeprefix("module."): v for k, v in state.items()}

    # strict=False tolerates missing/extra keys but not shape mismatches, so filter first.
    own = model.state_dict()
    usable: dict[str, Any] = {}
    skipped: list[str] = []
    for key, value in state.items():
        target = own.get(key)
        if target is None or not hasattr(value, "shape") or tuple(value.shape) != tuple(target.shape):
            skipped.append(key)
        else:
            usable[key] = value

    if not usable:
        raise ValueError(f"no tensors in {path} matched {type(model).__name__}; wrong architecture?")

    missing, unexpected = model.load_state_dict(usable, strict=False)
    skipped += list(unexpected)
    logger.info(
        "local weights: %s | %d/%d tensors loaded, %d missing, %d skipped",
        path,
        len(usable),
        len(state),
        len(missing),
        len(skipped),
    )
    if skipped:
        logger.info("  skipped (shape mismatch or unknown): %s", _preview(skipped))
    if missing:
        logger.info("  missing (kept at random init): %s", _preview(missing))
    return {"loaded": len(usable), "skipped": skipped, "missing": list(missing)}


def _preview(keys: list[str], limit: int = 8) -> str:
    head = ", ".join(keys[:limit])
    return f"{head}, ... (+{len(keys) - limit} more)" if len(keys) > limit else head


def build_model(cfg: ModelConfig, num_classes: int) -> nn.Module:
    """ResNet with ``fc`` replaced by a new head.

    Weights come from ``cfg.weights_path`` when set, otherwise from the ImageNet
    weights torchvision would download (``cfg.pretrained``).
    """
    weights = get_model_weights(cfg.arch).DEFAULT if cfg.pretrained and not cfg.weights_path else None
    model = get_model(cfg.arch, weights=weights)
    if not hasattr(model, "fc"):
        raise ValueError(f"{cfg.arch} has no `fc` head; this framework targets the ResNet family")

    in_features = model.fc.in_features
    head: nn.Module = nn.Linear(in_features, num_classes)
    if cfg.dropout > 0:
        head = nn.Sequential(nn.Dropout(cfg.dropout), head)
    model.fc = head

    if cfg.weights_path:
        load_local_weights(model, cfg.weights_path)
    return model


def is_head_param(name: str) -> bool:
    return name.startswith(HEAD_PREFIX)


def set_backbone_trainable(model: nn.Module, trainable: bool) -> None:
    for name, param in model.named_parameters():
        if not is_head_param(name):
            param.requires_grad_(trainable)


def set_backbone_eval(model: nn.Module) -> None:
    """Keep frozen BatchNorm layers in eval mode so their running stats stay fixed."""
    for name, module in model.named_modules():
        if name and not name.startswith("fc") and isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()


def build_optimizer(model: nn.Module, cfg: OptimConfig) -> torch.optim.Optimizer:
    backbone_lr = cfg.lr * cfg.backbone_lr_mult
    groups: dict[tuple[str, bool], dict] = {}
    for name, param in model.named_parameters():
        # No weight decay on biases and norm parameters.
        no_decay = param.ndim <= 1
        is_head = is_head_param(name)
        key = ("head" if is_head else "backbone", no_decay)
        group = groups.setdefault(
            key,
            {
                "params": [],
                "lr": cfg.lr if is_head else backbone_lr,
                "weight_decay": 0.0 if no_decay else cfg.weight_decay,
                "name": f"{key[0]}{'_no_decay' if no_decay else ''}",
            },
        )
        group["params"].append(param)

    param_groups = list(groups.values())
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(param_groups, lr=cfg.lr, momentum=cfg.momentum)
    return torch.optim.AdamW(param_groups, lr=cfg.lr)


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: OptimConfig, epochs: int
) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-epoch schedule with optional linear warmup."""
    warmup = min(cfg.warmup_epochs, max(0, epochs - 1))
    total = max(1, epochs - warmup)

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup:
            return (epoch + 1) / (warmup + 1)
        step = epoch - warmup
        if cfg.scheduler == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * step / total))
        if cfg.scheduler == "step":
            return cfg.gamma ** (step // max(1, cfg.step_size))
        return 1.0

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
