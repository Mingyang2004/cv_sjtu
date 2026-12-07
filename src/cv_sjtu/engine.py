"""Train / eval loops."""

from __future__ import annotations

import logging
from typing import Any, Iterable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import Config
from .models import set_backbone_eval
from .utils import AverageMeter


def accuracy(logits: torch.Tensor, targets: torch.Tensor, topk: tuple[int, ...] = (1, 5)) -> list[int]:
    """Number of samples whose target is within the top-k predictions."""
    maxk = min(max(topk), logits.size(1))
    _, pred = logits.topk(maxk, dim=1, largest=True, sorted=True)
    correct = pred.eq(targets.view(-1, 1))
    return [int(correct[:, : min(k, maxk)].any(dim=1).sum().item()) for k in topk]


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    cfg: Config,
    scaler: torch.amp.GradScaler,
    epoch: int,
    backbone_frozen: bool,
    logger: logging.Logger | None = None,
    writer: Any = None,
) -> dict[str, float]:
    logger = logger or logging.getLogger("cv_sjtu")
    model.train()
    if backbone_frozen:
        set_backbone_eval(model)

    loss_meter, top1_meter, top5_meter = AverageMeter(), AverageMeter(), AverageMeter()
    amp_enabled = scaler.is_enabled()
    max_batches = cfg.train.max_train_batches
    total = len(loader) if not max_batches else min(len(loader), max_batches)

    pbar = tqdm(loader, desc=f"epoch {epoch + 1} train", total=total, leave=False)
    for step, (images, targets) in enumerate(pbar):
        if max_batches and step >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if cfg.train.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(images)
            loss = criterion(logits, targets)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if cfg.optim.grad_clip > 0:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(
                [p for group in optimizer.param_groups for p in group["params"]], cfg.optim.grad_clip
            )
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        correct1, correct5 = accuracy(logits.detach().float(), targets, topk=(1, 5))
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(correct1 / batch_size, batch_size)
        top5_meter.update(correct5 / batch_size, batch_size)

        if step % cfg.train.log_interval == 0:
            pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", top1=f"{top1_meter.avg:.4f}")
        if writer is not None and step % cfg.train.log_interval == 0:
            global_step = epoch * len(loader) + step
            writer.add_scalar("train/loss_step", loss.item(), global_step)
            writer.add_scalar("train/lr", optimizer.param_groups[-1]["lr"], global_step)

    stats = {
        "loss": loss_meter.avg,
        "top1": top1_meter.avg,
        "top5": top5_meter.avg,
    }
    logger.info(
        "epoch %d train | loss %.4f | top1 %.4f | top5 %.4f",
        epoch + 1,
        stats["loss"],
        stats["top1"],
        stats["top5"],
    )
    return stats


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    cfg: Config,
    num_classes: int,
    desc: str = "eval",
) -> dict[str, Any]:
    model.eval()
    loss_meter, top1_meter, top5_meter = AverageMeter(), AverageMeter(), AverageMeter()
    per_class_correct = torch.zeros(num_classes, dtype=torch.long)
    per_class_total = torch.zeros(num_classes, dtype=torch.long)
    max_batches = cfg.train.max_eval_batches
    total = len(loader) if not max_batches else min(len(loader), max_batches)

    pbar = tqdm(loader, desc=desc, total=total, leave=False)
    for step, (images, targets) in enumerate(pbar):
        if max_batches and step >= max_batches:
            break
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if cfg.train.channels_last:
            images = images.contiguous(memory_format=torch.channels_last)

        with torch.autocast(device_type=device.type, enabled=cfg.train.amp and device.type == "cuda"):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        correct1, correct5 = accuracy(logits.float(), targets, topk=(1, 5))
        loss_meter.update(loss.item(), batch_size)
        top1_meter.update(correct1 / batch_size, batch_size)
        top5_meter.update(correct5 / batch_size, batch_size)

        pred = logits.float().argmax(dim=1).cpu()
        targets_cpu = targets.cpu()
        per_class_total += torch.bincount(targets_cpu, minlength=num_classes)
        per_class_correct += torch.bincount(targets_cpu[pred == targets_cpu], minlength=num_classes)

    return {
        "loss": loss_meter.avg,
        "top1": top1_meter.avg,
        "top5": top5_meter.avg,
        "per_class_top1": (per_class_correct.float() / per_class_total.clamp(min=1)).tolist(),
        "per_class_support": per_class_total.tolist(),
    }


def format_per_class(per_class_top1: Iterable[float], class_names: list[str] | None, top: int = 10) -> str:
    """Worst-performing classes, to spot label noise or class imbalance."""
    rows = list(enumerate(per_class_top1))
    rows.sort(key=lambda item: item[1])
    lines = []
    for idx, acc in rows[:top]:
        name = class_names[idx] if class_names and idx < len(class_names) else str(idx)
        lines.append(f"  {name}: {acc:.4f}")
    return "\n".join(lines)
