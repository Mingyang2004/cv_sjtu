"""Entry point: fine-tune an ImageNet-pretrained ResNet-18 on a torchvision dataset."""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from .config import load_config, save_config, to_dict
from .data import build_dataloaders, build_test_loader
from .engine import evaluate, format_per_class, train_one_epoch
from .models import build_model, build_optimizer, build_scheduler, set_backbone_trainable
from .utils import (
    CSVLogger,
    Timer,
    count_parameters,
    human_time,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    set_seed,
    setup_logging,
)

CSV_FIELDS = [
    "epoch",
    "lr",
    "backbone_frozen",
    "train_loss",
    "train_top1",
    "val_loss",
    "val_top1",
    "val_top5",
    "test_loss",
    "test_top1",
    "test_top5",
    "seconds",
]


def main(argv: list[str] | None = None) -> None:
    cfg = load_config(argv)
    out_dir = Path(cfg.train.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Attach the file handler before anything else can fail, so even a crash is recorded.
    logger = setup_logging(log_file=out_dir / "train.log")
    try:
        run(cfg, out_dir, logger)
    except BaseException:  # includes KeyboardInterrupt / SystemExit
        logger.exception("training aborted")
        raise


def run(cfg, out_dir: Path, logger) -> None:
    set_seed(cfg.train.seed)
    logger.info(
        "---- run started %s | pid %d | %s ----",
        datetime.now().isoformat(timespec="seconds"),
        os.getpid(),
        "resuming" if cfg.train.resume else "fresh run",
    )

    device = resolve_device(cfg.train.device)
    save_config(cfg, out_dir / "config.yaml")
    logger.info("device: %s | amp: %s", device, cfg.train.amp and device.type == "cuda")
    logger.info("config snapshot: %s", out_dir / "config.yaml")

    train_loader, val_loader, num_classes, class_names = build_dataloaders(
        cfg.data,
        cfg.train.batch_size,
        seed=cfg.train.seed,
        pin_memory=device.type == "cuda",
    )
    logger.info(
        "dataset %s | %d classes | train %d | val %d",
        cfg.data.dataset,
        num_classes,
        len(train_loader.dataset),
        len(val_loader.dataset),
    )
    test_loader = build_test_loader(
        cfg.data, cfg.train.batch_size, seed=cfg.train.seed, pin_memory=device.type == "cuda"
    )
    if test_loader is not None:
        logger.info(
            "held-out domain %s | test %d (model selection uses val, not test)",
            cfg.data.pacs_holdout,
            len(test_loader.dataset),
        )
    if cfg.model.num_classes is not None and cfg.model.num_classes != num_classes:
        logger.warning(
            "model.num_classes=%d overrides the dataset's %d classes", cfg.model.num_classes, num_classes
        )
        num_classes = cfg.model.num_classes

    model = build_model(cfg.model, num_classes).to(device)
    if cfg.train.channels_last:
        model = model.to(memory_format=torch.channels_last)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.optim.label_smoothing)
    optimizer = build_optimizer(model, cfg.optim)
    scheduler = build_scheduler(optimizer, cfg.optim, cfg.train.epochs)
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.train.amp and device.type == "cuda")

    writer = None
    if cfg.train.tensorboard:
        try:
            from torch.utils.tensorboard import SummaryWriter

            writer = SummaryWriter(out_dir / "tb")
        except ImportError:
            logger.warning("tensorboard is not installed; skipping TensorBoard logging")

    csv_logger = CSVLogger(out_dir / "metrics.csv", CSV_FIELDS, reset=not cfg.train.resume)
    logger.info(
        "model %s | weights: %s | params %d (trainable %d)",
        cfg.model.arch,
        cfg.model.weights_path
        or ("ImageNet (torchvision download)" if cfg.model.pretrained else "random init"),
        count_parameters(model, trainable_only=False),
        count_parameters(model),
    )

    start_epoch, best_top1, best_epoch, best_test_top1 = 0, 0.0, -1, None
    if cfg.train.resume:
        path = out_dir / "last.pt" if cfg.train.resume == "auto" else Path(cfg.train.resume)
        ckpt = load_checkpoint(path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if scaler.is_enabled() and ckpt.get("scaler"):
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = ckpt["epoch"] + 1
        best_top1 = ckpt.get("best_top1", 0.0)
        best_epoch = ckpt.get("best_epoch", -1)
        best_test_top1 = ckpt.get("best_test_top1")
        logger.info("resumed from %s at epoch %d (best top1 %.4f)", path, start_epoch, best_top1)

    timer = Timer()
    for epoch in range(start_epoch, cfg.train.epochs):
        frozen = cfg.model.freeze_backbone or epoch < cfg.model.freeze_epochs
        set_backbone_trainable(model, not frozen)
        head_lr = next(g["lr"] for g in optimizer.param_groups if g.get("name") == "head")
        logger.info(
            "epoch %d/%d | head lr %.6f | backbone %s",
            epoch + 1,
            cfg.train.epochs,
            head_lr,
            "frozen" if frozen else "trainable",
        )

        epoch_timer = Timer()
        train_stats = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            cfg,
            scaler,
            epoch,
            backbone_frozen=frozen,
            logger=logger,
            writer=writer,
        )

        val_stats = None
        test_stats = None
        if (epoch + 1) % cfg.train.eval_interval == 0 or epoch + 1 == cfg.train.epochs:
            val_stats = evaluate(
                model, val_loader, criterion, device, cfg, num_classes, desc=f"epoch {epoch + 1} val"
            )
            logger.info(
                "epoch %d val   | loss %.4f | top1 %.4f | top5 %.4f",
                epoch + 1,
                val_stats["loss"],
                val_stats["top1"],
                val_stats["top5"],
            )
            if test_loader is not None:
                test_stats = evaluate(
                    model, test_loader, criterion, device, cfg, num_classes, desc=f"epoch {epoch + 1} test"
                )
                logger.info(
                    "epoch %d test  | loss %.4f | top1 %.4f | top5 %.4f  (%s)",
                    epoch + 1,
                    test_stats["loss"],
                    test_stats["top1"],
                    test_stats["top5"],
                    cfg.data.pacs_holdout,
                )

        scheduler.step()
        row = {
            "epoch": epoch + 1,
            "lr": head_lr,
            "backbone_frozen": int(frozen),
            "train_loss": round(train_stats["loss"], 6),
            "train_top1": round(train_stats["top1"], 6),
            "seconds": round(epoch_timer.elapsed(), 2),
        }
        if val_stats:
            row.update(
                val_loss=round(val_stats["loss"], 6),
                val_top1=round(val_stats["top1"], 6),
                val_top5=round(val_stats["top5"], 6),
            )
        if test_stats:
            row.update(
                test_loss=round(test_stats["loss"], 6),
                test_top1=round(test_stats["top1"], 6),
                test_top5=round(test_stats["top5"], 6),
            )
        csv_logger.log(row)
        if writer is not None:
            writer.add_scalar("train/loss", train_stats["loss"], epoch)
            writer.add_scalar("train/top1", train_stats["top1"], epoch)
            if val_stats:
                writer.add_scalar("val/loss", val_stats["loss"], epoch)
                writer.add_scalar("val/top1", val_stats["top1"], epoch)
                writer.add_scalar("val/top5", val_stats["top5"], epoch)
            if test_stats:
                writer.add_scalar("test/loss", test_stats["loss"], epoch)
                writer.add_scalar("test/top1", test_stats["top1"], epoch)
                writer.add_scalar("test/top5", test_stats["top5"], epoch)

        # Update the best-* bookkeeping first so both checkpoints carry the same values
        # and a resumed run reports the right best score.
        is_best = bool(val_stats) and val_stats["top1"] > best_top1
        if is_best:
            best_top1, best_epoch = val_stats["top1"], epoch
            # Test accuracy is only recorded, never used for model selection.
            best_test_top1 = test_stats["top1"] if test_stats else best_test_top1

        payload = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "epoch": epoch,
            "best_top1": best_top1,
            "best_epoch": best_epoch,
            "best_test_top1": best_test_top1,
            "num_classes": num_classes,
            "class_names": class_names,
            "config": to_dict(cfg),
        }
        if cfg.train.save_last:
            save_checkpoint(out_dir / "last.pt", **payload)
        if is_best:
            save_checkpoint(out_dir / "best.pt", **payload)
            logger.info("new best top1 %.4f (epoch %d) -> %s", best_top1, epoch + 1, out_dir / "best.pt")
            if class_names:
                logger.info("worst classes:\n%s", format_per_class(val_stats["per_class_top1"], class_names))

    summary = {
        "dataset": cfg.data.dataset,
        "arch": cfg.model.arch,
        "pretrained": cfg.model.pretrained,
        "num_classes": num_classes,
        "epochs_run": cfg.train.epochs - start_epoch,
        "best_top1": best_top1,
        "best_epoch": best_epoch + 1,
        "total_time": human_time(timer.elapsed()),
        "device": str(device),
    }
    if test_loader is not None:
        summary["holdout_domain"] = cfg.data.pacs_holdout
        summary["test_top1_at_best_val"] = best_test_top1
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if writer is not None:
        writer.close()
    logger.info("done in %s | best top1 %.4f (epoch %d)", summary["total_time"], best_top1, best_epoch + 1)


if __name__ == "__main__":
    main()
