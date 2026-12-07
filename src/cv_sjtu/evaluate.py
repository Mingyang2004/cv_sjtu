"""Evaluate a saved checkpoint on the validation split (and the held-out domain, if any)."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .config import Config, from_dict, set_dotted
from .data import build_datasets, build_test_loader
from .engine import evaluate, format_per_class
from .models import build_model
from .utils import load_checkpoint, resolve_device, set_seed, setup_logging


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="cv-eval", description="Evaluate a checkpoint saved by cv-train."
    )
    parser.add_argument("checkpoint", type=str, help="path to best.pt / last.pt")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--split",
        choices=["val", "test", "all"],
        default="all",
        help="test = held-out PACS domain (falls back to val when there is none)",
    )
    parser.add_argument(
        "--log-file",
        type=str,
        default=None,
        help="where to append the log (default: <checkpoint dir>/eval.log)",
    )
    parser.add_argument(
        "--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides (e.g. data.root=...)"
    )
    args = parser.parse_args(argv)

    log_file = Path(args.log_file) if args.log_file else Path(args.checkpoint).parent / "eval.log"
    logger = setup_logging(log_file=log_file)
    try:
        run(args, logger)
    except BaseException:  # includes KeyboardInterrupt / SystemExit
        logger.exception("evaluation aborted")
        raise


def run(args: argparse.Namespace, logger: logging.Logger) -> None:
    device = resolve_device(args.device)
    ckpt = load_checkpoint(Path(args.checkpoint), map_location=device)

    cfg = Config()
    if ckpt.get("config"):
        from_dict(cfg, ckpt["config"])
    cfg.train.device = args.device
    if args.batch_size:
        cfg.train.batch_size = args.batch_size
    for item in args.set:
        key, value = item.split("=", 1)
        set_dotted(cfg, key.strip(), value.strip())
    set_seed(cfg.train.seed)

    _, val_set, num_classes, class_names = build_datasets(cfg.data, cfg.train.seed)
    num_classes = ckpt.get("num_classes", num_classes)
    val_loader = DataLoader(
        val_set,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=max(0, cfg.data.num_workers),
        pin_memory=device.type == "cuda",
    )
    test_loader = build_test_loader(
        cfg.data, cfg.train.batch_size, seed=cfg.train.seed, pin_memory=device.type == "cuda"
    )

    model = build_model(cfg.model, num_classes).to(device)
    model.load_state_dict(ckpt["model"])
    criterion = nn.CrossEntropyLoss()

    splits: list[tuple[str, DataLoader]] = []
    if args.split in {"val", "all"}:
        splits.append(("val", val_loader))
    if args.split in {"test", "all"}:
        splits.append(("test", test_loader if test_loader is not None else val_loader))

    for name, loader in splits:
        stats = evaluate(model, loader, criterion, device, cfg, num_classes, desc=name)
        logger.info(
            "checkpoint %s (epoch %d) | %s | loss %.4f | top1 %.4f | top5 %.4f",
            args.checkpoint,
            ckpt.get("epoch", -1) + 1,
            name,
            stats["loss"],
            stats["top1"],
            stats["top5"],
        )
        if class_names:
            logger.info(
                "%s per-class top1:\n%s",
                name,
                format_per_class(stats["per_class_top1"], class_names, top=len(class_names)),
            )


if __name__ == "__main__":
    main()
