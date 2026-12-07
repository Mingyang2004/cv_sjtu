"""Fast tests that need no dataset download: config, model wiring, train loop."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from cv_sjtu.config import Config, ModelConfig, from_dict, load_config, set_dotted, validate
from cv_sjtu.data import build_datasets, build_test_dataset, build_transforms
from cv_sjtu.engine import accuracy, evaluate, train_one_epoch
from cv_sjtu.models import (
    build_model,
    build_optimizer,
    build_scheduler,
    set_backbone_trainable,
)
from cv_sjtu.pacs import PACS_CLASSES, PACS_DOMAINS
from cv_sjtu.utils import load_checkpoint, save_checkpoint


def test_config_defaults_and_overrides(tmp_path):
    cfg = load_config(["--set", "optim.lr=0.05", "train.epochs=3", "model.pretrained=false"])
    assert cfg.optim.lr == pytest.approx(0.05)
    assert cfg.train.epochs == 3
    assert cfg.model.pretrained is False

    yaml_path = tmp_path / "c.yaml"
    yaml_path.write_text("data:\n  dataset: cifar100\n  image_size: 96\n", encoding="utf-8")
    cfg = load_config(["--config", str(yaml_path), "--data.image_size", "128", "--optim.optimizer", "adamw"])
    assert cfg.data.dataset == "cifar100"
    assert cfg.data.image_size == 128  # CLI beats YAML
    assert cfg.optim.optimizer == "adamw"


def test_config_coercion_and_errors():
    cfg = Config()
    from_dict(cfg, {"data": {"mean": "0.1,0.2,0.3", "download": "false"}, "model": {"num_classes": "7"}})
    assert cfg.data.mean == (0.1, 0.2, 0.3)
    assert cfg.data.download is False
    assert cfg.model.num_classes == 7

    with pytest.raises(KeyError):
        set_dotted(cfg, "optim.nonexistent", "1")
    with pytest.raises(ValueError):
        load_config(["--train.epochs", "0"])


def test_transforms_shapes():
    from PIL import Image

    cfg = Config().data
    cfg.image_size = 64
    train_tf, eval_tf = build_transforms(cfg)
    gray = Image.new("L", (32, 40), color=128)
    assert train_tf(gray).shape == (3, 64, 64)
    assert eval_tf(gray).shape == (3, 64, 64)
    assert torch.isfinite(train_tf(gray)).all()


def test_model_head_and_freeze():
    cfg = Config().model
    cfg.pretrained = False
    model = build_model(cfg, num_classes=7)
    assert model.fc.out_features == 7
    assert model(torch.randn(2, 3, 64, 64)).shape == (2, 7)

    set_backbone_trainable(model, False)
    assert not any(p.requires_grad for n, p in model.named_parameters() if not n.startswith("fc."))
    assert all(p.requires_grad for n, p in model.named_parameters() if n.startswith("fc."))


def test_optimizer_groups_and_schedule():
    cfg = Config()
    cfg.model.pretrained = False
    cfg.optim.lr = 0.1
    cfg.optim.backbone_lr_mult = 0.1
    model = build_model(cfg.model, num_classes=5)
    optimizer = build_optimizer(model, cfg.optim)
    lrs = {group["name"]: group["lr"] for group in optimizer.param_groups}
    assert lrs["head"] == pytest.approx(0.1)
    assert lrs["backbone"] == pytest.approx(0.01)
    # Biases and norm parameters must not be weight-decayed.
    assert all(group["weight_decay"] == 0.0 for group in optimizer.param_groups if "no_decay" in group["name"])

    cfg.optim.scheduler = "cosine"
    cfg.optim.warmup_epochs = 1
    scheduler = build_scheduler(optimizer, cfg.optim, epochs=5)
    optimizer.step()  # keeps the scheduler's step-order check quiet
    factors = []
    for _ in range(5):
        factors.append(optimizer.param_groups[-1]["lr"] / 0.1)
        scheduler.step()
    assert factors[0] == pytest.approx(0.5)  # warmup
    assert factors[1] == pytest.approx(1.0)
    assert factors[-1] == pytest.approx(0.5 * (1 + math.cos(math.pi * 3 / 4)))


def _tiny_loader(n: int = 8, num_classes: int = 4) -> DataLoader:
    images = torch.randn(n, 3, 64, 64)
    targets = torch.randint(0, num_classes, (n,))
    return DataLoader(TensorDataset(images, targets), batch_size=4)


def test_train_and_eval_loops_run():
    cfg = Config()
    cfg.model.pretrained = False
    cfg.train.log_interval = 1
    cfg.model.arch = "resnet18"
    model = build_model(cfg.model, num_classes=4)
    optimizer = build_optimizer(model, cfg.optim)
    criterion = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    loader = _tiny_loader()
    device = torch.device("cpu")

    before = model.fc.weight.detach().clone()
    stats = train_one_epoch(
        model, loader, criterion, optimizer, device, cfg, scaler, 0, backbone_frozen=False, logger=None
    )
    assert math.isfinite(stats["loss"])
    assert not torch.allclose(before, model.fc.weight)  # head actually updated

    val = evaluate(model, loader, criterion, device, cfg, num_classes=4)
    assert 0.0 <= val["top1"] <= 1.0
    assert len(val["per_class_top1"]) == 4
    assert sum(val["per_class_support"]) == 8


def test_train_frozen_backbone_only_updates_head():
    cfg = Config()
    cfg.model.pretrained = False
    model = build_model(cfg.model, num_classes=4)
    set_backbone_trainable(model, False)
    optimizer = build_optimizer(model, cfg.optim)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    conv_before = model.conv1.weight.detach().clone()

    train_one_epoch(
        model,
        _tiny_loader(),
        nn.CrossEntropyLoss(),
        optimizer,
        torch.device("cpu"),
        cfg,
        scaler,
        0,
        backbone_frozen=True,
        logger=None,
    )
    assert torch.allclose(conv_before, model.conv1.weight)


def test_accuracy_counts():
    logits = torch.tensor([[2.0, 1.0, 0.0], [0.0, 1.0, 2.0], [2.0, 1.0, 0.0]])
    targets = torch.tensor([0, 2, 1])
    top1, top5 = accuracy(logits, targets, topk=(1, 5))
    assert top1 == 2
    assert top5 == 3  # top-5 collapses to "any" with only 3 classes


def test_checkpoint_roundtrip(tmp_path):
    model = nn.Linear(4, 3)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model=model.state_dict(), epoch=3, config={"a": 1})
    ckpt = load_checkpoint(path)
    assert ckpt["epoch"] == 3
    model.load_state_dict(ckpt["model"])


def test_local_weights_roundtrip(tmp_path):
    src = build_model(ModelConfig(pretrained=False), num_classes=7)
    path = tmp_path / "w.pth"
    torch.save(src.state_dict(), path)

    dst = build_model(ModelConfig(pretrained=False, weights_path=str(path)), num_classes=7)
    assert torch.allclose(src.conv1.weight, dst.conv1.weight)
    assert torch.allclose(src.fc.weight, dst.fc.weight)


def test_local_weights_head_mismatch(tmp_path):
    # An ImageNet-style 1000-way head must seed the backbone without touching the new head.
    src = build_model(ModelConfig(pretrained=False), num_classes=1000)
    path = tmp_path / "imagenet.pth"
    torch.save(src.state_dict(), path)

    dst = build_model(ModelConfig(pretrained=False, weights_path=str(path)), num_classes=7)
    assert torch.allclose(src.conv1.weight, dst.conv1.weight)
    assert dst.fc.out_features == 7
    assert not torch.allclose(src.fc.weight[:7], dst.fc.weight)


def test_local_weights_wrapped_and_errors(tmp_path):
    # Our own checkpoint format ({"model": ..., "config": ...}) is also accepted.
    src = build_model(ModelConfig(pretrained=False), num_classes=7)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model=src.state_dict(), epoch=0, config={"a": 1})
    dst = build_model(ModelConfig(pretrained=False, weights_path=str(path)), num_classes=7)
    assert torch.allclose(src.layer4[1].conv2.weight, dst.layer4[1].conv2.weight)

    with pytest.raises(FileNotFoundError):
        build_model(ModelConfig(pretrained=False, weights_path=str(tmp_path / "nope.pth")), num_classes=7)

    bad = tmp_path / "bad.pth"
    torch.save({"foo": torch.zeros(3)}, bad)
    with pytest.raises(ValueError):
        build_model(ModelConfig(pretrained=False, weights_path=str(bad)), num_classes=7)

    cfg = Config()
    cfg.model.weights_path = str(tmp_path / "nope.pth")
    with pytest.raises(ValueError):
        validate(cfg)


def _make_pacs_tree(root: Path, per_class: int = 2) -> None:
    for domain in PACS_DOMAINS:
        for class_name in PACS_CLASSES:
            class_dir = root / domain / class_name
            class_dir.mkdir(parents=True, exist_ok=True)
            for i in range(per_class):
                Image.new("RGB", (40, 40), color=(i * 40, 10, 20)).save(class_dir / f"{i}.jpg")


def test_pacs_splits(tmp_path):
    _make_pacs_tree(tmp_path)
    cfg = Config().data
    cfg.dataset = "pacs"
    cfg.root = str(tmp_path)
    cfg.image_size = 32
    cfg.val_fraction = 0.5

    train_set, val_set, num_classes, class_names = build_datasets(cfg, seed=0)
    assert num_classes == len(PACS_CLASSES)
    assert class_names == sorted(PACS_CLASSES)
    assert len(train_set) + len(val_set) == 3 * len(PACS_CLASSES) * 2
    assert train_set.domains == ["art_painting", "cartoon", "photo"]
    assert set(train_set.domains) == set(val_set.domains)  # every source domain in both splits
    assert not ({s.path for s in train_set.samples} & {s.path for s in val_set.samples})

    test_set = build_test_dataset(cfg, seed=0)
    assert test_set is not None
    assert test_set.domains == ["sketch"]
    assert len(test_set) == len(PACS_CLASSES) * 2
    image, label = test_set[0]
    assert image.shape == (3, 32, 32)
    assert 0 <= label < num_classes


def test_pacs_config_errors(tmp_path):
    cfg = Config()
    cfg.data.dataset = "pacs"
    cfg.data.pacs_domains = ("photo", "sketch")
    cfg.data.pacs_holdout = "sketch"
    with pytest.raises(ValueError):
        validate(cfg)

    _make_pacs_tree(tmp_path)
    cfg = Config().data
    cfg.dataset = "pacs"
    cfg.root = str(tmp_path)
    cfg.pacs_domains = ("photo", "nonexistent")
    with pytest.raises(FileNotFoundError):
        build_datasets(cfg, seed=0)
