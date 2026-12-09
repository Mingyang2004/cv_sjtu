import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from cv_sjtu.config import Config, from_dict
from cv_sjtu.data import build_transforms
from cv_sjtu.models import build_model
from cv_sjtu.pacs import PACSDataset, scan_pacs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    device = torch.device(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config()
    from_dict(cfg, checkpoint["config"])
    samples, classes = scan_pacs(cfg.data.root, ["sketch"])
    assert len(samples) == 3929 and classes == checkpoint["class_names"]
    _, transform = build_transforms(cfg.data)
    loader = DataLoader(PACSDataset(samples, classes, transform), batch_size=cfg.train.batch_size,
                        num_workers=cfg.data.num_workers, pin_memory=device.type == "cuda")
    cfg.model.pretrained = False
    cfg.model.weights_path = ""
    model = build_model(cfg.model, len(classes)).to(device).eval()
    model.load_state_dict(checkpoint["model"])
    size = len(classes)
    matrix = torch.zeros((size, size), dtype=torch.long, device=device)
    with torch.inference_mode(), torch.autocast(device_type=device.type, enabled=device.type=="cuda" and cfg.train.amp):
        for images, targets in loader:
            predicted = model(images.to(device, non_blocking=True)).argmax(1)
            ids = targets.to(device, non_blocking=True) * size + predicted
            matrix += torch.bincount(ids, minlength=size**2).reshape(size, size)
    matrix = matrix.cpu()
    correct = matrix.diag()
    support = matrix.sum(dim=1)
    predicted_count = matrix.sum(dim=0)
    assert matrix.sum().item() == len(samples)
    result = dict(dataset="PACS Sketch", n=len(samples), checkpoint=str(args.checkpoint), device=str(device),
                  best_epoch=checkpoint["epoch"]+1, photo_val_top1=checkpoint["best_top1"],
                  top1=(correct.sum().double()/matrix.sum()).item(),
                  macro_f1=(2*correct.double()/(support+predicted_count).clamp(min=1)).mean().item(),
                  per_class_accuracy=dict(zip(classes, (correct.double()/support).tolist())),
                  predicted_counts=dict(zip(classes, predicted_count.tolist())),
                  classes=classes, confusion_matrix=matrix.tolist())
    output = args.checkpoint.parent / "sketch_eval.json"
    output.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    print(output, "Sketch Top-1", round(result["top1"] * 100, 4), "Macro-F1", round(result["macro_f1"] * 100, 4), flush=True)


if __name__ == "__main__":
    main()
