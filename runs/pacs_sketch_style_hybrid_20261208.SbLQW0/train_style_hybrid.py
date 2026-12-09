import argparse
import csv
import json
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from torchvision import transforms as T

from cv_sjtu import data, train
from cv_sjtu.utils import setup_logging

ROOT = Path(__file__).resolve().parent
PRIOR = Path("runs/pacs_sketch_robustness_20261208.az8lv8").resolve()
sys.path.insert(0, str(PRIOR))
from run_round import B_AUGMENTATION, DATA_SEED, config_for, csv_rows, fingerprint, save_json

SELECTION = PRIOR / "style_selection.csv"


def replacement_rows():
    rows = csv_rows(SELECTION)
    lookup = {row["input"]: row for row in rows}
    assert len(lookup) == len(rows) == 210
    for row in rows:
        assert row["match"] == "1" and float(row["style_score"]) > 0
        original, synthetic = Path(row["input"]), Path(row["output"])
        assert original.stem == synthetic.stem and original.parent.name == row["label"] == synthetic.parent.name
        assert original.is_file() and synthetic.is_file()
    return lookup


def replace_in_order(samples, lookup):
    output = [
        replace(sample, path=Path(lookup[sample.path.as_posix()]["output"]), domain="generated")
        if sample.path.as_posix() in lookup else sample
        for sample in samples
    ]
    assert len(output) == 1503 and Counter(s.domain for s in output) == {"photo": 1293, "generated": 210}
    assert [(s.label, s.path.stem) for s in samples] == [(s.label, s.path.stem) for s in output]
    return output


def signature(training, validation):
    return {"train_sha256": fingerprint(training), "val_sha256": fingerprint(validation)}


def prepare():
    previous = json.loads((PRIOR / "fixed_data.json").read_text())
    signatures = {}
    for group in ("style", "B"):
        cfg = config_for(group, DATA_SEED, ROOT)
        training, validation, classes, _ = data.build_datasets(cfg.data, DATA_SEED)
        assert len(training) == 1503 and len(validation) == 167 and classes == 7
        original = signature(training.samples, validation.samples)
        assert all(original[key] == previous[group][key] for key in original)
        if group == "style":
            signatures["style"] = original
            continue
        lookup = replacement_rows()
        assert set(lookup) <= {sample.path.as_posix() for sample in training.samples}
        assert not set(lookup) & {sample.path.as_posix() for sample in validation.samples}
        hybrid = replace_in_order(training.samples, lookup)
        signatures["B"] = original
        signatures["B_style"] = signature(hybrid, validation.samples)
        with (ROOT / "one_to_one_replacements.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["dataset_index", "input", "output", "label", "style_score"])
            for i, sample in enumerate(training.samples):
                row = lookup.get(sample.path.as_posix())
                if row:
                    writer.writerow([i, row["input"], row["output"], row["label"], row["style_score"]])
    save_json(ROOT / "fixed_inputs.json", signatures)
    print("verified exact reuse of the style training set and 210 one-to-one replacements of B", flush=True)


def fit(group, seed):
    out = ROOT / group / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    base_group = "style" if group == "style" else "B"
    cfg = config_for(base_group, seed, out)
    fixed = json.loads((ROOT / "fixed_inputs.json").read_text())
    augmentation = B_AUGMENTATION if group == "B_style" else None
    lookup = replacement_rows() if augmentation else {}

    def loaders(cfg, batch_size, seed, pin_memory=None):
        result = data.build_dataloaders(cfg, batch_size, seed=DATA_SEED, pin_memory=pin_memory)
        training, validation = result[0].dataset, result[1].dataset
        assert signature(training.samples, validation.samples) == fixed[base_group]
        if augmentation:
            training.samples = replace_in_order(training.samples, lookup)
            ops = training.transform.transforms
            assert isinstance(ops[-2], T.ToTensor)
            ops[-2:-2] = [
                T.ColorJitter(brightness=augmentation["brightness"], contrast=augmentation["contrast"],
                              saturation=augmentation["saturation"]),
                T.RandomGrayscale(p=augmentation["grayscale_p"]),
            ]
        assert signature(training.samples, validation.samples) == fixed[group]
        return result

    save_json(out / "protocol.json", {
        "group": group, "training_seed": seed, "data_seed": DATA_SEED, "augmentations": augmentation,
        "synthetic_count": 210, **fixed[group],
        "selection_manifest": str(SELECTION),
        "one_to_one_replacement": group == "B_style",
    })
    with patch.object(train, "build_dataloaders", loaders):
        train.run(cfg, out, setup_logging(log_file=out / "train.log"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--group", choices=("style", "B_style"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44))
    args = parser.parse_args()
    if args.prepare:
        prepare()
    else:
        assert args.group and args.seed is not None
        fit(args.group, args.seed)
