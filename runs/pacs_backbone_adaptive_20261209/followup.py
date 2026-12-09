import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from unittest.mock import patch

from torchvision import transforms as T

from cv_sjtu import data, train
from cv_sjtu.utils import setup_logging

ROOT = Path("runs/pacs_backbone_adaptive_20261209")
FIRST = Path("runs/pacs_sketch_followup_20261208.cxSuln")
ROUND = Path("runs/pacs_sketch_robustness_20261208.az8lv8")
HYBRID = Path("runs/pacs_sketch_style_hybrid_20261208.SbLQW0")
sys.path[:0] = [str(ROUND), str(HYBRID)]
from run_round import B_AUGMENTATION, DATA_SEED, config_for, csv_rows, fingerprint, save_json
from train_style_hybrid import replace_in_order, replacement_rows

WEIGHTS = Path("/home/ubuntu/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth")
SEEDS = (42, 43, 44)
GROUPS = ("B", "B_fixed", "E", "A", "old_C", "old_D")


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def select_version(fixed, alternatives):
    eligible = [fixed, *(row for row in alternatives if row["match"] == "1")]
    return max(eligible, key=lambda row: float(row["style_score"]))


def prepare():
    historical = replacement_rows()
    sources = read_json(ROOT / "sources.json")
    assert len(sources) == 210 and set(sources) == set(historical)
    candidates = {}
    for strength in ("0.25", "0.45"):
        pool = ROOT / f"strength_{strength}"
        rows = csv_rows(pool / "clip/clip_scores.csv")
        spec = read_json(pool / "generation_spec.json")
        baseline_spec = read_json(FIRST / "class65_full/generation_spec.json")
        for field in ("base_config", "batch_size", "torch", "diffusers", "transformers", "actual_model_path"):
            assert spec[field] == baseline_spec[field], field
        assert len(rows) == 210 and {row["input"] for row in rows} == set(sources)
        assert all(row["strength"] == strength for row in rows)
        candidates[strength] = {row["input"]: row for row in rows}
    rows = []
    for source in sources:
        fixed = historical[source]
        alternatives = [pool[source] for pool in candidates.values()]
        for row in alternatives:
            for field in ("input", "label", "seed", "prompt", "negative_prompt", "variant"):
                assert row[field] == fixed[field], (source, field)
            assert Path(row["output"]).is_file()
        selected = select_version(fixed, alternatives)
        assert selected["match"] == "1" and float(selected["style_score"]) >= float(fixed["style_score"]) > 0
        rows.append({
            "input": source, "label": selected["label"], "output": selected["output"],
            "strength": selected["strength"], "seed": selected["seed"],
            "fixed_output": fixed["output"], "fixed_style_score": fixed["style_score"],
            "style_score": selected["style_score"], "margin": selected["margin"],
        })
    cfg = config_for("B", DATA_SEED, ROOT)
    training, validation, classes, _ = data.build_datasets(cfg.data, DATA_SEED)
    fixed_inputs = read_json(HYBRID / "fixed_inputs.json")
    assert classes == 7 and fingerprint(training.samples) == fixed_inputs["B"]["train_sha256"]
    assert fingerprint(validation.samples) == fixed_inputs["B"]["val_sha256"]
    assert set(sources) <= {sample.path.as_posix() for sample in training.samples}
    assert fingerprint(replace_in_order(training.samples, historical)) == fixed_inputs["B_style"]["train_sha256"]
    selected = replace_in_order(training.samples, {row["input"]: row for row in rows})
    strength_counts = dict(sorted(Counter(row["strength"] for row in rows).items()))
    write_csv(ROOT / "adaptive_selection.csv", rows)
    save_json(ROOT / "adaptive_protocol.json", {
        "source_count": len(rows), "changed_count": sum(row["strength"] != "0.65" for row in rows),
        "strength_counts": strength_counts,
        "changed_per_class": dict(sorted(Counter(row["label"] for row in rows if row["strength"] != "0.65").items())),
        "train_sha256": fingerprint(selected),
        "val_sha256": fingerprint(validation.samples),
    })
    print("Adaptive strength counts:", strength_counts, flush=True)


def fit(arch, group, seed):
    out = ROOT / arch / group / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    mixed = group in ("B_fixed", "E")
    base = "B" if mixed else group
    cfg = config_for(base, seed, out)
    if arch == "resnet50":
        assert WEIGHTS.is_file()
        cfg.model.arch = arch
        cfg.model.weights_path = str(WEIGHTS)
    assert cfg.model.arch == arch
    assert cfg.data.pacs_holdout == "" and cfg.train.batch_size == 64
    prior = read_json(ROUND / "fixed_data.json")[base]
    selected, selection_path = {}, None
    expected_fingerprint = prior["train_sha256"]
    if group == "B_fixed":
        selected = replacement_rows()
        selection_path = ROUND / "style_selection.csv"
        expected_fingerprint = read_json(HYBRID / "fixed_inputs.json")["B_style"]["train_sha256"]
    if group == "E":
        selection_path = ROOT / "adaptive_selection.csv"
        selected = {row["input"]: row for row in csv_rows(selection_path)}
        expected_fingerprint = read_json(ROOT / "adaptive_protocol.json")["train_sha256"]
    augmentation = B_AUGMENTATION if base == "B" else None

    def loaders(cfg, batch_size, seed, pin_memory=None):
        result = data.build_dataloaders(cfg, batch_size, seed=DATA_SEED, pin_memory=pin_memory)
        training, validation = result[0].dataset, result[1].dataset
        assert fingerprint(training.samples) == prior["train_sha256"]
        assert fingerprint(validation.samples) == prior["val_sha256"]
        if mixed:
            training.samples = replace_in_order(training.samples, selected)
        if augmentation:
            ops = training.transform.transforms
            assert isinstance(ops[-2], T.ToTensor)
            ops[-2:-2] = [
                T.ColorJitter(brightness=augmentation["brightness"], contrast=augmentation["contrast"],
                              saturation=augmentation["saturation"]),
                T.RandomGrayscale(p=augmentation["grayscale_p"]),
            ]
        assert fingerprint(training.samples) == expected_fingerprint
        return result

    save_json(out / "protocol.json", {
        "architecture": arch, "group": group, "training_seed": seed, "data_seed": DATA_SEED,
        "augmentation": augmentation, "train_sha256": expected_fingerprint,
        "val_sha256": prior["val_sha256"], "synthetic_count": 210 if mixed or group in ("old_C", "old_D") else 0,
        "selection_manifest": str(selection_path) if selection_path else None,
    })
    with patch.object(train, "build_dataloaders", loaders):
        train.run(cfg, out, setup_logging(log_file=out / "train.log"))


def previous_run(group, seed):
    if group == "B_fixed":
        return HYBRID / "B_style" / f"seed_{seed}"
    if group in ("old_C", "old_D") and seed == 42:
        return FIRST / "matched65_14pct" / group[-1]
    return ROUND / group / f"seed_{seed}"


def summarize():
    adaptive = read_json(ROOT / "adaptive_protocol.json")
    changed = adaptive["changed_count"]
    historic = [(group, seed, previous_run(group, seed)) for group in GROUPS if group != "E" for seed in SEEDS]
    jobs = [("resnet18", group, seed, path, 0) for group, seed, path in historic]
    jobs += [(arch, group, seed, ROOT / arch / group / f"seed_{seed}", 1)
             for arch in ("resnet18", "resnet50") for group in GROUPS for seed in SEEDS
             if (arch == "resnet50" and group != "E") or (group == "E" and changed)]
    records, class_rows, scores = [], [], {}
    for arch, group, seed, path, new in jobs:
        result = read_json(path / "sketch_eval.json")
        status = read_json(path / "summary.json")
        epochs = csv_rows(path / "metrics.csv")
        assert (path / "best.pt").is_file() and status["epochs_run"] == 30
        assert [int(row["epoch"]) for row in epochs] == list(range(1, 31))
        assert all(not row["test_top1"] for row in epochs)
        if new:
            protocol = read_json(path / "protocol.json")
            assert (protocol["architecture"], protocol["group"], protocol["training_seed"]) == (arch, group, seed)
        matrix = result["confusion_matrix"]
        assert len(matrix) == 7 and all(len(row) == 7 for row in matrix)
        support = [sum(row) for row in matrix]
        predicted = [sum(row[i] for row in matrix) for i in range(7)]
        correct = [row[i] for i, row in enumerate(matrix)]
        assert sum(support) == result["n"] == 3929
        assert math.isclose(sum(correct) / sum(support), result["top1"])
        assert math.isclose(mean(2 * c / max(1, s + p) for c, s, p in zip(correct, support, predicted)), result["macro_f1"])
        record = dict(arch=arch, group=group, seed=seed, new_run=new, top1_pct=100 * result["top1"],
                      macro_f1_pct=100 * result["macro_f1"], photo_val_pct=100 * result["photo_val_top1"],
                      best_epoch=result["best_epoch"], train_time=status["total_time"], run_dir=str(path))
        records.append(record)
        scores[arch, group, seed] = record
        for label, n, p, c in zip(result["classes"], support, predicted, correct):
            class_rows.append(dict(arch=arch, group=group, seed=seed, label=label, support=n, predicted=p,
                                   correct=c, recall_pct=100 * c / n))
    write_csv(ROOT / "by_seed.csv", records)
    write_csv(ROOT / "per_class.csv", class_rows)
    lines = [
        "# PACS Photo → Sketch 骨干与自适应 Strength 对照", "",
        f"本轮新增 {sum(row['new_run'] for row in records)} 次完整训练，每组使用种子 42、43、44。",
        f"E 组在固定的 210 个来源 ID 中换档 {changed} 张，强度选择分布为 {adaptive['strength_counts']}。",
        "分类器仅使用 Photo 验证集选择 checkpoint。真实 Sketch 已用于前期探索，本轮为同一目标集上的对照。", "",
        "| 骨干 | 组 | Top-1 (%) | Macro-F1 (%) |",
        "| --- | --- | ---: | ---: |",
    ]
    fields = ("top1_pct", "macro_f1_pct")
    for arch in ("resnet18", "resnet50"):
        for group in GROUPS:
            if (arch, group, 42) in scores:
                values = [[scores[arch, group, seed][field] for seed in SEEDS] for field in fields]
                lines.append(f"| {arch} | {group} | " + " | ".join(f"{mean(v):.2f} ± {stdev(v):.2f}" for v in values) + " |")
    lines += ["", "| 配对比较 | Top-1 差（百分点） | Macro-F1 差（百分点） |",
              "| --- | ---: | ---: |"]
    pairs = [("resnet50", "B", "resnet18", "B")]
    for arch in ("resnet18", "resnet50"):
        pairs.extend((arch, x, arch, y) for x, y in (("B", "A"), ("old_D", "old_C"), ("B_fixed", "B"), ("E", "B_fixed"))
                     if x != "E" or changed)
    deltas = []
    for arch, group, control_arch, control_group in pairs:
        items = []
        for seed in SEEDS:
            treatment, control = scores[arch, group, seed], scores[control_arch, control_group, seed]
            items.append(dict(arch=arch, group=group, control_arch=control_arch, control_group=control_group, seed=seed,
                              delta_top1_pp=treatment["top1_pct"]-control["top1_pct"],
                              delta_macro_f1_pp=treatment["macro_f1_pct"]-control["macro_f1_pct"]))
        deltas.extend(items)
        values = [[row[field] for row in items] for field in ("delta_top1_pp", "delta_macro_f1_pp")]
        lines.append(f"| {arch} {group} − {control_arch} {control_group} | "
                     + " | ".join(f"{mean(v):+.2f} ± {stdev(v):.2f}" for v in values) + " |")
    write_csv(ROOT / "paired_deltas.csv", deltas)
    lines += ["", "[各种子结果](by_seed.csv) · [逐类召回](per_class.csv) · [配对差值](paired_deltas.csv) · "
              "[自适应选样记录](adaptive_selection.csv)"]
    (ROOT / "SUMMARY.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare")
    commands.add_parser("summarize")
    run = commands.add_parser("fit")
    run.add_argument("arch", choices=("resnet18", "resnet50"))
    run.add_argument("group", choices=GROUPS)
    run.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.arch, args.group, args.seed)
    elif args.action == "prepare":
        prepare()
    else:
        summarize()
