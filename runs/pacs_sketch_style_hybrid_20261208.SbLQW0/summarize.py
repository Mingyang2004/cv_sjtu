import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).parent
PRIOR = Path("runs/pacs_sketch_robustness_20261208.az8lv8")
INITIAL = Path("runs/pacs_sketch_followup_20261208.cxSuln")
GROUPS = {
    "class_C": "类别 prompt C",
    "style": "类别 prompt + 风格筛选",
    "B": "B 常规增强",
    "B_style": "B + 风格筛选生成图",
}
SEEDS = (42, 43, 44)


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_dir(group, seed):
    base = f"seed_{seed}"
    if group == "class_C" and seed == 42:
        return INITIAL / "class65_full/matched_C"
    if group in ("B", "class_C") or group == "style" and seed == 42:
        return PRIOR / group / base
    return ROOT / group / base


def format_stats(values, signed=False):
    center = f"{mean(values):+.2f}" if signed else f"{mean(values):.2f}"
    return f"{center} ± {stdev(values):.2f}"


def main():
    assert (ROOT / "queue.exit").read_text().split()[-1] == "0"
    fixed = read_json(ROOT / "fixed_inputs.json")
    runs, recalls, outcomes = [], [], {}
    for group in GROUPS:
        for seed in SEEDS:
            path = run_dir(group, seed)
            evaluation = read_json(path / "sketch_eval.json")
            train = read_json(path / "summary.json")
            with (path / "metrics.csv").open() as stream:
                epochs = list(csv.DictReader(stream))
            assert train["epochs_run"] == len(epochs) == 30
            assert [int(r["epoch"]) for r in epochs] == list(range(1, 31))
            assert all(not row["test_top1"] for row in epochs)
            matrix = evaluation["confusion_matrix"]
            counts = [sum(row) for row in matrix]
            preds = [sum(row[i] for row in matrix) for i in range(7)]
            correct = [row[i] for i, row in enumerate(matrix)]
            assert len(matrix) == 7 and sum(counts) == evaluation["n"] == 3929
            assert math.isclose(sum(correct) / sum(counts), evaluation["top1"])
            assert math.isclose(mean(2*t/max(1,c+p) for t,c,p in zip(correct, counts, preds)), evaluation["macro_f1"])
            is_new = group == "B_style" or group == "style" and seed != 42
            if is_new:
                p = read_json(path / "protocol.json")
                assert p["training_seed"] == seed and p["data_seed"] == 42
                assert all(p[key] == fixed[group][key] for key in fixed[group])
                assert p["synthetic_count"] == 210
                if group == "B_style":
                    b = read_json(PRIOR / "B" / f"seed_{seed}" / "protocol.json")
                    assert b["augmentation"] == p["augmentations"] and p["one_to_one_replacement"]
            record = dict(group=group, seed=seed, new_run=int(is_new),
                          top1_pct=100*evaluation["top1"], macro_f1_pct=100*evaluation["macro_f1"],
                          validation_top1_pct=100*evaluation["photo_val_top1"], best_epoch=evaluation["best_epoch"],
                          train_time=train["total_time"], checkpoint=evaluation["checkpoint"])
            runs.append(record)
            outcomes[group, seed] = record
            for i, category in enumerate(evaluation["classes"]):
                recalls.append(dict(group=group, seed=seed, category=category, correct=correct[i],
                                    support=counts[i], predicted=preds[i],
                                    recall_pct=100*correct[i]/counts[i]))
    assert len(runs) == 12 and len(recalls) == 84 and sum(row["new_run"] for row in runs) == 5
    write_csv(ROOT / "by_seed.csv", runs)
    write_csv(ROOT / "per_class.csv", recalls)
    summary = [
        "# PACS 风格筛选复现与 B 增量对照",
        "",
        "单张 RTX A6000，新增 5 次训练。每次 ResNet-18 训练 30 轮、1,503 张，固定 Photo 训练和验证划分。"
        "训练结束后统一在已经查看过的 3,929 张 Sketch 上评估。结果用于探索性对照。",
        "",
        "| 组别 | Top-1 (%) | Macro-F1 (%) |",
        "|---|---:|---:|",
    ]
    for name, label in GROUPS.items():
        top = [outcomes[name, seed]["top1_pct"] for seed in SEEDS]
        f1 = [outcomes[name, seed]["macro_f1_pct"] for seed in SEEDS]
        summary.append(f"| {label} | {format_stats(top)} | {format_stats(f1)} |")
    summary += [
        "",
        "上表为三个种子的均值 ± 样本标准差。",
        "",
        "| 配对比较 | Top-1 变化（pp） | Macro-F1 变化（pp） |",
        "|---|---:|---:|",
    ]
    deltas = []
    for treatment, control in (("style", "class_C"), ("B_style", "B")):
        values = []
        for seed in SEEDS:
            a, b = outcomes[treatment, seed], outcomes[control, seed]
            row = dict(treatment=treatment, control=control, seed=seed,
                       delta_top1_pp=a["top1_pct"]-b["top1_pct"],
                       delta_macro_f1_pp=a["macro_f1_pct"]-b["macro_f1_pct"])
            values.append(row)
            deltas.append(row)
        top = format_stats([row["delta_top1_pp"] for row in values], signed=True)
        f1 = format_stats([row["delta_macro_f1_pp"] for row in values], signed=True)
        summary.append(f"| {GROUPS[treatment]} − {GROUPS[control]} | {top} | {f1} |")
    write_csv(ROOT / "paired_deltas.csv", deltas)
    summary += [
        "",
        "风格筛选复用上轮的固定 210 张，和未筛选类别版使用相同的真实样本、逐类配额及生成池。"
        "B 混合组直接在 B 原始的 1,503 张清单中一对一替换 210 张，所以与 B 的来源 ID、"
        "清单顺序、每类总数和增强策略一致。",
        "",
        "[各种子结果](by_seed.csv) · [配对差值](paired_deltas.csv) · [逐类结果](per_class.csv) · "
        "[一对一替换记录](one_to_one_replacements.csv)",
    ]
    (ROOT / "SUMMARY.md").write_text("\n".join(summary)+"\n", encoding="utf-8")
    print("\n".join(summary), flush=True)


if __name__ == "__main__":
    main()
