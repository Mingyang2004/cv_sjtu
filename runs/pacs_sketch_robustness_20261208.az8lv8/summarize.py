import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).parent
PREVIOUS = Path("runs/pacs_sketch_followup_20261208.cxSuln")
GROUPS = ("A", "B", "old_C", "old_D", "class_C", "style")
LABELS = {
    "A": "A 纯 Photo",
    "B": "B 常规增强",
    "old_C": "旧 C 未筛选",
    "old_D": "旧 D CLIP 筛选",
    "class_C": "类别 prompt C",
    "style": "类别 prompt + 风格筛选",
}
REUSED = {
    "old_C": PREVIOUS / "matched65_14pct/C",
    "old_D": PREVIOUS / "matched65_14pct/D",
    "class_C": PREVIOUS / "class65_full/matched_C",
}
PAIRS = [
    ("B", "A", "传统增强"),
    ("old_C", "A", "未筛选扩散"),
    ("old_D", "old_C", "CLIP 筛选"),
    ("old_D", "B", "筛选 D 与常规 B"),
    ("class_C", "old_C", "加源类别 prompt"),
    ("style", "class_C", "同类别池加风格筛选"),
]


def read_json(path):
    return json.loads(path.read_text())


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def normalized(values):
    if len(values) == 1:
        return f"{values[0]*100:.2f}%"
    return f"{mean(values)*100:.2f} ± {stdev(values)*100:.2f}"


def signed(values):
    return f"{mean(values)*100:+.2f} ± {stdev(values)*100:.2f}" if len(values)>1 else f"{values[0]*100:+.2f}"


def main():
    assert (ROOT / "queue.exit").read_text().split()[-1] == "0"
    fingerprints = read_json(ROOT / "fixed_data.json")
    raw, per_class, outcomes = [], [], {}
    for group in GROUPS:
        seeds = (42,) if group == "style" else (42, 43, 44)
        for seed in seeds:
            reused = seed == 42 and group in REUSED
            path = REUSED[group] if reused else ROOT / group / f"seed_{seed}"
            with (path / "metrics.csv").open() as stream:
                epochs = list(csv.DictReader(stream))
            assert [int(row["epoch"]) for row in epochs] == list(range(1, 31))
            assert all(not row["test_top1"] for row in epochs)
            e = read_json(path / "sketch_eval.json")
            s = read_json(path / "summary.json")
            if not reused:
                p = read_json(path / "protocol.json")
                assert p["training_seed"] == seed and p["split_and_selection_seed"] == 42
                assert all(p[k] == fingerprints[group][k] for k in ("train_sha256", "val_sha256"))
            cm = e["confusion_matrix"]
            support = [sum(row) for row in cm]
            pred = [sum(row[i] for row in cm) for i in range(len(cm))]
            correct = [row[i] for i, row in enumerate(cm)]
            assert len(correct) == 7 and e["n"] == sum(support) == 3929
            assert math.isclose(e["top1"], sum(correct)/3929)
            assert math.isclose(e["macro_f1"], mean(2*t/max(1,r+c) for t,r,c in zip(correct,support,pred)))
            assert e["best_epoch"] == s["best_epoch"] and s["epochs_run"] == 30
            raw.append(dict(group=group, seed=seed, reused=int(reused), top1_pct=round(e["top1"]*100,4),
                            macro_f1_pct=round(e["macro_f1"]*100,4), photo_val_top1_pct=round(e["photo_val_top1"]*100,4),
                            best_epoch=e["best_epoch"], train_time=s["total_time"], checkpoint=e["checkpoint"]))
            for i, label in enumerate(e["classes"]):
                per_class.append(dict(group=group, seed=seed, category=label, correct=correct[i],
                                      support=support[i], predictions=pred[i], recall_pct=round(100*correct[i]/support[i],4)))
            outcomes[(group, seed)] = e
    assert len(raw) == 16 and sum(row["reused"] for row in raw) == 3 and len(per_class) == 112
    write_csv(ROOT / "classification_by_seed.csv", raw)
    write_csv(ROOT / "per_class_by_seed.csv", per_class)

    lines = [
        "# PACS Photo → Sketch 复现实验与风格筛选",
        "",
        "单张 RTX A6000。固定 Photo train/val 及样本选择 seed 42，分类训练使用 42、43、44；风格筛选先跑 seed 42。每组 1,503 张、30 轮，训练结束后统一评估 3,929 张 Sketch。已有旧 C、旧 D、类别 prompt C 的 seed 42 复用，其余完成新训练。已有目标集曾被查看，本轮用于探索性稳定性验证。",
        "",
        "B 在 A 的裁剪与翻转后插入 ColorJitter（亮度、对比度、饱和度均为 0.2）和随机灰度（概率 0.3）。A、B 全部使用真实 Photo，余组使用相同的 1,293 张真实图，合成 210 张且逐类配额一致。",
        "",
        "## 各组结果",
        "",
        "| 组别 | 种子数 | Sketch Top-1 | Macro-F1 |",
        "|---|---:|---:|---:|",
    ]
    stats = []
    for g in GROUPS:
        values = [v for (name,_),v in outcomes.items() if name==g]
        top = [v["top1"] for v in values]
        f1 = [v["macro_f1"] for v in values]
        lines.append(f"| {LABELS[g]} | {len(values)} | {normalized(top)} | {normalized(f1)} |")
        stats.append(dict(group=g, seeds=len(values), top1_mean_pct=100*mean(top), macro_f1_mean_pct=100*mean(f1),
                          top1_std_pp=100*stdev(top) if len(top)>1 else "",
                          macro_f1_std_pp=100*stdev(f1) if len(f1)>1 else ""))
    write_csv(ROOT / "classification_mean_std.csv", stats)
    lines.extend([
        "",
        "三种子行采用均值 ± 样本标准差，单位为百分点。单种子行给出实测值。",
        "",
        "## 配对增量",
        "",
        "| 比较 | 种子数 | Top-1 增量（pp） | Macro-F1 增量（pp） |",
        "|---|---:|---:|---:|",
    ])
    paired = []
    for g,b,label in PAIRS:
        top,f1=[],[]
        for seed in (42,43,44):
            if (g,seed) not in outcomes:
                continue
            a,c=outcomes[(g,seed)],outcomes[(b,seed)]
            top.append(a["top1"]-c["top1"])
            f1.append(a["macro_f1"]-c["macro_f1"])
            paired.append(dict(comparison=label, treatment=g, control=b, seed=seed,
                               top1_delta_pp=round(top[-1]*100,5), macro_f1_delta_pp=round(f1[-1]*100,5)))
        lines.append(f"| {label} | {len(top)} | {signed(top)} | {signed(f1)} |")
    write_csv(ROOT / "paired_deltas.csv", paired)
    style=read_json(ROOT / "style_protocol.json")
    lines.extend([
        "",
        "风格对照的两组均从类别 prompt 生成池取样，且各自 210/210 张都通过原类别一致性。"
        f"未筛选对照中 {style['random_control_style_positive']}/210 张 CLIP 偏向线稿，风格组为 210/210。"
        "该对照衡量按风格分数选样的下游影响。",
        "",
        "[各种子结果](classification_by_seed.csv) · [逐类结果](per_class_by_seed.csv) · [配对增量](paired_deltas.csv)",
    ])
    (ROOT / "SUMMARY.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines),flush=True)


if __name__ == "__main__":
    main()
