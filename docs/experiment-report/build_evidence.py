"""Build the report tables and figures from recorded PACS evaluation outputs."""

import csv
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from PIL import Image

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
os.chdir(REPO)
FOLLOW = Path("runs/pacs_sketch_followup_20261208.cxSuln")
ROBUST = Path("runs/pacs_sketch_robustness_20261208.az8lv8")
HYBRID = Path("runs/pacs_sketch_style_hybrid_20261208.SbLQW0")
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

LABELS = {
    "A": "A 纯 Photo", "B": "B 常规增强", "old_C": "C 旧 prompt，未筛选",
    "old_D": "D 旧 prompt，CLIP 类别筛选", "class_C": "类别 prompt C，未筛选",
    "style": "类别 prompt + 风格筛选", "B_style": "B + 筛选生成图",
}
PAIRS = [
    ("B", "A", "传统增强 B vs. A", "B vs A"),
    ("old_C", "A", "旧 C vs. A", "Old C vs A"),
    ("old_D", "old_C", "CLIP 筛选 D vs. 旧 C", "D vs old C"),
    ("class_C", "old_C", "类别提示 vs. 旧 C", "Class prompt vs old C"),
    ("style", "class_C", "风格筛选 vs. 同池随机选图", "Style filter vs class prompt"),
    ("old_D", "B", "CLIP 筛选 D vs. 常规增强 B", "D vs B"),
    ("B_style", "B", "B + 筛选生成图 vs. B", "B + synthetic vs B"),
]


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_eval(path):
    e = json_file(path)
    m = e["confusion_matrix"]
    assert len(m) == 7 and all(len(row) == 7 for row in m)
    assert sum(map(sum,m)) == e["n"] == 3929
    assert math.isclose(sum(m[i][i] for i in range(7))/3929, e["top1"])
    assert math.isclose(mean(2*m[i][i]/max(1,sum(m[i])+sum(row[i] for row in m)) for i in range(7)), e["macro_f1"])
    return e


def table(headers, rows):
    def line(row):
        return "| " + " | ".join(map(str, row)) + " |"
    return "\n".join([line(headers), line(["---"]+["---:"]*(len(headers)-1)), *(line(row) for row in rows)])


def stat(values, signed=False):
    left = f"{mean(values):+.2f}" if signed else f"{mean(values):.2f}"
    return f"{left} ± {stdev(values):.2f}"


def scores(e):
    return (100*e["top1"], 100*e["macro_f1"])


archive = csv_rows(FOLLOW / "comparison/classification_results.csv")
legacy = [r for r in archive if r["phase"] == "historical" or r["run"].startswith("C100_")]
assert len(legacy) == 13

current = {(r["group"], int(r["seed"])): r for r in csv_rows(ROBUST / "classification_by_seed.csv")
           if r["group"] in {"A", "old_C", "old_D"}}
current.update({(r["group"], int(r["seed"])): r for r in csv_rows(HYBRID / "by_seed.csv")})
assert set(current) == {(group,seed) for group in LABELS for seed in (42,43,44)}

records, evals = [], {}
for r in legacy:
    location, ep = Path(r["run_dir"]), Path(r["eval_json"])
    ev = read_eval(ep)
    assert abs(100*ev["top1"]-float(r["common_sketch_top1_pct"])) < 0.00006
    records.append(dict(cohort="historical_grid" if r["phase"]=="historical" else "synthetic_only",
                        group=r["run"], seed=42, strength=r["strength"], train_n=1503, real_photo_n=r["real_photo_count"],
                        synthetic_n=r["synthetic_count"], photo_val_top1_pct=100*ev["photo_val_top1"],
                        sketch_top1_pct=100*ev["top1"], sketch_macro_f1_pct=100*ev["macro_f1"],
                        archived_sketch_top1_pct=r["original_sketch_top1_pct"],
                        best_epoch=ev["best_epoch"], run_dir=str(location), eval_json=str(ep)))

for (group, seed), r in sorted(current.items(), key=lambda p: (list(LABELS).index(p[0][0]), p[0][1])):
    location = Path(r["checkpoint"]).parent
    ep = location / "sketch_eval.json"
    ev = read_eval(ep)
    with (location/"metrics.csv").open(newline="") as stream:
        epochs = list(csv.DictReader(stream))
    assert [int(row["epoch"]) for row in epochs] == list(range(1,31))
    assert all(not row["test_top1"] for row in epochs)
    assert abs(100*ev["top1"]-float(r["top1_pct"])) < 0.00006
    assert abs(100*ev["macro_f1"]-float(r["macro_f1_pct"])) < 0.00006
    evals[group, seed] = ev
    synth = 0 if group in ("A","B") else 210
    records.append(dict(cohort="three_seed_main",group=group,seed=seed,strength="0.65" if synth else "",
                        train_n=1503,real_photo_n=1503-synth,synthetic_n=synth,
                        photo_val_top1_pct=100*ev["photo_val_top1"],sketch_top1_pct=100*ev["top1"],
                        sketch_macro_f1_pct=100*ev["macro_f1"],archived_sketch_top1_pct="",
                        best_epoch=ev["best_epoch"],run_dir=str(location),eval_json=str(ep)))
assert len(records) == 34 and len({Path(r["run_dir"]).resolve() for r in records})==34
assert all((Path(r["run_dir"])/"best.pt").is_file() for r in records)
with (OUT/"pacs_all_runs.csv").open("w",encoding="utf-8-sig",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(records[0]))
    writer.writeheader()
    for row in records:
        writer.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})

text = {}
classes = evals["B",42]["classes"]
support = {c: sum(evals["B",42]["confusion_matrix"][i]) for i,c in enumerate(classes)}
train_counts = Counter(r["label"] for r in csv_rows(FOLLOW/"splits/photo_train.csv"))
val_counts = Counter(r["label"] for r in csv_rows(FOLLOW/"splits/photo_val.csv"))
zh = dict(dog="狗",elephant="大象",giraffe="长颈鹿",guitar="吉他",horse="马",house="房子",person="人")
text["DATA"] = table(["类别", "Photo 训练", "Photo 验证", "Sketch 测试"],
    [(zh[c],train_counts[c],val_counts[c],support[c]) for c in classes] +
    [("合计",sum(train_counts.values()),sum(val_counts.values()),sum(support.values()))])
assert (sum(train_counts.values()),sum(val_counts.values()),sum(support.values())) == (1503,167,3929)

old = {r["group"]:r for r in records[:13]}
def cell(r):
    return f'{r["sketch_top1_pct"]:.2f} / {r["sketch_macro_f1_pct"]:.2f}'
text["GRID"] = table(["Strength", "20%（301 张）", "60%（902 张）", "80%（1,202 张）", "C-100（1,503 张）"],
    [(strength, *(cell(old[f"C_strength_{strength}_{pct}"]) for pct in (20,60,80)),cell(old[f"C100_{strength}"]))
     for strength in ("0.25","0.45","0.65")])

quality = csv_rows(FOLLOW/"comparison/generation_quality.csv")
text["QUALITY"] = table(["候选池", "Strength", "CLIP 标签一致", "CLIP 偏向线稿", "目视明显错类", "目视仍有照片感"],[
    ("旧 prompt" if r["dataset"]=="old_full" else "类别 prompt", r["strength"],
     f'{int(r["clip_label_agree"]):,}/{int(r["count"]):,}', f'{int(r["clip_style_positive"]):,}/{int(r["count"]):,}',
     "—" if not r["visual_count"] else f'{r["visual_wrong_class"]}/{r["visual_count"]}',
     "—" if not r["visual_count"] else f'{r["visual_photo_like"]}/{r["visual_count"]}')
    for r in quality])
pilot = {(r["variant"],r["strength"]):r for r in csv_rows(FOLLOW/"prompt_pilot/pilot_comparison.csv")}
text["PILOT"] = table(["提示词", "0.25 标签一致", "0.45 标签一致", "0.65 标签一致", "三档合计偏向线稿"],[
    (label, *(f'{pilot[tag,strength]["class_match"]}/21' for strength in ("0.25","0.45","0.65")),
     f'{pilot[tag,"all"]["style_positive"]}/63')
    for tag,label in (("old","旧 prompt"),("class","旧 prompt + 原类别"),("sparse","类别 + 细粒度简笔画描述"))])

main_rows = []
for group,label in LABELS.items():
    t, f = zip(*(scores(evals[group,seed]) for seed in (42,43,44)))
    mix = "1,503 + 0" if group in ("A","B") else "1,293 + 210"
    main_rows.append((label,mix,stat(t),stat(f)))
text["MAIN"] = table(["训练组", "Photo + 生成图", "Sketch Top-1 (%)", "Sketch Macro-F1 (%)"],main_rows)
deltas = {}
for tr,ct,label,short in PAIRS:
    values = [[a-b for a,b in zip(scores(evals[tr,seed]), scores(evals[ct,seed]))] for seed in (42,43,44)]
    deltas[tr,ct] = list(zip(*values))
text["PAIRS"] = table(["同种子配对", "Top-1 差值（百分点）", "Macro-F1 差值（百分点）", "双指标均提高的种子数"],[
    (label,stat(deltas[tr,ct][0],True),stat(deltas[tr,ct][1],True),
     f'{sum(t>0 and f>0 for t,f in zip(*deltas[tr,ct]))}/3') for tr,ct,label,short in PAIRS])
text["FINAL_SEEDS"] = table(["seed", "B Top-1 / Macro-F1 (%)", "B + 筛选图 Top-1 / Macro-F1 (%)", "Top-1 变化（pp）", "Macro-F1 变化（pp）"],[
    (seed, *(f"{x:.2f} / {y:.2f}" for x,y in (scores(evals[g,seed]) for g in ("B","B_style"))),
     *(f'{deltas["B_style","B"][i][j]:+.2f}' for i in range(2))) for j,seed in enumerate((42,43,44))])
text["RECALL"] = table(["Sketch 类别", "支持数", "B 平均召回 (%)", "B + 筛选图平均召回 (%)"],[
    (zh[c],support[c],*(f'{100*mean(evals[g,seed]["per_class_accuracy"][c] for seed in (42,43,44)):.2f}'
        for g in ("B","B_style"))) for c in classes])

# Paired changes preserve the single-seed dots and make the two metrics directly readable.
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
for j, ax in enumerate(axes):
    all_values = [x for tr,ct,_,_ in PAIRS for x in deltas[tr,ct][j]]
    for i,(tr,ct,label,short) in enumerate(PAIRS):
        vals = deltas[tr,ct][j]
        color = "#087b81" if tr=="B_style" or tr=="style" else "#395679"
        ax.scatter(vals,[i-0.12,i,i+0.12],color=color,s=38,alpha=0.58,zorder=3,linewidths=0)
        ax.scatter(mean(vals),i,marker="D",s=41,facecolors=color,edgecolors="white",linewidths=0.8,zorder=4)
    ax.axvline(0,color="#77828f",lw=1)
    ax.set_xlim(min(all_values+[0])-0.9,max(all_values+[0])+1.15)
    ax.grid(axis="x",color="#e2e8ee",lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel(("Top-1","Macro-F1")[j]+" change (percentage points)")
    ax.set_yticks(range(len(PAIRS)),[x[3] for x in PAIRS])
    ax.tick_params(axis="y",length=0)
axes[0].invert_yaxis()
fig.tight_layout(pad=1.3)
fig.savefig(FIG/"paired_deltas.png",dpi=160,facecolor="white")
plt.close(fig)

fig, axes = plt.subplots(1,2,figsize=(12.1,5.7),layout="constrained")
for ax,g,title in zip(axes,("B","B_style"),("B: standard augmentation","B + selected synthetic images")):
    matrix = [[sum(evals[g,seed]["confusion_matrix"][i][j] for seed in (42,43,44))/(3*support[classes[i]])*100
               for j in range(7)] for i in range(7)]
    im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100)
    ax.set_title(title,fontsize=12,pad=10)
    ax.set_xticks(range(7),classes,rotation=45,ha="right",fontsize=9)
    ax.set_yticks(range(7),classes,fontsize=9)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    for i, row in enumerate(matrix):
        for j,v in enumerate(row):
            ax.text(j,i,"–" if v==0 else f"{v:.1f}",ha="center",va="center",fontsize=8.5,color="white" if v>=57 else "#17304a")
bar = fig.colorbar(im,ax=axes,shrink=.82,pad=.035)
bar.set_label("Percent within each true class")
fig.savefig(FIG/"confusion_b_and_hybrid.png",dpi=160,facecolor="white")
plt.close(fig)

example = "giraffe/004894"
paths = [Path(f"data/pacs/photo/{example}.jpg"),
         *(Path(f"data/pacs_sd15/strength_{s}/{example}.png") for s in ("0.25","0.45","0.65")),
         HYBRID.parent/"pacs_sketch_followup_20261208.cxSuln/class65_full/class/strength_0.65"/f"{example}.png"]
fig, axes = plt.subplots(1,len(paths),figsize=(11.6,2.65),layout="constrained")
for ax,path,label in zip(axes,paths,("Source Photo","Old · 0.25","Old · 0.45","Old · 0.65","Class prompt · 0.65")):
    with Image.open(path) as im:
        ax.imshow(im.convert("RGB"))
    ax.set_title(label,fontsize=9.5)
    ax.axis("off")
fig.savefig(FIG/"strength_example.png",dpi=160,facecolor="white")
plt.close(fig)

if len(sys.argv)>1:
    Path(sys.argv[1]).write_text(json.dumps(text,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print("Verified 34 unique completed training runs, 21 main runs with three seeds, and built three figures.")
