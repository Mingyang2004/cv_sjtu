import csv
import json
import math
from pathlib import Path

out = Path(__file__).resolve().parent
project = out.parents[2]
followup = out.parent
root = project / "runs"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


specs = [
    ("A", "historical", 0, "", root / "pacs_photo2sketch_A", out / "historical_eval/A/sketch_eval.json"),
]
for strength in ("0.25", "0.45", "0.65"):
    for pct in (20, 60, 80):
        name = f"C_strength_{strength}_{pct}"
        specs.append((name, "historical", round(1503*pct/100), strength,
                      root / f"pacs_photo2_sketch_C/strength_{strength}/{pct}", out / f"historical_eval/{name}/sketch_eval.json"))
for strength in ("0.25", "0.45", "0.65"):
    path = followup / f"c100/strength_{strength}"
    specs.append((f"C100_{strength}", "followup", 1503, strength, path, path/"sketch_eval.json"))
for name, rel in (
    ("C14_old_raw", "matched65_14pct/C"),
    ("D14_old_clip", "matched65_14pct/D"),
    ("C14_class_prompt_raw", "class65_full/matched_C"),
):
    path = followup/rel
    specs.append((name, "followup", 210, "0.65", path, path/"sketch_eval.json"))

base = read_json(specs[0][-1])
rows, per_class = [], []
for name, phase, synthetic, strength, run, eva in specs:
    archived = read_json(run/"summary.json")
    common = read_json(eva)
    with (run/"metrics.csv").open(newline="") as stream:
        epochs = list(csv.DictReader(stream))
    matrix = common["confusion_matrix"]
    classes = common["classes"]
    assert len(classes)==7 and common["n"]==3929 and sum(map(sum,matrix))==3929
    assert [int(row["epoch"]) for row in epochs]==list(range(1,31))
    if phase=="followup":
        assert all(not row["test_top1"] for row in epochs)
    correct = sum(row[i] for i,row in enumerate(matrix))
    f1 = sum(2*matrix[i][i]/max(1,sum(matrix[i])+sum(row[i] for row in matrix)) for i in range(7))/7
    assert math.isclose(correct/3929,common["top1"]) and math.isclose(f1,common["macro_f1"])
    assert common["best_epoch"]==archived["best_epoch"]
    historical = archived.get("test_top1_at_best_val")
    rows.append(dict(
        run=name, phase=phase, strength=strength, seed=42, train_size=1503,
        synthetic_count=synthetic, real_photo_count=1503-synthetic, synthetic_pct=round(synthetic/1503*100,4),
        photo_val_top1_pct=round(archived["best_top1"]*100,4), best_epoch=common["best_epoch"],
        original_sketch_top1_pct=round(historical*100,4) if historical is not None else "",
        common_sketch_top1_pct=round(common["top1"]*100,4),
        common_macro_f1_pct=round(f1*100,4), sketch_correct=correct, sketch_size=3929,
        top1_delta_vs_A_pp=round((common["top1"]-base["top1"])*100,4),
        macro_f1_delta_vs_A_pp=round((f1-base["macro_f1"])*100,4),
        epoch_seconds_total=round(sum(float(row["seconds"]) for row in epochs),2),
        run_dir=str(run.relative_to(project)), eval_json=str(eva.relative_to(project))))
    for i,label in enumerate(classes):
        support = sum(matrix[i])
        predicted = sum(row[i] for row in matrix)
        tp = matrix[i][i]
        per_class.append(dict(run=name, label=label, support=support, predicted=predicted, correct=tp,
                              recall_pct=round(100*tp/support,4),
                              precision_pct=round(100*tp/max(1,predicted),4),
                              f1_pct=round(200*tp/max(1,support+predicted),4)))
assert len(rows)==16 and len(per_class)==112
write_table(out/"classification_results.csv",rows)
write_table(out/"per_class_results.csv",per_class)

clip = read_json(followup/"clip/clip_summary.json")["groups"]
visual = read_json(followup/"visual_audit/visual_summary.json")
full = read_json(followup/"class65_full/full_prompt_comparison.json")["all"]
quality = []
for strength in ("0.25","0.45","0.65"):
    c,v = clip[strength],visual[strength]
    quality.append(dict(dataset="old_full",strength=strength,count=c["n"],
                        clip_label_agree=round(c["n"]*c["clip_agree"]),
                        clip_style_positive=round(c["n"]*c["style_preference"]),
                        mean_clip_style_score=c["mean_style_score"],
                        visual_count=sum(v.get(k,0) for k in "YNU"),
                        visual_wrong_class=v.get("N",0),visual_uncertain_class=v.get("U",0),
                        visual_photo_like=v.get("P",0)))
quality.append(dict(
    dataset="class_prompt_full",strength="0.65",count=full["count"],
    clip_label_agree=full["new_agree"],clip_style_positive=full["new_sketch_preference"],
    mean_clip_style_score=full["new_mean_style"],visual_count="",visual_wrong_class="",
    visual_uncertain_class="",visual_photo_like=""))
write_table(out/"generation_quality.csv",quality)
for row in rows:
    print(row["run"],row["original_sketch_top1_pct"],row["common_sketch_top1_pct"],row["common_macro_f1_pct"],row["epoch_seconds_total"])
