import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean


root = Path(sys.argv[1])
with (root / "clip/clip_scores.csv").open() as stream:
    old = {row["input"]: row for row in csv.DictReader(stream) if row["strength"] == "0.65"}
with (root / "class65_full/clip/clip_scores.csv").open() as stream:
    new = {row["input"]: row for row in csv.DictReader(stream)}
assert len(old) == len(new) == 1503 and old.keys() == new.keys()
groups = defaultdict(list)
for key in old:
    a, b = old[key], new[key]
    assert a["seed"] == b["seed"] and a["strength"] == b["strength"] and a["label"] == b["label"]
    groups["all"].append((a, b))
    groups[a["label"]].append((a, b))
report = {}
for name, rows in sorted(groups.items()):
    report[name] = {
        "count": len(rows),
        "old_agree": sum(a["match"] == "1" for a, _ in rows),
        "new_agree": sum(b["match"] == "1" for _, b in rows),
        "gained_agreement": sum(a["match"] == "0" and b["match"] == "1" for a, b in rows),
        "lost_agreement": sum(a["match"] == "1" and b["match"] == "0" for a, b in rows),
        "old_sketch_preference": sum(float(a["style_score"]) > 0 for a, _ in rows),
        "new_sketch_preference": sum(float(b["style_score"]) > 0 for _, b in rows),
        "old_mean_style": mean(float(a["style_score"]) for a, _ in rows),
        "new_mean_style": mean(float(b["style_score"]) for _, b in rows),
    }
directory = root / "class65_full"
(directory / "full_prompt_comparison.json").write_text(json.dumps(report, indent=2)+"\n")
with (directory / "full_prompt_comparison.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=["class", *report["all"]])
    writer.writeheader()
    for label, row in report.items():
        writer.writerow({"class": label, **row})
print(json.dumps(report, indent=2))
