import csv
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import mean


root = Path(sys.argv[1])
pilot = root / "prompt_pilot"
subset = set(json.loads((root / "prompt_pilot_sources.json").read_text()))
assert len(subset) == 21
with (root / "clip/clip_scores.csv").open() as f:
    archive = [r for r in csv.DictReader(f) if r["input"] in subset]
reference = {(r["input"], r["strength"], r["seed"]) for r in archive}
assert len(archive) == len(reference) == 63
all_rows = {"archived_old": archive}
for tag in ("old", "class", "sparse"):
    with (pilot / tag / "clip/clip_scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 63 and {(r["input"], r["strength"], r["seed"]) for r in rows} == reference
    all_rows[tag] = rows
summary = []
for tag, rows in all_rows.items():
    for strength in ("0.25", "0.45", "0.65", "all"):
        group = [r for r in rows if strength == "all" or r["strength"] == strength]
        summary.append(dict(variant=tag, strength=strength, n=len(group),
                            class_match=sum(r["match"] == "1" for r in group),
                            style_positive=sum(float(r["style_score"]) > 0 for r in group),
                            mean_margin=mean(float(r["margin"]) for r in group),
                            mean_style=mean(float(r["style_score"]) for r in group)))
    assert Counter(r["label"] for r in rows) == {label: 9 for label in {r["label"] for r in archive}}
with (pilot / "pilot_comparison.csv").open("w", newline="") as f:
    writer=csv.DictWriter(f,fieldnames=list(summary[0]))
    writer.writeheader()
    writer.writerows(summary)
print(json.dumps(summary, indent=2))
