import argparse
import csv
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

from cv_sjtu.pacs import mix_generated, scan_pacs, split_by_domain


cli = argparse.ArgumentParser()
cli.add_argument("out", type=Path)
args = cli.parse_args()
source, classes = scan_pacs("data/pacs", ["photo"])
train, val = split_by_domain(source, 0.1, 42)
train_ids = {str(s.path) for s in train}
with (args.out / "clip/clip_scores.csv").open() as stream:
    rows = [r for r in csv.DictReader(stream) if r["strength"] == "0.65"]
assert len(rows) == 1503 and {r["input"] for r in rows} == train_ids
by_class = defaultdict(list)
for row in rows:
    by_class[row["label"]].append(row)
quotas = {label: round(len(by_class[label]) * 0.14) for label in classes}
assert sum(quotas.values()) == 210
rng = random.Random(42)
root = args.out / "matched65_14pct"
root.mkdir(exist_ok=True)
metadata = []
for label in classes:
    raw = sorted(by_class[label], key=lambda row: row["input"])
    accepted = [row for row in raw if row["match"] == "1"]
    for group, pool in (("C", raw), ("D", accepted)):
        chosen = rng.sample(pool, quotas[label])
        for row in chosen:
            path = Path(row["output"])
            dest = root / f"{group}_pool" / label / path.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.is_symlink():
                dest.symlink_to(os.path.relpath(path, dest.parent))
            assert dest.resolve() == path.resolve() and dest.is_file()
            metadata.append(dict(group=group, **row))
with (root / "synthetic_selection.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(metadata[0]))
    writer.writeheader()
    writer.writerows(metadata)
selection = {}
for group in "CD":
    mixed, stats = mix_generated(train, root / f"{group}_pool", 0.14, 42)
    assert stats == {"real": 1293, "generated": 210, "total": 1503}
    real = [item.path for item in mixed if item.domain != "generated"]
    generated = [item for item in mixed if item.domain == "generated"]
    assert Counter(item.label for item in generated) == quotas
    assert not {item.path for item in val}.intersection(real)
    selection[group] = real
assert selection["C"] == selection["D"]
policy = dict(strength=0.65, seed=42, ratio=210/1503, synthetic_quotas=quotas, real_count=1293,
              selection="C uniform from each class; D uniform from CLIP top-1 original-label agreement",
              reason="The 0.65 pool has 24 CLIP-agreeing giraffes out of 171, so matched proportional quotas are feasible up to 14%.")
(root / "policy.json").write_text(json.dumps(policy, indent=2)+"\n")
print(policy)
