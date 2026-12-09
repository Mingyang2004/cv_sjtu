import csv
import os
import sys
from pathlib import Path

from cv_sjtu.pacs import mix_generated, scan_pacs, split_by_domain


root = Path(sys.argv[1])
with (root / "matched65_14pct/synthetic_selection.csv").open() as stream:
    original = [r for r in csv.DictReader(stream) if r["group"] == "C"]
with (root / "class65_full/class/manifest.csv").open() as stream:
    generated = {r["input"]: r for r in csv.DictReader(stream)}
assert len(original) == 210 and len(generated) == 1503
photo, _ = scan_pacs("data/pacs", ["photo"])
train, _ = split_by_domain(photo, 0.1, 42)
assert set(generated) == {str(sample.path) for sample in train}
out = root / "class65_full/matched_C_pool"
pairs = []
for row in original:
    new = generated[row["input"]]
    assert new["seed"] == row["seed"] and new["strength"] == row["strength"] and new["label"] == row["label"]
    image = Path(new["output"])
    old_image = Path(row["output"])
    assert image.name == old_image.name and image.is_file()
    link = out / row["label"] / image.name
    link.parent.mkdir(parents=True, exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(os.path.relpath(image, link.parent))
    assert link.resolve() == image.resolve()
    pairs.append(dict(input=row["input"], label=row["label"], strength=row["strength"], seed=row["seed"],
                      old_output=row["output"], new_output=new["output"]))
old_mix, old_stats = mix_generated(train, root/"matched65_14pct/C_pool", 0.14, 42)
new_mix, new_stats = mix_generated(train, out, 0.14, 42)
fingerprint = lambda mix: [(s.label, s.path.stem, s.domain) for s in mix]
assert old_stats == new_stats == {"generated": 210, "real": 1293, "total": 1503}
assert fingerprint(old_mix) == fingerprint(new_mix)
with (root / "class65_full/prompt_pair_selection.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(pairs[0]))
    writer.writeheader()
    writer.writerows(pairs)
print("Prompt pair: exactly the same 210 synthetic source IDs and 1293 real paths")
