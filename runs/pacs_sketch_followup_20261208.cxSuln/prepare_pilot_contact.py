import csv
import json
import random
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

root = Path(sys.argv[1])
pilot = root / "prompt_pilot"
target = json.loads((root / "prompt_pilot_sources.json").read_text())
lookup = {}
for tag in ("old", "class", "sparse"):
    with (pilot / tag / "manifest.csv").open() as stream:
        lookup[tag] = {(row["input"], row["strength"]): row["output"] for row in csv.DictReader(stream)}
    assert len(lookup[tag]) == 63
out = pilot / "visual"
out.mkdir(exist_ok=True)
rng = random.Random(651503)
font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
records = []
for strength in ("0.45", "0.65"):
    for page in range(3):
        sheet = Image.new("RGB", (720, 1150), "#eaedef")
        draw = ImageDraw.Draw(sheet)
        draw.text((12, 8), f"strength {strength} / page {page+1} / three randomized prompts", font=font, fill="#151515")
        for row, source in enumerate(target[page*7:page*7+7]):
            tags = ["old", "class", "sparse"]
            rng.shuffle(tags)
            record = dict(strength=strength, idx=7*page+row+1, source=source, label=Path(source).parent.name)
            record.update(dict(zip("ABC", tags)))
            records.append(record)
            paths = [source, *(lookup[tag][(source, strength)] for tag in tags)]
            for i, name in enumerate(paths):
                with Image.open(name) as original:
                    thumb = ImageOps.contain(original.convert("RGB"), (165, 133))
                x, y = 10+178*i, 34+158*row
                sheet.paste(thumb, (x+(165-thumb.width)//2, y+18+(133-thumb.height)//2))
                draw.text((x, y), f'{record["idx"]:02d} '+("source" if i==0 else "ABC"[i-1]), font=font, fill="#151515")
        sheet.save(out / f"strength_{strength}_{page+1}.jpg", quality=86)
with (out / "blind_key.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(records[0]))
    writer.writeheader()
    writer.writerows(records)
print(out, len(records), "paired rows")
