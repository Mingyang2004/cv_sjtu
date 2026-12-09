import argparse
import csv
import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import clip
from PIL import Image
import torch

from cv_sjtu.pacs import scan_pacs, split_by_domain


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--weights", default="/home/ubuntu/.cache/clip/ViT-B-32.pt")
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--manifest", type=Path, default=Path("data/pacs_sd15/manifest.csv"))
    cli.add_argument("--expected", type=int, default=4509)
    args = cli.parse_args()

    source, classes = scan_pacs("data/pacs", ["photo"])
    train, _ = split_by_domain(source, 0.1, 42)
    train_ids = {str(sample.path): sample.label for sample in train}
    with args.manifest.open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row["input"] in train_ids]
    assert len(rows) == args.expected
    assert len({row["output"] for row in rows}) == len(rows)
    if args.expected == 4509:
        assert Counter(row["strength"] for row in rows) == {"0.25": 1503, "0.45": 1503, "0.65": 1503}

    start = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    model, preprocess = clip.load(args.weights, device=args.device, jit=False)
    model.eval()
    phrases = [f'{"an" if label == "elephant" else "a"} {label}' for label in classes]
    semantic = [f"an image depicting {phrase}" for phrase in phrases]
    sketch = [f"a sparse black ink outline drawing of {phrase} on a blank white background" for phrase in phrases]
    photo = [f"a real photograph of {phrase}" for phrase in phrases]
    by_group = defaultdict(list)
    n = len(classes)
    predictions = []
    with torch.inference_mode():
        texts = torch.nn.functional.normalize(model.encode_text(clip.tokenize(semantic + sketch + photo).to(args.device)).float())
        for offset in range(0, len(rows), 48):
            batch = rows[offset:offset + 48]
            images = []
            for row in batch:
                with Image.open(row["output"]) as im:
                    images.append(preprocess(im))
            feats = torch.nn.functional.normalize(model.encode_image(torch.stack(images).to(args.device)).float())
            scores = (feats @ texts.T).cpu().tolist()
            for row, values in zip(batch, scores):
                label = train_ids[row["input"]]
                index = classes.index(label)
                sem = values[:n]
                predicted = classes[max(range(n), key=sem.__getitem__)]
                margin = sem[index] - max(value for j, value in enumerate(sem) if j != index)
                style = values[n + index] - values[2 * n + index]
                result = dict(row, label=label, predicted=predicted, match=int(predicted == label), margin=margin,
                              sketch_score=values[n + index], photo_score=values[2 * n + index], style_score=style)
                result.update({f"score_{name}": score for name, score in zip(classes, sem)})
                predictions.append(result)
                for group in (row["strength"], f'{row["strength"]}/{label}'):
                    by_group[group].append(result)
            if (offset // 48) % 10 == 0 or offset + len(batch) == len(rows):
                print(f"scored {offset + len(batch)}/{len(rows)} ({time.monotonic()-start:.1f}s)", flush=True)

    temporary = args.out / "clip_scores.partial.csv"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    temporary.replace(args.out / "clip_scores.csv")
    groups = {}
    for group, results in sorted(by_group.items()):
        groups[group] = {
            "n": len(results),
            "clip_agree": mean(row["match"] for row in results),
            "style_preference": mean(row["style_score"] > 0 for row in results),
            "mean_style_score": mean(row["style_score"] for row in results),
            "mean_margin": mean(row["margin"] for row in results),
            "predicted_counts": dict(Counter(row["predicted"] for row in results)),
        }
    summary = dict(device=args.device, weights=args.weights, manifest=str(args.manifest),
                   text_prompts=dict(semantic=semantic, sketch=sketch, photo=photo),
                   seconds=time.monotonic() - start, count=len(predictions), groups=groups)
    (args.out / "clip_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("completed CLIP scoring", len(predictions), flush=True)


if __name__ == "__main__":
    main()
