import argparse
import csv
import json
import time
from pathlib import Path

import diffusers
import torch
import transformers
from diffusers import StableDiffusionImg2ImgPipeline

from cv_sjtu.i2i import prep_image, seed_for
from cv_sjtu.pacs import scan_pacs, split_by_domain


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("out", type=Path)
    cli.add_argument("--sources", type=Path)
    cli.add_argument("--variant", action="append", choices=["old", "class", "sparse"])
    args = cli.parse_args()
    source_root = Path("data/pacs/photo")
    source, _ = scan_pacs("data/pacs", ["photo"])
    train, _ = split_by_domain(source, 0.1, 42)
    train_ids = {str(s.path) for s in train}
    targets = json.loads(args.sources.read_text()) if args.sources else sorted(train_ids)
    assert targets and len(targets) == len(set(targets)) and set(targets) <= train_ids
    spec = json.loads(Path("data/pacs_sd15/config.json").read_text())
    old, negative = spec["prompt"], spec["negative_prompt"]
    variants = args.variant or ["old", "class", "sparse"]
    assert len(variants) == len(set(variants))
    args.out.mkdir(parents=True, exist_ok=True)
    args.out.joinpath("generation_spec.json").write_text(json.dumps({
        "source_count": len(targets), "variants": variants, "base_config": spec,
        "device": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "diffusers": diffusers.__version__, "transformers": transformers.__version__,
        "actual_model_path": "sd15",
    }, indent=2) + "\n")
    model = StableDiffusionImg2ImgPipeline.from_pretrained(
        "sd15", torch_dtype=torch.float16, local_files_only=True, safety_checker=None, requires_safety_checker=False,
    ).to("cuda")
    model.set_progress_bar_config(disable=True)
    keys = ["output", "input", "strength", "seed", "seconds", "label", "prompt", "negative_prompt", "variant"]
    total = len(targets) * len(spec["strengths"]) * len(variants)
    print("generation ready", total, torch.cuda.get_device_name(0), flush=True)
    count = 0
    stage_start = time.monotonic()
    for variant in variants:
        root = args.out / variant
        root.mkdir(exist_ok=True)
        manifest = root / "manifest.csv"
        complete = set()
        if manifest.exists():
            with manifest.open(newline="") as stream:
                complete = {row["output"] for row in csv.DictReader(stream) if Path(row["output"]).is_file()}
        with manifest.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            if stream.tell() == 0:
                writer.writeheader()
            for src in targets:
                path = Path(src)
                rel = path.relative_to(source_root)
                label = rel.parts[0]
                phrase = f'{"an" if label == "elephant" else "a"} {label}'
                if variant == "old":
                    prompt, neg = old, negative
                elif variant == "class":
                    prompt = f"a pencil sketch drawing of {phrase}, black and white line art, clean white background"
                    neg = negative
                else:
                    prompt = (f"A simple hand-drawn black ink outline of a single {label} on a plain white background. "
                              "Clear recognizable silhouette, few interior lines, sparse unshaded contour drawing.")
                    neg = negative + ", colored background, scenic background, shadows, shading, hatching, gradients, drawing tools"
                image = prep_image(path, spec["size"])
                seed = seed_for(spec["seed_strategy"], spec["base_seed"], str(rel))
                for strength in spec["strengths"]:
                    output = (root / f"strength_{strength:.2f}" / rel).with_suffix(".png")
                    if str(output) not in complete:
                        output.parent.mkdir(parents=True, exist_ok=True)
                        gen = torch.Generator("cuda").manual_seed(seed)
                        start = time.monotonic()
                        result = model(image=image, prompt=prompt, negative_prompt=neg, strength=strength,
                                       num_inference_steps=spec["steps"], guidance_scale=spec["guidance"],
                                       generator=gen, num_images_per_prompt=1)
                        temporary = output.with_suffix(".tmp")
                        result.images[0].save(temporary, format="PNG")
                        temporary.replace(output)
                        writer.writerow(dict(output=output, input=src, label=label, strength=f"{strength:.2f}", seed=seed,
                                             seconds=round(time.monotonic()-start, 3), prompt=prompt,
                                             negative_prompt=neg, variant=variant))
                        stream.flush()
                    count += 1
                    if count % 21 == 0 or count == total:
                        print(f"{variant} {count}/{total} ({time.monotonic()-stage_start:.1f}s)", flush=True)
        with manifest.open(newline="") as stream:
            entries=list(csv.DictReader(stream))
        assert len(entries) == len(targets) * len(spec["strengths"]) == len({r["output"] for r in entries})
        assert all(Path(r["output"]).is_file() for r in entries)
    print("generation completed", count, flush=True)


if __name__ == "__main__":
    main()
