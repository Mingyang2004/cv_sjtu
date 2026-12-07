"""Stable Diffusion v1.5 image-to-image generation over a folder of images.

Local weights only (nothing is downloaded at run time), a fixed prompt and
negative prompt for the whole run, batch size 1, and a reproducible seed
strategy. Every run writes its own log file, a config snapshot and a manifest
CSV recording the seed used for every output image.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import secrets
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import yaml
from PIL import Image, ImageOps

from .utils import human_time, resolve_device, setup_logging

IMG_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

DEFAULT_PROMPT = (
    "a pencil sketch drawing, black and white line art, clean white background"
)
DEFAULT_NEGATIVE_PROMPT = (
    "photo, photograph, colorful, realistic, watermark, text, signature, "
    "blurry, low quality, deformed, extra limbs"
)
SEED_STRATEGIES = ("fixed", "per-image", "random")


@dataclass
class I2IConfig:
    """Everything needed for one i2i run. Batch size is 1 by design."""

    model_path: str = "sd15"  # local diffusers directory, no network
    input_root: str = "data/pacs/photo"  # images are discovered recursively
    output_root: str = "data/pacs_sd15"  # one subdir per strength, mirrors input layout
    size: int = 512
    strengths: tuple[float, ...] = (0.25, 0.45, 0.65)
    steps: int = 30
    guidance: float = 7.5
    prompt: str = DEFAULT_PROMPT
    negative_prompt: str = DEFAULT_NEGATIVE_PROMPT
    seed_strategy: str = "per-image"  # fixed | per-image | random
    base_seed: int = 42
    limit: int = 0  # 0 = all images; >0 = smoke test on the first N
    overwrite: bool = False  # regenerate outputs that already exist
    device: str = "auto"
    dtype: str = "auto"  # fp16 on cuda, fp32 otherwise
    log_every: int = 50


def find_images(root: Path) -> list[Path]:
    """All image files under ``root``, sorted for deterministic ordering."""
    if not root.is_dir():
        raise FileNotFoundError(f"input_root is not a directory: {root}")
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def prep_image(path: Path, size: int) -> Image.Image:
    """Resize so the short side covers ``size``, then center-crop a ``size`` square."""
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left, top = (new_w - size) // 2, (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def seed_for(strategy: str, base_seed: int, rel_path: str) -> int:
    """Seed for one image under the chosen strategy.

    fixed:     every image uses ``base_seed``.
    per-image: deterministic seed derived from the image path, so reruns are
               identical but different images get different seeds. The same
               seed is reused across strengths of one image, which keeps the
               strength sweep comparable.
    random:    a fresh random seed on every call; the value used is recorded
               in the manifest.
    """
    if strategy == "fixed":
        return base_seed
    if strategy == "per-image":
        digest = hashlib.md5(rel_path.encode("utf-8")).digest()
        return (base_seed + int.from_bytes(digest[:4], "little")) % (2**31 - 1)
    if strategy == "random":
        return secrets.randbelow(2**31 - 1)
    raise ValueError(f"unknown seed strategy: {strategy!r} (choose from {SEED_STRATEGIES})")


def load_yaml_config(path: str | Path) -> dict:
    """Read an i2i YAML file into argparse defaults (underscore key names).

    Precedence is I2IConfig defaults < this file < CLI flags. Unknown keys are
    rejected so typos surface immediately instead of being silently ignored.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"config file not found: {path}")
    with open(path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a mapping of config keys")
    valid = {f.name for f in fields(I2IConfig)}
    unknown = sorted(set(data) - valid)
    if unknown:
        raise ValueError(f"unknown keys in {path}: {unknown} (valid keys: {sorted(valid)})")
    out = dict(data)
    for name in ("size", "steps", "base_seed", "limit", "log_every"):
        if name in out:
            out[name] = int(out[name])
    if "guidance" in out:
        out["guidance"] = float(out["guidance"])
    if "strengths" in out:
        if not isinstance(out["strengths"], (list, tuple)):
            raise ValueError(f"strengths in {path} must be a YAML list, e.g. [0.25, 0.45]")
        out["strengths"] = [float(s) for s in out["strengths"]]
    return out


def build_parser() -> argparse.ArgumentParser:
    cfg = I2IConfig()
    p = argparse.ArgumentParser(
        description="SD v1.5 img2img over a folder (local weights, fixed prompts, seeded)"
    )
    p.add_argument("--config", default=None,
                   help="YAML file with i2i hyperparameters; CLI flags override it")
    p.add_argument("--model-path", default=cfg.model_path, help="local diffusers model directory")
    p.add_argument("--input-root", default=cfg.input_root, help="folder of input images (recursive)")
    p.add_argument("--output-root", default=cfg.output_root, help="one subdir per strength is created here")
    p.add_argument("--size", type=int, default=cfg.size, help="resize+center-crop to size*size")
    p.add_argument("--strengths", type=float, nargs="+", default=list(cfg.strengths),
                   help="denoising strengths, one output per image per strength")
    p.add_argument("--steps", type=int, default=cfg.steps, help="num_inference_steps")
    p.add_argument("--guidance", type=float, default=cfg.guidance, help="guidance scale (CFG)")
    p.add_argument("--prompt", default=cfg.prompt, help="fixed prompt used for every image")
    p.add_argument("--negative-prompt", default=cfg.negative_prompt,
                   help="fixed negative prompt used for every image")
    p.add_argument("--seed-strategy", choices=SEED_STRATEGIES, default=cfg.seed_strategy,
                   help="fixed: one seed for all | per-image: deterministic per path | random")
    p.add_argument("--base-seed", type=int, default=cfg.base_seed)
    p.add_argument("--limit", type=int, default=cfg.limit, help=">0: only the first N images (smoke test)")
    p.add_argument("--overwrite", action="store_true", help="regenerate outputs that already exist")
    p.add_argument("--device", default=cfg.device, help="auto | cuda | cuda:0 | cpu")
    p.add_argument("--dtype", choices=("auto", "fp16", "fp32"), default=cfg.dtype)
    p.add_argument("--log-every", type=int, default=cfg.log_every)
    return p


def parse_args(argv: list[str] | None) -> I2IConfig:
    # Two-pass parse: find --config first so YAML values can become argparse defaults.
    # Precedence: I2IConfig defaults < YAML file < CLI flags.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    cfg_file, _ = pre.parse_known_args(argv)
    parser = build_parser()
    if cfg_file.config:
        parser.set_defaults(**load_yaml_config(cfg_file.config))
    args = parser.parse_args(argv)
    bad = [s for s in args.strengths if not 0.0 < s <= 1.0]
    if bad:
        raise ValueError(f"strengths must be in (0, 1], got {bad}")
    if args.size < 64:
        raise ValueError(f"size must be >= 64, got {args.size}")
    if args.steps < 1 or args.guidance <= 0:
        raise ValueError("steps must be >= 1 and guidance > 0")
    return I2IConfig(
        model_path=args.model_path,
        input_root=args.input_root,
        output_root=args.output_root,
        size=args.size,
        strengths=tuple(args.strengths),
        steps=args.steps,
        guidance=args.guidance,
        prompt=args.prompt,
        negative_prompt=args.negative_prompt,
        seed_strategy=args.seed_strategy,
        base_seed=args.base_seed,
        limit=args.limit,
        overwrite=args.overwrite,
        device=args.device,
        dtype=args.dtype,
        log_every=args.log_every,
    )


def main(argv: list[str] | None = None) -> None:
    cfg = parse_args(argv)
    out_root = Path(cfg.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(log_file=out_root / "i2i.log")
    try:
        run(cfg, out_root, logger)
    except BaseException:  # record crashes in the log file, like cv-train
        logger.exception("i2i generation aborted")
        raise


def run(cfg: I2IConfig, out_root: Path, logger: logging.Logger) -> None:
    import torch  # lazy: keep this module importable without torch installed

    from diffusers import StableDiffusionImg2ImgPipeline
    from tqdm import tqdm

    started = time.time()
    logger.info("---- i2i run started %s ----", time.strftime("%Y-%m-%dT%H:%M:%S"))
    logger.info("config snapshot: %s", out_root / "config.json")
    (out_root / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")

    in_root = Path(cfg.input_root)
    images = find_images(in_root)
    if cfg.limit > 0:
        images = images[: cfg.limit]
    logger.info(
        "input %s | %d images | strengths %s | steps %d | guidance %s | seeds %s (base %d)",
        in_root, len(images), ",".join(str(s) for s in cfg.strengths), cfg.steps,
        cfg.guidance, cfg.seed_strategy, cfg.base_seed,
    )

    device = resolve_device(cfg.device)
    dtype = torch.float16 if (
        cfg.dtype == "fp16" or (cfg.dtype == "auto" and device.type == "cuda")
    ) else torch.float32
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        cfg.model_path,
        torch_dtype=dtype,
        local_files_only=True,  # local weights only: never touch the network
        safety_checker=None,
        requires_safety_checker=False,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    logger.info("pipeline ready | device %s | dtype %s | batch size 1", device, dtype)

    manifest = open(out_root / "manifest.csv", "a", newline="", encoding="utf-8")
    writer = csv.writer(manifest)
    if manifest.tell() == 0:
        writer.writerow(["output", "input", "strength", "seed", "seconds"])
        manifest.flush()

    total = len(images) * len(cfg.strengths)
    done = skipped = failed = 0
    pbar = tqdm(total=total, desc="i2i", ncols=100)
    try:
        for path in images:
            rel = path.relative_to(in_root)
            init = None  # load/preprocess lazily, once per image
            for strength in cfg.strengths:
                out_path = (out_root / f"strength_{strength:.2f}" / rel).with_suffix(".png")
                if out_path.exists() and not cfg.overwrite:
                    skipped += 1
                    pbar.update(1)
                    continue
                out_path.parent.mkdir(parents=True, exist_ok=True)
                seed = seed_for(cfg.seed_strategy, cfg.base_seed, str(rel))
                try:
                    if init is None:
                        init = prep_image(path, cfg.size)
                    generator = torch.Generator(device).manual_seed(seed)
                    t0 = time.time()
                    result = pipe(
                        prompt=cfg.prompt,
                        negative_prompt=cfg.negative_prompt,
                        image=init,
                        strength=strength,
                        num_inference_steps=cfg.steps,
                        guidance_scale=cfg.guidance,
                        generator=generator,
                        num_images_per_prompt=1,  # batch size 1
                    )
                    result.images[0].save(out_path)
                    secs = time.time() - t0
                    done += 1
                    writer.writerow([out_path, path, f"{strength:.2f}", seed, f"{secs:.3f}"])
                    manifest.flush()
                except Exception:
                    failed += 1
                    logger.exception("failed: %s strength %.2f", rel, strength)
                pbar.update(1)
            if done % cfg.log_every == 0 and (done + skipped + failed) % cfg.log_every == 0:
                logger.info("progress %d/%d | done %d | skipped %d | failed %d",
                            done + skipped + failed, total, done, skipped, failed)
    finally:
        pbar.close()
        manifest.close()

    logger.info(
        "done in %s | outputs %d/%d | skipped %d | failed %d",
        human_time(time.time() - started), done, total, skipped, failed,
    )


if __name__ == "__main__":
    main()
