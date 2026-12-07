#!/usr/bin/env bash
# Download Stable Diffusion v1.5 (img2img subset, fp32 safetensors) into sd15/.
# Only the files needed by StableDiffusionImg2ImgPipeline are fetched (~4.3GB):
# unet, vae, text_encoder, tokenizer, scheduler — no safety checker, no .bin.
set -euo pipefail

BASE="${HF_BASE:-https://huggingface.co}"
REPO="${SD_REPO:-stable-diffusion-v1-5/stable-diffusion-v1-5}"
DEST="${1:-sd15}"

FILES=(
  model_index.json
  scheduler/scheduler_config.json
  tokenizer/merges.txt
  tokenizer/special_tokens_map.json
  tokenizer/tokenizer_config.json
  tokenizer/vocab.json
  text_encoder/config.json
  text_encoder/model.safetensors
  unet/config.json
  unet/diffusion_pytorch_model.safetensors
  vae/config.json
  vae/diffusion_pytorch_model.safetensors
)

mkdir -p "$DEST"
for f in "${FILES[@]}"; do
  mkdir -p "$DEST/$(dirname "$f")"
  if [ -s "$DEST/$f" ]; then
    echo "skip  $f (exists)"
    continue
  fi
  echo "fetch $f"
  curl -fL --retry 3 --retry-delay 5 -C - -o "$DEST/$f" "$BASE/$REPO/resolve/main/$f"
done

# Drop the safety checker from model_index.json: it is disabled at load time
# anyway, and its weights would be ~1.2GB of extra download.
python3 -I - "$DEST/model_index.json" <<'PY'
import json, sys
path = sys.argv[1]
with open(path, encoding="utf-8") as fh:
    cfg = json.load(fh)
for key in ("safety_checker", "feature_extractor"):
    cfg.pop(key, None)
with open(path, "w", encoding="utf-8") as fh:
    json.dump(cfg, fh, indent=2)
PY

echo "done -> $DEST"
