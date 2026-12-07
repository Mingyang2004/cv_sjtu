#!/usr/bin/env bash
# Reassemble the >100MB files that are stored in the repo as *.partNN chunks
# (GitHub rejects single files >100MB). Verifies sha256 afterwards.
set -euo pipefail
cd "$(dirname "$0")/.."

FILES=(
  sd15/unet/diffusion_pytorch_model.safetensors
  sd15/text_encoder/model.safetensors
  sd15/vae/diffusion_pytorch_model.safetensors
  data/pacs.parquet
)

for dest in "${FILES[@]}"; do
  if [ -f "$dest" ]; then
    echo "exists: $dest"
    continue
  fi
  if ! compgen -G "$dest.part*" > /dev/null; then
    echo "ERROR: no parts found for $dest" >&2
    exit 1
  fi
  cat "$dest".part* > "$dest"
  echo "assembled $dest"
done

sha256sum -c tools/large_files.sha256 && echo "all hashes OK"
