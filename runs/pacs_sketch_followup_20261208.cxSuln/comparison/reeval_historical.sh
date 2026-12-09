#!/usr/bin/env bash
set -euo pipefail
out=$(dirname "$0")
runner="$(dirname "$out")/evaluate_sketch.py"
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src
py=/home/ubuntu/anaconda3/envs/lfx/bin/python
for source in runs/pacs_photo2sketch_A runs/pacs_photo2_sketch_C/strength_*/*; do
  if [[ "$source" == runs/pacs_photo2sketch_A ]]; then
    name=A
  else
    parent=$(dirname "$source")
    name="C_${parent##*/}_${source##*/}"
  fi
  destination="$out/historical_eval/$name"
  mkdir -p "$destination"
  if [[ ! -e "$destination/best.pt" ]]; then
    ln -sr "$source/best.pt" "$destination/best.pt"
  fi
  if [[ ! -e "$destination/sketch_eval.json" ]]; then
    "$py" "$runner" "$destination/best.pt" --device cuda
  fi
done
