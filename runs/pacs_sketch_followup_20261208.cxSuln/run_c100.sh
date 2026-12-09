#!/usr/bin/env bash
set -euo pipefail
run_dir=$(dirname "$0")
py=${PACS_PYTHON:-/home/ubuntu/anaconda3/envs/lfx/bin/python}
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
for strength in 0.25 0.45 0.65; do
  out="$run_dir/c100/strength_$strength"
  mkdir -p "$out"
  if [[ ! -f "$out/summary.json" ]]; then
    resume=()
    if [[ -f "$out/last.pt" ]]; then resume=(train.resume=auto); fi
    "$py" -m cv_sjtu.train --config "configs/experiment_c/strength_${strength}_60.yaml" \
      --set "train.output_dir=$out" train.device=cuda train.tensorboard=false data.pacs_holdout= data.gen_ratio=1.0 \
      "${resume[@]}" >> "$out/console.log" 2>&1
  fi
  if [[ ! -f "$out/sketch_eval.json" ]]; then
    "$py" "$run_dir/evaluate_sketch.py" "$out/best.pt"
  fi
done
