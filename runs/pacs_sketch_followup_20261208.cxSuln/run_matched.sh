#!/usr/bin/env bash
set -euo pipefail
run_dir=$(dirname "$0")
py=${PACS_PYTHON:-/home/ubuntu/anaconda3/envs/lfx/bin/python}
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
matched="$run_dir/matched65_14pct"
for group in C D; do
  out="$matched/$group"
  mkdir -p "$out"
  if [[ ! -f "$out/summary.json" ]]; then
    "$py" -m cv_sjtu.train --config configs/experiment_c/strength_0.65_60.yaml \
      --set "train.output_dir=$out" train.device=cuda train.tensorboard=false data.pacs_holdout= \
            "data.gen_root=$matched/${group}_pool" data.gen_ratio=0.14 > "$out/console.log" 2>&1
  fi
  if [[ ! -f "$out/sketch_eval.json" ]]; then
    "$py" "$run_dir/evaluate_sketch.py" "$out/best.pt"
  fi
done
