#!/usr/bin/env bash
set -euo pipefail
run_dir=$(dirname "$0")
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$run_dir/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="src:$run_dir/pydeps"
exec /home/ubuntu/anaconda3/envs/lfx/bin/python -u "$run_dir/generate_class_batched.py" \
  "$run_dir/class65_batched_probe" --sources "$run_dir/prompt_pilot_sources.json" --variant class --batch-size 8
