#!/usr/bin/env bash
set -euo pipefail
run_dir=$(dirname "$0")
py=/home/ubuntu/anaconda3/envs/maskclip/bin/python
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
for variant in old class sparse; do
  "$py" -u "$run_dir/score_clip.py" --manifest "$run_dir/prompt_pilot/$variant/manifest.csv" \
    --expected 63 --out "$run_dir/prompt_pilot/$variant/clip"
done
python3 "$run_dir/summarize_pilot.py" "$run_dir"
