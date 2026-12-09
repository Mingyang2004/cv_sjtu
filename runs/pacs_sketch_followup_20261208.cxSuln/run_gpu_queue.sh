#!/usr/bin/env bash
set -euo pipefail
run_dir=$(dirname "$0")
export CUDA_VISIBLE_DEVICES=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$run_dir/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec >> "$run_dir/gpu_queue.log" 2>&1
printf '%s\n' "$$" > "$run_dir/gpu_queue.pid"
trap 'status=$?; printf "%s %s\n" "$(date -Iseconds)" "$status" > "$run_dir/gpu_queue.exit"' EXIT
printf '%s %s\n' "$(date -Iseconds)" c100
bash "$run_dir/run_c100.sh"
printf '%s %s\n' "$(date -Iseconds)" matched
bash "$run_dir/run_matched.sh"
printf '%s %s\n' "$(date -Iseconds)" prompt_pilot
PYTHONPATH="src:$run_dir/pydeps" /home/ubuntu/anaconda3/envs/lfx/bin/python -u "$run_dir/generate_prompt.py" \
  "$run_dir/prompt_pilot" --sources "$run_dir/prompt_pilot_sources.json"
printf '%s %s\n' "$(date -Iseconds)" queue_finished
