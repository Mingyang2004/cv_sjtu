#!/usr/bin/env bash
set -euo pipefail
run_dir=$(dirname "$0")
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$run_dir/hf_cache" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="src:$run_dir/pydeps"
exec >> "$run_dir/class65_full.log" 2>&1
printf '%s\n' "$$" > "$run_dir/class65_full.pid"
trap 'status=$?; printf "%s %s\n" "$(date -Iseconds)" "$status" > "$run_dir/class65_full.exit"' EXIT
printf '%s %s\n' "$(date -Iseconds)" full_generation
py=/home/ubuntu/anaconda3/envs/lfx/bin/python
clip_py=/home/ubuntu/anaconda3/envs/maskclip/bin/python
full="$run_dir/class65_full"
"$py" -u "$run_dir/generate_class_batched.py" "$full" --variant class --batch-size 8
printf '%s %s\n' "$(date -Iseconds)" matched_training_and_cpu_scoring
"$py" "$run_dir/prepare_prompt_pair.py" "$run_dir"
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$clip_py" -u "$run_dir/score_clip.py" --out "$full/clip" \
  --manifest "$full/class/manifest.csv" --expected 1503 > "$full/clip.log" 2>&1 &
score_pid=$!
out="$full/matched_C"
mkdir -p "$out"
"$py" -m cv_sjtu.train --config configs/experiment_c/strength_0.65_60.yaml \
  --set "train.output_dir=$out" train.device=cuda train.tensorboard=false data.pacs_holdout= \
        "data.gen_root=$full/matched_C_pool" data.gen_ratio=0.14 > "$out/console.log" 2>&1
"$py" "$run_dir/evaluate_sketch.py" "$out/best.pt"
wait "$score_pid"
printf '%s %s\n' "$(date -Iseconds)" class65_finished
