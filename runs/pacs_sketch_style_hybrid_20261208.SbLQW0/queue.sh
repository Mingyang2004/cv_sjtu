#!/usr/bin/env bash
set -euo pipefail
round_dir=$(dirname "$0")
previous=runs/pacs_sketch_followup_20261208.cxSuln
py=/home/ubuntu/anaconda3/envs/lfx/bin/python
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
exec >> "$round_dir/queue.log" 2>&1
printf '%s\n' "$$" > "$round_dir/queue.pid"
trap 'status=$?; printf "%s %s\n" "$(date -Iseconds)" "$status" > "$round_dir/queue.exit"' EXIT
"$py" -u "$round_dir/train_style_hybrid.py" --prepare
for spec in style:43 style:44 B_style:42 B_style:43 B_style:44; do
  group=${spec%:*}
  seed=${spec#*:}
  dest="$round_dir/$group/seed_$seed"
  mkdir -p "$dest"
  printf '%s starting %s seed=%s\n' "$(date -Iseconds)" "$group" "$seed"
  if [[ ! -f "$dest/summary.json" ]]; then
    "$py" -u "$round_dir/train_style_hybrid.py" --group "$group" --seed "$seed" >> "$dest/console.log" 2>&1
  fi
  if [[ ! -f "$dest/sketch_eval.json" ]]; then
    "$py" "$previous/evaluate_sketch.py" "$dest/best.pt"
  fi
done
printf '%s all complete\n' "$(date -Iseconds)"
