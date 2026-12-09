#!/usr/bin/env bash
set -euo pipefail
round_dir=$(dirname "$0")
previous=runs/pacs_sketch_followup_20261208.cxSuln
py=/home/ubuntu/anaconda3/envs/lfx/bin/python
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1
exec >> "$round_dir/queue.log" 2>&1
printf '%s\n' "$$" > "$round_dir/queue.pid"
trap 'status=$?; printf "%s %s\n" "$(date -Iseconds)" "$status" > "$round_dir/queue.exit"' EXIT
"$py" -u "$round_dir/run_round.py" --prepare
for seed in 42 43 44; do
  case "$seed" in
    42) groups=(A B) ;;
    *) groups=(A B old_C old_D class_C) ;;
  esac
  for group in "${groups[@]}"; do
    dest="$round_dir/$group/seed_$seed"
    mkdir -p "$dest"
    printf '%s starting %s seed=%s\n' "$(date -Iseconds)" "$group" "$seed"
    if [[ ! -f "$dest/summary.json" ]]; then
      "$py" -u "$round_dir/run_round.py" --group "$group" --seed "$seed" >> "$dest/console.log" 2>&1
    fi
    if [[ ! -f "$dest/sketch_eval.json" ]]; then
      "$py" "$previous/evaluate_sketch.py" "$dest/best.pt"
    fi
  done
done
dest="$round_dir/style/seed_42"
mkdir -p "$dest"
printf '%s starting style seed=42\n' "$(date -Iseconds)"
if [[ ! -f "$dest/summary.json" ]]; then
  "$py" -u "$round_dir/run_round.py" --group style --seed 42 >> "$dest/console.log" 2>&1
fi
if [[ ! -f "$dest/sketch_eval.json" ]]; then
  "$py" "$previous/evaluate_sketch.py" "$dest/best.pt"
fi
printf '%s all complete\n' "$(date -Iseconds)"
