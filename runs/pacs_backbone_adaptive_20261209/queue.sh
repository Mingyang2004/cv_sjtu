#!/usr/bin/env bash
set -euo pipefail
run=runs/pacs_backbone_adaptive_20261209
previous=runs/pacs_sketch_followup_20261208.cxSuln
py=/home/ubuntu/anaconda3/envs/lfx/bin/python
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
export PYTHONPATH=src PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec 9>"$run/queue.lock"
flock -n 9
exec >> "$run/queue.log" 2>&1
rm -f "$run/queue.exit"
trap 'status=$?; printf "%s %s\n" "$(date -Iseconds)" "$status" > "$run/queue.exit"' EXIT

run_job() {
    local arch=$1 group=$2 seed=$3 dest
    dest="$run/$arch/$group/seed_$seed"
    mkdir -p "$dest"
    printf '%s %s %s seed=%s\n' "$(date -Iseconds)" "$arch" "$group" "$seed"
    if [[ ! -s "$dest/summary.json" || ! -s "$dest/best.pt" ]]; then
        "$py" -u "$run/followup.py" fit "$arch" "$group" "$seed" >> "$dest/console.log" 2>&1
    fi
    if [[ ! -s "$dest/sketch_eval.json" ]]; then
        "$py" "$previous/evaluate_sketch.py" "$dest/best.pt"
    fi
}

printf '%s waiting for generation and CLIP scoring\n' "$(date -Iseconds)"
while [[ ! -s "$run/generation.exit" ]]; do sleep 5; done
generation_status=$(cat "$run/generation.exit")

for seed in 42 43 44; do
    run_job resnet50 B "$seed"
    run_job resnet50 B_fixed "$seed"
done

# Keep the backbone comparisons available even if adaptive preparation fails.
adaptive_status=0
changed=0
if [[ "$generation_status" == 0 ]] && "$py" "$run/followup.py" prepare; then
    changed=$("$py" -c 'import json,sys; print(json.load(open(sys.argv[1]))["changed_count"])' "$run/adaptive_protocol.json")
else
    adaptive_status=1
    printf '%s adaptive preparation failed\n' "$(date -Iseconds)"
fi
if [[ "$changed" -gt 0 ]]; then
    for seed in 42 43 44; do run_job resnet18 E "$seed"; done
fi
for group in A old_C old_D; do
    for seed in 42 43 44; do run_job resnet50 "$group" "$seed"; done
done
if [[ "$changed" -gt 0 ]]; then
    for seed in 42 43 44; do run_job resnet50 E "$seed"; done
fi
if [[ "$adaptive_status" != 0 ]]; then exit "$adaptive_status"; fi
"$py" "$run/followup.py" summarize
printf '%s all complete\n' "$(date -Iseconds)"
