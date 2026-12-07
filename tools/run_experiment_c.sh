#!/usr/bin/env bash
# Experiment C: photo -> sketch, with generated (SD img2img) images mixed into
# the training set. 3 strengths x 3 ratios = 9 runs, sequential.
# Output layout: runs/pacs_photo2_sketch_C/strength_<S>/<pct>/ with each run's
# train.log / metrics.csv / summary.json inside.
set -u
cd "$(dirname "$0")/.."
BASE=runs/pacs_photo2_sketch_C
failed=0
for strength in 0.25 0.45 0.65; do
  for pct in 20 60 80; do
    ratio=$(python3 -c "print($pct / 100)")
    out="$BASE/strength_${strength}/${pct}"
    echo "=== $(date +%F_%T) strength=${strength} ratio=${ratio} -> ${out}"
    uv run cv-train --config configs/pacs.yaml \
      --set data.gen_root=data/pacs_sd15/strength_${strength} \
            data.gen_ratio=${ratio} \
            train.output_dir=${out} \
    || { echo "FAILED: ${out}"; failed=1; }
  done
done
echo "experiment C done (failed=${failed}); results under ${BASE}"
exit ${failed}
