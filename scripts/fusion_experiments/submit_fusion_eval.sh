#!/bin/bash
# Submit the five-seed fusion evaluation array and print the follow-up commands.
#
#   bash scripts/fusion_experiments/submit_fusion_eval.sh
#
# Requires prepare_inputs.py to have run first (outputs/inputs/.complete must exist).
# Override the scheduler with EMB_ACCOUNT / EMB_PARTITION, and the paths with
# EMB_INPUTS_DIR / EMB_METRICS_DIR / EMB_CONDA_ENV.

set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT"

ACCOUNT="${EMB_ACCOUNT:-datascience}"
PARTITION="${EMB_PARTITION:-preempt}"
INPUTS_DIR="${EMB_INPUTS_DIR:-$HERE/outputs/inputs}"
METRICS_DIR="${EMB_METRICS_DIR:-$HERE/outputs/metrics}"

if [[ ! -f "$INPUTS_DIR/.complete" ]]; then
    echo "No completed inputs at $INPUTS_DIR" >&2
    echo "Run prepare_inputs.py (or slurm_prepare_inputs.sbatch) first." >&2
    exit 1
fi

mkdir -p "$HERE/outputs/logs"

job_id=$(sbatch --parsable \
    --account="$ACCOUNT" \
    --partition="$PARTITION" \
    --export=ALL \
    scripts/fusion_experiments/slurm_fusion_eval.sbatch)

cat <<EOF
Submitted array job $job_id (5 tasks, one per seed) to partition '$PARTITION'.

  squeue -j $job_id
  tail -f scripts/fusion_experiments/outputs/logs/eval_${job_id}_0.out

When every task has finished, merge and then render:

  python scripts/fusion_experiments/merge_fusion_eval.py \\
      --tasks-dir $METRICS_DIR/tasks \\
      --output-dir $METRICS_DIR

  python scripts/fusion_experiments/make_fusion_figures.py \\
      --results-dir $METRICS_DIR \\
      --outdir scripts/fusion_experiments/outputs/figures
EOF
