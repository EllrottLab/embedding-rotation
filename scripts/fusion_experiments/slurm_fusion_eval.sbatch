#!/bin/bash
#SBATCH --job-name=fusion-eval
#SBATCH --account=datascience
#SBATCH --partition=preempt
#SBATCH --array=0-4
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=scripts/fusion_experiments/outputs/logs/eval_%A_%a.out
#SBATCH --error=scripts/fusion_experiments/outputs/logs/eval_%A_%a.err

set -euo pipefail

# One task per seed.  CPU-only: prepare_inputs.py has already encoded the modalities and fitted
# the rotations, so this stage only reads .npz files and fits random forests.
#
# Submit from the repository root (submit_fusion_eval.sh does that for you); the relative
# #SBATCH log paths above resolve against the submission directory.
#
# Override with EMB_INPUTS_DIR, EMB_METRICS_DIR, EMB_CONDA_ENV.

ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
HERE="$ROOT/scripts/fusion_experiments"
INPUTS_DIR="${EMB_INPUTS_DIR:-$HERE/outputs/inputs}"
TASK_DIR="${EMB_METRICS_DIR:-$HERE/outputs/metrics}/tasks"
CONDA_ENV="${EMB_CONDA_ENV:-ml_env}"
SEEDS=(42 123 456 789 101112)

if ((SLURM_ARRAY_TASK_ID >= ${#SEEDS[@]})); then
    echo "Invalid array index $SLURM_ARRAY_TASK_ID" >&2
    exit 2
fi
SEED=${SEEDS[$SLURM_ARRAY_TASK_ID]}

module load miniconda3/20240410
export PYTHONNOUSERSITE=1
conda activate "$CONDA_ENV"

mkdir -p "$TASK_DIR"
cd "$ROOT"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "array_job_id=$SLURM_ARRAY_JOB_ID task=$SLURM_ARRAY_TASK_ID seed=$SEED"
echo "host=$(hostname) started=$(date --iso-8601=seconds) env=$CONDA_ENV"
echo "inputs_dir=$INPUTS_DIR"
echo "task_dir=$TASK_DIR"

python -u "$HERE/run_fusion_eval.py" \
    --seed "$SEED" \
    --inputs-dir "$INPUTS_DIR" \
    --output-dir "$TASK_DIR" \
    --rf-jobs "$SLURM_CPUS_PER_TASK"

echo "finished=$(date --iso-8601=seconds)"
