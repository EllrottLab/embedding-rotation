#!/bin/bash
#SBATCH --job-name=fusion-prepare
#SBATCH --account=datascience
#SBATCH --partition=preempt
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=02:00:00
#SBATCH --output=scripts/fusion_experiments/outputs/logs/prepare_%j.out
#SBATCH --error=scripts/fusion_experiments/outputs/logs/prepare_%j.err

set -euo pipefail

# Encode the three modalities and fit the rotations.  This is the only GPU step; everything
# downstream reads its output on CPU.  The memory request is driven by the methylation matrix,
# which is read into RAM in full.
#
# Submit from the repository root:
#   EMB_DATA_DIR=... EMB_MODELS_DIR=... sbatch scripts/fusion_experiments/slurm_prepare_inputs.sbatch

ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
HERE="$ROOT/scripts/fusion_experiments"
CONDA_ENV="${EMB_CONDA_ENV:-ml_env}"
OUTPUT_DIR="${EMB_INPUTS_DIR:-$HERE/outputs/inputs}"

: "${EMB_DATA_DIR:?Set EMB_DATA_DIR to the directory holding the raw matrices}"
: "${EMB_MODELS_DIR:?Set EMB_MODELS_DIR to the directory holding the trained encoders}"

module load miniconda3/20240410
export PYTHONNOUSERSITE=1
conda activate "$CONDA_ENV"

cd "$ROOT"
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"

echo "job=$SLURM_JOB_ID host=$(hostname) started=$(date --iso-8601=seconds) env=$CONDA_ENV"
echo "data_dir=$EMB_DATA_DIR"
echo "models_dir=$EMB_MODELS_DIR"
echo "output_dir=$OUTPUT_DIR"

python -u "$HERE/prepare_inputs.py" \
    --data-dir "$EMB_DATA_DIR" \
    --models-dir "$EMB_MODELS_DIR" \
    --output-dir "$OUTPUT_DIR"

echo "finished=$(date --iso-8601=seconds)"
