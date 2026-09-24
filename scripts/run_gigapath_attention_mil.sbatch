#!/bin/bash
#SBATCH --job-name=gigapath_attn_mil
#SBATCH --partition=gpu
#SBATCH --account=cedar
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --array=0-14%3
#SBATCH --output=logs/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# One array task per (seed, fold): task = 3 * seed_index + fold, matching Figure_5's seeds and 3 folds.
# Usage (from repo root): sbatch scripts/run_gigapath_attention_mil.sbatch [extra train args]

set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
SEEDS=(42 123 456 789 101112)

SEED=${SEEDS[$((SLURM_ARRAY_TASK_ID / 3))]}
FOLD=$((SLURM_ARRAY_TASK_ID % 3))

cd "$REPO_ROOT/scripts"
echo "Task $SLURM_ARRAY_TASK_ID: seed $SEED fold $FOLD"
PYTHONUNBUFFERED=1 "$ENV/bin/python" train_gigapath_attention_mil.py --seed "$SEED" --fold "$FOLD" "$@"
