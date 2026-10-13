#!/bin/bash
#SBATCH --job-name=crossmod_ffnn
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-49%6
#SBATCH --exclude=cnode-10-30
#SBATCH --output=logs/crossmod_ffnn/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# FFNN-vs-rotation comparison baseline (condition "ffnn") for the fig52+fig53+fig54 pair set
# from list_ffnn_pairs.py. --isect-dim 512 is a no-op for BulkFormer-only pairs (both sides
# fixed-dim) and selects the shared 512-dim for the RNA/Meth/RPPA/BF-93M and GigaPath-motif
# pairs, matching what fig53/fig54 already use.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"
mkdir -p logs/crossmod_ffnn

PAIR=$("$ENV/bin/python" list_ffnn_pairs.py | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
SOURCE=$(echo "$PAIR" | cut -d' ' -f1)
TARGET=$(echo "$PAIR" | cut -d' ' -f2)

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t "$TARGET" --ffnn anchors --isect-dim 512
