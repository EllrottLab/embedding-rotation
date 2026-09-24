#!/bin/bash
#SBATCH --job-name=gigapath_attn_refresh
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-6
#SBATCH --output=logs/gigapath_attn_refresh/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# One array task per remaining stale gigapath_attn pair in ga_pairs_remaining.txt, plain + centered.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
export LD_LIBRARY_PATH="$ENV/lib:${LD_LIBRARY_PATH:-}"

cd "$REPO_ROOT/scripts"

PAIR=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ga_pairs_remaining.txt)
SOURCE=$(echo "$PAIR" | cut -d' ' -f1)
TARGET=$(echo "$PAIR" | cut -d' ' -f2)

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t "$TARGET"
"$ENV/bin/python" Figure_5_crossmod_matrix_centered.py -s "$SOURCE" -t "$TARGET" -o ../results/crossmod_matrix/centered
