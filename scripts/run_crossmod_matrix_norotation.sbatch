#!/bin/bash
#SBATCH --job-name=crossmod_fig5_norotation
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-89%10
#SBATCH --output=logs/crossmod_norotation/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# One array task per source/target pair from list_crossmod_pairs.py. Array size must equal: python list_crossmod_pairs.py | wc -l
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"

PAIR=$("$ENV/bin/python" list_crossmod_pairs.py | sed -n "$((SLURM_ARRAY_TASK_ID + 1))p")
SOURCE=$(echo "$PAIR" | cut -d' ' -f1)
TARGET=$(echo "$PAIR" | cut -d' ' -f2)

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t "$TARGET" --no-rotation -o ../results/crossmod_matrix/no_rotation
