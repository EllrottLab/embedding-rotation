#!/bin/bash
#SBATCH --job-name=crossmod_giga512
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-11
#SBATCH --output=logs/crossmod_centered/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# Centered-Procrustes runs for GigaPath/GigaPath-attn <-> RNA/Meth/RPPA with the omics side at the shared 512 dim (fig54).
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"

WSI=(gigapath gigapath_attn)
OMICS=(rna meth rppa)
PAIRS=()
for w in "${WSI[@]}"; do
  for o in "${OMICS[@]}"; do
    PAIRS+=("$w $o" "$o $w")
  done
done

PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
SOURCE=${PAIR% *}
TARGET=${PAIR#* }

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" Figure_5_crossmod_matrix_centered.py -s "$SOURCE" -t "$TARGET" --isect-dim 512 -o ../results/crossmod_matrix/centered
