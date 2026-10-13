#!/bin/bash
#SBATCH --job-name=crossmod_ffnn_full
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --array=0-11%6
#SBATCH --exclude=cnode-10-30
#SBATCH --output=logs/crossmod_ffnn/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# Full-training-pool FFNN baseline (condition "ffnn_full_pool"), for the fig57 RNA/Meth/RPPA/BF-93M
# pairs only (12), as a second comparison point alongside the --anchors-capped "ffnn" condition.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"

MODS=(rna meth rppa bf93m)
PAIRS=()
for s in "${MODS[@]}"; do
  for t in "${MODS[@]}"; do
    [ "$s" != "$t" ] && PAIRS+=("$s $t")
  done
done

PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
SOURCE=${PAIR% *}
TARGET=${PAIR#* }

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t "$TARGET" --ffnn full_pool --isect-dim 512
