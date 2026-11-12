#!/bin/bash
#SBATCH --job-name=crossmod_rotation_decoded
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%2
#SBATCH --exclude=cnode-10-30,cnode-10-0,cnode-12-2
#SBATCH --output=logs/crossmod_ffnn/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# Centered-Procrustes rotation with decode (condition "procrustes_centered_decoded") for targets with decoder
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"

TARGETS=(rna rppa)  # meth-as-target pairs run separately, isolated (see *_meth.sbatch)
SOURCES=(rna meth rppa bf93m)
PAIRS=()
for t in "${TARGETS[@]}"; do
  for s in "${SOURCES[@]}"; do
    [ "$s" != "$t" ] && PAIRS+=("$s $t")
  done
done

PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
SOURCE=${PAIR% *}
TARGET=${PAIR#* }

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" Figure_5_crossmod_matrix_centered.py -s "$SOURCE" -t "$TARGET" --isect-dim 512 --decoder-dir ../models/allmodels -o ../results/crossmod_matrix/centered
