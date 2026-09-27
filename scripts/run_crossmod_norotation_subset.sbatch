#!/bin/bash
#SBATCH --job-name=crossmod_norot_sub
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-11
#SBATCH --output=logs/crossmod_norotation/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# No-rotation baseline for the 12 ordered pairs among RNA/Meth/RPPA/BF-93M at the shared 512 dim (fig53 modalities).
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
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t "$TARGET" --no-rotation --isect-dim 512 -o ../results/crossmod_matrix/no_rotation
