#!/bin/bash
#SBATCH --job-name=crossmod_norot_bf
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-19
#SBATCH --output=logs/crossmod_norotation/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# No-rotation baseline for the 20 ordered BulkFormer-BulkFormer pairs at native dims (fig52 modalities).
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"

MODS=(bf37m bf50m bf93m bf127m bf147m)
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
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t "$TARGET" --no-rotation -o ../results/crossmod_matrix/no_rotation
