#!/bin/bash
#SBATCH --job-name=raw_rot_cheap
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --array=0-5%2
#SBATCH --exclude=cnode-10-30,cnode-10-0,cnode-12-2,cnode-11-2,cnode-10-2
#SBATCH --output=logs/crossmod_ffnn/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# The 6 rotation_raw pairs whose TARGET isn't Meth. Meth as a source is just its 512-dim
# embedding here (rotation happens in embedding space), so only Meth-as-target is expensive.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$REPO_ROOT/scripts"

PAIRS=("rna rppa" "rppa rna" "bf93m rna" "bf93m rppa" "meth rna" "meth rppa")
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
SOURCE=${PAIR% *}
TARGET=${PAIR#* }

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" -u Figure_5_crossmod_raw_rotation.py -s "$SOURCE" -t "$TARGET"
