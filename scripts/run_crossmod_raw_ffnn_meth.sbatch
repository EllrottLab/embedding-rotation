#!/bin/bash
#SBATCH --job-name=raw_ffnn_meth
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --array=0-4%1
#SBATCH --exclude=cnode-10-30,cnode-10-0,cnode-12-2,cnode-11-2,cnode-10-2
#SBATCH --output=logs/crossmod_ffnn/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# All 5 Meth-involving raw-to-raw FFNN pairs (either as source or target) in ONE serialized
# array -- the raw Meth feature width (385,475) is what blew up memory/contention in the
# earlier decoded-Meth work too, so this mirrors that fix: one combined %1 array, not several
# separately-serialized ones that could still collide with each other.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$REPO_ROOT/scripts"

PAIRS=("rna meth" "meth rna" "meth rppa" "rppa meth" "bf93m meth")
PAIR=${PAIRS[$SLURM_ARRAY_TASK_ID]}
SOURCE=${PAIR% *}
TARGET=${PAIR#* }

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> $TARGET"
"$ENV/bin/python" -u Figure_5_crossmod_raw_ffnn.py -s "$SOURCE" -t "$TARGET"
