#!/bin/bash
#SBATCH --job-name=raw_rot_meth
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=02:30:00
#SBATCH --array=0-2%1
#SBATCH --exclude=cnode-10-30,cnode-10-0,cnode-12-2,cnode-11-2,cnode-10-2
#SBATCH --output=logs/crossmod_ffnn/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# The 3 rotation_raw pairs targeting Meth -- 385,475-wide RF plus the 7.4GB Meth decoder.
# Serialized for the same contention reasons as the other Meth-target arrays.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "$REPO_ROOT/scripts"

SOURCES=(rna rppa bf93m)
SOURCE=${SOURCES[$SLURM_ARRAY_TASK_ID]}

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> meth"
"$ENV/bin/python" -u Figure_5_crossmod_raw_rotation.py -s "$SOURCE" -t meth
