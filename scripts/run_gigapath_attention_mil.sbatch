#!/bin/bash
#SBATCH --job-name=gigapath_attn_mil
#SBATCH --partition=gpu
#SBATCH --account=cedar
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=ALL

# Usage: sbatch run_gigapath_attention_mil.sbatch [--epochs N] [--fold N] ...

set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"
PYTHONUNBUFFERED=1 "$ENV/bin/python" train_gigapath_attention_mil.py "$@"
