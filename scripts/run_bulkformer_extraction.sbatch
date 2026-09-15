#!/bin/bash
#SBATCH --job-name=bulkformer_embed
#SBATCH --partition=gpu
#SBATCH --account=cedar
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=92G
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=ALL

# Usage: sbatch run_bulkformer_extraction.sbatch [SCALE]
# SCALE defaults to 147M; pass 93M or 127M to run a different checkpoint.

set -euo pipefail

SCALE="${1:-147M}"
ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT"
"$ENV/bin/python" scripts/generate_bulkformer_embeddings.py --scale "$SCALE"
