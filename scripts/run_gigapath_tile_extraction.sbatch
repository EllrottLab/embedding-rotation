#!/bin/bash
#SBATCH --job-name=gigapath_tiles
#SBATCH --partition=batch
#SBATCH --account=cedar
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=ALL

# Usage: sbatch run_gigapath_tile_extraction.sbatch [--limit N] [--sample-type 01]

set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT"
"$ENV/bin/python" scripts/extract_gigapath_tile_embeddings.py "$@"
