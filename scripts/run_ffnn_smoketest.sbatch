#!/bin/bash
#SBATCH --job-name=ffnn_smoketest
#SBATCH --account=cedar
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/ffnn_smoketest_%j.log
#SBATCH --mail-type=FAIL

set -euo pipefail
ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
cd "$REPO_ROOT/scripts"
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s bf37m -t bf50m --ffnn --seeds 42 123 -o /tmp/ffnn_smoke_out
