#!/bin/bash
#SBATCH --job-name=ffnn_smoketest_gpu
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --exclude=cnode-10-30
#SBATCH --output=logs/ffnn_smoketest_gpu_%j.log
#SBATCH --mail-type=FAIL

set -euo pipefail
ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
cd "$REPO_ROOT/scripts"
"$ENV/bin/python" Figure_5_crossmod_matrix.py -s bf37m -t bf50m --ffnn --seeds 42 -o /tmp/ffnn_smoke_gpu_out
