#!/bin/bash
#SBATCH --job-name=check_cuda
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/crossmod_ffnn/%x_%j.log

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
echo "---"
"$ENV/bin/python" -c "
import torch
print('torch version:', torch.__version__)
print('cuda available:', torch.cuda.is_available())
print('cuda build version:', torch.version.cuda)
print('device count:', torch.cuda.device_count())
import os
print('CUDA_VISIBLE_DEVICES:', os.environ.get('CUDA_VISIBLE_DEVICES'))
"
