#!/bin/bash
#SBATCH --job-name=verify_decoders
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --exclude=cnode-10-30
#SBATCH --output=logs/crossmod_ffnn/%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT"

"$ENV/bin/python" -c "
import crossmod_common as cc
import torch

for mod, dim in [('rna', 512), ('rppa', 512), ('meth', 512)]:
    print(f'loading {mod} decoder...')
    model = cc.load_decoder(mod, dim, 'models/allmodels', device='cpu', dtype=torch.float32)
    print(f'  OK: {type(model).__name__}, features set: {getattr(model, \"features\", None) is not None}')
"
