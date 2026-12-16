#!/bin/bash
#SBATCH --job-name=check_model_size
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:05:00
#SBATCH --output=logs/crossmod_ffnn/%x_%j.log

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
cd "/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation/scripts"
"$ENV/bin/python" -c "
from embkit.factory import Layer, LayerList
from embkit.models.ffnn import FFNN

model = FFNN(19146, 385475, LayerList([Layer(u) for u in [5120, 1024]]))
n_params = sum(p.numel() for p in model.parameters())
print(model.layers)
print(f'{n_params:,} params, {n_params*4/1e9:.2f} GB (float32)')
"
