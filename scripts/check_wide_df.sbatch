#!/bin/bash
#SBATCH --job-name=check_wide_df
#SBATCH --account=cedar
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=00:10:00
#SBATCH --exclude=cnode-10-30,cnode-10-0,cnode-12-2,cnode-11-2,cnode-10-2
#SBATCH --output=logs/crossmod_ffnn/%x_%j.log

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
"$ENV/bin/python" -u -c "
import resource
import numpy as np
import pandas as pd

def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

print('start:', peak_mb(), 'MB')
arr = np.random.rand(5017, 385475).astype('float32')
print('after numpy array (expect ~7.7GB):', peak_mb(), 'MB')

df = pd.DataFrame(arr, index=[f's{i}' for i in range(5017)], columns=[f'c{i}' for i in range(385475)])
print('after pd.DataFrame construction:', peak_mb(), 'MB')

sub = df.loc[df.index[:400]]
print('after .loc slice:', peak_mb(), 'MB')

renamed = df.rename(index=lambda x: x[:3])
print('after .rename:', peak_mb(), 'MB')
"
