#!/bin/bash
#SBATCH --job-name=verify_raw_data
#SBATCH --account=cedar
#SBATCH --cpus-per-task=2
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --exclude=cnode-10-30
#SBATCH --output=logs/crossmod_ffnn/%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT"

"$ENV/bin/python" -c "
import common
rna, meth, rppa, isect, tcgaTypes, tissues, tissueMap = common.load_tcga_all()
print('rna:', rna.shape)
print('meth:', meth.shape)
print('rppa:', rppa.shape)
print('isect patients:', len(isect))
print('tissues:', len(tissues))
print(rna.iloc[:3, :3])
print(meth.iloc[:3, :3])
print(rppa.iloc[:3, :3])
"
