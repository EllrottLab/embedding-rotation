#!/bin/bash
# Runs tcga_to_meta_mbatch.py, writing tcga_metabric_rotation_vs_mbatch_rmsd.json + reported_stats TSV. Requires MBatch, GPU, and ~32G RAM

[[ -n "${R_MODULE:-}" ]] && module load "$R_MODULE" # Ex: R_MODULE=R/4.4.2 on clusters using environment modules; otherwise R must be on PATH
set -e
export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH
export MBATCH_PYTHON_ENV=$CONDA_PREFIX # EBN+ never calls Python

cd "$(dirname "${BASH_SOURCE[0]}")"
./tcga_to_meta_mbatch.py -m ../models/allmodels -o ../results/cross_cohort/tcga_metabric_rotation_vs_mbatch_rmsd.json -td 512 -md 256 --savestats
