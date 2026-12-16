#!/bin/bash
#SBATCH --job-name=fetch_rna
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=32G
#SBATCH --time=72:00:00
#SBATCH --output=logs/gdc_fetch/%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=END,FAIL

# BMEG-free alternative to prep/tcga-rna-fetch-convert.py: fetches TCGA RNA-Seq (STAR-Counts
# workflow, open access, ~49GB across ~11,500 files) directly from GDC, then builds
# tcga.tumor.hugo.tsv / tcga.normal.hugo.tsv from each file's tpm_unstranded column.
# Requires files.json already present (see run_fetch_gdc_files_meta.sbatch).
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
RAW_DIR="/home/groups/cedar-digpath/Users/kolluri/data/embedding-rotation-raw"

cd "$REPO_ROOT/prep"

if [ ! -f "$RAW_DIR/files.json" ]; then
  echo "missing $RAW_DIR/files.json -- run run_fetch_gdc_files_meta.sbatch first" >&2
  exit 1
fi

mkdir -p "$RAW_DIR/rna"
"$ENV/bin/python" gdc-scan.py expression "$RAW_DIR/rna"
"$ENV/bin/python" rna_prep.py -r "$RAW_DIR/rna" -f "$RAW_DIR/files.json" -o "$RAW_DIR"
