#!/bin/bash
#SBATCH --job-name=fetch_rppa
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/gdc_fetch/%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=END,FAIL

# Downloads all TCGA primary-tumor RPPA files (~166MB total, per GDC) then builds rppa.tsv.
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

mkdir -p "$RAW_DIR/rppa"
"$ENV/bin/python" gdc-scan.py rppa "$RAW_DIR/rppa"
"$ENV/bin/python" rppa_prep.py -r "$RAW_DIR/rppa" -f "$RAW_DIR/files.json" -o "$RAW_DIR/rppa.tsv"
