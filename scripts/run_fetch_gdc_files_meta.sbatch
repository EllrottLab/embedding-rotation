#!/bin/bash
#SBATCH --job-name=gdc_files_meta
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=72:00:00
#SBATCH --output=logs/gdc_fetch/%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=END,FAIL

# Scrapes GDC's full file metadata (all TCGA files, all data types) to files.json.
# Needed by both the RPPA and methylation preps, to map GDC file IDs -> TCGA barcodes.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
RAW_DIR="/home/groups/cedar-digpath/Users/kolluri/data/embedding-rotation-raw"

cd "$REPO_ROOT/prep"
mkdir -p "$RAW_DIR"

"$ENV/bin/python" gdc-scan.py files "$RAW_DIR/files.json"
