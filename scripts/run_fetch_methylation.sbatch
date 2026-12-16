#!/bin/bash
#SBATCH --job-name=fetch_methylation
#SBATCH --account=cedar
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=96:00:00
#SBATCH --output=logs/gdc_fetch/%x_%j.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=END,FAIL

# Downloads all TCGA primary-tumor HM450 methylation files (~110GB, per GDC) then builds
# tcga_HM450.hdf5. Requires files.json and the HM450 probe manifest already present
# (see run_fetch_gdc_files_meta.sbatch; manifest was fetched directly, no job needed for it).
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"
RAW_DIR="/home/groups/cedar-digpath/Users/kolluri/data/embedding-rotation-raw"

cd "$REPO_ROOT/prep"

if [ ! -f "$RAW_DIR/files.json" ]; then
  echo "missing $RAW_DIR/files.json -- run run_fetch_gdc_files_meta.sbatch first" >&2
  exit 1
fi
if [ ! -f "$RAW_DIR/HM450.hg38.manifest.gencode.v36.tsv.gz" ]; then
  echo "missing $RAW_DIR/HM450.hg38.manifest.gencode.v36.tsv.gz" >&2
  exit 1
fi

mkdir -p "$RAW_DIR/hm450"
"$ENV/bin/python" gdc-scan.py methylation "$RAW_DIR/hm450"
"$ENV/bin/python" load_methylation.py "$RAW_DIR/HM450.hg38.manifest.gencode.v36.tsv.gz" "$RAW_DIR/files.json" "$RAW_DIR/hm450" "$RAW_DIR/tcga_HM450.hdf5"
