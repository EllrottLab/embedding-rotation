#!/bin/bash
# Fetches and preps all data, then checks with test_fetch.py. Manual steps are described in prep/README.md
# Usage: ./run_setup.sh [--test|--local]   (flags: scripts/slurm_common.sh)
# Requires data/gdan_labels.tsv and bmeg_credentials.json (manual downloads, see README.md)
# Set FETCH_GIGAPATH=1 to also pull the 141 GB of Prov-GigaPath tile embeddings

set -euo pipefail
export PYTHONUNBUFFERED=1 # ORdering

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE=setup
source "$REPO_ROOT/scripts/slurm_common.sh" # Cluster settings, LOGDIR, submit_job, submit_packed
cd "$REPO_ROOT"

BULKFORMER_ZENODO=15744294
declare -A BULKFORMER_DRIVE_IDS=(
    [37M]=1qY2qaXfKfDot9EMcOF9gr8T0jghrH7km
    [50M]=12ZYGYrZIQJyodaVicrJpnY_8_JG-hamK
    [93M]=1s_3XoMaHiBfxi5C8D3bgwwzNrihafaIk
    [127M]=1-5AdgIpkm8dOm9tuwOXcqS1sUyGN6vHg
    [147M]=1UtqN_vCh3669Fs-GU5CTE7F7UnuQCAzN
)

[[ -f data/gdan_labels.tsv ]] || { echo "Missing data/gdan_labels.tsv (manual download, see README.md)" >&2; exit 1; }
[[ -f bmeg_credentials.json || -f data/tcga.normal.hugo.tsv ]] || { echo "Missing bmeg_credentials.json (see README.md)" >&2; exit 1; }

# Submit self as one job that reruns with --local
if [[ "$LOCAL" -eq 0 || "$MODE" == "test" ]]; then
    submit_job "setup_data" "$CPU_PARTITION" 24:00:00 32G 0 "" "cd $REPO_ROOT && ./run_setup.sh --local"
    [[ "$MODE" == "test" ]] && echo "      --test complete: no jobs submitted." >&2
    exit 0
fi

mkdir -p data/raw

current=""
trap '[[ -n "$current" ]] && rm -f "$current"' EXIT
trap 'exit 1' INT TERM

start_step() {
    local name="$1" output="$2"
    if [[ -e "$output" ]]; then
        echo "===== Skipping $name ($output exists) ====="
        return 1
    fi
    echo "===== $name ====="
    current="$output"
}

# Indents a command's output (stdout and stderr) under its step header
indent() {
    sed -u 's/^/    /'
}

if start_step "HM450 Manifest" data/raw/HM450.hg38.manifest.gencode.v36.tsv.gz; then
    curl -sSf -o data/raw/HM450.hg38.manifest.gencode.v36.tsv.gz \
        https://api.gdc.cancer.gov/v0/data/021a2330-951d-474f-af24-1acd77e7664f 2>&1 | indent
    echo "e163fc110043abb5a7ef623816383bb9  data/raw/HM450.hg38.manifest.gencode.v36.tsv.gz" | md5sum -c 2>&1 | indent
    current=""
fi

if start_step "GDC File Metadata" data/raw/files.json; then
    ./prep/gdc-scan.py files data/raw/files.json 2>&1 | indent
    current=""
fi

if start_step "RPPA Fetch and Prep" data/rppa.tsv; then
    ./prep/gdc-scan.py rppa data/raw/rppa 2>&1 | indent
    ./prep/rppa_prep.py -r data/raw/rppa -f data/raw/files.json -o data/rppa.tsv 2>&1 | indent
    current=""
fi

if start_step "HM450 Fetch and Prep" data/tcga_HM450.hdf5; then
    ./prep/gdc-scan.py methylation data/raw/hm450 2>&1 | indent
    ./prep/load_methylation.py data/raw/HM450.hg38.manifest.gencode.v36.tsv.gz data/raw/files.json data/raw/hm450 data/tcga_HM450.hdf5 2>&1 | indent
    current=""
fi

if start_step "BMEG RNA Fetch and Convert" data/tcga.normal.hugo.tsv; then
    ./prep/tcga-rna-fetch-convert.py 2>&1 | indent
    current=""
fi

if start_step "METABRIC Fetch and Prep" data/metabric.hugo.tsv; then
    bash prep/metabric_download.sh 2>&1 | indent
    tar -xzf data/brca_metabric.tar.gz -C data/ 2>&1 | indent
    ./prep/metabric_fix_rna.py data/brca_metabric/data_mrna_illumina_microarray.txt data/metabric.hugo.tsv 2>&1 | indent
    current=""
fi

echo "===== Verifying Data ====="
./prep/test_fetch.py 2>&1 | indent

if start_step "Sample Intersection" data/tcga_isect_ids.txt; then
    (cd scripts && ./build_tcga_isect_index.py) 2>&1 | indent
    current=""
fi

# Cross-modality matrix inputs; after the core data so a download failure here leaves it complete
# Temp clone, copied in without clobbering fetched checkpoints
if start_step "BulkFormer Clone" external/BulkFormer/utils/BulkFormer.py; then
    current=""
    rm -rf external/BulkFormer.tmp
    git clone --depth 1 https://github.com/KangBoming/BulkFormer.git external/BulkFormer.tmp 2>&1 | indent
    mkdir -p external/BulkFormer
    cp -rn external/BulkFormer.tmp/. external/BulkFormer/
    rm -rf external/BulkFormer.tmp
fi

if start_step "BulkFormer Resources" external/BulkFormer/data/esm2_feature_concat.pt; then
    mkdir -p external/BulkFormer/data
    for resource in G_tcga.pt G_tcga_weight.pt interested_gene_list.pt bulkformer_gene_info.csv esm2_feature_concat.pt; do
        echo "fetching $resource" | indent
        curl -sSfL --retry 3 -o "external/BulkFormer/data/$resource" \
            "https://zenodo.org/records/$BULKFORMER_ZENODO/files/$resource?download=1" 2>&1 | indent
    done
    current=""
fi

checkpoints_present() {
    local scale
    for scale in "${!BULKFORMER_DRIVE_IDS[@]}"; do
        [[ -f "external/BulkFormer/model/bulkformer_${scale}.pt" ]] || return 1
    done
}

if checkpoints_present; then
    echo "===== Skipping BulkFormer Checkpoints (all five present) ====="
else
    echo "===== BulkFormer Checkpoints ====="
    mkdir -p external/BulkFormer/model
    python -c "import gdown" 2>/dev/null || { echo "Needs gdown (pip install gdown); checkpoints are Google Drive only" >&2; exit 1; }
    for scale in "${!BULKFORMER_DRIVE_IDS[@]}"; do
        target="external/BulkFormer/model/bulkformer_${scale}.pt"
        if [[ ! -f "$target" ]]; then
            echo "fetching bulkformer_${scale}.pt" | indent
            current="$target"
            python -m gdown "${BULKFORMER_DRIVE_IDS[$scale]}" -O "$target" 2>&1 | indent
            current=""
        fi
    done
fi

if start_step "GigaPath Slide Embeddings" data/provgigapath_embeddings_with_metadata.parquet; then
    (cd scripts && ./build_provgigapath_parquet.py) 2>&1 | indent
    current=""
fi

if [[ -n "${FETCH_GIGAPATH:-}" ]] && start_step "GigaPath Tile Embeddings" data/gigapath_tile_embeddings/.complete; then
    (cd scripts && ./extract_gigapath_tile_embeddings.py) 2>&1 | indent
    touch data/gigapath_tile_embeddings/.complete
    current=""
fi

echo "===== Setup Complete ====="
