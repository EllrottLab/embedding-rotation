#!/bin/bash
# Builds every model in the README's Model Names table as SLURM jobs. 
# Usage: ./run_build.sh [--test|--local|--after <ids>|--only <names>]   (flags: scripts/slurm_common.sh)
# Monitor with: squeue -u $USER

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE=build
source "$REPO_ROOT/scripts/slurm_common.sh" # Cluster settings, LOGDIR, submit_job, submit_packed

# Own work/ dir per builder; finished models are skipped
nf_cmd() { # name nf_script models_subdir [builder args]
    local name=$1 script=$2 outdir=$3; shift 3
    echo "$name|mkdir -p $REPO_ROOT/work/$name && cd $REPO_ROOT/work/$name && nextflow run $REPO_ROOT/builders/$script --outdir $REPO_ROOT/models/$outdir/ --max_forks ${MAX_FORKS:-1} $*"
}

# Longest first; small builds share a GPU, HM450 (~30 GB VRAM) gets its own
jobs=()
jobs+=("$(submit_packed 1 long_builds 7-00:00:00 96G 12 \
    "$(nf_cmd impute build_impute_models.nf imputation)" \
    "$(nf_cmd genesplit build_gene_split_models.nf genesplit)" \
    "$(nf_cmd betascan build_betascan_models.nf betascan)")")
jobs+=("$(submit_packed 2 allmodels_small 3-00:00:00 112G 16 \
    "$(nf_cmd rna build_models.nf allmodels --modalities rna)" \
    "$(nf_cmd rna_pancan build_models_tcga_pancancer.nf allmodels)" \
    "$(nf_cmd seed_models build_seed_models.nf seed_models)" \
    "$(nf_cmd rppa build_models.nf allmodels --modalities rppa)")")
lane=3
for dim in 64 128 256 512 768 1024 1280; do # ~5-6.5 h per dim, alternating lanes 3/2
    jobs+=("$(submit_packed $lane hm450_$dim 2-00:00:00 64G 4 "$(nf_cmd hm450_$dim build_models.nf allmodels --modalities hm450 --dims $dim)")")
    lane=$(( lane == 3 ? 2 : 3 ))
done

[[ "$LOCAL" -eq 0 ]] && clean_ids "$(IFS=:; echo "${jobs[*]}")" # IDs for run_experiments.sh --after

if [[ "$MODE" == "test" ]]; then
    echo "      --test complete: no jobs submitted." >&2
elif [[ "$LOCAL" -eq 1 ]]; then
    echo "      All builds finished." >&2
else
    echo "      All jobs submitted. Monitor with: squeue -u \$USER" >&2
fi
