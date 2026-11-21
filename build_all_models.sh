#!/bin/bash
# Builds models in the README's Model Names table by running each Nextflow builder in turn. Contains no scheduler options.
#
# Usage:
#   ./build_all_models.sh                       run every builder, sequentially
#   ./build_all_models.sh genesplit betascan    run only the named builders (Ex: one builder per job)

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

declare -A NF_SCRIPT=(
    [allmodels]=builders/build_models.nf
    [pancancer]=builders/build_models_tcga_pancancer.nf
    [seed]=builders/build_seed_models.nf
    [genesplit]=builders/build_gene_split_models.nf
    [betascan]=builders/build_betascan_models.nf
    [impute]=builders/build_impute_models.nf)

declare -A OUTDIR=(
    [allmodels]=allmodels
    [pancancer]=allmodels
    [seed]=seed_models
    [genesplit]=genesplit
    [betascan]=betascan
    [impute]=imputation)

BUILDERS=("$@")
[[ ${#BUILDERS[@]} -eq 0 ]] && BUILDERS=(allmodels pancancer seed genesplit betascan impute)

for name in "${BUILDERS[@]}"; do
    if [[ -z "${NF_SCRIPT[$name]:-}" ]]; then
        echo "Unknown builder: $name (choose from: allmodels pancancer seed genesplit betascan impute)" >&2
        exit 1
    fi
done

for name in "${BUILDERS[@]}"; do
    # Builder launches from its own dir (nf state)
    mkdir -p "$REPO_ROOT/work/$name"
    (cd "$REPO_ROOT/work/$name" && nextflow run "$REPO_ROOT/${NF_SCRIPT[$name]}" --outdir "$REPO_ROOT/models/${OUTDIR[$name]}/" --max_forks "${MAX_FORKS:-1}")
done
