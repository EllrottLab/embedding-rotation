#!/bin/bash
# Runs the full embedding-rotation post-AE (nf) pipeline
# Usage: ./run_experiments.sh [--test|--local|--after <ids>|--only <names>]   (flags: scripts/slurm_common.sh)
# Monitor with: squeue -u $USER

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAGE=experiments
source "$REPO_ROOT/scripts/slurm_common.sh"

#Cheap
FIG_PARTITION="$CPU_PARTITION"
FIG_TIME="01:00:00"
FIG_MEM="32G"
FIG_GPUS=""

echo "===== Checking That Model Dirs And Scripts Exist (always run) =====" >&2
FAIL=0

[[ -n "$AFTER" ]] && echo "      Skipping model dir check (--after: models are built upstream)" >&2
for d in models/genesplit models/betascan models/allmodels models/seed_models models/imputation; do
    if [[ -z "$AFTER" && ! -d "$REPO_ROOT/$d" ]]; then
        echo "      MISSING model dir: $d" >&2
        FAIL=1
    fi
done

DATA_GEN_SCRIPTS=(
    scripts/gene_split_transform.py
    scripts/gene_split_curve.py
    scripts/gene_split_betascan.py
    scripts/cross_cohort_curve.py
    scripts/cross_modality_curve.py
    scripts/merge_crossmod_seeds.py
    scripts/tcga_seed_rotate.py
    scripts/cross_cohort_transform_linear.py
    scripts/tcga_to_meta_mbatch.py
    scripts/gene_split_impute.py
    scripts/cross_modality_matrix_list_pairs.py
    scripts/cross_modality_matrix_list_ffnn_pairs.py
    scripts/cross_modality_matrix_transform.py
    scripts/cross_modality_matrix_transform_centered.py
    scripts/cross_modality_matrix_raw_ffnn.py
    scripts/cross_modality_matrix_raw_rotation.py
    scripts/cross_modality_matrix_combine.py
    )

FIGURE_SCRIPTS=(
    figures/gene_split_by_dim.py
    figures/rotation_by_anchor.py
    figures/gene_split_by_cancer.py
    figures/gene_split_reconstruction_by_gene.py
    figures/gene_split_by_beta.py
    figures/cross_cohort_umap.py
    figures/cross_cohort_sankey.py
    figures/cross_modality_by_cancer.py
    figures/cross_modality_ffnn_vs_rotation.py
    figures/cross_modality_matrix_by_space.py
    figures/cross_modality_matrix_heatmap.py
    figures/cross_modality_matrix_umap.py
    figures/cross_modality_matrix_gigapath.py
    figures/cross_modality_matrix_heatmap_omics.py
    figures/cross_modality_matrix_heatmap_bulkformer.py
    figures/cross_modality_matrix_heatmap_full.py
    figures/cross_modality_matrix_rotation_gain.py
    figures/cross_modality_matrix_heatmap_delta.py
    figures/cross_modality_matrix_heatmap_omics_norotation.py
    figures/cross_modality_matrix_heatmap_bulkformer_norotation.py
    )

for f in "${DATA_GEN_SCRIPTS[@]}" "${FIGURE_SCRIPTS[@]}"; do
    if [[ ! -f "$REPO_ROOT/$f" ]]; then
        echo "      MISSING script: $f" >&2
        FAIL=1
    fi
done

if [[ "$FAIL" -eq 1 ]]; then
    echo "      Check FAILED! Fix the above before continuing." >&2
    exit 1
fi
echo "      Check OK: Necessary model dirs and scripts exist." >&2

if [[ "$MODE" == "test" ]]; then
    echo "===== --test: Verifying each script's CLI (dry run) =====" >&2
    for f in "${DATA_GEN_SCRIPTS[@]}" "${FIGURE_SCRIPTS[@]}"; do
        dir="$REPO_ROOT/$(dirname "$f")"
        base="$(basename "$f")"
        if (cd "$dir" && mamba run -n "$CONDA_ENV" python "$base" --help > /dev/null 2>&1); then
            echo "      OK    $f" >&2
        else
            echo "      FAIL  $f  (run 'cd $dir && python $base --help' for info)" >&2
            FAIL=1
        fi
    done
    [[ "$FAIL" -eq 1 ]] && { echo "--test failed." >&2; exit 1; }
    echo "      Test OK: All scripts import and parse cleanly." >&2
    echo >&2
    echo "===== --test: job plan (no jobs submitted) =====" >&2
fi

echo "===== Data Generation =====" >&2
CROSSMOD_SEEDS=(42 123 456 789 101112)
crossmod_cmd() { echo "crossmod_ffnn_$1|export TQDM_DISABLE=1 && cd $REPO_ROOT/scripts && ./cross_modality_curve.py -m ../models/allmodels -s $1 -o ../results/cross_modality/seed_$1/"; }

job_crossmod_a=$(submit_packed 1 crossmod_ffnn_a 6-00:00:00 48G 12 "$(crossmod_cmd 42)" "$(crossmod_cmd 123)" "$(crossmod_cmd 456)")
job_crossmod_b=$(submit_packed 2 crossmod_ffnn_b 6-00:00:00 32G 8 "$(crossmod_cmd 789)" "$(crossmod_cmd 101112)")

job_short=$(submit_packed 3 short_data 1-00:00:00 96G 16 \
    "pancan_perf|cd $REPO_ROOT/scripts && ./gene_split_transform.py -m ../models/genesplit -o ../results/gene_split" \
    "betascan_data|cd $REPO_ROOT/scripts && ./gene_split_betascan.py -s 42 123 456 789 101112 -b 0 1e-6 1e-5 1e-4 1e-3 1e-2 1e-1 1 -d 512 -m ../models/betascan -g ../models/genesplit -a 400 -o ../results/gene_split_betascan" \
    "metabric_lc|cd $REPO_ROOT/scripts && ./cross_cohort_curve.py -m ../models/allmodels -o ../results/cross_cohort/transformation_alignment_learning_curve_brca.json" \
    "impute_overlap|cd $REPO_ROOT/scripts && ./gene_split_impute.py -m ../models/imputation -d 512 -o ../results/gene_split_impute/tcga_imputation_overlap_rmsd.json --savestats" \
    "seed_rotate|cd $REPO_ROOT/scripts && ./tcga_seed_rotate.py -m ../models/seed_models -d 512 -o ../results/tcga_seed_rotate --savestats" \
    "tcga_meta_linear|cd $REPO_ROOT/scripts && ./cross_cohort_transform_linear.py -m ../models/allmodels -o ../results/cross_cohort/tcga_metabric_rotation_vs_linear_rmsd.json -td 512 -md 256 --savestats" \
    "cross_cohort_umap|cd $REPO_ROOT/figures && ./cross_cohort_umap.py --dim-tm 512 --dim-mt 256 --dim-joint 1024 -m ../models/allmodels -c 400 -o ./svgs/cross_cohort_umap.svg --savestats")

# Not Gated ->> LONG_GPU_PARTITION
job_genesplit_lc=$(submit_job "genesplit_lc" "$LONG_GPU_PARTITION" 4-00:00:00 24G 1 "" \
    "cd $REPO_ROOT/scripts && ./gene_split_curve.py -m ../models/genesplit -o ../results/gene_split/tcga_genesplit_alignment_learning_curve.json")

# Own job
submit_job "tcga_meta_mbatch" "$SHORT_GPU_PARTITION" 1:00:00 32G 1 "" \
    "R_MODULE=$R_MODULE $REPO_ROOT/scripts/tcga_meta_mbatch.sh" > /dev/null
job_pancan=$job_short; job_betascan=$job_short; job_metabric_lc=$job_short
job_crossmod_ffnn="$job_crossmod_a:$job_crossmod_b" # afterok:id1:id2 waits on all seeds

job_crossmod_merge=$(submit_job "crossmod_merge" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_crossmod_ffnn" \
    "cd $REPO_ROOT/scripts && ./merge_crossmod_seeds.py -s ${CROSSMOD_SEEDS[*]} -r ../results/cross_modality/")

# Figures —> Gated on data-gen job
echo "===== Figures: Gene Split =====" >&2

submit_job "gene_split_by_dim_input" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_pancan" \
    "cd $REPO_ROOT/figures && ./gene_split_by_dim.py -j ../results/gene_split/tcga_genesplit.{d}.json -t ../results/gene_split/tcga_genesplit_rmsd.{d}.tsv -o ./svgs/gene_split_by_dim.svg --savestats --run_sigtesting" > /dev/null

submit_job "gene_split_by_dim_embedding" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_pancan" \
    "cd $REPO_ROOT/figures && ./gene_split_by_dim.py -j ../results/gene_split/tcga_genesplit_nodecode.{d}.json -t ../results/gene_split/tcga_genesplit_rmsd.{d}.tsv -o ./svgs/gene_split_by_dim.svg --embedding --savestats" > /dev/null

submit_job "rotation_by_anchor_tcga_genesplit" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_genesplit_lc" \
    "cd $REPO_ROOT/figures && ./rotation_by_anchor.py -j ../results/gene_split/tcga_genesplit_alignment_learning_curve.json -o ./svgs/rotation_by_anchor_tcga_genesplit.svg -d 512 -a 400 -y 0.35 0.775 --savestats" > /dev/null

submit_job "gene_split_by_cancer" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_pancan" \
    "cd $REPO_ROOT/figures && ./gene_split_by_cancer.py -d 512 -r ../results/gene_split/ -o ./svgs/gene_split_by_cancer.svg --savestats" > /dev/null

submit_job "gene_split_reconstruction_by_gene" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_pancan" \
    "cd $REPO_ROOT/figures && ./gene_split_reconstruction_by_gene.py -d 512 -t ../results/gene_split/tcga_genesplit_gene_reconstruction.{d}.tsv" > /dev/null

submit_job "gene_split_by_beta" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_betascan" \
    "cd $REPO_ROOT/figures && ./gene_split_by_beta.py -r ../results/gene_split_betascan -o ./svgs/gene_split_by_beta.svg --savestats" > /dev/null

echo "===== Figures: Cross Cohort =====" >&2

submit_job "rotation_by_anchor_tcga_to_meta_brca" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_metabric_lc" \
    "cd $REPO_ROOT/figures && ./rotation_by_anchor.py -j ../results/cross_cohort/tcga_to_meta_alignment_learning_curve_brca.json -sj ../results/cross_cohort/meta_to_tcga_alignment_learning_curve_brca.json -d 512 -a 400 -y 0.45 0.875 --title 'TCGA Transformed to Metabric' -o ./svgs/rotation_by_anchor_tcga_to_meta_brca.svg --savestats" > /dev/null

submit_job "rotation_by_anchor_meta_to_tcga_brca" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_metabric_lc" \
    "cd $REPO_ROOT/figures && ./rotation_by_anchor.py -j ../results/cross_cohort/meta_to_tcga_alignment_learning_curve_brca.json -sj ../results/cross_cohort/tcga_to_meta_alignment_learning_curve_brca.json -d 256 -a 400 -y 0.45 0.875 --title 'Metabric Transformed to TCGA' -o ./svgs/rotation_by_anchor_meta_to_tcga_brca.svg --savestats" > /dev/null

# cross_cohort_umap (+ cross_cohort_sankey) -> short_data GPU
echo "===== Figures: Cross Modality =====" >&2

submit_job "cross_modality_by_cancer" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_crossmod_merge" \
    "cd $REPO_ROOT/figures && ./cross_modality_by_cancer.py -r ../results/cross_modality/ --proj_anchors 400 --nn_anchors 4000 -o svgs/cross_modality_by_cancer.svg --savestats" > /dev/null

submit_job "cross_modality_ffnn_vs_rotation" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_crossmod_merge" \
    "cd $REPO_ROOT/figures && ./cross_modality_ffnn_vs_rotation.py -r ../results/cross_modality/ -o svgs/cross_modality_ffnn_vs_rotation.svg --savestats" > /dev/null

# Cross Modality Matrix last, so in --local mode its failures cannot block the figures above
echo "===== Data Generation: Cross Modality Matrix =====" >&2
MATRIX_RESULTS="../results/crossmod_matrix"
MATRIX_SOURCES=(bf127m bf147m bf37m bf50m bf93m gigapath gigapath_attn meth rna rppa)

MATRIX_SKIP=()
[[ -f "$REPO_ROOT/data/provgigapath_embeddings_with_metadata.parquet" ]] || MATRIX_SKIP+=(gigapath)
[[ -n "${FETCH_GIGAPATH:-}" ]] || MATRIX_SKIP+=(gigapath_attn)
[[ ${#MATRIX_SKIP[@]} -gt 0 ]] && echo "      Skipping matrix sources with missing inputs: ${MATRIX_SKIP[*]}" >&2
skipped() { [[ " ${MATRIX_SKIP[*]} " == *" $1 "* ]]; }

# One job per source modality; pairs targeting a skipped source are dropped
matrix_cmd() {
    local lister=$1 script=$2 source=$3 outdir=$4; shift 4
    echo "set -o pipefail; cd $REPO_ROOT/scripts && ./$lister | awk -v s=$source -v skip='${MATRIX_SKIP[*]}' 'BEGIN { split(skip, x, \" \"); for (i in x) drop[x[i]] } \$1 == s && !(\$2 in drop)' | { status=0; while read -r src tgt; do ./$script -s \"\$src\" -t \"\$tgt\" -o $outdir $* || status=1; done; exit \$status; }"
}

pairs_cmd() {
    local script=$1 outdir=$2 extra=$3; shift 3
    local quoted=""
    local pair
    for pair in "$@"; do quoted+="\"$pair\" "; done
    echo "export PYTORCH_ALLOC_CONF=expandable_segments:True; cd $REPO_ROOT/scripts && { status=0; for pair in $quoted; do ./$script -s \"\${pair%% *}\" -t \"\${pair##* }\" -o $outdir $extra || status=1; done; exit \$status; }"
}

matrix_jobs=()
for source in "${MATRIX_SOURCES[@]}"; do
    skipped "$source" && continue
    matrix_jobs+=("$(submit_job "crossmod_matrix_centered_$source" "$CPU_PARTITION" 8:00:00 8G 0 "" \
        "$(matrix_cmd cross_modality_matrix_list_pairs.py cross_modality_matrix_transform_centered.py "$source" $MATRIX_RESULTS/centered)")")
    matrix_jobs+=("$(submit_job "crossmod_matrix_scale_$source" "$CPU_PARTITION" 8:00:00 8G 0 "" \
        "$(matrix_cmd cross_modality_matrix_list_pairs.py cross_modality_matrix_transform.py "$source" $MATRIX_RESULTS)")")
    matrix_jobs+=("$(submit_job "crossmod_matrix_norotation_$source" "$CPU_PARTITION" 8:00:00 8G 0 "" \
        "$(matrix_cmd cross_modality_matrix_list_pairs.py cross_modality_matrix_transform.py "$source" $MATRIX_RESULTS/no_rotation --no-rotation)")")
done

# WSI pairings
GIGAPATH_512_PAIRS=()
for wsi in gigapath gigapath_attn; do
    skipped "$wsi" && continue
    for omic in rna meth rppa; do
        GIGAPATH_512_PAIRS+=("$wsi $omic" "$omic $wsi")
    done
done
if [[ ${#GIGAPATH_512_PAIRS[@]} -gt 0 ]]; then
    matrix_jobs+=("$(submit_job "crossmod_matrix_gigapath_512" "$CPU_PARTITION" 8:00:00 8G 0 "" \
        "$(pairs_cmd cross_modality_matrix_transform_centered.py $MATRIX_RESULTS/centered "--isect-dim 512" "${GIGAPATH_512_PAIRS[@]}")")")
fi

# Embedding-space FFNN baseline
lane=4
for source in "${MATRIX_SOURCES[@]}"; do
    skipped "$source" && continue
    matrix_jobs+=("$(submit_packed $lane "crossmod_matrix_ffnn_$source" 6:00:00 32G 8 \
        "crossmod_matrix_ffnn_$source|$(matrix_cmd cross_modality_matrix_list_ffnn_pairs.py cross_modality_matrix_transform.py "$source" $MATRIX_RESULTS --ffnn anchors --isect-dim 512)")")
    lane=$(( lane == 4 ? 5 : 4 ))
done

# Input space. Raw Meth split off and serialized
matrix_jobs+=("$(submit_job "crossmod_matrix_raw_ffnn" "$GPU_PARTITION" 8:00:00 64G 1 "" \
    "$(pairs_cmd cross_modality_matrix_raw_ffnn.py $MATRIX_RESULTS "" "rna rppa" "rppa rna")")")
matrix_jobs+=("$(submit_job "crossmod_matrix_raw_ffnn_meth" "$GPU_PARTITION" 1-00:00:00 128G 1 "" \
    "$(pairs_cmd cross_modality_matrix_raw_ffnn.py $MATRIX_RESULTS "" "rna meth" "meth rna" "meth rppa" "rppa meth")")")
matrix_jobs+=("$(submit_job "crossmod_matrix_raw_rotation" "$GPU_PARTITION" 8:00:00 64G 1 "" \
    "$(pairs_cmd cross_modality_matrix_raw_rotation.py $MATRIX_RESULTS "" "rna rppa" "rppa rna" "meth rna" "meth rppa")")")
matrix_jobs+=("$(submit_job "crossmod_matrix_raw_rotation_meth" "$GPU_PARTITION" 1-00:00:00 128G 1 "" \
    "$(pairs_cmd cross_modality_matrix_raw_rotation.py $MATRIX_RESULTS "" "rna meth" "rppa meth")")")

job_matrix_combine=$(submit_job "crossmod_matrix_combine" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$(clean_ids "$(IFS=:; echo "${matrix_jobs[*]}")")" \
    "cd $REPO_ROOT/scripts && ./cross_modality_matrix_combine.py -i $MATRIX_RESULTS")

echo "===== Figures: Cross Modality Matrix =====" >&2

for figure in by_space heatmap gigapath heatmap_omics heatmap_bulkformer heatmap_full \
              rotation_gain heatmap_delta heatmap_omics_norotation heatmap_bulkformer_norotation; do
    [[ "$figure" == gigapath && ${#MATRIX_SKIP[@]} -gt 0 ]] && continue # Needs both WSI sources
    submit_job "crossmod_matrix_$figure" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_matrix_combine" \
        "cd $REPO_ROOT/figures && ./cross_modality_matrix_$figure.py" > /dev/null
done

for figure in heatmap_omics heatmap_bulkformer; do
    submit_job "crossmod_matrix_${figure}_matched" "$FIG_PARTITION" "$FIG_TIME" "$FIG_MEM" "$FIG_GPUS" "$job_matrix_combine" \
        "cd $REPO_ROOT/figures && ./cross_modality_matrix_$figure.py --match-size -o ./svgs/cross_modality_matrix_${figure}_matched.svg -t None" > /dev/null
done

# UMAP
submit_job "crossmod_matrix_umap" "$SHORT_GPU_PARTITION" 2:00:00 64G 1 "$job_matrix_combine" \
    "cd $REPO_ROOT/figures && ./cross_modality_matrix_umap.py" > /dev/null

if [[ "$MODE" == "test" ]]; then
    echo >&2
    echo "      --test complete: no jobs submitted." >&2
elif [[ "$LOCAL" -eq 1 ]]; then
    echo >&2
    echo "      All jobs finished." >&2
else
    echo >&2
    echo "      All jobs submitted. Monitor with: squeue -u \$USER" >&2
fi