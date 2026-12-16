#!/bin/bash

# Runs the full embedding-rotation post-AE (nf) pipeline
#
# Usage:
#   ./run_pipeline.sh          submit the real pipeline w figure jobs gated on their data-gen job via --dependency=afterok)
#   ./run_pipeline.sh --test   dry run (no serious compute)
#                
# Monitor a real run with: squeue -u $USER

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOGDIR="$REPO_ROOT/logs"
mkdir -p "$LOGDIR"

# Cluster settings
#   GPU_PARTITION        (required) partition for the packed multi-day GPU lanes
#   CPU_PARTITION        (required) partition for the CPU-only merge and figure jobs
#   LONG_GPU_PARTITION   single-GPU multi-day job (gene split learning curve). Default: GPU_PARTITION
#   SHORT_GPU_PARTITION  single-GPU ~1 h job (MBatch). Default: GPU_PARTITION
#   SLURM_ACCOUNT        passed as --account only if set
#   SBATCH_EXTRA         extra sbatch flags added to every job (Ex: "--nice=1000")
#   R_MODULE             environment module loaded for the MBatch job (Ex: R/4.4.2). Skipped if unset (R already on PATH)
#   CONDA_ENV            Default: embedding-rotation

: "${GPU_PARTITION:?Set GPU_PARTITION (see the cluster settings at the top of run_pipeline.sh)}"
: "${CPU_PARTITION:?Set CPU_PARTITION (see the cluster settings at the top of run_pipeline.sh)}"
LONG_GPU_PARTITION="${LONG_GPU_PARTITION:-$GPU_PARTITION}"
SHORT_GPU_PARTITION="${SHORT_GPU_PARTITION:-$GPU_PARTITION}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
read -ra SBATCH_EXTRA_ARGS <<< "${SBATCH_EXTRA:-}"
R_MODULE="${R_MODULE:-}"
CONDA_ENV="${CONDA_ENV:-embedding-rotation}"

MODE="run"
[[ "${1:-}" == "--test" ]] && MODE="test"
#Cheap
FIG_PARTITION="$CPU_PARTITION"
FIG_TIME="01:00:00"
FIG_MEM="32G"
FIG_GPUS=""

submit_job() {
    local job_name="$1" partition="$2" time_limit="$3" mem="$4" gpus="$5" dependency="$6" command="$7" constraint="${8:-}"

    if [[ "$MODE" == "test" ]]; then
        {
            echo "      [$job_name] depends_on ${dependency:-<none>}"
        } >&2
        echo "      <$job_name>"
        return 0
    fi

    local script_file
    script_file="$(mktemp "$LOGDIR/${job_name}_XXXXXX.sbatch")"
    {
        echo "#!/bin/bash"
        echo "#SBATCH --job-name=$job_name"
        [[ -n "$SLURM_ACCOUNT" ]] && echo "#SBATCH --account=$SLURM_ACCOUNT"
        echo "#SBATCH --partition=$partition"
        echo "#SBATCH --time=$time_limit"
        echo "#SBATCH --mem=$mem"
        echo "#SBATCH --cpus-per-task=2"
        [[ "$gpus" -gt 0 ]] && echo "#SBATCH --gres=gpu:$gpus"
        [[ -n "$constraint" ]] && echo "#SBATCH --constraint=$constraint"
        echo "#SBATCH --output=$LOGDIR/${job_name}_%j.out.log"
        echo "#SBATCH --error=$LOGDIR/${job_name}_%j.err.log"
        echo
        echo "mamba activate $CONDA_ENV"
        echo "set -e"
        echo "$command"
    } > "$script_file"

    local args=(--parsable "${SBATCH_EXTRA_ARGS[@]}")
    [[ -n "$dependency" ]] && args+=(--dependency="afterok:$dependency")
    local jobid
    jobid=$(sbatch "${args[@]}" "$script_file")
    rm -f "$script_file"
    echo "submitted $job_name -> job $jobid (depends on: ${dependency:-none})" >&2
    echo "$jobid"
    }

submit_packed() { # lane job_name time mem cpus "name|command" ...
    local lane=$1 job_name=$2 time_limit=$3 mem=$4 cpus=$5; shift 5

    if [[ "$MODE" == "test" ]]; then
        echo "      [lane$lane $job_name] $GPU_PARTITION $time_limit $mem cpus:$cpus  runs: $(printf '%s ' "${@%%|*}")" >&2
        echo "      <$job_name>"
        return 0
    fi

    local script_file pair name cmd
    script_file="$(mktemp "$LOGDIR/${job_name}_XXXXXX.sbatch")"
    {
        echo "#!/bin/bash"
        echo "#SBATCH --job-name=pipeline_lane$lane"
        [[ -n "$SLURM_ACCOUNT" ]] && echo "#SBATCH --account=$SLURM_ACCOUNT"
        echo "#SBATCH --partition=$GPU_PARTITION"
        echo "#SBATCH --gres=gpu:1"
        echo "#SBATCH --time=$time_limit"
        echo "#SBATCH --mem=$mem"
        echo "#SBATCH --cpus-per-task=$cpus"
        echo "#SBATCH --dependency=singleton"
        echo "#SBATCH --output=$LOGDIR/${job_name}_%j.out.log"
        echo "#SBATCH --error=$LOGDIR/${job_name}_%j.err.log"
        echo
        echo "mamba activate $CONDA_ENV"
        echo "pids=()"
        for pair in "$@"; do
            name=${pair%%|*}; cmd=${pair#*|}
            echo "($cmd) > $LOGDIR/${name}_\$SLURM_JOB_ID.log 2>&1 & pids+=(\$!)"
        done
        echo "status=0"
        echo "for p in \"\${pids[@]}\"; do wait \$p || status=1; done"
        echo "exit \$status"
    } > "$script_file"

    local jobid
    jobid=$(sbatch --parsable "${SBATCH_EXTRA_ARGS[@]}" "$script_file")
    rm -f "$script_file"
    echo "submitted $job_name (lane$lane) -> job $jobid" >&2
    echo "$jobid"
    }


echo "===== Checking That Model Dirs And Scripts Exist (always run) =====" >&2
FAIL=0

for d in models/genesplit models/betascan models/allmodels models/seed_models models/imputation; do
    if [[ ! -d "$REPO_ROOT/$d" ]]; then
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

if [[ "$MODE" == "test" ]]; then
    echo >&2
    echo "      --test complete: no jobs submitted." >&2
else
    echo >&2
    echo "      All jobs submitted. Monitor with: squeue -u \$USER" >&2
fi