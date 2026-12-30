# Shared SLURM helpers, sourced by the stage scripts. Expects REPO_ROOT and STAGE to be set before sourcing.
LOGDIR="$REPO_ROOT/logs"
mkdir -p "$LOGDIR"

# Cluster settings
#   GPU_PARTITION        (required) partition for the packed multi-day GPU lanes
#   CPU_PARTITION        (required) partition for the CPU-only merge and figure jobs
#   LONG_GPU_PARTITION   single-GPU multi-day job (gene split learning curve). Default: GPU_PARTITION
#   SHORT_GPU_PARTITION  single-GPU ~1 h job (MBatch). Default: GPU_PARTITION
#   SLURM_ACCOUNT        passed as --account only if set
#   SBATCH_EXTRA         extra sbatch flags added to every job
#   R_MODULE             environment module loaded for the MBatch job. Skipped if unset
#   CONDA_ENV            def: embedding-rotation

# Stage flags
#   --test           dry run, submits nothing
#   --local          run jobs here, in order, without SLURM (activate the env first)
#   --after <ids>    root jobs wait on these job IDs (Ex: 123:456)
#   --only <names>   run only these jobs (Ex: seed_rotate,crossmod_merge); skipped upstream outputs must exist
MODE="run"
LOCAL=0
AFTER=""
ONLY=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --test) MODE="test" ;;
        --local) LOCAL=1 ;;
        --after) AFTER="${2:?--after needs job IDs (Ex: --after 123:456)}"; shift ;;
        --only) ONLY="${2:?--only needs job names (Ex: --only seed_rotate,crossmod_merge)}"; shift ;;
        *) echo "Unknown option: $1 (choose from: --test, --local, --after <ids>, --only <names>)" >&2; exit 1 ;;
    esac
    shift
done

selected() { # name -> true if the job runs under --only
    [[ -z "$ONLY" || ",$ONLY," == *",$1,"* ]]
}

clean_ids() { # Drops empty IDs (jobs skipped by --only)
    local ids
    ids=$(tr -s ':' <<< "$1")
    ids="${ids#:}"
    echo "${ids%:}"
}
AFTER=$(clean_ids "$AFTER")

if [[ "$LOCAL" -eq 1 ]]; then
    [[ -z "$AFTER" ]] || { echo "--after is SLURM-only. With --local, run the stages one after another instead." >&2; exit 1; }
    if [[ "$MODE" == "run" ]]; then
        : "${CONDA_PREFIX:?Activate the conda env first (--local runs in the current shell)}"
        export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}" # Same libstdc++ fix as the SLURM jobs
    fi
else
    : "${GPU_PARTITION:?Set GPU_PARTITION (see the cluster settings at the top of scripts/slurm_common.sh), or pass --local}"
    : "${CPU_PARTITION:?Set CPU_PARTITION (see the cluster settings at the top of scripts/slurm_common.sh), or pass --local}"
    if [[ "$MODE" == "run" ]] && ! command -v sbatch > /dev/null; then
        echo "sbatch not found. Pass --local to run without SLURM." >&2
        exit 1
    fi
fi

GPU_PARTITION="${GPU_PARTITION:-}"
CPU_PARTITION="${CPU_PARTITION:-}"
LONG_GPU_PARTITION="${LONG_GPU_PARTITION:-$GPU_PARTITION}"
SHORT_GPU_PARTITION="${SHORT_GPU_PARTITION:-$GPU_PARTITION}"
SLURM_ACCOUNT="${SLURM_ACCOUNT:-}"
read -ra SBATCH_EXTRA_ARGS <<< "${SBATCH_EXTRA:-}"
R_MODULE="${R_MODULE:-}"
CONDA_ENV="${CONDA_ENV:-embedding-rotation}"

submit_job() {
    local job_name="$1" partition="$2" time_limit="$3" mem="$4" gpus="$5" dependency="$6" command="$7" constraint="${8:-}" cpus="${9:-2}"
    selected "$job_name" || return 0
    dependency=$(clean_ids "$dependency")
    dependency="${dependency:-$AFTER}" # --after reaches root jobs only

    if [[ "$MODE" == "test" ]]; then
        {
            echo "      [$job_name] depends_on ${dependency:-<none>}"
        } >&2
        echo "      <$job_name>"
        return 0
    fi

    if [[ "$LOCAL" -eq 1 ]]; then
        echo "running $job_name (log: $LOGDIR/${job_name}_local.log)" >&2
        bash -c "set -e; $command" > "$LOGDIR/${job_name}_local.log" 2>&1 || { echo "FAILED: $job_name (see its log)" >&2; return 1; }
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
        echo "#SBATCH --cpus-per-task=$cpus"
        [[ "$gpus" -gt 0 ]] && echo "#SBATCH --gres=gpu:$gpus"
        [[ -n "$constraint" ]] && echo "#SBATCH --constraint=$constraint"
        echo "#SBATCH --output=$LOGDIR/${job_name}_%j.out.log"
        echo "#SBATCH --error=$LOGDIR/${job_name}_%j.err.log"
        echo
        echo "mamba activate $CONDA_ENV"
        echo "export LD_LIBRARY_PATH=\"\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}\"" # Avoid older OS libstdc++
        echo "set -e"
        echo "$command"
    } > "$script_file"

    local args=(--parsable "${SBATCH_EXTRA_ARGS[@]}")
    [[ -n "$dependency" ]] && args+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes) # Upstream failure cancels this job
    local jobid
    jobid=$(sbatch "${args[@]}" "$script_file")
    rm -f "$script_file"
    echo "submitted $job_name -> job $jobid (depends on: ${dependency:-none})" >&2
    echo "$jobid"
    }

submit_packed() { 
    local lane=$1 job_name=$2 time_limit=$3 mem=$4 cpus=$5; shift 5

    # --only: keep selected commands; lane keeps its resources
    if ! selected "$job_name"; then
        local pair kept=()
        for pair in "$@"; do selected "${pair%%|*}" && kept+=("$pair"); done
        [[ ${#kept[@]} -eq 0 ]] && return 0
        set -- "${kept[@]}"
    fi

    if [[ "$MODE" == "test" ]]; then
        echo "      [lane$lane $job_name] $GPU_PARTITION $time_limit $mem cpus:$cpus  runs: $(printf '%s ' "${@%%|*}")${AFTER:+ depends_on $AFTER}" >&2
        echo "      <$job_name>"
        return 0
    fi

    local script_file pair name cmd
    if [[ "$LOCAL" -eq 1 ]]; then # One at a time (packing assumed one large GPU)
        for pair in "$@"; do
            name=${pair%%|*}; cmd=${pair#*|}
            echo "running $name (log: $LOGDIR/${name}_local.log)" >&2
            bash -c "$cmd" > "$LOGDIR/${name}_local.log" 2>&1 || { echo "FAILED: $name (see its log)" >&2; return 1; }
        done
        return 0
    fi

    script_file="$(mktemp "$LOGDIR/${job_name}_XXXXXX.sbatch")"
    {
        echo "#!/bin/bash"
        echo "#SBATCH --job-name=${STAGE}_lane$lane" # Per stage, so singleton doesn't chain stages
        [[ -n "$SLURM_ACCOUNT" ]] && echo "#SBATCH --account=$SLURM_ACCOUNT"
        echo "#SBATCH --partition=$GPU_PARTITION"
        echo "#SBATCH --gres=gpu:1"
        echo "#SBATCH --time=$time_limit"
        echo "#SBATCH --mem=$mem"
        echo "#SBATCH --cpus-per-task=$cpus"
        echo "#SBATCH --dependency=singleton${AFTER:+,afterok:$AFTER}" # Comma = both must hold
        [[ -n "$AFTER" ]] && echo "#SBATCH --kill-on-invalid-dep=yes"
        echo "#SBATCH --output=$LOGDIR/${job_name}_%j.out.log"
        echo "#SBATCH --error=$LOGDIR/${job_name}_%j.err.log"
        echo
        echo "mamba activate $CONDA_ENV"
        echo "export LD_LIBRARY_PATH=\"\$CONDA_PREFIX/lib:\${LD_LIBRARY_PATH:-}\"" # Avoid older OS libstdc++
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
