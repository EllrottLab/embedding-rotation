#!/bin/bash
#SBATCH --job-name=crossmod_decoded_meth
#SBATCH --account=cedar
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --array=0-8%1
#SBATCH --exclude=cnode-10-30,cnode-10-0,cnode-12-2
#SBATCH --output=logs/crossmod_ffnn/%x_%A_%a.log
#SBATCH --mail-user=kolluri@ohsu.edu
#SBATCH --mail-type=FAIL

# All 9 Meth-as-decode-target tasks (3 source pairs x 3 run types) in ONE array at %1, so they
# are genuinely serialized across the whole set -- 3 separately-serialized arrays (%1 each) still
# let their first tasks collide on one node, since nothing stops the 3 arrays running concurrently.
set -euo pipefail

ENV=/home/groups/cedar-digpath/Users/kolluri/miniconda3/envs/embedrotate
REPO_ROOT="/home/groups/cedar-digpath/Users/kolluri/Ellrott Lab Rotation/embedding-rotation"

cd "$REPO_ROOT/scripts"

SOURCES=(rna rppa bf93m)
RUN_TYPES=(ffnn_anchors ffnn_full_pool rotation)
TASKS=()
for rt in "${RUN_TYPES[@]}"; do
  for s in "${SOURCES[@]}"; do
    TASKS+=("$s $rt")
  done
done

TASK=${TASKS[$SLURM_ARRAY_TASK_ID]}
SOURCE=${TASK% *}
RUN_TYPE=${TASK#* }

echo "Task $SLURM_ARRAY_TASK_ID: $SOURCE -> meth ($RUN_TYPE)"
case "$RUN_TYPE" in
  ffnn_anchors)
    "$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t meth --ffnn anchors --isect-dim 512 --decoder-dir ../models/allmodels
    ;;
  ffnn_full_pool)
    "$ENV/bin/python" Figure_5_crossmod_matrix.py -s "$SOURCE" -t meth --ffnn full_pool --isect-dim 512 --decoder-dir ../models/allmodels
    ;;
  rotation)
    "$ENV/bin/python" Figure_5_crossmod_matrix_centered.py -s "$SOURCE" -t meth --isect-dim 512 --decoder-dir ../models/allmodels -o ../results/crossmod_matrix/centered
    ;;
esac
