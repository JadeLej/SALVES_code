#!/bin/bash
#SBATCH --job-name=salves_imagenet
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=120G
#SBATCH --time=12:00:00
#SBATCH --array=4-10,12-14,21-24,31,218,231,232,278,282,310-321,333-360,362-375,382-385

export SALVES_DATA=${SALVES_DATA:-.}

cd active_learning_imagenet || exit 1
mkdir -p results
mapfile -t CMDS < <(python3 curve_tasks.py ${SLURM_ARRAY_TASK_ID})
for CMD in "${CMDS[@]}"; do
    echo "[$(date +%H:%M:%S)] ${CMD}"
    ${CMD} || exit 1
done
