#!/bin/bash
#SBATCH --job-name=salves_inputs_vm
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=12:00:00

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

cd input_selection || exit 1
mkdir -p fs_results
python3 fs_fetch_datasets.py || exit 1
python3 fs_scorer_v4.py --n-tasks 240 \
    --out fs_results/scorer_v4.pkl \
    --out-csv fs_results/scorer_v4_ladder.csv || exit 1
