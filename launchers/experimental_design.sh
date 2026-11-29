#!/bin/bash
#SBATCH --job-name=salves_design
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=24:00:00

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

cd experimental_design || exit 1
mkdir -p omars_results
python3 omars_movecritic.py --phase corpus || exit 1
python3 omars_movecritic.py --phase train || exit 1
for s in 300 500 800 1200 1600 2000 2600 3400 4400; do
    python3 omars_movecritic.py --phase race --steps $s --race-reps 50 \
        --out-csv omars_results/movecritic_curve.csv || exit 1
done
for k in 2 8; do
    python3 omars_movecritic.py --phase race --steps 2000 --race-reps 50 \
        --filter-k $k --out-csv omars_results/movecritic_curve.csv || exit 1
done
