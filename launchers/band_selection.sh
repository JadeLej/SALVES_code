#!/bin/bash
#SBATCH --job-name=salves_bands
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=24:00:00

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

cd band_selection || exit 1
mkdir -p hsi_results
python3 hsi_meta.py || exit 1
for k in 3 4 5 6 7 8 9 10 12 15 20; do
    python3 hsi_deploy.py --scorer hsi_results/hsi_scorer.pkl --k $k --seeds 10 --tag k${k}b || exit 1
done
