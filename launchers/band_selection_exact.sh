#!/bin/bash
#SBATCH --job-name=salves_exact
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=10:00:00
#SBATCH --array=0-79

export OMP_NUM_THREADS=1
KS=(3 5 10 20)
k=${KS[$((SLURM_ARRAY_TASK_ID / 20))]}
p=$((SLURM_ARRAY_TASK_ID % 20))

cd band_selection || exit 1
mkdir -p hsi_results/hsi_exact
[ -f hsi_results/hsi_scorer_mlp.npz ] || { echo "run tools/export_scorers.py first"; exit 1; }
python3 hsi_exact.py --k $k --pair-index $p --seeds 10 --time-limit 600 --resume || exit 1
