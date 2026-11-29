#!/bin/bash
#SBATCH --job-name=salves_inputs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --array=0-4

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
DS=(colon leukemia madelon arcene prostate)
SEEDS=(30 30 30 10 10)
d=${DS[$SLURM_ARRAY_TASK_ID]}
n=${SEEDS[$SLURM_ARRAY_TASK_ID]}

cd input_selection || exit 1
[ -f fs_results/scorer_v4.pkl ] || { echo "run launchers/input_selection_value_model.sh first"; exit 1; }
python3 fs_round3.py --scorer fs_results/scorer_v4.pkl --datasets $d \
    --ks 5 10 15 20 30 40 50 75 100 --seeds $n \
    --out-csv fs_results/fs_round3_v5_$d.csv || exit 1
python3 fs_round3.py --scorer fs_results/scorer_v4.pkl --datasets $d \
    --ks 5 10 15 20 30 40 50 75 100 --seeds $n \
    --arms scorer_lr rankavg --out-csv fs_results/fs_rankavg_$d.csv || exit 1
