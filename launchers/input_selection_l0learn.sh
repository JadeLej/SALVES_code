#!/bin/bash
#SBATCH --job-name=salves_inputs_l0
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --array=0-4

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
DS=(colon leukemia madelon arcene prostate)
SEEDS=(30 30 30 10 10)
d=${DS[$SLURM_ARRAY_TASK_ID]}
n=${SEEDS[$SLURM_ARRAY_TASK_ID]}

cd input_selection || exit 1
python3 -c "import l0learn" || { echo "install l0learn (Linux or macOS, Python 3.7 to 3.10)"; exit 1; }
python3 fs_round3.py --scorer fs_results/scorer_v4.pkl --datasets $d \
    --ks 5 10 15 20 30 40 50 75 100 --seeds $n \
    --arms scorer_lr l0 --out-csv fs_results/fs_l0_$d.csv || exit 1
