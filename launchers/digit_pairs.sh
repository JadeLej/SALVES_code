#!/bin/bash
#SBATCH --job-name=salves_digits
#SBATCH --cpus-per-task=8
#SBATCH --mem=8G
#SBATCH --time=24:00:00

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}

cd active_learning_digits || exit 1
mkdir -p al_results
python3 al_meta.py --n-pairs 30 --val-pairs 6 --episodes 3 \
    --rounds 3 --init-n 10 --batch 10 --cand-n 100 --pool-n 2000 \
    --max-epochs 100 --patience 12 \
    --out al_results/al_scorer_tight.pkl \
    --log-csv al_results/al_meta_tight.csv || exit 1
python3 al_trlsa.py --scorer al_results/al_scorer_tight.pkl \
    --pairs 9 --seeds 10 --pool-n 2000 --init-n 10 --batch 10 --rounds 7 \
    --out-csv al_results/al_trlsa_budget80.csv || exit 1
python3 al_trlsa.py --scorer al_results/al_scorer_tight.pkl \
    --dataset fashion --pairs 9 --seeds 10 --init-n 10 --batch 10 --rounds 3 \
    --out-csv al_results/al_trlsa_fashion10.csv || exit 1
