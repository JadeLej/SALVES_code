#!/bin/bash
#SBATCH --job-name=salves_confirm
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus-per-node=1
#SBATCH --mem=120G
#SBATCH --time=16:00:00

SALVES_DATA=${SALVES_DATA:-.}

cd active_learning_imagenet || exit 1
mkdir -p results
python3 inet_next.py --exp confirm --features "${SALVES_DATA}/imagenet_features" || exit 1
