#!/bin/bash
#SBATCH --job-name=salves_divsearch
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=06:00:00
#SBATCH --array=0-8

export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
STAGE=${1:-test}
[ "${STAGE}" = "val" ] && [ "${SLURM_ARRAY_TASK_ID}" -ge 6 ] && exit 0

cd active_learning_digits || exit 1
[ -f al_results/al_scorer_tight_mlp.npz ] || { echo "run tools/export_scorers.py first"; exit 1; }
python3 al_div_search.py --stage ${STAGE} --pair-index ${SLURM_ARRAY_TASK_ID} || exit 1
