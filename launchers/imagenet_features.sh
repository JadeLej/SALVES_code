#!/bin/bash
#SBATCH --job-name=salves_features
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=18
#SBATCH --gpus-per-node=1
#SBATCH --mem=64G
#SBATCH --time=04:00:00

MODEL=${MODEL:-dinov2_vits14}
IMAGENET=${IMAGENET:?set IMAGENET to the folder that holds train_blurred.tar.gz and val_blurred.tar.gz}
SALVES_DATA=${SALVES_DATA:-.}
OUT=${SALVES_DATA}/imagenet_features
[ "${MODEL}" = dinov2_vits14 ] || OUT=${OUT}_${MODEL}

cd active_learning_imagenet || exit 1
mkdir -p "${OUT}"
for SPLIT in val train; do
    [ -f "${OUT}/${SPLIT}_feats.npy" ] && continue
    python3 extract_features.py --tar "${IMAGENET}/${SPLIT}_blurred.tar.gz" --model ${MODEL} \
        --split ${SPLIT} --out-dir "${OUT}" --workers 16 --resume || exit 1
done
