#!/bin/bash
#SBATCH --job-name=salves_networks
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-5

KINDS=(dino_vits16 dino_vitb16 dinov2_vits14_reg swav_resnet50 vicreg_resnet50 barlowtwins_resnet50)
KIND=${KINDS[$SLURM_ARRAY_TASK_ID]}
IMAGENET=${IMAGENET:?set IMAGENET to the folder that holds train_blurred.tar.gz and val_blurred.tar.gz}
SALVES_DATA=${SALVES_DATA:-.}
OUT=${SALVES_DATA}/imagenet_features_${KIND}

cd active_learning_imagenet || exit 1
mkdir -p results "${OUT}"
for SPLIT in val train; do
    [ -f "${OUT}/${SPLIT}_feats.npy" ] && continue
    python3 extract_features.py --tar "${IMAGENET}/${SPLIT}_blurred.tar.gz" --model ${KIND} \
        --split ${SPLIT} --out-dir "${OUT}" --workers 14 --resume || exit 1
done
AL="python3 inet_curve_al.py --features ${OUT} --pool-per-class 100 --per-class 1 2 3 4 5 6 7 8 9 10 --C 1"
OWN="--corpus results/inet_corpus_v2_${KIND}.npz"
SA="--composer fixed_sa --fixed-k 0 --fixed-mult 1.5 --sa-iters 0 --sa-per-item 300 --sa-per-pool 3"
python3 inet_curve_al.py --features "${OUT}" --method corpus_v2 ${OWN} || exit 1
for S in 0 1 2 3 4; do
    for M in random margin badge typiclust probcover maxherding uherding; do
        ${AL} --method ${M} --seed ${S} --tag main_${KIND} || exit 1
    done
    ${AL} --method trl_mlp --seed ${S} --tag main_sa1m1.5_${KIND} ${OWN} ${SA} || exit 1
    ${AL} --method trl_mlp --seed ${S} --tag main_sa1m1.5xfer_${KIND} --corpus results/inet_corpus_v2.npz ${SA} || exit 1
done
