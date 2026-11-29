# SALVES: Subset Acquisition with Learned Value Estimates and Search

Reference implementation of SALVES, a framework for subset selection when the utility of a subset depends on information that is revealed only after the selection. A value model is trained by supervised learning on tasks where this hidden information is known. On a new task, it predicts the utility each candidate would add to the current selection. A selection step then chooses the subset from these predictions, typically by simulated annealing with a diversity term.

The code covers the four applications of the paper: batch active learning (ImageNet and pairs of digits), band selection, input selection and experimental design.

## Code

Each folder is standalone. Its scripts import each other by name, so they are run from inside the folder, and they write their results to a subfolder of it.

### Batch active learning on ImageNet: `active_learning_imagenet/`

Features and environment

* `extract_features.py`: one frozen embedding per image from a self-supervised network, read directly from the ImageNet archives
* `inet_core.py`: active learning environment on the frozen features, with the data splits, the logistic-regression classifier and the first baselines

Value model

* `inet_gain.py`: true value of a candidate, the gain of labelling one image, computed with the influence function on tasks whose labels are known
* `inet_signals.py`: signals of a candidate, computed without its label
* `inet_corpus.py`: builds the corpus of training examples, with the states, the signals and the true values
* `inet_bigdsd.py`: settings and training of the value model, and the choice of one candidate per group
* `inet_vfam.py`: other families of value models, selected with `--method trl_mlp7`, `trl_settf`, `trl_gnn`, `trl_tf` or `trl_cnn`

Selection and evaluation

* `inet_sa_compose.py`: selection step, with the group constraint and the simulated annealing variants
* `inet_curve_al.py`: one run of one method with one seed, which reports the test accuracy as labels are added. It also builds the corpora, with `--method corpus_v2`
* `curve_tasks.py`: numbered list of the groups of runs launched during the project, called tasks. `python curve_tasks.py list` prints it and `python curve_tasks.py N` prints the commands of task N
* `inet_next.py`: reference runs of random selection, margin sampling, BADGE and TypiClust on the reduced pool, with `--exp confirm`
* `inet_extra_judges.py`: other classifiers trained on the selected images

Baselines

* `inet_core.py`: random selection, margin sampling, entropy, k-center, BADGE and TypiClust
* `inet_baselines2.py`: lowest largest probability, ProbCover, Cluster-Margin, class-balanced random selection, balanced margin, MaxHerding and Uncertainty Herding

In the result files, SALVES is the method `trl_mlp`. The ablations are `comp_margin` (margin score in place of the value model, same selection step) and `trl_top` (value model without diversity).

### Batch active learning on pairs of digits: `active_learning_digits/`

* `al_core.py`: environment for pairs of MNIST or Fashion-MNIST classes, with the signals, the baselines (random selection, margin sampling, k-center, BADGE, TypiClust, MaxHerding, Uncertainty Herding) and the simulated annealing over batches
* `al_meta.py`: computes the true gains on the training pairs and trains the value model
* `al_trlsa.py`: selection on the test pairs, for SALVES, its two ablations and the baselines
* `al_div_search.py`: comparison of the diversity terms and of the search algorithms, with the weight of the diversity term chosen on validation pairs
* `common.py`: appends a row to a result file

In the result files of `al_trlsa.py`, SALVES is the method `trlsa_l025`. In those of `al_div_search.py`, it is `sa_spread_l0.25`, and `uncertainty` is margin sampling.

### Band selection: `band_selection/`

* `hsi_core.py`: loads the hyperspectral scenes, builds the tasks (a pair of classes and a small labelled sample) and computes the signals of each band
* `hsi_meta.py`: trains the value model on Indian Pines and Salinas
* `hsi_deploy.py`: selection on Pavia University, for SALVES, its two ablations and the baselines (evenly spaced bands, OPBS, FDPC, mutual information, random selection)
* `hsi_search.py`: simulated annealing against a greedy search on the same objective
* `hsi_exact.py`: exact optimum of the objective by mixed-integer optimisation
* `hsi_cnn.py`: one-dimensional convolutional classifier, used with `--judge cnn1d`
* `common.py`: appends a row to a result file

In the result files, SALVES is the method `trlsa_cvlam`, in which the weight of the diversity term is chosen by cross-validation on the labelled sample. `sa_hand` replaces the value model by mutual information and `scorer_topk` removes the diversity term.

### Input selection: `input_selection/`

* `fs_fetch_datasets.py`: downloads Arcene and Prostate and stores them in the format read by the other scripts
* `fs_data.py`: data loaders
* `fs_signals.py`: synthetic training tasks and signals of an input variable
* `fs_scorer_v4.py`: three further signals and training of the value model used in the paper
* `fs_round3.py`: selection on the five real datasets, for SALVES and the baselines (SVM-RFE, mRMR, mutual information, RELIEF, logistic weights, equal weights)
* `l0_select.py`: best-subset baseline with the package L0Learn
* `common.py`: appends a row to a result file

In the result files, SALVES is the method `scorer_lr`. The other methods are `rfe`, `mrmr`, `mi`, `relieff`, `ard` (logistic weights), `rankavg` (equal weights), `l0` (L0Learn) and `full` (all variables).

### Experimental design: `experimental_design/`

* `omars_core.py`: quality criterion of a three-level design, criterion after every swap within a column, descent by best swap and loading of the starting designs
* `omars_movecritic.py`: records swaps during ordinary searches, trains the value model on them and compares the search with and without the move filter at the same number of evaluations
* `common.py`: appends a row to a result file
* `jmp_inits/`: the 16 starting designs, of which 11 sizes are used for training and 5 for testing

In the result files, the column `critic` is the criterion reached with the move filter and the column `plain` the criterion reached with random swaps.

### Tools: `tools/`

* `export_scorers.py`: saves the value models of the digit pairs and of band selection as plain arrays, which `al_div_search.py`, `hsi_search.py` and `hsi_exact.py` read

## Launchers

SLURM jobs, submitted from the root of the repository. Adjust the `#SBATCH` header for your cluster. These carry the settings used in the paper, so prefer them over the illustrative commands below.

* `launchers/imagenet_features.sh`: extracts the features of one network, DINOv2 ViT-S/14 by default
* `launchers/imagenet_tasks.sh`: runs the tasks of `curve_tasks.py` given by `--array`. Its default list holds the tasks behind the results of the paper
* `launchers/imagenet_reference_baselines.sh`: reference runs of four baselines on the reduced pool
* `launchers/imagenet_other_networks.sh`: features, corpus, baselines and SALVES for six other networks
* `launchers/digit_pairs.sh`: trains the value model, then runs the selection on the digit pairs and on Fashion-MNIST
* `launchers/digit_pairs_diversity.sh`: diversity terms and search algorithms, first with the argument `val`, then with `test`
* `launchers/band_selection.sh`: trains the value model, then runs the selection for 3 to 20 bands
* `launchers/band_selection_exact.sh`: exact optimum for 3, 5, 10 and 20 bands
* `launchers/input_selection_value_model.sh`: downloads the datasets and trains the value model
* `launchers/input_selection.sh`: selection on the five datasets, with the equal-weights control
* `launchers/input_selection_l0learn.sh`: L0Learn baseline
* `launchers/experimental_design.sh`: records the swaps, trains the value model and runs the comparison at nine numbers of evaluations

The ImageNet launchers read two variables. `IMAGENET` is the folder that holds `train_blurred.tar.gz` and `val_blurred.tar.gz`. `SALVES_DATA` is the folder in which the features are written, the current folder by default.

## Requirements

```
pip install -r requirements.txt
```

Python 3.10 or newer. The ImageNet experiments need a GPU. One package is optional: `l0learn` for the L0Learn baseline (Linux or macOS, Python 3.10).

## Data

* ImageNet: the face-blurred ILSVRC-2012 archives. The networks are downloaded by `torch.hub`
* MNIST and Fashion-MNIST: downloaded from OpenML at the first run
* Hyperspectral scenes: Indian Pines, Salinas and Pavia University, placed in `band_selection/hsi_data/` as `Indian_pines_corrected.mat`, `Indian_pines_gt.mat`, `Salinas_corrected.mat`, `Salinas_gt.mat`, `PaviaU.mat` and `PaviaU_gt.mat`
* Input selection: Colon, Leukemia and Madelon are downloaded from OpenML at the first run, Arcene and Prostate by `fs_fetch_datasets.py`
* Experimental design: the starting designs are in `experimental_design/jmp_inits/`

## Batch active learning on ImageNet

Extract the features, then build the corpus of training examples.

```
cd active_learning_imagenet
python extract_features.py --tar $IMAGENET/val_blurred.tar.gz --split val --out-dir imagenet_features --resume
python extract_features.py --tar $IMAGENET/train_blurred.tar.gz --split train --out-dir imagenet_features --resume
python inet_curve_al.py --method corpus_v2 --features imagenet_features
```

SALVES on the reduced pool, one seed:

```
python inet_curve_al.py --method trl_mlp --seed 0 --tag main_vits14_sa1m1.5 \
--features imagenet_features \
--pool-per-class 100 --per-class 1 2 3 4 5 6 7 8 9 10 --C 1 \
--composer fixed_sa --fixed-k 0 --fixed-mult 1.5 \
--sa-iters 0 --sa-per-item 300 --sa-per-pool 3
```

A baseline with the same protocol:

```
python inet_curve_al.py --method typiclust --seed 0 --tag main_vits14 \
--features imagenet_features \
--pool-per-class 100 --per-class 1 2 3 4 5 6 7 8 9 10 --C 1
```

Replace `typiclust` with any method listed under Baselines.

The two commands above use the reduced pool: the method chooses among 100 images per class, and the number of labels goes from 1 to 10 per class. Without `--pool-per-class`, `--per-class` and `--C`, a run uses the full pool: the method chooses among all the images of the pool, about 640 per class, and the number of labels goes from 1 to 400 per class. `--switch-at 50` passes the selection to margin sampling once 50 labels per class are reached.

The runs of the paper are launched from the root of the repository. The first line extracts the features and the second builds the training examples of the value model. Each of these two must finish before the next line is submitted. The three other lines run the methods.

```
sbatch launchers/imagenet_features.sh
sbatch --array=0,1,309,361 launchers/imagenet_tasks.sh
sbatch launchers/imagenet_tasks.sh
sbatch launchers/imagenet_reference_baselines.sh
sbatch launchers/imagenet_other_networks.sh
```

## Batch active learning on pairs of digits

`--rounds` sets the number of batches. With 10 initial labels and batches of 10, `--rounds 7` gives 80 labels.

```
cd active_learning_digits
python al_meta.py --n-pairs 30 --val-pairs 6 --episodes 3 \
--rounds 3 --init-n 10 --batch 10 --cand-n 100 --pool-n 2000 \
--max-epochs 100 --patience 12 \
--out al_results/al_scorer_tight.pkl

python al_trlsa.py --scorer al_results/al_scorer_tight.pkl \
--pairs 9 --seeds 10 --pool-n 2000 --init-n 10 --batch 10 --rounds 7 \
--out-csv al_results/al_trlsa_budget80.csv
```

Add `--dataset fashion --rounds 3` for the transfer test on Fashion-MNIST. `--arms` restricts the run to the methods listed.

## Band selection

```
cd band_selection
mkdir -p hsi_results
python hsi_meta.py
python hsi_deploy.py --scorer hsi_results/hsi_scorer.pkl --k 3 --seeds 10 --tag k3b
```

`--k` is the number of bands. The paper uses 3 to 10, 12, 15 and 20 bands, with 20 pairs of classes and 10 seeds.

The search comparison and the exact optimum read the value model saved by `tools/export_scorers.py`:

```
cd tools && python export_scorers.py && cd ../band_selection
python hsi_search.py
python hsi_exact.py --k 3 --seeds 10 --time-limit 600
```

## Input selection

```
cd input_selection
python fs_fetch_datasets.py
python fs_scorer_v4.py --n-tasks 240 --out fs_results/scorer_v4.pkl

python fs_round3.py --scorer fs_results/scorer_v4.pkl --datasets colon \
--ks 5 10 15 20 30 40 50 75 100 --seeds 30 \
--out-csv fs_results/fs_round3_v5_colon.csv
```

The paper uses 30 seeds for Colon, Leukemia and Madelon and 10 seeds for Arcene and Prostate. `--arms scorer_lr rankavg` runs the equal-weights control and `--arms scorer_lr l0` the L0Learn baseline.

## Experimental design

```
cd experimental_design
mkdir -p omars_results
python omars_movecritic.py --phase corpus
python omars_movecritic.py --phase train
python omars_movecritic.py --phase race --steps 2000 --race-reps 50 \
--out-csv omars_results/movecritic_curve.csv
```

`--steps` is the number of evaluations of the criterion and `--filter-k` the number of swaps proposed at each step, 4 by default. `python omars_movecritic.py --smoke` runs the three phases at a small scale in a few minutes.

## Reference

If you use this code, please cite:

Lejeune Herman, J., Suykens, J., and Goos, P. Budgeted Subset Selection with a Transferable Learned Value Model. arXiv:2611.27751, 2026.

Preprint: <https://arxiv.org/abs/2611.27751>
