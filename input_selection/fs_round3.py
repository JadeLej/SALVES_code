from __future__ import annotations

import argparse
import pickle
import time
import warnings

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

from fs_data import load_data
from fs_signals import descriptors, relief_scores

try:
    from fs_signals import descriptors_v3
except ImportError:
    descriptors_v3 = None
try:
    from fs_scorer_v4 import descriptors_v4
except ImportError:
    descriptors_v4 = None

warnings.filterwarnings("ignore")

from common import append_csv

ASSOC_COLS = {10: [0, 1, 2, 3], 12: [0, 1, 2, 3, 10, 11], 15: [0, 1, 2, 3, 10, 11, 13, 14]}
RED_COLS = [4, 5]


def make_judge(kind, seed):
    if kind == "logistic":
        return LogisticRegression(C=1.0, max_iter=2000, random_state=seed)
    if kind == "linear_svm":
        return LinearSVC(C=0.1, max_iter=5000, random_state=seed)
    if kind == "rbf_svm":
        return SVC(C=1.0, kernel="rbf", gamma="scale", random_state=seed)
    raise ValueError(kind)


def _discretize(X, bins=3):
    qs = np.quantile(X, np.linspace(0, 1, bins + 1)[1:-1], axis=0)
    return (X[None] > qs[:, None]).sum(0).astype(np.int8)


def _mi_vs_vector(Xd, v, bins_x=3, bins_v=3):
    n = len(v)
    mi = np.zeros(Xd.shape[1])
    pv = np.array([(v == b).mean() for b in range(bins_v)])
    px = np.stack([(Xd == b).mean(0) for b in range(bins_x)])
    for bv in range(bins_v):
        mask = (v == bv).astype(np.float64)
        for bx in range(bins_x):
            pj = (mask @ (Xd == bx)) / n
            with np.errstate(divide="ignore", invalid="ignore"):
                term = pj * np.log(pj / (px[bx] * pv[bv]))
            mi += np.where(pj > 0, term, 0.0)
    return mi


def mrmr_rank(Xtr, ytr, k_max=60, bins=3):
    Xd = _discretize(Xtr, bins)
    rel = _mi_vs_vector(Xd, ytr.astype(np.int8), bins_x=bins,
                        bins_v=int(ytr.max()) + 1)
    P = Xtr.shape[1]
    selected = [int(np.argmax(rel))]
    red_sum = np.zeros(P)
    for _ in range(min(k_max, P) - 1):
        red_sum += _mi_vs_vector(Xd, Xd[:, selected[-1]], bins_x=bins,
                                 bins_v=bins)
        score = rel - red_sum / len(selected)
        score[selected] = -np.inf
        selected.append(int(np.argmax(score)))
    rest = np.setdiff1d(np.argsort(-rel), selected, assume_unique=False)
    return np.concatenate([selected, rest])


def rfe_rank(Xtr, ytr, seed):
    Xs = StandardScaler().fit_transform(Xtr)
    remaining = np.arange(Xs.shape[1])
    eliminated = []
    while len(remaining) > 1:
        svm = LinearSVC(C=0.1, max_iter=5000, random_state=seed)
        w = np.abs(svm.fit(Xs[:, remaining], ytr).coef_).ravel()
        drop = np.argsort(w)[:max(1, int(0.1 * len(remaining)))]
        eliminated.extend(remaining[drop].tolist())
        remaining = np.delete(remaining, drop)
    eliminated.extend(remaining.tolist())
    return np.array(eliminated[::-1])


def rankings(Xtr, ytr, scorers, seed, desc_fn=descriptors, k_max=60, only=None, ks=None, pos=None):
    want = lambda a: only is None or a in only
    rng = np.random.default_rng(seed)
    out = {}
    if want("ard"):
        Xs = StandardScaler().fit_transform(Xtr)
        lg = LogisticRegression(C=1.0, max_iter=2000).fit(Xs, ytr)
        out["ard"] = np.argsort(-np.abs(lg.coef_).ravel())
    if want("mi"):
        out["mi"] = np.argsort(-mutual_info_classif(Xtr, ytr, random_state=0))
    rel = relief_scores(Xtr, ytr, rng)
    if want("relieff"):
        out["relieff"] = np.argsort(-rel)
    if want("mrmr"):
        out["mrmr"] = mrmr_rank(Xtr, ytr, k_max=k_max)
    if want("rfe"):
        out["rfe"] = rfe_rank(Xtr, ytr, seed)
    D = desc_fn(Xtr, ytr, rng)
    for kind, model in scorers.items():
        if want(f"scorer_{kind}"):
            out[f"scorer_{kind}"] = np.argsort(-model.predict_proba(D)[:, 1])
    if want("rankavg"):
        out["rankavg"] = np.argsort(-D[:, ASSOC_COLS[D.shape[1]]].mean(1), kind="stable")
    extra = lambda a: only is not None and a in only
    if extra("scorer_lr_nored"):
        D0 = D.copy()
        D0[:, RED_COLS] = 0.5
        out["scorer_lr_nored"] = np.argsort(-scorers["lr"].predict_proba(D0)[:, 1])
    if extra("rankavg_red"):
        out["rankavg_red"] = np.argsort(-(D[:, ASSOC_COLS[D.shape[1]]].mean(1) - D[:, RED_COLS].mean(1)), kind="stable")
    if extra("scorer_lr_pos"):
        out["scorer_lr_pos"] = np.argsort(-(D.astype(float) @ pos["coef"]), kind="stable")
    if extra("scorer_lr_refit"):
        out["scorer_lr_refit"] = np.argsort(-(D.astype(float) @ pos["coef_free"]), kind="stable")
    if extra("l0"):
        from l0_select import l0_subsets
        out["l0"] = l0_subsets(Xtr, ytr, ks)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scorer", default="fs_results/scorer.pkl")
    ap.add_argument("--datasets", nargs="+",
                    default=["colon", "leukemia", "madelon"])
    ap.add_argument("--models", nargs="+",
                    default=["logistic", "linear_svm", "rbf_svm"])
    ap.add_argument("--ks", type=int, nargs="+", default=[10, 20, 50])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--out-csv", default="fs_results/fs_round3.csv")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="evaluate only these arms (default: all, with 'full'); e.g. --arms scorer_lr rankavg")
    ap.add_argument("--pos-scorer", default="fs_results/scorer_v4_pos.npz",
                    help="weights written by fs_scorer_pos.py, read only for the arm scorer_lr_pos")
    args = ap.parse_args()
    pos = None
    if args.arms and ("scorer_lr_pos" in args.arms or "scorer_lr_refit" in args.arms):
        pos = dict(np.load(args.pos_scorer))

    with open(args.scorer, "rb") as f:
        sc = pickle.load(f)
    scorers = {"lr": sc["models"]["logistic"], "mlp": sc["models"]["mlp"]}
    n_feat = len(sc.get("feat_names", [])) or 10
    desc_fn = descriptors
    if n_feat == 12:
        desc_fn = descriptors_v3
    elif n_feat == 15:
        desc_fn = descriptors_v4
    if desc_fn is None:
        raise RuntimeError(f"scorer expects {n_feat} descriptors but the "
                           "matching fs_scorer module is not importable")
    print(f"  scorer: {args.scorer} ({n_feat} descriptors)")

    for ds in args.datasets:
        X, y = load_data(ds)
        y = (y == y.max()).astype(int) if y.dtype.kind != "i" else y
        P = X.shape[1]
        t0 = time.time()
        print(f"\n{'='*70}\nROUND 3  {ds}  n={len(y)} P={P}\n{'='*70}",
              flush=True)
        for s in range(args.seeds):
            tr, te = train_test_split(np.arange(len(y)), test_size=0.3,
                                      stratify=y, random_state=s)
            Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
            rk = rankings(Xtr, ytr, scorers, s, desc_fn=desc_fn,
                          k_max=max(60, max(args.ks)), only=args.arms,
                          ks=args.ks, pos=pos)
            for judge in args.models:
                for k in args.ks:
                    sels = {a: (r[k] if isinstance(r, dict) else r[:k]) for a, r in rk.items()}
                    if args.arms is None or "full" in args.arms:
                        sels["full"] = np.arange(P)
                    for arm, sel in sels.items():
                        scl = StandardScaler().fit(Xtr[:, sel])
                        m = make_judge(judge, s)
                        m.fit(scl.transform(Xtr[:, sel]), ytr)
                        acc = float(m.score(scl.transform(Xte[:, sel]), yte))
                        append_csv(args.out_csv, dict(
                            dataset=ds, judge=judge, k=k, seed=s, arm=arm,
                            test_acc=round(100 * acc, 3)))
            print(f"  seed {s} done  [{time.time()-t0:.0f}s]", flush=True)
    print(f"\n  wrote {args.out_csv}")


if __name__ == "__main__":
    main()
