from __future__ import annotations

import argparse
import os
import pickle
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from fs_signals import (FEAT_NAMES_V3, REGIMES, _q, descriptors_v3, make_task, per_task_auc,
                        relief_scores)
from common import append_csv

warnings.filterwarnings("ignore")

FEAT_NAMES_V4 = FEAT_NAMES_V3 + ["nl_gap", "q_pairmax", "q_enet"]


def nl_gap(Xs, y, rng, max_rows=300):
    idx = rng.choice(len(y), size=min(len(y), max_rows), replace=False)
    Xr, yr = Xs[idx], y[idx]
    if yr.min() == yr.max():
        return 0.0
    a_rbf = cross_val_score(SVC(C=1.0, kernel="rbf", gamma="scale"),
                            Xr, yr, cv=3).mean()
    a_lin = cross_val_score(LogisticRegression(C=1.0, max_iter=500),
                            Xr, yr, cv=3).mean()
    return float(a_rbf - a_lin)


def pairmax_scores(Xs, y, rel, rng, n_top=40, n_rand=20):
    P = Xs.shape[1]
    partners = list(np.argsort(-np.abs(rel))[:min(n_top, P)])
    partners += list(rng.choice(P, size=min(n_rand, P), replace=False))
    partners = np.unique(partners)
    B = np.sign(Xs)
    yc = (y - y.mean()) / max(y.std(), 1e-9)
    best = np.zeros(P)
    for j in partners:
        c = np.abs((B * B[:, [j]] * yc[:, None]).mean(0))
        c[j] = 0.0
        best = np.maximum(best, c)
    return best


def enet_scores(Xs, y):
    m = LogisticRegression(penalty="elasticnet", solver="saga",
                           l1_ratio=0.5, C=1.0, max_iter=300,
                           random_state=0)
    m.fit(Xs, y)
    return np.abs(m.coef_).ravel()


def descriptors_v4(X, y, rng):
    D12 = descriptors_v3(X, y, rng)
    Xs = StandardScaler().fit_transform(X)
    rel = relief_scores(X, y, rng)
    P = X.shape[1]
    return np.column_stack([
        D12,
        np.full(P, nl_gap(Xs, y, rng)),
        _q(pairmax_scores(Xs, y, rel, rng)),
        _q(enet_scores(Xs, y))]).astype(np.float32)


def build_corpus(n_tasks, seed):
    rng = np.random.default_rng(seed)
    Ds, labs, tasks, regs = [], [], [], []
    per, tid, t0 = n_tasks // len(REGIMES), 0, time.time()
    for reg in REGIMES:
        for _ in range(per):
            X, y, lab = make_task(reg, rng)
            Ds.append(descriptors_v4(X, y, rng))
            labs.append(lab)
            tasks.append(np.full(len(lab), tid))
            regs.append(np.array([reg] * len(lab)))
            tid += 1
            if tid % 20 == 0:
                print(f"  {tid}/{n_tasks} tasks  [{time.time()-t0:.0f}s]",
                      flush=True)
    return (np.vstack(Ds), np.concatenate(labs), np.concatenate(tasks),
            np.concatenate(regs))


LADDER = [
    ("ridge_like_C0.01", dict(kind="logistic", C=0.01, penalty="l2")),
    ("logistic_C1", dict(kind="logistic", C=1.0, penalty="l2")),
    ("logistic_C100", dict(kind="logistic", C=100.0, penalty="l2")),
    ("lasso_C1", dict(kind="logistic", C=1.0, penalty="l1")),
    ("enet_C1", dict(kind="logistic", C=1.0, penalty="elasticnet")),
    ("mlp_a1e-5", dict(kind="mlp", alpha=1e-5)),
    ("mlp_a1e-3", dict(kind="mlp", alpha=1e-3)),
    ("mlp_a1e-1", dict(kind="mlp", alpha=1e-1)),
]


def fit_cell(cfg, D, lab, task, tr, va, seed, max_epochs, patience):
    w = np.where(lab[tr] == 1,
                 (lab[tr] == 0).sum() / max((lab[tr] == 1).sum(), 1), 1.0)
    if cfg["kind"] == "logistic":
        kw = dict(C=cfg["C"], max_iter=2000, random_state=seed)
        if cfg["penalty"] != "l2":
            kw.update(solver="saga", penalty=cfg["penalty"], max_iter=500)
            if cfg["penalty"] == "elasticnet":
                kw.update(l1_ratio=0.5)
        m = LogisticRegression(**kw)
        m.fit(D[tr], lab[tr], sample_weight=w)
    else:
        m = MLPClassifier(hidden_layer_sizes=(64, 64), alpha=cfg["alpha"],
                          learning_rate_init=1e-3, max_iter=1,
                          warm_start=True, random_state=seed)
        rep = np.maximum(w, 1).astype(int)
        Dtr, ltr = np.repeat(D[tr], rep, axis=0), np.repeat(lab[tr], rep)
        best, best_state, wait = -np.inf, None, 0
        for _ in range(max_epochs):
            m.fit(Dtr, ltr)
            auc, _ = per_task_auc(m, D[va], lab[va], task[va])
            if auc > best + 1e-4:
                best, wait, best_state = auc, 0, pickle.dumps(m)
            else:
                wait += 1
                if wait >= patience:
                    break
        m = pickle.loads(best_state)
    a_tr, _ = per_task_auc(m, D[tr], lab[tr], task[tr])
    a_va, _ = per_task_auc(m, D[va], lab[va], task[va])
    return m, a_tr, a_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-tasks", type=int, default=240)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="fs_results/scorer_v4.pkl")
    ap.add_argument("--out-csv", default="fs_results/scorer_v4_ladder.csv")
    args = ap.parse_args()

    print(f"\n{'='*70}\nSCORER V4  ({args.n_tasks} tasks, 15 descriptors, "
          f"{args.folds}-fold task CV)\n{'='*70}", flush=True)
    D, lab, task, reg = build_corpus(args.n_tasks, args.seed)
    print(f"  corpus: {len(lab)} rows, {task.max()+1} tasks")

    rng = np.random.default_rng(args.seed)
    folds = [[] for _ in range(args.folds)]
    for r in REGIMES:
        ts = rng.permutation(np.unique(task[reg == r]))
        for i, t in enumerate(ts):
            folds[i % args.folds].append(t)

    from sklearn.metrics import roc_auc_score
    def col_auc(c, m):
        aucs = []
        for t in np.unique(task[m]):
            mm = m & (task == t)
            if lab[mm].min() == lab[mm].max():
                continue
            aucs.append(roc_auc_score(lab[mm], D[mm][:, c]))
        return float(np.mean(aucs))

    base = {}
    for name, c in [("corr", 0), ("relief", 2), ("ard_true", 10),
                    ("lsvm", 11), ("pairmax", 13), ("enet", 14)]:
        base[name] = np.mean([col_auc(c, np.isin(task, f)) for f in folds])
    print("\n  single-descriptor baselines (val AUC): "
          + "  ".join(f"{k} {v:.3f}" for k, v in base.items()))

    print(f"\n  {'cell':<18}{'train AUC':>10}{'val AUC':>9}{'gap':>7}")
    print("  " + "-" * 46)
    cell_val = {}
    for name, cfg in LADDER:
        r_tr, r_va = [], []
        for f in folds:
            va = np.isin(task, f)
            tr = ~va
            _, a_tr, a_va = fit_cell(cfg, D, lab, task, tr, va, args.seed,
                                     args.max_epochs, args.patience)
            r_tr.append(a_tr)
            r_va.append(a_va)
            append_csv(args.out_csv, dict(cell=name,
                                          train_auc=round(a_tr, 4),
                                          val_auc=round(a_va, 4),
                                          gap=round(a_tr - a_va, 4)))
        cell_val[name] = np.mean(r_va)
        print(f"  {name:<18}{np.mean(r_tr):>10.3f}{np.mean(r_va):>9.3f}"
              f"{np.mean(r_tr)-np.mean(r_va):>7.3f}", flush=True)

    best_name = max(cell_val, key=cell_val.get)
    best_cfg = dict(LADDER)[best_name]
    print(f"\n  best cell: {best_name}  (val AUC {cell_val[best_name]:.3f} "
          f"vs best single descriptor {max(base.values()):.3f})")

    va = np.isin(task, folds[0])
    tr = ~va
    m, _, _ = fit_cell(best_cfg, D, lab, task, tr, va, args.seed,
                       args.max_epochs, args.patience)
    print(f"\n  {'regime':<14}{'v4 val AUC':>11}")
    for r in REGIMES:
        mm = va & (reg == r)
        auc, _ = per_task_auc(m, D[mm], lab[mm], task[mm])
        print(f"  {r:<14}{auc:>11.3f}")

    lg = LogisticRegression(C=1.0, max_iter=2000, random_state=args.seed)
    w = np.where(lab == 1, (lab == 0).sum() / max((lab == 1).sum(), 1), 1.0)
    lg.fit(D, lab, sample_weight=w)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "wb") as f:
        pickle.dump(dict(models={"logistic": lg, "mlp": m},
                         best_cell=best_name, feat_names=FEAT_NAMES_V4,
                         cell_val=cell_val, baselines=base), f)
    print(f"\n  saved {args.out}")


if __name__ == "__main__":
    main()
