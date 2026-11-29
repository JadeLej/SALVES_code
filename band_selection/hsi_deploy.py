from __future__ import annotations

import argparse
import os
import pickle
import time
import warnings

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score

from hsi_core import (DEPLOY_SCENE, descriptors_hsi, fit_judge, load_scene,
                      make_pair_env, scene_pairs)
from common import append_csv

warnings.filterwarnings("ignore")

CV_LAMS = (0.0, 0.5, 1.0, 2.0, 4.0)


def cv_acc(env, sel):
    return float(cross_val_score(LogisticRegression(C=1.0, max_iter=300),
                                 env["Xtr"][:, sel], env["ytr"], cv=3)
                 .mean())


def acc_of(env, sel, seed=0, judge="logistic"):
    m = fit_judge(env["Xtr"][:, sel], env["ytr"], seed, kind=judge)
    return float(m.score(env["Xte"][:, sel], env["yte"]))


def band_dist(Xtr):
    Z = (Xtr - Xtr.mean(0)) / np.maximum(Xtr.std(0), 1e-9)
    return 1.0 - np.abs(Z.T @ Z) / len(Z)


def spread(sel, Dm):
    s = 0.0
    for i, b in enumerate(sel):
        others = np.delete(sel, i)
        s += Dm[b, others].min()
    return s / len(sel)


def sa_bands(env, k, rng, scores, lam, iters=800, weights=None):
    P = env["Xtr"].shape[1]
    Dm = band_dist(env["Xtr"])
    sel = np.argsort(-scores)[:k].copy()

    def J(s):
        return float(scores[s].mean()) + lam * spread(s, Dm)

    j = J(sel)
    probe = [abs(J(np.where(np.arange(len(sel)) == rng.integers(k),
                            rng.integers(P), sel)) - j) for _ in range(20)]
    T = max(np.median(probe), 1e-6)
    alpha = (max(T / 100, 1e-9) / T) ** (1.0 / iters)
    if weights is not None:
        w = np.maximum(weights - weights.min(), 0) + 1e-9
        w = w / w.sum()
    best, bestJ = sel.copy(), j
    for _ in range(iters):
        ns = sel.copy()
        ns[rng.integers(k)] = rng.choice(P, p=w) if weights is not None \
            else rng.integers(P)
        if len(np.unique(ns)) < k:
            continue
        nj = J(ns)
        if nj > j or rng.random() < np.exp((nj - j) / T):
            sel, j = ns, nj
            if j > bestJ:
                best, bestJ = sel.copy(), j
        T *= alpha
    return best


def opbs_bands(Xs, k):
    R = Xs - Xs.mean(0)
    sel = [int(np.argmax(np.linalg.norm(R, axis=0)))]
    R = R / np.maximum(np.linalg.norm(R, axis=0), 1e-12)
    for _ in range(k - 1):
        q = R[:, sel[-1]]
        nq = np.linalg.norm(q)
        if nq > 1e-12:
            q = q / nq
            R = R - np.outer(q, q @ R)
        res = np.linalg.norm(R, axis=0)
        res[sel] = -np.inf
        sel.append(int(np.argmax(res)))
    return np.array(sel)


def fdpc_bands(Xs, k):
    C = np.corrcoef(Xs.T)
    C = np.nan_to_num(C, nan=0.0)
    d = 1.0 - np.abs(C)
    np.fill_diagonal(d, 0.0)
    tri = d[np.triu_indices_from(d, 1)]
    dc = max(np.quantile(tri, 0.02), 1e-6)
    rho = np.exp(-(d / dc) ** 2).sum(1) - 1.0
    delta = np.zeros(len(rho))
    for i in range(len(rho)):
        higher = rho > rho[i]
        delta[i] = d[i, higher].min() if higher.any() else d[i].max()
    return np.argsort(-(rho * delta))[:k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scorer", default="hsi_results/hsi_scorer.pkl")
    ap.add_argument("--scene", default=DEPLOY_SCENE)
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--n-small", type=int, default=100)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--lam", type=float, default=0.25)
    ap.add_argument("--judge", default="logistic",
                    choices=["logistic", "cnn1d"])
    ap.add_argument("--tag", default="")
    ap.add_argument("--out-csv", default="hsi_results/hsi_deploy.csv")
    args = ap.parse_args()
    if args.tag:
        s_, e_ = os.path.splitext(args.out_csv)
        args.out_csv = f"{s_}_{args.tag}{e_}"
    if args.smoke:
        args.max_pairs, args.seeds = 3, 1

    with open(args.scorer, "rb") as f:
        sc = pickle.load(f)
    model = sc["models"][sc["best"]]
    print(f"  scorer: {sc['best']} (val AUC {sc['val_auc'][sc['best']]:.3f})"
          f"   lambda={args.lam}")

    X, y = load_scene(args.scene)
    rng0 = np.random.default_rng(7)
    pairs = scene_pairs(y)
    pairs = [pairs[i] for i in
             rng0.choice(len(pairs), size=min(args.max_pairs, len(pairs)),
                         replace=False)]
    print(f"\n{'='*70}\nHSI DEPLOY  scene={args.scene}  {len(pairs)} pairs "
          f"x {args.seeds} seeds  k={args.k}\n{'='*70}", flush=True)

    finals = {}
    t0 = time.time()
    for (a, b) in pairs:
        for s in range(args.seeds):
            rng = np.random.default_rng(999 * s + 10 * a + b)
            env = make_pair_env(X, y, a, b, args.n_small, rng)
            P = X.shape[1]
            mi_s = mutual_info_classif(env["Xtr"], env["ytr"],
                                       random_state=0)
            D = descriptors_hsi(env["Xtr"], env["ytr"], rng)
            pred = model.predict_proba(D)[:, 1]
            arms = {
                "random": rng.choice(P, args.k, replace=False),
                "mi_small": np.argsort(-mi_s)[:args.k],
                "evenly_spaced": np.linspace(0, P - 1, args.k).astype(int),
                "opbs": opbs_bands(env["Xtr"], args.k),
                "fdpc": fdpc_bands(env["Xtr"], args.k),
                "scorer_topk": np.argsort(-pred)[:args.k],
                "sa_hand": sa_bands(env, args.k, rng, mi_s, args.lam),
                "trlsa": sa_bands(env, args.k, rng, pred, args.lam,
                                  weights=pred),
            }
            cands = {lm: sa_bands(env, args.k, rng, pred, lm, weights=pred)
                     for lm in CV_LAMS}
            best_lm = max(cands, key=lambda lm: cv_acc(env, cands[lm]))
            arms["trlsa_cvlam"] = cands[best_lm]
            for arm, sel in arms.items():
                acc = acc_of(env, sel, s, judge=args.judge)
                finals.setdefault(arm, []).append(acc)
                append_csv(args.out_csv, dict(
                    scene=args.scene, pair=f"{a}v{b}", seed=s, arm=arm,
                    k=args.k, lam=args.lam, judge=args.judge,
                    test_acc=round(100 * acc, 3)))
        print(f"  {a}v{b} done  [{time.time()-t0:.0f}s]", flush=True)

    print(f"\n  {'arm':<15}{'final test acc':>15}")
    print("  " + "-" * 32)
    for arm, v in sorted(finals.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {arm:<15}{100*np.mean(v):>15.2f}")
    contrasts = [("trlsa", "sa_hand"), ("trlsa", "scorer_topk"),
                 ("scorer_topk", "mi_small"),
                 ("trlsa_cvlam", "evenly_spaced"),
                 ("trlsa_cvlam", "scorer_topk")]
    for x, z in contrasts:
        d = np.array(finals[x]) - np.array(finals[z])
        t = d.mean() / max(d.std(ddof=1) / np.sqrt(len(d)), 1e-12)
        print(f"  {x} - {z}: {100*d.mean():+.3f} pts  t={t:.2f} "
              f"(n={len(d)})")


if __name__ == "__main__":
    main()
