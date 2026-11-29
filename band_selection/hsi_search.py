from __future__ import annotations

import argparse
import pickle
import time
import warnings

import numpy as np
import pandas as pd

from hsi_core import DEPLOY_SCENE, descriptors_hsi, load_scene, make_pair_env, scene_pairs
from hsi_deploy import CV_LAMS, acc_of, band_dist, cv_acc, sa_bands, spread
from common import append_csv

warnings.filterwarnings("ignore")


class NpzMLP:

    def __init__(self, path):
        self.z = dict(np.load(path))

    def predict_proba(self, X):
        h = np.asarray(X, np.float64)
        n = int(self.z["n_layers"])
        for k in range(n):
            h = h @ self.z[f"W{k}"] + self.z[f"b{k}"]
            h = np.maximum(h, 0) if k < n - 1 else h
        p = 1 / (1 + np.exp(-h.ravel()))
        return np.column_stack([1 - p, p])


def J_of(sel, scores, lam, Dm):
    return float(scores[sel].mean()) + lam * spread(sel, Dm)


def greedy_bands(env, k, scores, lam):
    Dm = band_dist(env["Xtr"])
    S = [int(np.argmax(scores))]
    m = np.array([np.inf])
    avail = np.ones(len(scores), bool)
    avail[S[0]] = False
    sumv = float(scores[S[0]])
    for n in range(1, k):
        c = np.where(avail)[0]
        tot = np.minimum(m[:, None], Dm[np.ix_(S, c)]).sum(0) + Dm[np.ix_(c, S)].min(1)
        J = (sumv + scores[c]) / (n + 1) + lam * tot / (n + 1)
        j = int(c[np.argmax(J)])
        m = np.append(np.minimum(m, Dm[S, j]), Dm[j, S].min())
        S.append(j)
        sumv += float(scores[j])
        avail[j] = False
    return np.array(S)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scorer", default="hsi_results/hsi_scorer_mlp.npz",
                    help=".npz from export_scorers.py, or the original .pkl")
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-small", type=int, default=100)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out-csv", default="hsi_results/hsi_search.csv")
    args = ap.parse_args()
    if args.smoke:
        args.max_pairs, args.seeds, args.out_csv = 2, 1, "hsi_results/hsi_search_smoke.csv"

    if args.scorer.endswith(".npz"):
        model = NpzMLP(args.scorer)
    else:
        with open(args.scorer, "rb") as f:
            sc = pickle.load(f)
        model = sc["models"][sc["best"]]
    X, y = load_scene(DEPLOY_SCENE)
    rng0 = np.random.default_rng(7)
    pairs = scene_pairs(y)
    pairs = [pairs[i] for i in rng0.choice(len(pairs), size=min(args.max_pairs, len(pairs)), replace=False)]
    print(f"  scorer {args.scorer}, {len(pairs)} pairs x {args.seeds} seeds, k={args.k}", flush=True)
    t0 = time.time()
    for (a, b) in pairs:
        for s in range(args.seeds):
            rng = np.random.default_rng(999 * s + 10 * a + b)
            env = make_pair_env(X, y, a, b, args.n_small, rng)
            pred = model.predict_proba(descriptors_hsi(env["Xtr"], env["ytr"], rng))[:, 1]
            Dm = band_dist(env["Xtr"])
            arms = {"top_k": (np.argsort(-pred)[:args.k], 0.0),
                    "sa_l0.25": (sa_bands(env, args.k, rng, pred, 0.25, weights=pred), 0.25),
                    "greedy_l0.25": (greedy_bands(env, args.k, pred, 0.25), 0.25)}
            for name, fn in (("sa", lambda lm: sa_bands(env, args.k, rng, pred, lm, weights=pred)),
                             ("greedy", lambda lm: greedy_bands(env, args.k, pred, lm))):
                cands = {lm: fn(lm) for lm in CV_LAMS}
                lm = max(cands, key=lambda l_: cv_acc(env, cands[l_]))
                arms[f"{name}_cvlam"] = (cands[lm], lm)
            for arm, (sel, lam) in arms.items():
                append_csv(args.out_csv, dict(scene=DEPLOY_SCENE, pair=f"{a}v{b}", seed=s, arm=arm,
                                              search=arm.split("_")[0], k=args.k, lam=lam,
                                              obj=round(J_of(sel, pred, lam, Dm), 5),
                                              test_acc=round(100 * acc_of(env, sel, s), 3)))
        print(f"  {a}v{b} done  [{time.time() - t0:.0f}s]", flush=True)
    d = pd.read_csv(args.out_csv)
    print(d.groupby("arm")[["test_acc", "obj"]].mean().round(4).to_string())


if __name__ == "__main__":
    main()
