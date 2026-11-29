from __future__ import annotations

import argparse
import glob
import pickle
import time

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from al_core import (TEST_PAIRS, TRAIN_PAIRS, choose_sa, choose_typiclust, choose_uncertainty,
                     fit_model, load_mnist, make_pair_env, state_features)
from al_trlsa import predicted_gain
from common import append_csv

VAL_PAIRS = TRAIN_PAIRS[30:36]


class NpzMLP:

    def __init__(self, path):
        self.z = dict(np.load(path))

    def predict(self, X):
        h = np.asarray(X, np.float64)
        n = int(self.z["n_layers"])
        for k in range(n):
            h = h @ self.z[f"W{k}"] + self.z[f"b{k}"]
            h = np.maximum(h, 0) if k < n - 1 else h
        return h.ravel()
LAMS = {"spread": (0.1, 0.25, 0.5, 1.0, 2.0), "renyi": (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)}


def prepare(env):
    D = cdist(env["emb"], env["emb"])
    iu = np.triu_indices(len(D), 1)
    sigma = float(np.median(D[iu]))
    env["D"], env["K"] = D, np.exp(-D ** 2 / (2 * sigma ** 2))


def spread(env, lab, batch):
    R = np.concatenate([lab, batch])
    sub = env["D"][np.ix_(batch, R)].copy()
    sub[np.arange(len(batch)), len(lab) + np.arange(len(batch))] = np.inf
    return float(sub.min(1).mean())


def renyi(env, lab, batch):
    R = np.concatenate([lab, batch])
    return float(-np.log(env["K"][np.ix_(R, R)].mean()))


DIV = {"spread": spread, "renyi": renyi}


def objective(env, lab, batch, v, div, lam):
    return float(v[batch].mean()) + lam * DIV[div](env, lab, batch)


def sa_search(env, lab, B, rng, v, div, lam, iters=800):
    if div == "spread":
        return choose_sa(env, None, lab, B, rng, base_scores=v, lam=lam, in_weights=v)
    cand = np.setdiff1d(np.arange(len(env["ypool"])), lab)
    batch = cand[np.argsort(-v[cand])[:B]].copy()
    J = objective(env, lab, batch, v, div, lam)
    probe = []
    for _ in range(30):
        nb = batch.copy()
        nb[rng.integers(B)] = rng.choice(np.setdiff1d(cand, nb))
        probe.append(abs(objective(env, lab, nb, v, div, lam) - J))
    T = max(np.median(probe), 1e-6)
    alpha = (0.01) ** (1.0 / max(iters, 1))
    w = v[cand].astype(np.float64)
    w = np.maximum(w - w.min(), 0) + 1e-9
    w /= w.sum()
    best, bestJ = batch.copy(), J
    for _ in range(iters):
        out, new = rng.integers(B), rng.choice(cand, p=w)
        if new in batch:
            continue
        nb = batch.copy()
        nb[out] = new
        nJ = objective(env, lab, nb, v, div, lam)
        if nJ > J or rng.random() < np.exp((nJ - J) / T):
            batch, J = nb, nJ
            if J > bestJ:
                best, bestJ = batch.copy(), J
        T *= alpha
    return best


def greedy_search(env, lab, B, v, div, lam):
    D, K = env["D"], env["K"]
    avail = np.ones(len(v), bool)
    avail[lab] = False
    S, sumv = [], 0.0
    if div == "spread":
        m = np.zeros(0)
        dR = D[:, lab].min(1)
    else:
        kR = K[:, lab].sum(1)
        ksum = K[np.ix_(lab, lab)].sum()
    for k in range(B):
        c = np.where(avail)[0]
        if div == "spread":
            tot = (np.minimum(m[:, None], D[np.ix_(S, c)]).sum(0) if S else 0.0) + dR[c]
            J = (sumv + v[c]) / (k + 1) + lam * tot / (k + 1)
        else:
            n = len(lab) + k + 1
            J = (sumv + v[c]) / (k + 1) - lam * np.log((ksum + 2 * kR[c] + 1.0) / n ** 2)
        j = int(c[np.argmax(J)])
        if div == "spread":
            m = np.append(np.minimum(m, D[S, j]) if S else m, dR[j])
            dR = np.minimum(dR, D[:, j])
        else:
            ksum += 2 * kR[j] + 1.0
            kR = kR + K[:, j]
        S.append(j)
        sumv += v[j]
        avail[j] = False
    return np.array(S)


def run_game(env, scorer, arm, B, rounds, init_n, seed):
    name, search, div, lam = arm
    rng = np.random.default_rng(seed)
    lab = []
    for c in (0, 1):
        rows = np.where(env["ypool"] == c)[0]
        lab += list(rng.choice(rows, size=init_n // 2, replace=False))
    lab = np.array(lab)
    out = []
    for r in range(rounds + 1):
        model = fit_model(env["Xpool"][lab], env["ypool"][lab], seed)
        acc = float(model.score(env["Xtest"], env["ytest"]))
        if r == rounds:
            out.append((r, len(lab), acc, np.nan))
            break
        f = state_features(env, model, lab)
        f["round_frac"] = r / rounds
        v = predicted_gain(env, f, lab, scorer)
        if search == "sa":
            batch = sa_search(env, lab, B, rng, v, div, lam)
        elif search == "greedy":
            batch = greedy_search(env, lab, B, v, div, lam)
        elif search == "top":
            s = v.copy()
            s[lab] = -np.inf
            batch = np.argsort(-s)[:B]
        elif search == "uncertainty":
            batch = choose_uncertainty(env, f, lab, B, rng)
        else:
            batch = choose_typiclust(env, f, lab, B, rng)
        obj = objective(env, lab, batch, v, div, lam) if div else np.nan
        out.append((r, len(lab), acc, obj))
        lab = np.concatenate([lab, batch])
    return out


def chosen_lams(csv_glob):
    files = glob.glob(csv_glob)
    if not files:
        raise SystemExit(f"no validation results in {csv_glob}: run --stage val first")
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d[(d["round"] >= 1) & (d.search == "sa")]
    m = d.groupby(["div", "lam"]).test_acc.mean()
    print("  validation, SA, mean accuracy over rounds 1-end:\n" + m.round(3).to_string())
    return {div: float(m.loc[div].idxmax()) for div in LAMS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["val", "test"], default="val")
    ap.add_argument("--pair-index", type=int, default=-1, help="-1 = all pairs of the stage")
    ap.add_argument("--seeds", type=int, default=0, help="0 = 5 for val, 10 for test")
    ap.add_argument("--scorer", default="al_results/al_scorer_tight_mlp.npz",
                    help=".npz from export_scorers.py, or the original .pkl")
    ap.add_argument("--pool-n", type=int, default=2000)
    ap.add_argument("--init-n", type=int, default=10)
    ap.add_argument("--batch", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.rounds, args.seeds, args.pool_n = 2, 1, 400

    if args.scorer.endswith(".npz"):
        scorer = NpzMLP(args.scorer)
        print(f"  scorer {args.scorer}", flush=True)
    else:
        with open(args.scorer, "rb") as fh:
            sc = pickle.load(fh)
        kind = max(sc["models"], key=lambda k: sc["val_rho"][k])
        scorer = sc["models"][kind]
        print(f"  scorer {kind} (val rho {sc['val_rho'][kind]:.3f})", flush=True)

    pairs = VAL_PAIRS if args.stage == "val" else TEST_PAIRS
    if args.pair_index >= 0:
        pairs = [pairs[args.pair_index]]
    if args.smoke:
        pairs = pairs[:1]
    seeds = args.seeds or (5 if args.stage == "val" else 10)
    if args.stage == "val":
        lams = {div: (LAMS[div][:2] if args.smoke else LAMS[div]) for div in LAMS}
        arms = [(f"sa_{div}_l{lam:g}", "sa", div, lam) for div in LAMS for lam in lams[div]]
    else:
        lam = ({"spread": 0.25, "renyi": 1.0} if args.smoke else
               chosen_lams("al_results/al_divsearch_val_*.csv"))
        print(f"  lam chosen on validation pairs: {lam}", flush=True)
        arms = [("sa_spread_l0.25", "sa", "spread", 0.25), ("greedy_spread_l0.25", "greedy", "spread", 0.25)]
        for div in LAMS:
            if not (div == "spread" and lam[div] == 0.25):
                arms += [(f"sa_{div}_val", "sa", div, lam[div]), (f"greedy_{div}_val", "greedy", div, lam[div])]
        arms += [("top_B", "top", "", 0.0), ("uncertainty", "uncertainty", "", 0.0), ("typiclust", "typiclust", "", 0.0)]

    Xtr, ytr, Xte, yte = load_mnist()
    tag = f"{args.stage}_{args.pair_index if args.pair_index >= 0 else 'all'}" + ("_smoke" if args.smoke else "")
    out_csv = f"al_results/al_divsearch_{tag}.csv"
    t0 = time.time()
    for (a, b) in pairs:
        for s in range(seeds):
            env = make_pair_env(Xtr, ytr, Xte, yte, a, b, args.pool_n, 1500, seed=1000 + s)
            prepare(env)
            for arm in arms:
                for r, n, acc, obj in run_game(env, scorer, arm, args.batch, args.rounds, args.init_n, seed=s):
                    append_csv(out_csv, dict(stage=args.stage, pair=f"{a}v{b}", arm=arm[0], search=arm[1],
                                             div=arm[2], lam=arm[3], seed=s, round=r, n_labelled=n,
                                             test_acc=round(100 * acc, 3), obj=round(obj, 5)))
            print(f"  {a}v{b} seed {s} done  [{time.time() - t0:.0f}s]", flush=True)
    d = pd.read_csv(out_csv)
    print(d[d["round"] >= 1].groupby("arm").test_acc.mean().sort_values(ascending=False).round(2).to_string())


if __name__ == "__main__":
    main()
