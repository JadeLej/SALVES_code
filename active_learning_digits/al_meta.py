from __future__ import annotations

import argparse
import pickle
import time
import warnings

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR

from al_core import (FEAT_NAMES, TRAIN_PAIRS, descriptors, fit_model,
                     load_mnist, make_pair_env, state_features)
from common import append_csv

warnings.filterwarnings("ignore")


def collect_pair(env, rounds, batch, init_n, cand_n, seed):
    rng = np.random.default_rng(seed)
    labelled = []
    for c in (0, 1):
        rows = np.where(env["ypool"] == c)[0]
        labelled += list(rng.choice(rows, size=init_n // 2, replace=False))
    labelled = np.array(labelled)
    Ds, gains, sids = [], [], []
    for r in range(rounds):
        model = fit_model(env["Xpool"][labelled], env["ypool"][labelled])
        base = model.score(env["Xval"], env["yval"])
        feats = state_features(env, model, labelled)
        D = descriptors(feats, len(labelled), len(env["ypool"]), r / rounds)
        cand = rng.choice(np.setdiff1d(np.arange(len(env["ypool"])),
                                       labelled), size=cand_n, replace=False)
        for i in cand:
            idx = np.concatenate([labelled, [i]])
            m = fit_model(env["Xpool"][idx], env["ypool"][idx])
            Ds.append(D[i])
            gains.append(m.score(env["Xval"], env["yval"]) - base)
            sids.append(1000 * seed + r)
        nxt = rng.choice(np.setdiff1d(np.arange(len(env["ypool"])),
                                      labelled), size=batch, replace=False)
        labelled = np.concatenate([labelled, nxt])
    return np.array(Ds, np.float32), np.array(gains, np.float32), \
        np.array(sids)


def per_state_rho(pred, gains, states):
    rhos = []
    for s in np.unique(states):
        m = states == s
        if gains[m].std() < 1e-12:
            continue
        rhos.append(spearmanr(pred[m], gains[m]).statistic)
    return float(np.nanmean(rhos))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--n-pairs", type=int, default=24)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--cand-n", type=int, default=60)
    ap.add_argument("--pool-n", type=int, default=1500)
    ap.add_argument("--init-n", type=int, default=20)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--val-pairs", type=int, default=6)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--out", default="al_results/al_scorer.pkl")
    ap.add_argument("--log-csv", default="al_results/al_meta_log.csv")
    ap.add_argument("--exp-csv", default="",
                    help="if set, append (n train pairs, val rhos) row")
    args = ap.parse_args()
    if args.smoke:
        args.n_pairs, args.episodes, args.rounds, args.cand_n = 4, 1, 2, 25
        args.val_pairs, args.max_epochs = 1, 8

    Xtr, ytr, Xte, yte = load_mnist()
    pairs = TRAIN_PAIRS[:args.n_pairs]
    va_pairs = pairs[:args.val_pairs]
    tr_pairs = pairs[args.val_pairs:]
    print(f"\n{'='*70}\nAL META  {len(tr_pairs)} train pairs, "
          f"{len(va_pairs)} val pairs\n{'='*70}", flush=True)

    D_all, g_all, s_all, p_all = [], [], [], []
    t0 = time.time()
    for pi, (a, b) in enumerate(pairs):
        for ep in range(args.episodes):
            env = make_pair_env(Xtr, ytr, Xte, yte, a, b, args.pool_n,
                                1500, seed=500 + ep)
            D, g, sid = collect_pair(env, args.rounds, args.batch,
                                     args.init_n, args.cand_n,
                                     seed=10 * pi + ep)
            D_all.append(D)
            g_all.append(g)
            s_all.append(sid + 100000 * pi)
            p_all.append(np.full(len(g), pi))
        print(f"  pair {a}v{b} done  [{time.time()-t0:.0f}s]", flush=True)
    D = np.vstack(D_all)
    g = np.concatenate(g_all)
    st = np.concatenate(s_all)
    pid = np.concatenate(p_all)
    va = np.isin(pid, np.arange(args.val_pairs))
    tr = ~va
    print(f"  corpus: {len(g)} (descriptor, gain) rows "
          f"({tr.sum()} train / {va.sum()} val)")

    rho_ent = per_state_rho(D[va][:, 0], g[va], st[va])

    mu, sd = g[tr].mean(), max(g[tr].std(), 1e-12)
    gs = (g - mu) / sd

    ridge = Ridge(alpha=1.0).fit(D[tr], gs[tr])
    rho_lr = per_state_rho(ridge.predict(D[va]), g[va], st[va])

    mlp = MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3,
                       learning_rate_init=1e-3, max_iter=1,
                       warm_start=True, random_state=0)
    best_rho, best_state, wait = -np.inf, None, 0
    for epch in range(1, args.max_epochs + 1):
        mlp.fit(D[tr], gs[tr])
        rho = per_state_rho(mlp.predict(D[va]), g[va], st[va])
        append_csv(args.log_csv, dict(epoch=epch, val_rho=round(rho, 4)))
        if rho > best_rho + 1e-4:
            best_rho, wait = rho, 0
            best_state = pickle.dumps(mlp)
        else:
            wait += 1
            if wait >= args.patience:
                break
    mlp_best = pickle.loads(best_state)

    idx_tr = np.where(tr)[0]
    sub = idx_tr if len(idx_tr) <= 8000 else \
        np.random.default_rng(0).choice(idx_tr, 8000, replace=False)
    svr = SVR(kernel="rbf", C=1.0, gamma="scale", epsilon=0.05)
    svr.fit(D[sub], gs[sub])
    rho_svr = per_state_rho(svr.predict(D[va]), g[va], st[va])

    print(f"\n  {'ranking of candidate gains':<30}{'val Spearman':>13}")
    print("  " + "-" * 45)
    print(f"  {'entropy (the heuristic)':<30}{rho_ent:>13.3f}")
    print(f"  {'scorer ridge':<30}{rho_lr:>13.3f}")
    print(f"  {'scorer MLP':<30}{best_rho:>13.3f}")
    print(f"  {'scorer RBF-SVR':<30}{rho_svr:>13.3f}")
    ok = max(rho_lr, best_rho, rho_svr) > rho_ent
    print(f"\n  TRAIN VERDICT: scorer "
          f"{'BEATS' if ok else 'does NOT beat'} the entropy heuristic at "
          f"predicting label value on unseen pairs")

    with open(args.out, "wb") as f:
        pickle.dump(dict(models={"ridge": ridge, "mlp": mlp_best,
                                 "svr": svr},
                         feat_names=FEAT_NAMES,
                         val_rho={"entropy": rho_ent, "ridge": rho_lr,
                                  "mlp": best_rho, "svr": rho_svr}), f)
    print(f"  saved {args.out}")
    if args.exp_csv:
        append_csv(args.exp_csv, dict(
            n_train_pairs=len(tr_pairs), rho_entropy=round(rho_ent, 4),
            rho_ridge=round(rho_lr, 4), rho_mlp=round(best_rho, 4),
            rho_svr=round(rho_svr, 4)))


if __name__ == "__main__":
    main()
