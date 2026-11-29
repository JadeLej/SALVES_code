from __future__ import annotations

import argparse
import math
import pickle
import time

import numpy as np

from omars_core import (HELDOUT, J_of, descend, find_inits, iname, load_initial_design,
                        perturbed_start)
from common import append_csv

T0, T_MIN, ALPHA = 5.0, 1e-3, 0.99


def propose(M, rng):
    N, K = M.shape
    for _ in range(50):
        j = rng.integers(K)
        r1, r2 = rng.integers(N), rng.integers(N)
        if M[r1, j] != M[r2, j]:
            return j, r1, r2
    return 0, 0, 1


def swap_features(M, j, r1, r2, T, k, steps, E, best_E, acc_rate):
    N, K = M.shape
    col = M[:, j].astype(float)
    return np.array([
        T, k / steps, j / K,
        M[r1, j], M[r2, j],
        col.mean(), np.abs(col).mean(),
        r1 / N, r2 / N,
        E, E - best_E, acc_rate,
    ], dtype=np.float32)


def run_sa_collect(M0, steps, rng, collect=None, critic=None,
                   filter_k=4):
    M = M0.copy()
    E = J_of(M)
    best, best_E = M.copy(), E
    acc_hist = []
    for k in range(steps):
        T = max(T0 * ALPHA ** k, T_MIN)
        acc_rate = float(np.mean(acc_hist[-50:])) if acc_hist else 0.5
        if critic is None:
            j, r1, r2 = propose(M, rng)
        else:
            cands = [propose(M, rng) for _ in range(filter_k)]
            feats = np.stack([swap_features(M, *c, T, k, steps, E,
                                            best_E, acc_rate)
                              for c in cands])
            j, r1, r2 = cands[int(np.argmax(critic(feats)))]
        f = None
        if collect is not None:
            f = swap_features(M, j, r1, r2, T, k, steps, E, best_E,
                              acc_rate)
        M2 = M.copy()
        M2[r1, j], M2[r2, j] = M2[r2, j], M2[r1, j]
        E2 = J_of(M2)
        if collect is not None:
            collect.append((f, 1 if E2 < E else 0))
        accept = E2 <= E or rng.random() < math.exp((E - E2) / T)
        acc_hist.append(1 if accept else 0)
        if accept:
            M, E = M2, E2
            if E < best_E:
                best, best_E = M.copy(), E
    return best, best_E


def finish(M):
    _, Jd = descend(M)
    return float(min(Jd, J_of(M)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="all",
                    choices=["corpus", "train", "race", "all"])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--corpus-chains", type=int, default=6)
    ap.add_argument("--race-reps", type=int, default=10)
    ap.add_argument("--filter-k", type=int, default=4)
    ap.add_argument("--anti", action="store_true",
                    help="control: evaluate the critic's LEAST favourite")
    ap.add_argument("--out-csv", default="omars_results/movecritic_race.csv")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.steps, args.corpus_chains, args.race_reps = 150, 2, 1

    inits = find_inits()
    train_inits = [p for p in inits if iname(p) not in HELDOUT]
    test_inits = [p for p in inits if iname(p) in HELDOUT]
    print(f"{len(train_inits)} training instances, "
          f"{len(test_inits)} held-out")

    if args.phase in ("corpus", "all"):
        t0 = time.time()
        rows_X, rows_y, rows_inst = [], [], []
        for pi, path in enumerate(train_inits):
            M0 = load_initial_design(path)
            for c in range(args.corpus_chains):
                rng = np.random.default_rng(9_000 + 37 * pi + c)
                Ms = perturbed_start(M0, rng)
                coll = []
                run_sa_collect(Ms, args.steps, rng, collect=coll)
                for f, y in coll:
                    rows_X.append(f)
                    rows_y.append(y)
                    rows_inst.append(pi)
            print(f"  {iname(path)}: corpus {len(rows_y)} swaps "
                  f"[{time.time()-t0:.0f}s]", flush=True)
        np.savez_compressed("omars_results/swap_corpus.npz",
                            X=np.array(rows_X), y=np.array(rows_y),
                            inst=np.array(rows_inst))
        print(f"corpus: {len(rows_y)} swaps, improving rate "
              f"{np.mean(rows_y):.3f}")

    if args.phase in ("train", "all"):
        from sklearn.linear_model import LogisticRegression
        from sklearn.neural_network import MLPClassifier
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import roc_auc_score
        z = np.load("omars_results/swap_corpus.npz")
        X, y, inst = z["X"], z["y"], z["inst"]
        hold = np.unique(inst)[-2:]
        te = np.isin(inst, hold)
        tr = ~te
        sc = StandardScaler().fit(X[tr])
        best = None
        for name, m in [("logistic",
                         LogisticRegression(C=1.0, max_iter=1000)),
                        ("mlp", MLPClassifier((32, 32), alpha=1e-3,
                                              max_iter=300,
                                              random_state=0))]:
            m.fit(sc.transform(X[tr]), y[tr])
            auc = roc_auc_score(y[te],
                                m.predict_proba(sc.transform(X[te]))[:, 1])
            print(f"  critic {name}: held-out AUC = {auc:.3f}")
            if best is None or auc > best[2]:
                best = (name, m, auc)
        with open("omars_results/swap_critic.pkl", "wb") as f:
            pickle.dump({"model": best[1], "scaler": sc,
                         "name": best[0], "auc": best[2]}, f)
        print(f"saved critic: {best[0]} (AUC {best[2]:.3f})")

    if args.phase in ("race", "all"):
        with open("omars_results/swap_critic.pkl", "rb") as f:
            cr = pickle.load(f)
        model, scaler = cr["model"], cr["scaler"]

        def critic(F):
            p = model.predict_proba(scaler.transform(F))[:, 1]
            return -p if args.anti else p

        t0 = time.time()
        rows = []
        for path in test_inits:
            nm = iname(path)
            M0 = load_initial_design(path)
            for rep in range(args.race_reps):
                base = 31_000 + 613 * rep
                Ms = perturbed_start(M0, np.random.default_rng(base))
                _, _ = 0, 0
                b1, _ = run_sa_collect(Ms.copy(), args.steps,
                                       np.random.default_rng(base + 1))
                b2, _ = run_sa_collect(Ms.copy(), args.steps,
                                       np.random.default_rng(base + 1),
                                       critic=critic,
                                       filter_k=args.filter_k)
                row = dict(instance=nm, rep=rep, steps=args.steps,
                           filter_k=args.filter_k,
                           arm="anti" if args.anti else "critic",
                           plain=round(finish(b1), 6),
                           critic=round(finish(b2), 6))
                append_csv(args.out_csv, row)
                rows.append(row)
                print(f"  {nm} rep {rep}: plain {row['plain']:.5f}  "
                      f"critic {row['critic']:.5f} "
                      f"[{(time.time()-t0)/60:.1f} min]", flush=True)
        d = [100 * (r["critic"] - r["plain"]) / abs(r["plain"])
             for r in rows]
        t = (np.mean(d) / max(np.std(d, ddof=1) / math.sqrt(len(d)),
                              1e-12)) if len(d) > 2 else 0.0
        print(f"\ncritic vs plain (equal J-evaluations): "
              f"{np.mean(d):+.2f}%  t={t:.2f}  (negative = better)")


if __name__ == "__main__":
    main()
