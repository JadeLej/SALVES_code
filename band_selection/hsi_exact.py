from __future__ import annotations

import argparse
import os
import time
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from common import append_csv
from hsi_core import DEPLOY_SCENE, descriptors_hsi, load_scene, make_pair_env, scene_pairs
from hsi_deploy import CV_LAMS, acc_of, band_dist, cv_acc, sa_bands
from hsi_search import J_of, NpzMLP, greedy_bands

warnings.filterwarnings("ignore")
FIXED_LAM = 0.25


def exact_bands(scores, Dm, k, lam, time_limit):
    t0 = time.time()
    P = len(scores)
    if lam == 0:
        return np.sort(np.argsort(-scores)[:k]), "trivial", 0.0, 0.0
    D = np.asarray(Dm, float)
    M = D.max(1)
    c = -np.concatenate([np.asarray(scores, float) / k, np.full(P, lam / k)])
    rows = [coo_matrix((np.ones(P), (np.zeros(P, int), np.arange(P))), shape=(1, 2 * P))]
    lbs, ubs = [np.array([k])], [np.array([k])]
    rows.append(coo_matrix((np.concatenate([np.ones(P), -M]),
                            (np.tile(np.arange(P), 2), np.concatenate([P + np.arange(P), np.arange(P)]))),
                           shape=(P, 2 * P)))
    lbs.append(np.full(P, -np.inf))
    ubs.append(np.zeros(P))
    I, J = np.meshgrid(np.arange(P), np.arange(P), indexing="ij")
    keep = I != J
    I, J = I[keep], J[keep]
    r = np.arange(len(I))
    rows.append(coo_matrix((np.concatenate([np.ones(len(I)), M[I]]),
                            (np.concatenate([r, r]), np.concatenate([P + I, J]))), shape=(len(I), 2 * P)))
    lbs.append(np.full(len(I), -np.inf))
    ubs.append(D[I, J] + M[I])
    from scipy.sparse import vstack
    A = vstack(rows).tocsr()
    res = milp(c, constraints=LinearConstraint(A, np.concatenate(lbs), np.concatenate(ubs)),
               integrality=np.concatenate([np.ones(P), np.zeros(P)]),
               bounds=Bounds(np.zeros(2 * P), np.concatenate([np.ones(P), M])),
               options={"time_limit": time_limit, "mip_rel_gap": 1e-7, "disp": False})
    secs = time.time() - t0
    if res.x is None:
        return None, f"failed_{res.status}", np.nan, secs
    sel = np.sort(np.where(res.x[:P] > 0.5)[0])
    status = "optimal" if res.status == 0 else "time_limit" if res.status == 1 else f"status_{res.status}"
    gap = float(getattr(res, "mip_gap", np.nan) or 0.0)
    if len(sel) == k and status == "optimal" and abs(J_of(sel, scores, lam, D) - (-res.fun)) > 1e-6:
        print(f"    check: recomputed objective {J_of(sel, scores, lam, D):.8f} vs solver {-res.fun:.8f}", flush=True)
        status = "optimal_check"
    return sel, status, gap, secs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scorer", default="hsi_results/hsi_scorer_mlp.npz")
    ap.add_argument("--max-pairs", type=int, default=20)
    ap.add_argument("--pair-index", type=int, default=-1, help="run one pair only (job array), -1 = all")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--n-small", type=int, default=100)
    ap.add_argument("--k", type=int, nargs="+", default=[10])
    ap.add_argument("--time-limit", type=float, default=600.0, help="seconds per exact solve")
    ap.add_argument("--out-csv", default="")
    ap.add_argument("--resume", action="store_true",
                    help="skip the (pair, seed, k) already complete in --out-csv and drop the rows of incomplete ones; "
                         "exact when each run has one k (the job array), since every seed has its own generator")
    args = ap.parse_args()
    if args.smoke:
        args.max_pairs, args.seeds, args.k, args.time_limit = 1, 1, [3, 10], 120.0
        args.out_csv = "hsi_results/hsi_exact_smoke.csv"
        if os.path.exists(args.out_csv):
            os.remove(args.out_csv)
    if not args.out_csv:
        ks = "-".join(map(str, args.k))
        args.out_csv = f"hsi_results/hsi_exact/hsi_exact_k{ks}" + (f"_p{args.pair_index:02d}" if args.pair_index >= 0 else "") + ".csv"
    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    done = set()
    if args.resume and os.path.exists(args.out_csv):
        old = pd.read_csv(args.out_csv)
        key = ["pair", "seed", "k"]
        complete = old.groupby(key).arm.transform(lambda a: (a == "exact_at_sa_lam").any())
        if (~complete).any():
            print(f"  resume: dropping {int((~complete).sum())} rows of incomplete seeds", flush=True)
            old[complete].to_csv(args.out_csv, index=False)
        done = {(str(p), int(s), int(k)) for p, s, k in old.loc[complete, key].drop_duplicates().values}
        print(f"  resume: {len(done)} (pair, seed, k) already complete in {args.out_csv}", flush=True)

    model = NpzMLP(args.scorer)
    X, y = load_scene(DEPLOY_SCENE)
    rng0 = np.random.default_rng(7)
    pairs = scene_pairs(y)
    pairs = [pairs[i] for i in rng0.choice(len(pairs), size=min(args.max_pairs, len(pairs)), replace=False)]
    if args.pair_index >= 0:
        pairs = [pairs[args.pair_index]]
    print(f"  scorer {args.scorer}, pairs {pairs}, {args.seeds} seeds, k={args.k}, "
          f"time limit {args.time_limit:.0f}s per solve -> {args.out_csv}", flush=True)
    t0 = time.time()
    for (a, b) in pairs:
        for s in range(args.seeds):
            if all((f"{a}v{b}", s, k) in done for k in args.k):
                continue
            rng = np.random.default_rng(999 * s + 10 * a + b)
            env = make_pair_env(X, y, a, b, args.n_small, rng)
            pred = model.predict_proba(descriptors_hsi(env["Xtr"], env["ytr"], rng))[:, 1]
            Dm = band_dist(env["Xtr"])
            for k in args.k:
                if (f"{a}v{b}", s, k) in done:
                    continue
                rows = {}
                rows["top_k"] = (np.argsort(-pred)[:k], 0.0, "", np.nan, 0.0)
                tt = time.time()
                rows[f"sa_l{FIXED_LAM}"] = (sa_bands(env, k, rng, pred, FIXED_LAM, weights=pred), FIXED_LAM, "", np.nan,
                                            time.time() - tt)
                tt = time.time()
                rows[f"greedy_l{FIXED_LAM}"] = (greedy_bands(env, k, pred, FIXED_LAM), FIXED_LAM, "", np.nan, time.time() - tt)
                sel, st, gap, secs = exact_bands(pred, Dm, k, FIXED_LAM, args.time_limit)
                rows[f"exact_l{FIXED_LAM}"] = (sel, FIXED_LAM, st, gap, secs)
                sa_c, gr_c, ex_c = {}, {}, {}
                for lm in CV_LAMS:
                    tt = time.time()
                    sa_c[lm] = sa_bands(env, k, rng, pred, lm, weights=pred)
                    rows[f"sa_l{lm}"] = (sa_c[lm], lm, "", np.nan, time.time() - tt)
                    tt = time.time()
                    gr_c[lm] = greedy_bands(env, k, pred, lm)
                    rows[f"greedy_l{lm}"] = (gr_c[lm], lm, "", np.nan, time.time() - tt)
                    ex_c[lm] = exact_bands(pred, Dm, k, lm, args.time_limit)
                    rows[f"exact_l{lm}"] = (ex_c[lm][0], lm, *ex_c[lm][1:])
                lm_sa = max(sa_c, key=lambda l_: cv_acc(env, sa_c[l_]))
                lm_gr = max(gr_c, key=lambda l_: cv_acc(env, gr_c[l_]))
                ok = [lm for lm in CV_LAMS if ex_c[lm][0] is not None]
                lm_ex = max(ok, key=lambda l_: cv_acc(env, ex_c[l_][0]))
                rows["sa_cvlam"] = (sa_c[lm_sa], lm_sa, "", np.nan, np.nan)
                rows["greedy_cvlam"] = (gr_c[lm_gr], lm_gr, "", np.nan, np.nan)
                rows["exact_cvlam"] = (ex_c[lm_ex][0], lm_ex, *ex_c[lm_ex][1:])
                rows["exact_at_sa_lam"] = (ex_c[lm_sa][0], lm_sa, *ex_c[lm_sa][1:])
                for arm, (sel, lam, st, gap, secs) in rows.items():
                    append_csv(args.out_csv, dict(
                        scene=DEPLOY_SCENE, pair=f"{a}v{b}", seed=s, k=k, arm=arm, search=arm.split("_")[0], lam=lam,
                        obj=np.nan if sel is None else round(J_of(np.asarray(sel), pred, lam, Dm), 6),
                        test_acc=np.nan if sel is None else round(100 * acc_of(env, np.asarray(sel), s), 3),
                        status=st, gap=gap, seconds=round(secs, 2) if secs == secs else np.nan))
            print(f"  {a}v{b} seed {s} done  [{time.time() - t0:.0f}s]", flush=True)
    d = pd.read_csv(args.out_csv)
    print(d.groupby(["k", "arm"])[["test_acc", "obj", "seconds"]].mean().round(4).to_string())
    e = d[(d.search == "exact") & d.arm.str.startswith("exact_l")]
    print("exact solves:", e.status.value_counts().to_dict())
    print("seconds per exact solve, by k and weight:\n", e.pivot_table(index="k", columns="lam", values="seconds", aggfunc="max"))


if __name__ == "__main__":
    main()
