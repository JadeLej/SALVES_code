from __future__ import annotations

import argparse
import os
import time
import traceback

import pandas as pd
import torch

import inet_bigdsd as bd
import inet_core as ic

TUNED = {**bd.DEFAULT, "typ_weight": 0.5, "cluster_order": "score"}


def best16():
    return bd.decode(bd.encode(bd.BEST16))


def evaluate(arms, seeds, make_env, out, run, extra=None):
    rows = []
    for s in seeds:
        env = make_env(s)
        for name, ch in arms.items():
            t1 = time.time()
            try:
                res = run(env, ch, s)
            except Exception:
                print(f"  !! {name} seed {s} failed:\n{traceback.format_exc()}",
                      flush=True)
                continue
            for r, (n, acc) in enumerate(res):
                rows.append(dict(arm=name, seed=s, round=r, n_labelled=n,
                                 per_class=round(n / env.K, 2),
                                 val_acc=round(100 * acc, 3),
                                 **(extra or {})))
            print(f"  {name:<14} seed {s}: " + "  ".join(
                f"{n / env.K:g}/cls {100 * a:.2f}" for n, a in res)
                + f"  [{time.time()-t1:.0f}s]", flush=True)
            pd.DataFrame(rows).to_csv(out, index=False)
        del env
        torch.cuda.empty_cache()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True, choices=["confirm"])
    ap.add_argument("--features",
                    default="imagenet_features")
    ap.add_argument("--seeds", type=int, default=0,
                    help="half-B seeds (0 = the experiment's default)")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--val-episodes", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--pool-per-class", type=int, default=100)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--max-epochs", type=int, default=30)
    args = ap.parse_args()
    n_seeds = args.seeds or 20
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    (Xtr, ytr, Xva, yva, mu, sd, rest, orc, Bh, corpus) = bd.setup(args)
    print(f"  {args.exp}: data and corpus v2 loaded  [{time.time()-t0:.0f}s]",
          flush=True)

    def half_b_env(s, ppc=args.pool_per_class):
        return ic.Env(Xtr, ytr, Xva, yva, ic.sample_pool(Bh, ytr, ppc, 100 + s),
                      mu, sd)

    def episode(env, ch, s):
        return ic.run_episode(env, ch, args.batch, args.rounds, seed=s)

    if args.exp == "confirm":
        arms = {b: ic.BASELINES[b] for b in
                ("random", "margin", "badge", "typiclust")}
        for name, cfg in (("trl_default", bd.DEFAULT), ("trl_tuned", TUNED),
                          ("trl_best16", best16())):
            predict, cols, rho = bd.train(corpus, cfg, 7000, args)
            arms[name] = bd.make_chooser(cfg, predict, cols)
            print(f"  {name}: held-out Spearman {rho:.3f}  {cfg}", flush=True)
        evaluate(arms, range(n_seeds), half_b_env, "results/next_confirm.csv",
                 episode)

    print(f"  done  [{time.time()-t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
