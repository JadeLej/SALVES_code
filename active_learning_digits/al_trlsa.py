from __future__ import annotations

import argparse
import os
import pickle
import time
import warnings

import numpy as np

from al_core import (FASHION_PAIRS, TEST_PAIRS, choose_badge,
                     choose_kcenter, choose_maxherding, choose_random, choose_sa,
                     choose_typiclust, choose_uherding, choose_uncertainty, descriptors,
                     load_dataset, make_pair_env, run_episode)
from common import append_csv

warnings.filterwarnings("ignore")


def predicted_gain(env, feats, labelled, model):
    D = descriptors(feats, len(labelled), len(env["ypool"]),
                    feats.get("round_frac", 0.0))
    return model.predict(D)


def make_choosers(scorer, lams=(0.0, 0.25, 1.0), theta_scratch=None):
    def scorer_greedy(env, f, lab, B, rng):
        s = predicted_gain(env, f, lab, scorer)
        s[lab] = -np.inf
        return np.argsort(-s)[:B]

    def mk_sa(base_fn, lam, weighted):
        def ch(env, f, lab, B, rng):
            s = base_fn(env, f, lab)
            return choose_sa(env, f, lab, B, rng, base_scores=s, lam=lam,
                             in_weights=(s if weighted else None))
        return ch

    ent_fn = lambda env, f, lab: f["ent"]
    gain_fn = lambda env, f, lab: predicted_gain(env, f, lab, scorer)
    choosers = {
        "random": choose_random,
        "uncertainty": choose_uncertainty,
        "kcenter": choose_kcenter,
        "badge": choose_badge,
        "typiclust": choose_typiclust,
        "maxherding": choose_maxherding,
        "uherding": choose_uherding,
        "scorer_greedy": scorer_greedy,
    }
    for lam in lams:
        tag = str(lam).replace(".", "")
        choosers[f"sa_hand_l{tag}"] = mk_sa(ent_fn, lam, False)
        choosers[f"trlsa_l{tag}"] = mk_sa(gain_fn, lam, True)

    if theta_scratch is not None:
        from scipy.spatial.distance import cdist

        def rl_scratch(env, f, lab, B, rng):
            D = descriptors(f, len(lab), len(env["ypool"]),
                            f.get("round_frac", 0.0))
            batch = []
            mask = np.zeros(len(env["ypool"]), bool)
            mask[lab] = True
            for _ in range(B):
                dmin = cdist(env["emb"], env["emb"][batch]).min(1) \
                    if batch else np.ones(len(mask))
                F = np.column_stack([D, dmin, np.ones(len(mask))])
                z = F @ theta_scratch
                z[mask] = -np.inf
                b = int(np.argmax(z))
                batch.append(b)
                mask[b] = True
            return np.array(batch)

        choosers["rl_scratch"] = rl_scratch
    return choosers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--scorer", default="al_results/al_scorer.pkl")
    ap.add_argument("--rl-scratch", default="al_results/al_rl_scratch.npz")
    ap.add_argument("--dataset", default="mnist",
                    choices=["mnist", "fashion"])
    ap.add_argument("--judge", default="logistic",
                    choices=["logistic", "rbf_svm"])
    ap.add_argument("--pairs", type=int, default=9)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--pool-n", type=int, default=2000)
    ap.add_argument("--init-n", type=int, default=20)
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--out-csv", default="al_results/al_trlsa.csv")
    ap.add_argument("--arms", nargs="+", default=None,
                    help="run only these arms (default: all). Every arm has its own generator seeded by the seed, "
                         "so an arm run alone gives the same episodes as in a full run.")
    args = ap.parse_args()
    if args.smoke:
        args.pairs, args.seeds, args.rounds = 2, 1, 2

    no_scorer = {"random", "uncertainty", "kcenter", "badge", "typiclust", "maxherding", "uherding"}
    scorer = None
    try:
        with open(args.scorer, "rb") as f:
            sc = pickle.load(f)
        kind = max(sc["models"], key=lambda k: sc["val_rho"][k])
        scorer = sc["models"][kind]
        print(f"  scorer: {kind} (val rho {sc['val_rho'][kind]:.3f} vs entropy "
              f"{sc['val_rho']['entropy']:.3f})")
    except Exception as e:
        if not (args.arms and set(args.arms) <= no_scorer):
            raise
        print(f"  scorer not loaded ({type(e).__name__}): not needed for {args.arms}")
    theta_scratch = None
    if os.path.exists(args.rl_scratch):
        z = np.load(args.rl_scratch)
        theta_scratch = z["theta"]
        print(f"  rl_scratch policy loaded (meta val gain "
              f"{100*float(z['val_gain']):+.3f} pts)")

    Xtr, ytr, Xte, yte = load_dataset(args.dataset)
    pairs = (FASHION_PAIRS if args.dataset == "fashion" else
             TEST_PAIRS)[:args.pairs]
    choosers = make_choosers(scorer, theta_scratch=theta_scratch)
    if args.arms:
        missing = [a for a in args.arms if a not in choosers]
        if missing:
            raise SystemExit(f"unknown arms {missing}; available: {sorted(choosers)}")
        choosers = {a: choosers[a] for a in args.arms}
    print(f"\n{'='*70}\nTRL-SA ACTIVE LEARNING  dataset={args.dataset} "
          f"judge={args.judge}  pairs={['%dv%d' % p for p in pairs]}"
          f"\n{'='*70}", flush=True)

    finals = {a: [] for a in choosers}
    t0 = time.time()
    for (a, b) in pairs:
        for s in range(args.seeds):
            env = make_pair_env(Xtr, ytr, Xte, yte, a, b, args.pool_n,
                                1500, seed=1000 + s)
            for arm, ch in choosers.items():
                accs = run_episode(env, ch, args.batch, args.rounds,
                                   args.init_n, seed=s, judge=args.judge)
                finals[arm].append(accs[-1])
                for r, acc in enumerate(accs):
                    append_csv(args.out_csv, dict(
                        dataset=args.dataset, judge=args.judge,
                        pair=f"{a}v{b}", arm=arm, seed=s, round=r,
                        n_labelled=args.init_n + r * args.batch,
                        test_acc=round(100 * acc, 3)))
            print(f"  {a}v{b} seed {s} done  [{time.time()-t0:.0f}s]",
                  flush=True)

    print(f"\n  {'arm':<16}{'final test acc':>15}")
    print("  " + "-" * 32)
    for arm, v in sorted(finals.items(), key=lambda kv: -np.mean(kv[1])):
        print(f"  {arm:<16}{100*np.mean(v):>15.2f}")
    import math

    def pt(a, b):
        if a not in finals or b not in finals:
            return
        d = np.array(finals[a]) - np.array(finals[b])
        t = d.mean() / max(d.std(ddof=1) / math.sqrt(len(d)), 1e-12)
        print(f"  {a} - {b}: {100*d.mean():+.3f} pts  t={t:.2f} "
              f"(n={len(d)})")

    for tag in ("l00", "l025", "l10"):
        pt(f"trlsa_{tag}", f"sa_hand_{tag}")
    pt("trlsa_l025", "scorer_greedy")
    pt("trlsa_l025", "uncertainty")
    pt("scorer_greedy", "uncertainty")
    pt("rl_scratch", "scorer_greedy")
    pt("rl_scratch", "uncertainty")
    if "trlsa_l025" in finals and "sa_hand_l025" in finals:
        d = 100 * (np.mean(finals["trlsa_l025"]) - np.mean(finals["sa_hand_l025"]))
        print(f"\n  learning effect (trlsa - sa_hand, paired): {d:+.2f} pts")


if __name__ == "__main__":
    main()
