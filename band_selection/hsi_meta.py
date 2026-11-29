from __future__ import annotations

import argparse
import pickle
import time
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPClassifier

from hsi_core import (FEAT_NAMES_HSI, TRAIN_SCENES, descriptors_hsi,
                      ground_truth, load_scene, make_pair_env, scene_pairs)
from common import append_csv

warnings.filterwarnings("ignore")


def per_task_auc(scores, lab, task):
    aucs = []
    for t in np.unique(task):
        m = task == t
        if lab[m].min() == lab[m].max():
            continue
        aucs.append(roc_auc_score(lab[m], scores[m]))
    return float(np.mean(aucs))


def build_corpus(pairs_per_scene, reps, n_small, seed):
    Ds, labs, tasks, scenes_r = [], [], [], []
    tid, t0 = 0, time.time()
    for scene in TRAIN_SCENES:
        X, y = load_scene(scene)
        rng0 = np.random.default_rng(7)
        pairs = scene_pairs(y)
        pairs = [pairs[i] for i in
                 rng0.choice(len(pairs), size=min(pairs_per_scene,
                                                  len(pairs)),
                             replace=False)]
        for (a, b) in pairs:
            gt_lab, _ = ground_truth(X, y, a, b, rng0)
            for r in range(reps):
                rng = np.random.default_rng(seed + 100 * tid + r)
                env = make_pair_env(X, y, a, b, n_small, rng)
                D = descriptors_hsi(env["Xtr"], env["ytr"], rng)
                Ds.append(D)
                labs.append(gt_lab)
                tasks.append(np.full(len(gt_lab), tid))
                scenes_r.append(np.array([scene] * len(gt_lab)))
                tid += 1
        print(f"  {scene}: {tid} tasks  [{time.time()-t0:.0f}s]", flush=True)
    return (np.vstack(Ds), np.concatenate(labs), np.concatenate(tasks),
            np.concatenate(scenes_r))


def fit_cell(name, D, lab, task, tr, va, seed, max_epochs, patience):
    w = np.where(lab[tr] == 1,
                 (lab[tr] == 0).sum() / max((lab[tr] == 1).sum(), 1), 1.0)
    if name.startswith("mlp"):
        m = MLPClassifier(hidden_layer_sizes=(64, 64), alpha=1e-3,
                          learning_rate_init=1e-3, max_iter=1,
                          warm_start=True, random_state=seed)
        rep = np.maximum(w, 1).astype(int)
        Dtr, ltr = np.repeat(D[tr], rep, axis=0), np.repeat(lab[tr], rep)
        best, best_state, wait = -np.inf, None, 0
        for _ in range(max_epochs):
            m.fit(Dtr, ltr)
            auc = per_task_auc(m.predict_proba(D[va])[:, 1], lab[va],
                               task[va])
            if auc > best + 1e-4:
                best, wait, best_state = auc, 0, pickle.dumps(m)
            else:
                wait += 1
                if wait >= patience:
                    break
        m = pickle.loads(best_state)
    else:
        kw = dict(C=1.0, max_iter=2000, random_state=seed)
        if name == "lasso":
            kw.update(solver="saga", penalty="l1", max_iter=500)
        elif name == "enet":
            kw.update(solver="saga", penalty="elasticnet", l1_ratio=0.5,
                      max_iter=500)
        m = LogisticRegression(**kw)
        m.fit(D[tr], lab[tr], sample_weight=w)
    a_tr = per_task_auc(m.predict_proba(D[tr])[:, 1], lab[tr], task[tr])
    a_va = per_task_auc(m.predict_proba(D[va])[:, 1], lab[va], task[va])
    return m, a_tr, a_va


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--pairs-per-scene", type=int, default=30)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--n-small", type=int, default=100)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--max-epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="hsi_results/hsi_scorer.pkl")
    ap.add_argument("--out-csv", default="hsi_results/hsi_meta_ladder.csv")
    args = ap.parse_args()
    if args.smoke:
        args.pairs_per_scene, args.reps, args.max_epochs = 4, 1, 8

    print(f"\n{'='*70}\nHSI META SCORER  ({args.pairs_per_scene}/scene x "
          f"{args.reps} reps, 18 descriptors)\n{'='*70}", flush=True)
    D, lab, task, scn = build_corpus(args.pairs_per_scene, args.reps,
                                     args.n_small, args.seed)
    print(f"  corpus: {len(lab)} band-rows, {task.max()+1} tasks")

    rng = np.random.default_rng(args.seed)
    va_tasks = []
    for s in TRAIN_SCENES:
        ts = np.unique(task[scn == s])
        va_tasks += list(rng.choice(ts, size=max(1, int(args.val_frac
                                                        * len(ts))),
                                    replace=False))
    va = np.isin(task, va_tasks)
    tr = ~va

    base = {}
    for name, c in [("corr", 0), ("mi", 1), ("relief", 2), ("ard", 10),
                    ("enet", 14), ("adjred", 16)]:
        base[name] = per_task_auc(D[va][:, c], lab[va], task[va])
    print("\n  baselines (val AUC): "
          + "  ".join(f"{k} {v:.3f}" for k, v in base.items()))

    print(f"\n  {'cell':<12}{'train AUC':>10}{'val AUC':>9}{'gap':>7}")
    print("  " + "-" * 40)
    models, val_auc = {}, {}
    for name in ("logistic", "lasso", "enet", "mlp"):
        m, a_tr, a_va = fit_cell(name, D, lab, task, tr, va, args.seed,
                                 args.max_epochs, args.patience)
        models[name], val_auc[name] = m, a_va
        append_csv(args.out_csv, dict(cell=name, train_auc=round(a_tr, 4),
                                      val_auc=round(a_va, 4),
                                      gap=round(a_tr - a_va, 4)))
        print(f"  {name:<12}{a_tr:>10.3f}{a_va:>9.3f}{a_tr-a_va:>7.3f}",
              flush=True)

    best = max(val_auc, key=val_auc.get)
    ok = val_auc[best] > max(base.values())
    print(f"\n  best cell: {best} ({val_auc[best]:.3f})  "
          f"vs best baseline {max(base.values()):.3f}")
    print(f"  TRAIN VERDICT: scorer "
          f"{'BEATS' if ok else 'does NOT beat'} every baseline ranking "
          f"on unseen pairs")

    print(f"\n  cross-scene (train one, score the other):")
    for s_tr, s_va in [("indian", "salinas"), ("salinas", "indian")]:
        m_tr = scn == s_tr
        m_va = va & (scn == s_va)
        if not m_va.any():
            m_va = scn == s_va
        m, _, a = fit_cell(best, D, lab, task, m_tr, m_va, args.seed,
                           args.max_epochs, args.patience)
        print(f"    {s_tr} -> {s_va}: val AUC {a:.3f}")

    with open(args.out, "wb") as f:
        pickle.dump(dict(models=models, best=best, val_auc=val_auc,
                         baselines=base, feat_names=FEAT_NAMES_HSI), f)
    print(f"\n  saved {args.out}")


if __name__ == "__main__":
    main()
