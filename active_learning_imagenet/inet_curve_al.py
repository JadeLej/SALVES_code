from __future__ import annotations

import argparse
import copy
import os
import time

import numpy as np
import pandas as pd
import torch

import inet_baselines2 as ib
import inet_bigdsd as bd
import inet_core as ic
import inet_corpus as icp
import inet_gain as ig
import inet_extra_judges as xjm
import inet_sa_compose as sac
import inet_signals as isg
import inet_vfam as vf

DEV = ic.DEV
TUNED = {**bd.DEFAULT, "typ_weight": 0.5, "cluster_order": "score"}
FAMILIES = ["trl_" + m for m in vf.MODELS]
BASELINES = {**ic.BASELINES, **ib.EXTRA}
ABLATIONS = ["comp_random", "comp_margin", "comp_typ", "comp_eqw"]
EQW = [("entropy", 1), ("margin", -1), ("top1", -1), ("dist_lab", 1), ("density", -1)]


def rf_of(pc, log_budget):
    return float(np.log(pc) / np.log(1000)) if log_budget else min((pc - 1) / 9, 8 / 9)


def build_corpus_sched(Xtr, ytr, mu, sd, rest, orc, args, t0):
    S_all, g_all, sid, eid = [], [], [], []
    sched = args.corpus_schedule
    for e in range(args.episodes):
        env = ic.Env(Xtr, ytr, Xtr[orc], ytr[orc],
                     ic.sample_pool(rest, ytr, args.corpus_pool, 300 + e), mu, sd)
        geo = isg.PoolGeometry(env)
        rng = np.random.default_rng(1000 + e)
        y = env.y_pool.cpu().numpy()
        K = len(np.unique(y))
        lab = np.concatenate([rng.choice(np.where(y == c)[0], 1, replace=False)
                              for c in np.unique(y)])
        judge = ic.Judge(env.pool.s.shape[1] - 1, env.K, C=args.C)
        prev = None
        for r, pc in enumerate(sched[:-1]):
            B = (sched[r + 1] - pc) * K
            L = torch.as_tensor(lab, device=DEV)
            judge.fit(env.pool.s[L], env.y_pool[L], max_iter=args.iters)
            P = judge.proba(env.pool.s)
            cl = isg.kmeans_with_centres(env.pool.n, len(lab) + B, seed=1000 * e + r)
            S, prev = isg.state_signals_v2(env, geo, lab, P, judge.W, rf_of(pc, True), cl,
                                           prev, committee=True, seed=1000 * e + r)
            unl = torch.where(ic.unlabelled_mask(len(y), lab))[0]
            cand = unl[torch.as_tensor(rng.choice(len(unl), min(args.cand, len(unl)),
                                                  replace=False), device=DEV)]
            g = ig.influence_gains(judge, env.pool.s[L], env.pool.s[cand],
                                   env.y_pool[cand], env.val.s, env.y_val)
            g = (g - g.mean()) / g.std().clamp_min(1e-12)
            S_all.append(S[cand].cpu().numpy().astype(np.float32))
            g_all.append(g.cpu().numpy().astype(np.float32))
            sid.append(np.full(len(cand), e * 100 + r))
            eid.append(np.full(len(cand), e))
            nxt = unl[torch.as_tensor(rng.choice(len(unl), B, replace=False), device=DEV)]
            lab = np.concatenate([lab, nxt.cpu().numpy()])
            print(f"  corpus episode {e}, {pc}/class  [{time.time() - t0:.0f}s]", flush=True)
            del P, S, cl
            torch.cuda.empty_cache()
    return (np.concatenate(S_all), np.concatenate(g_all),
            np.concatenate(sid), np.concatenate(eid))


def run(env, chooser, per_class, seed, C, iters, t0, balanced=False, log_budget=False, extra=False, picks=None,
        start="balanced", rank=None):
    rng = np.random.default_rng(seed)
    y = env.y_pool.cpu().numpy()
    n_cls = len(np.unique(y))
    if start == "random":
        lab = rng.choice(len(y), n_cls * per_class[0], replace=False)
    else:
        lab = np.concatenate([rng.choice(np.where(y == c)[0], 1, replace=False)
                              for c in np.unique(y)])
    judge = ic.Judge(env.pool.s.shape[1] - 1, env.K, C=C)
    out = []
    for r in range(len(per_class)):
        L = torch.as_tensor(lab, device=DEV)
        yL, w = env.y_pool[L], None
        if balanced:
            n = torch.bincount(yL, minlength=env.K).float()
            w = torch.where(n > 0, len(yL) / ((n > 0).sum() * n.clamp_min(1)),
                            torch.zeros_like(n))
        judge.fit(env.pool.s[L], yL, max_iter=iters, weight=w)
        acc = judge.accuracy(env.val.s, env.y_val)
        acc_ref = judge.accuracy(env.ref.s, env.y_ref) if hasattr(env, "ref") else np.nan
        xj = xjm.evaluate(env, lab, 1000 * seed + r) if extra else {}
        if rank is not None:
            yl = y[lab]
            xj = {**xj, "classes_seen": int(len(np.unique(yl))),
                  "tail_share": round(float(np.mean(rank[yl] >= 2 * (n_cls - 1) / 3)), 4)}
        out.append((len(lab), acc, time.time() - t0, acc_ref, xj))
        print(f"    {len(lab) / n_cls:g}/class: {100 * acc:.2f}  [{time.time() - t0:.0f}s]",
              flush=True)
        if r == len(per_class) - 1:
            break
        B = per_class[r + 1] * n_cls - len(lab)
        P = judge.proba(env.pool.s)
        rf = rf_of(per_class[r], log_budget)
        st = dict(P=P, lab=lab, mask=ic.unlabelled_mask(len(P), lab),
                  round_frac=rf, W=judge.W)
        batch = np.asarray(chooser(env, st, B, rng))
        assert len(set(batch.tolist())) == B and not np.isin(batch, lab).any()
        if picks is not None:
            picks.append((per_class[r + 1], batch.copy()))
        lab = np.concatenate([lab, batch])
        del P, st
        torch.cuda.empty_cache()
    return out


def n_clusters(args, B):
    return args.fixed_k if args.fixed_k > 0 else max(2, int(round(args.fixed_mult * B)))


@torch.no_grad()
def fixed_pick(raw, S, st, B, args, cfg, env):
    K = n_clusters(args, B)
    cache = env.__dict__.setdefault("fixed_cls", {})
    if K not in cache:
        cache[K] = isg.kmeans_with_centres(env.pool.n, K, seed=0)[0]
    fcl = cache[K]
    score = isg.quantile(raw) + cfg["typ_weight"] * S[:, bd.TYP]
    score = torch.where(st["mask"], score, torch.full_like(score, -float("inf")))
    o = torch.argsort(score, descending=True)
    o = o[torch.isfinite(score[o])]
    o2 = torch.argsort(fcl[o], stable=True)
    cs = fcl[o][o2]
    first = torch.ones_like(cs, dtype=torch.bool)
    first[1:] = cs[1:] != cs[:-1]
    pos = torch.arange(len(cs), device=DEV)
    start = torch.cummax(torch.where(first, pos, torch.zeros_like(pos)), 0).values
    rank = torch.empty_like(pos)
    rank[o2] = pos - start
    return o[torch.argsort(rank * len(o) + pos)[:B]].cpu().numpy()


SA_LOG = []
PICKS = []


def composer(st, B, rng, raw, S, cl, args, cfg=TUNED, env=None):
    if args.composer in ("fixed", "fixed_sa", "fl_sa"):
        S0 = fixed_pick(raw, S, st, B, args, cfg, env)
        if args.composer == "fixed":
            return S0
        score = isg.quantile(raw) + cfg["typ_weight"] * S[:, bd.TYP]
        iters = max(args.sa_iters, args.sa_per_item * B, int(args.sa_per_pool * int(st["mask"].sum())))
        if args.composer == "fixed_sa":
            K = n_clusters(args, B)
            best, info = sac.fixed_sa(score, env.fixed_cls[K], st["mask"], B, iters, rng)
        else:
            best, info = sac.fl_sa(score, S0, st["mask"], B, args.lam_fl, iters, rng, env)
        SA_LOG.append(dict(labelled=len(st["lab"]), B=B, **info))
        return best
    v = isg.quantile(raw)
    S0 = bd.pick(v + cfg["typ_weight"] * S[:, bd.TYP], cl[0], st["mask"], st["lab"], B,
                 cfg["cluster_order"])
    if args.sa_iters == 0:
        return S0
    pred = lab_y = None
    if args.lam3:
        pred = st["P"].argmax(1).cpu().numpy()
        lab_y = env.y_pool[torch.as_tensor(st["lab"], device=DEV)].cpu().numpy()
    best, _, _, _ = sac.sa_refine(v, S[:, bd.TYP], cl[0], st["mask"], st["lab"], S0,
                                  args.lam1, args.lam2, max(args.sa_iters, args.sa_per_item * B),
                                  rng, pred=pred, lab_y=lab_y, lam3=args.lam3)
    return best


def value_cfg(args):
    if args.value_cfg == "tuned":
        over = {}
        if args.train_episodes:
            over["episodes"] = args.train_episodes
        if args.train_candidates:
            over["candidates"] = args.train_candidates
        if over:
            over["patience"] = args.patience
        cfg = {**TUNED, **over}
        if args.typ_weight >= 0:
            cfg["typ_weight"] = args.typ_weight
        return cfg
    return bd.decode(bd.encode(bd.BEST16))


def full_corpus(Xtr, ytr, mu, sd, rest, orc, args):
    if os.path.exists(args.full_corpus):
        z = torch.load(args.full_corpus, weights_only=False)
        return z["states"], z["pools"]
    za = copy.copy(args)
    za.pool_per_class = args.corpus_pool
    states, pools = icp.build_full_corpus(Xtr, ytr, mu, sd, rest, orc, za)
    torch.save(dict(states=states, pools=pools), args.full_corpus)
    return states, pools


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=list(BASELINES) + FAMILIES + ABLATIONS
                    + ["trl_mlp", "trl_top", "trl_oracle", "corpus", "corpus_v2", "corpus_sched"])
    ap.add_argument("--log-budget", action="store_true")
    ap.add_argument("--value-cfg", default="tuned", choices=["tuned", "best16"])
    ap.add_argument("--composer", default="cluster", choices=["cluster", "fixed", "fixed_sa", "fl_sa"])
    ap.add_argument("--lam-fl", type=float, default=4.0)
    ap.add_argument("--typ-weight", type=float, default=-1.0,
                    help="weight of the typicality in the score of the composer (-1 = the tuned 0.5)")
    ap.add_argument("--fixed-mult", type=float, default=1.0)
    ap.add_argument("--extra-judges", action="store_true")
    ap.add_argument("--save-picks", action="store_true")
    ap.add_argument("--sa-per-pool", type=float, default=0.0)
    ap.add_argument("--fixed-k", type=int, default=1000)
    ap.add_argument("--switch-at", type=float, default=0)
    ap.add_argument("--train-episodes", type=int, default=0,
                    help="train the value model on this many training episodes (0 = the tuned 6)")
    ap.add_argument("--train-candidates", type=int, default=0,
                    help="candidates per state used to train the value model (0 = the tuned 10,000)")
    ap.add_argument("--switch-to", default="margin", choices=["margin", "value"])
    ap.add_argument("--lam3", type=float, default=0.0)
    ap.add_argument("--sa-per-item", type=int, default=0)
    ap.add_argument("--per-seed-model", action="store_true")
    ap.add_argument("--select-half-a", action="store_true")
    ap.add_argument("--val-set", default="ref", choices=["ref", "new"])
    ap.add_argument("--corpus-schedule", type=int, nargs="+",
                    default=[1, 2, 3, 5, 10, 20, 50, 100, 150, 200])
    ap.add_argument("--classes", type=int, nargs=2, default=None)
    ap.add_argument("--balanced-judge", action="store_true")
    ap.add_argument("--lt-ratio", type=float, default=0.0,
                    help="long-tailed pool: size of the largest over the smallest class (0 = off)")
    ap.add_argument("--lt-max", type=int, default=600, help="long-tailed pool: images of the largest class")
    ap.add_argument("--start", default="balanced", choices=["balanced", "random"],
                    help="starting set: one image per class, or the same number drawn at random")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--features", default="imagenet_features")
    ap.add_argument("--thumbs", default="imagenet_thumbs32")
    ap.add_argument("--corpus", default="results/inet_corpus_v2.npz")
    ap.add_argument("--full-corpus", default="results/inet_full_corpus.pt")
    ap.add_argument("--tag", default="vits14")
    ap.add_argument("--per-class", type=int, nargs="+",
                    default=[1, 2, 3, 5, 10, 20, 50, 100, 200, 300, 400])
    ap.add_argument("--pool-per-class", type=int, default=0)
    ap.add_argument("--C", type=float, default=0.03)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--sa-iters", type=int, default=50000)
    ap.add_argument("--lam1", type=float, default=0.0)
    ap.add_argument("--lam2", type=float, default=4.0)
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--val-episodes", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=9)
    ap.add_argument("--cand", type=int, default=10000)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--corpus-pool", type=int, default=100)
    ap.add_argument("--row-batch", type=int, default=1024)
    ap.add_argument("--max-epochs", type=int, default=30)
    ap.add_argument("--patience", type=int, default=5)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    t0 = time.time()
    Xtr, ytr, Xva, yva = ic.load_features(args.features)
    if args.classes:
        lo, hi = args.classes
        ktr, kva = (ytr >= lo) & (ytr < hi), (yva >= lo) & (yva < hi)
        Xtr, ytr, Xva, yva = Xtr[ktr], ytr[ktr] - lo, Xva[kva], yva[kva] - lo
    mu = torch.as_tensor(Xtr.mean(0, dtype=np.float64), device=DEV).float()
    sd = torch.as_tensor(Xtr.std(0, dtype=np.float64), device=DEV).float()
    A, Bh = ic.halves(ytr)
    orc = ic.sample_pool(A, ytr, 20, 7)
    rest = np.setdiff1d(A, orc)
    pool = Bh if args.pool_per_class == 0 else ic.sample_pool(
        Bh, ytr, args.pool_per_class, 100 + args.seed)
    rank = None
    if args.lt_ratio:
        pool, rank = ic.lt_pool(Bh, ytr, args.lt_max, args.lt_ratio, 100 + args.seed)
    val2 = None
    if args.select_half_a:
        cand = rest
        if args.val_set == "new":
            val2 = ic.sample_pool(rest, ytr, 20, 8)
            cand = np.setdiff1d(rest, val2)
        pool = cand if args.pool_per_class == 0 else ic.sample_pool(
            cand, ytr, args.pool_per_class, 900 + args.seed)
        Xva, yva = (Xtr[orc], ytr[orc]) if val2 is None else (Xtr[val2], ytr[val2])

    if args.method == "corpus":
        full_corpus(Xtr, ytr, mu, sd, rest, orc, args)
        print(f"  corpus saved [{time.time() - t0:.0f}s]", flush=True)
        return
    if args.method == "corpus_sched":
        if not os.path.exists(args.corpus):
            S, g, sid, eid = build_corpus_sched(Xtr, ytr, mu, sd, rest, orc, args, t0)
            np.savez(args.corpus, S=S, g=g, sid=sid, eid=eid)
        print(f"  {args.corpus} ready [{time.time() - t0:.0f}s]", flush=True)
        return
    if args.method == "corpus_v2":
        if not os.path.exists(args.corpus):
            za = copy.copy(args)
            za.pool_per_class, za.committee = args.corpus_pool, True
            za.batch = int(ytr.max()) + 1
            S, g, sid, eid = icp.build_corpus(Xtr, ytr, mu, sd, rest, orc, za)
            np.savez(args.corpus, S=S, g=g, sid=sid, eid=eid)
        print(f"  {args.corpus} ready [{time.time() - t0:.0f}s]", flush=True)
        return
    rho = float("nan")
    if args.method in BASELINES:
        chooser = BASELINES[args.method]
    elif args.method in ABLATIONS:
        kind = args.method[5:]

        def chooser(env, st, B, rng):
            S, cl, _ = sac.state(env, st, B, rng, lambda Z: Z[:, 0], [0])
            if kind == "random":
                raw = torch.as_tensor(rng.random(len(S)), device=DEV).float()
            elif kind == "margin":
                raw = -S[:, isg.ALL_NAMES.index("margin")].float()
            elif kind == "eqw":
                q = [isg.quantile(S[:, isg.ALL_NAMES.index(n)].float()) for n, _ in EQW]
                raw = torch.stack([x if sgn > 0 else 1 - x for x, (_, sgn) in zip(q, EQW)]).mean(0)
            else:
                raw = S[:, bd.TYP].float()
            return composer(st, B, rng, raw, S, cl, args, env=env)
    elif args.method == "trl_oracle":
        @torch.no_grad()
        def chooser(env, st, B, rng):
            S, cl, _ = sac.state(env, st, B, rng, lambda Z: Z[:, 0], [0])
            j = ic.Judge(env.pool.s.shape[1] - 1, env.K, C=args.C)
            j.W = st["W"]
            L = torch.as_tensor(st["lab"], device=DEV)
            raw = ig.influence_gains(j, env.pool.s[L], env.pool.s, env.y_pool, env.ref.s, env.y_ref).float()
            raw[~st["mask"]] = raw[st["mask"]].min()
            return composer(st, B, rng, raw, S, cl, args, env=env)
    elif args.method in ("trl_mlp", "trl_top"):
        z = np.load(args.corpus)
        corpus = (z["S"], z["g"], z["sid"], z["eid"])
        cfg = value_cfg(args)
        pred, cols, rho = bd.train(corpus, cfg, 7000 + (args.seed if args.per_seed_model else 0), args)
        print(f"  value model mlp ({len(cols)} signals, {args.value_cfg}) Spearman {rho:.3f}",
              flush=True)

        def chooser(env, st, B, rng):
            switched = args.switch_at and len(st["lab"]) / env.K >= args.switch_at
            if switched and args.switch_to == "margin":
                return ic.choose_margin(env, st, B, rng)
            S, cl, raw = sac.state(env, st, B, rng, pred, cols, cfg["cluster_mult"])
            if args.method == "trl_top" or switched:
                raw[~st["mask"]] = -float("inf")
                return raw.topk(B).indices.cpu().numpy()
            return composer(st, B, rng, raw, S, cl, args, cfg, env)
    else:
        fam = args.method[4:]
        states, pools = full_corpus(Xtr, ytr, mu, sd, rest, orc, args)
        th = vf.load_thumbs(args.thumbs, args.features) if fam == "cnn" else None
        ctxs = [vf.context(vf.normed(Xtr, p), None if th is None else th[p])
                for p in pools]
        va_eps = set(range(args.episodes - args.val_episodes, args.episodes))
        tr = [i for i, s in enumerate(states) if s["ep"] not in va_eps]
        va = [i for i, s in enumerate(states) if s["ep"] in va_eps]
        net, rho = vf.fit(vf.MODELS[fam](), states, ctxs, tr, va, args)
        del states, ctxs
        torch.cuda.empty_cache()
        print(f"  value model {fam} Spearman {rho:.3f}  [{time.time() - t0:.0f}s]",
              flush=True)

        @torch.no_grad()
        def chooser(env, st, B, rng):
            switched = args.switch_at and len(st["lab"]) / env.K >= args.switch_at
            if switched and args.switch_to == "margin":
                return ic.choose_margin(env, st, B, rng)
            if not hasattr(env, "ctx"):
                env.ctx = vf.context(env.pool.n, None if th is None else th[pool])
            S, cl, _ = sac.state(env, st, B, rng, lambda Z: Z[:, 0], [0])
            D = ic.state_signals(env, torch.as_tensor(st["lab"], device=DEV),
                                 st["P"], st["round_frac"])
            raw = vf.score(net, D.float(), env.ctx).float()
            if switched:
                raw[~st["mask"]] = -float("inf")
                return raw.topk(B).indices.cpu().numpy()
            return composer(st, B, rng, raw, S, cl, args, env=env)

    env = ic.Env(Xtr, ytr, Xva, yva, pool, mu, sd)
    env.judge_C, env.judge_iters = args.C, args.iters
    if val2 is not None or args.method == "trl_oracle":
        env.ref = ic.Views(Xtr[orc], mu, sd, need_n=False)
        env.y_ref = torch.as_tensor(ytr[orc], device=DEV)
    print(f"  {args.tag} {args.method} seed {args.seed}: pool {len(pool):,}  "
          f"[{time.time() - t0:.0f}s]", flush=True)
    res = run(env, chooser, args.per_class, args.seed, args.C, args.iters, t0,
              args.balanced_judge, args.log_budget, args.extra_judges, PICKS if args.save_picks else None,
              start=args.start, rank=rank)
    pd.DataFrame([dict(backbone=args.tag, method=args.method, seed=args.seed,
                       round=r, per_class=round(n / env.K, 2), acc=round(100 * a, 3),
                       seconds=round(s), acc_ref=round(100 * ar, 3), value_rho=round(rho, 4), **xj)
                  for r, (n, a, s, ar, xj) in enumerate(res)]).to_csv(
        f"results/curve_al_{args.tag}_{args.method}_s{args.seed}.csv", index=False)
    if PICKS:
        names = open(os.path.join(args.features, "train_names.txt")).read().split()
        rows = [dict(budget=b, pool_idx=int(i), train_idx=int(pool[i]), label=int(ytr[pool[i]]),
                     name=names[pool[i]] if not args.classes else "") for b, batch in PICKS for i in batch]
        pd.DataFrame(rows).to_csv(f"results/picks_{args.tag}_{args.method}_s{args.seed}.csv", index=False)
    if SA_LOG:
        pd.DataFrame(SA_LOG).to_csv(f"results/salog_{args.tag}_{args.method}_s{args.seed}.csv", index=False)
    if getattr(env, "uh_log", None):
        pd.DataFrame(env.uh_log).to_csv(f"results/uhlog_{args.tag}_{args.method}_s{args.seed}.csv", index=False)
    print(f"  done [{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
