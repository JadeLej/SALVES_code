from __future__ import annotations

import time

import numpy as np
import torch

import inet_core as ic
import inet_gain as ig
import inet_signals as isg

DEV = ic.DEV


def build_corpus(Xtr, ytr, mu, sd, rest, orc, args):
    S_all, g_all, sid, eid = [], [], [], []
    t0 = time.time()
    for e in range(args.episodes):
        if getattr(args, "lt_ratio", 0):
            pidx, _ = ic.lt_pool(rest, ytr, args.lt_max, args.lt_ratio, 300 + e)
        else:
            pidx = ic.sample_pool(rest, ytr, args.pool_per_class, 300 + e)
        env = ic.Env(Xtr, ytr, Xtr[orc], ytr[orc], pidx, mu, sd)
        geo = isg.PoolGeometry(env)
        rng = np.random.default_rng(1000 + e)
        y = env.y_pool.cpu().numpy()
        if getattr(args, "start", "balanced") == "random":
            lab = rng.choice(len(y), len(np.unique(y)), replace=False)
        else:
            lab = np.concatenate([rng.choice(np.where(y == c)[0], 1,
                                             replace=False) for c in np.unique(y)])
        judge = ic.Judge(env.pool.s.shape[1] - 1, env.K)
        prev = None
        for r in range(args.rounds):
            L = torch.as_tensor(lab, device=DEV)
            judge.fit(env.pool.s[L], env.y_pool[L])
            P = judge.proba(env.pool.s)
            cl = isg.kmeans_with_centres(env.pool.n, len(lab) + args.batch,
                                         seed=1000 * e + r)
            S, prev = isg.state_signals_v2(env, geo, lab, P, judge.W,
                                           r / args.rounds, cl, prev,
                                           committee=args.committee,
                                           seed=1000 * e + r)
            unl = torch.where(ic.unlabelled_mask(len(y), lab))[0]
            cand = unl[torch.as_tensor(rng.choice(
                len(unl), min(args.cand, len(unl)), replace=False),
                device=DEV)]
            g = ig.influence_gains(judge, env.pool.s[L], env.pool.s[cand],
                                   env.y_pool[cand], env.val.s, env.y_val)
            g = (g - g.mean()) / g.std().clamp_min(1e-12)
            S_all.append(S[cand].cpu().numpy().astype(np.float32))
            g_all.append(g.cpu().numpy().astype(np.float32))
            sid.append(np.full(len(cand), e * 100 + r))
            eid.append(np.full(len(cand), e))
            nxt = unl[torch.as_tensor(rng.choice(len(unl), args.batch,
                                                 replace=False), device=DEV)]
            lab = np.concatenate([lab, nxt.cpu().numpy()])
        print(f"  corpus episode {e}  [{time.time()-t0:.0f}s]", flush=True)
    return (np.concatenate(S_all), np.concatenate(g_all),
            np.concatenate(sid), np.concatenate(eid))


def build_full_corpus(Xtr, ytr, mu, sd, rest, orc, args):
    states = []
    pools = []
    for e in range(args.episodes):
        pidx = ic.sample_pool(rest, ytr, args.pool_per_class, 300 + e)
        pools.append(pidx)
        env = ic.Env(Xtr, ytr, Xtr[orc], ytr[orc], pidx, mu, sd)
        rng = np.random.default_rng(1000 + e)
        y = env.y_pool.cpu().numpy()
        lab = np.concatenate([rng.choice(np.where(y == c)[0], 1,
                                         replace=False) for c in np.unique(y)])
        judge = ic.Judge(env.pool.s.shape[1] - 1, env.K)
        for r in range(args.rounds):
            L = torch.as_tensor(lab, device=DEV)
            judge.fit(env.pool.s[L], env.y_pool[L])
            P = judge.proba(env.pool.s)
            D = ic.state_signals(env, L, P, r / args.rounds)
            unl = torch.where(ic.unlabelled_mask(len(y), lab))[0]
            cand = unl[torch.as_tensor(rng.choice(
                len(unl), min(args.cand, len(unl)), replace=False),
                device=DEV)]
            g = ig.influence_gains(judge, env.pool.s[L], env.pool.s[cand],
                                   env.y_pool[cand], env.val.s, env.y_val)
            g = (g - g.mean()) / g.std().clamp_min(1e-12)
            states.append(dict(ep=e, D=D.cpu().numpy().astype(np.float16),
                               cand=cand.cpu().numpy(),
                               g=g.cpu().numpy().astype(np.float32)))
            nxt = unl[torch.as_tensor(rng.choice(len(unl), args.batch,
                                                 replace=False), device=DEV)]
            lab = np.concatenate([lab, nxt.cpu().numpy()])
        print(f"  full corpus episode {e}", flush=True)
    return states, pools
