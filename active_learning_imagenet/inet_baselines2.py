from __future__ import annotations

import numpy as np
import torch

import inet_core as ic

DEV = ic.DEV
N_NB = 100
PURITY = 0.95
KM_FACTOR = 10


def least_conf(env, st, B, rng):
    s = st["P"].max(1).values
    s[~st["mask"]] = float("inf")
    return s.topk(B, largest=False).indices.cpu().numpy()


@torch.no_grad()
def _graph(env, rng):
    Xn = env.pool.n
    N = len(Xn)
    nb, sm = [], []
    for i in range(0, N, 1024):
        s = (Xn[i:i + 1024] @ Xn.T).float()
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
        v, j = s.topk(N_NB, 1)
        nb.append(j)
        sm.append(v)
    nb, sm = torch.cat(nb), torch.cat(sm)
    pseudo = ic.kmeans(Xn, int(env.y_pool.max()) + 1, seed=int(rng.integers(1 << 31)))
    probe = torch.as_tensor(rng.choice(N, min(N, 20000), replace=False), device=DEV)
    same = pseudo[nb[probe]] == pseudo[probe][:, None]
    t_best = 1.0
    for t in np.arange(0.95, 0.0, -0.01):
        inside = sm[probe] >= t
        pure = (same | ~inside).all(1) & ~inside[:, -1]
        if float(pure.float().mean()) < PURITY:
            break
        t_best = float(t)
    valid = sm >= t_best
    src = torch.cat([torch.arange(N, device=DEV),
                     torch.arange(N, device=DEV)[:, None].expand_as(nb)[valid]])
    dst = torch.cat([torch.arange(N, device=DEV), nb[valid]])
    src, dst = src.cpu().numpy(), dst.cpu().numpy()
    o = np.argsort(src, kind="stable")
    optr = np.searchsorted(src[o], np.arange(N + 1))
    r = np.argsort(dst, kind="stable")
    rptr = np.searchsorted(dst[r], np.arange(N + 1))
    print(f"    probcover: cosine radius {1 - t_best:.2f}, "
          f"mean ball {len(src) / N:.1f}", flush=True)
    return dict(out=dst[o], optr=optr, rev=src[r], rptr=rptr, src=src, dst=dst)


def probcover(env, st, B, rng):
    if not hasattr(env, "pc"):
        env.pc = _graph(env, rng)
    g = env.pc
    N = len(g["optr"]) - 1
    lab = np.asarray(st["lab"])
    covered = np.zeros(N, bool)
    covered[g["dst"][np.isin(g["src"], lab)]] = True
    deg = np.bincount(g["src"], weights=~covered[g["dst"]], minlength=N)
    deg = deg + 0.5 * rng.random(N)
    deg[lab] = -np.inf
    picked = []
    while len(picked) < B:
        x = int(np.argmax(deg))
        if deg[x] < 1:
            break
        picked.append(x)
        deg[x] = -np.inf
        ball = g["out"][g["optr"][x]:g["optr"][x + 1]]
        new = ball[~covered[ball]]
        covered[new] = True
        if len(new):
            z = np.concatenate([g["rev"][g["rptr"][y]:g["rptr"][y + 1]] for y in new])
            np.subtract.at(deg, z, 1.0)
    if len(picked) < B:
        free = np.setdiff1d(np.where(st["mask"].cpu().numpy())[0], picked)
        picked += rng.choice(free, B - len(picked), replace=False).tolist()
    return np.array(picked)


def cluster_margin(env, st, B, rng):
    if not hasattr(env, "cm"):
        K = 10 * (int(env.y_pool.max()) + 1)
        env.cm = ic.kmeans(env.pool.n, K, seed=int(rng.integers(1 << 31))).cpu().numpy()
    top2 = st["P"].topk(2, 1).values
    m = top2[:, 0] - top2[:, 1]
    m[~st["mask"]] = float("inf")
    km = min(KM_FACTOR * B, int(st["mask"].sum()))
    idx = m.topk(km, largest=False).indices.cpu().numpy()
    idx = idx[rng.permutation(len(idx))]
    c = env.cm[idx]
    o = np.argsort(c, kind="stable")
    cs = c[o]
    first = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1]
    size = np.diff(np.r_[first, len(cs)])
    grp = np.repeat(np.arange(len(first)), size)
    rank = np.arange(len(cs)) - first[grp]
    key = np.lexsort((cs, size[grp], rank))
    return idx[o][key[:B]]


def strat_random(env, st, B, rng):
    y = env.y_pool.cpu().numpy()
    free = st["mask"].cpu().numpy()
    K = int(y.max()) + 1
    picked = []
    for c in range(K):
        cand = np.where(free & (y == c))[0]
        picked += rng.choice(cand, min(B // K, len(cand)), replace=False).tolist()
    if len(picked) < B:
        rest = np.setdiff1d(np.where(free)[0], picked)
        picked += rng.choice(rest, B - len(picked), replace=False).tolist()
    return np.array(picked)


def balanced_margin(env, st, B, rng):
    top2 = st["P"].topk(2, 1).values
    m = (top2[:, 0] - top2[:, 1]).cpu().numpy()
    pred = st["P"].argmax(1).cpu().numpy()
    idx = np.where(st["mask"].cpu().numpy())[0]
    o = idx[np.lexsort((m[idx], pred[idx]))]
    c = pred[o]
    first = np.r_[0, np.flatnonzero(c[1:] != c[:-1]) + 1]
    rank = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)]))
    return o[np.lexsort((m[o], rank))][:B]


HERD_SIGMA = 1.0
TAUS = np.logspace(-1, 1, 21)
ECE_BINS = 15
DUP = 1e-4


def _kern(S, denom):
    return torch.exp((2 * S.float() - 2) / denom)


def _xf(env):
    if not hasattr(env, "herd_x"):
        env.herd_x = torch.nn.functional.normalize(env.pool.n.float(), dim=1)
    return env.herd_x


@torch.no_grad()
def _herd_init(Xn, lab, w, denom):
    N = len(Xn)
    XL = Xn[torch.as_tensor(lab, device=DEV)]
    step = max(64, int(2e8 // len(XL)))
    k = torch.cat([_kern((Xn[i:i + step] @ XL.T).float().max(1).values, denom) for i in range(0, N, step)])
    G = torch.zeros(N, device=DEV)
    live = torch.where((w > 0) & (k < 1))[0]
    step = max(64, int(2e8 // N))
    for i in range(0, len(live), step):
        r = live[i:i + step]
        G += (w[r, None] * (_kern(Xn[r] @ Xn.T, denom) - k[r, None]).clamp_min(0)).sum(0)
    return k, G


@torch.no_grad()
def _herd_pick(Xn, k, G, w, mask, B, denom):
    N = len(Xn)
    step = max(64, int(2e8 // N))
    G[~mask] = -float("inf")
    picked = []
    for _ in range(B):
        c = int(G.argmax())
        picked.append(c)
        kc = _kern(Xn @ Xn[c], denom)
        A = torch.where(kc > k)[0]
        for i in range(0, len(A), step):
            a = A[i:i + step]
            K = _kern(Xn[a] @ Xn.T, denom)
            G += (w[a, None] * ((K - kc[a, None]).clamp_min(0) - (K - k[a, None]).clamp_min(0))).sum(0)
        k[A] = kc[A]
        G[c] = -float("inf")
    return np.array(picked)


def _jitter(G, rng):
    g = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 31)))
    return G * (1 + 1e-6 * torch.rand(len(G), generator=g).to(DEV))


def maxherding(env, st, B, rng):
    Xn, lab = _xf(env), np.asarray(st["lab"])
    denom = 2 * HERD_SIGMA ** 2
    c = getattr(env, "mh", None)
    if c is None or not np.array_equal(c["lab"], lab):
        w = torch.ones(len(Xn), device=DEV)
        k, G = _herd_init(Xn, lab, w, denom)
        c = dict(k=k, G=_jitter(G, rng), w=w)
    picked = _herd_pick(Xn, c["k"], c["G"], c["w"], st["mask"], B, denom)
    env.mh = dict(c, lab=np.concatenate([lab, picked]))
    return picked


@torch.no_grad()
def _ece(logits, y, tau):
    conf, pred = torch.softmax(logits / tau, 1).max(1)
    hit = (pred == y).float()
    b = (conf * ECE_BINS).long().clamp(max=ECE_BINS - 1)
    n = torch.bincount(b, minlength=ECE_BINS).float()
    gap = (torch.bincount(b, weights=hit, minlength=ECE_BINS) - torch.bincount(b, weights=conf, minlength=ECE_BINS)).abs()
    return float(gap.sum() / n.sum())


def _temperature(env, st, rng):
    Xs, lab = env.pool.s, np.asarray(st["lab"])
    p = rng.permutation(len(lab))
    tr, va = (torch.as_tensor(lab[q], device=DEV) for q in (p[:len(lab) // 2], p[len(lab) // 2:]))
    j = ic.Judge(Xs.shape[1] - 1, env.K, C=getattr(env, "judge_C", 1.0))
    j.fit(Xs[tr], env.y_pool[tr], max_iter=getattr(env, "judge_iters", 100))
    with torch.no_grad():
        logits = Xs[va] @ j.W
    e = [_ece(logits, env.y_pool[va], float(t)) for t in TAUS]
    return float(TAUS[int(np.argmin(e))])


def uherding(env, st, B, rng):
    Xn, Xs = _xf(env), env.pool.s
    tau = _temperature(env, st, rng)
    with torch.no_grad():
        XL = Xn[torch.as_tensor(st["lab"], device=DEV)]
        step, smax = max(64, int(2e8 // len(XL))), -1.0
        for i in range(0, len(XL), step):
            s = (XL[i:i + step] @ XL.T).float()
            s[s > 1 - DUP] = -1
            smax = max(smax, float(s.max()))
        sigma = float(np.sqrt(2 - 2 * smax))
        top2 = torch.cat([torch.softmax((Xs[i:i + 50000] @ st["W"]) / tau, 1).topk(2, 1).values
                          for i in range(0, len(Xs), 50000)])
        w = (1 - (top2[:, 0] - top2[:, 1])) * st["mask"].float()
        k, G = _herd_init(Xn, st["lab"], w, sigma ** 2)
        picked = _herd_pick(Xn, k, _jitter(G, rng), w, st["mask"], B, sigma ** 2)
    env.__dict__.setdefault("uh_log", []).append(dict(labelled=len(st["lab"]), tau=round(tau, 3), sigma=round(sigma, 4)))
    print(f"    uherding: temperature {tau:.2f}, sigma {sigma:.3f}", flush=True)
    return picked


EXTRA = {"least_conf": least_conf, "probcover": probcover,
         "cluster_margin": cluster_margin, "strat_random": strat_random,
         "balanced_margin": balanced_margin, "maxherding": maxherding, "uherding": uherding}
