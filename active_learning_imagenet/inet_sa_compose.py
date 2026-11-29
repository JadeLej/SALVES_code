from __future__ import annotations

import math

import numpy as np
import torch

import inet_core as ic
import inet_signals as isg

K_NN = 50
DEV = ic.DEV


def _cooling(deltas, iters, end=0.01):
    d = [abs(x) for x in deltas if x != 0]
    return (float(np.median(d)) if d else 1e-3), end ** (1.0 / max(iters, 1))


def fixed_sa(score, cl, mask, B, iters, rng):
    score, cl, free = score.cpu().numpy(), cl.cpu().numpy(), mask.cpu().numpy()
    idx = np.where(free)[0]
    o = np.argsort(cl[idx], kind="stable")
    mem = idx[o]
    K = int(cl.max()) + 1
    starts = np.searchsorted(cl[mem], np.arange(K + 1))
    ne = np.where(starts[1:] > starts[:-1])[0]
    size = starts[ne + 1] - starts[ne]
    cur = mem[starts[ne] + (rng.random(len(ne)) * size).astype(int)]
    sm = score[mem]
    cs = np.concatenate([[0.0], np.cumsum((sm - sm.min() + 1e-6) ** 16)])

    def propose():
        p = int(rng.integers(len(ne)))
        a, b = starts[ne[p]], starts[ne[p] + 1]
        if rng.random() < 0.5:
            return p, int(mem[a + rng.integers(b - a)])
        u = cs[a] + rng.random() * (cs[b] - cs[a])
        return p, int(mem[min(max(np.searchsorted(cs, u, side="right") - 1, a), b - 1)])

    T, alpha = _cooling([score[y] - score[cur[p]] for p, y in (propose() for _ in range(200))], iters, 1e-4)
    J0 = float(score[cur].sum()) / B
    acc = 0
    for _ in range(iters):
        p, y = propose()
        d = score[y] - score[cur[p]]
        if d >= 0 or rng.random() < math.exp(d / T):
            cur[p] = y
            acc += 1
        T *= alpha
    best_in = np.maximum.reduceat(score[mem], starts[ne])
    match = float(np.mean(score[cur] >= best_in - 1e-12))
    picks = cur[np.argsort(-score[cur])][:B]
    if len(picks) < B:
        rest = np.setdiff1d(idx, picks)
        picks = np.concatenate([picks, rest[np.argsort(-score[rest])][:B - len(picks)]])
    return picks, dict(J_start=J0, J_best=float(score[picks].sum()) / B, accept=acc / max(iters, 1),
                       cluster_optimum=match)


@torch.no_grad()
def knn_graph(Xn, k=K_NN, chunk=2048):
    nb, sm = [], []
    for i in range(0, len(Xn), chunk):
        s = (Xn[i:i + chunk] @ Xn.T).float()
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
        v, j = s.topk(k, 1)
        nb.append(j.cpu())
        sm.append(v.clamp_min(0).cpu())
    nbr, sim = torch.cat(nb).numpy(), torch.cat(sm).numpy().astype(np.float32)
    N = len(nbr)
    src = np.repeat(np.arange(N), k)
    o = np.argsort(nbr.ravel(), kind="stable")
    rptr = np.searchsorted(nbr.ravel()[o], np.arange(N + 1))
    return nbr, sim, src[o], rptr


def fl_sa(score, S0, mask, B, lam, iters, rng, env):
    if not hasattr(env, "fl_graph"):
        env.fl_graph = knn_graph(env.pool.n)
    nbr, sim, ridx, rptr = env.fl_graph
    score, free = score.cpu().numpy(), mask.cpu().numpy()
    N = len(nbr)
    w = free.astype(np.float64)
    coef = lam * B / max(w.sum(), 1.0)
    S = np.array(S0, dtype=np.int64)
    inS = np.zeros(N, bool)
    inS[S] = True

    def cov(js):
        return np.maximum(inS[js].astype(np.float32), (sim[js] * inS[nbr[js]]).max(1))

    c = cov(np.arange(N))
    unl = np.where(free)[0]
    wv = np.maximum(score[unl], 0) + 1e-6
    cw = np.cumsum(wv) / wv.sum()

    def propose():
        k = int(rng.integers(B))
        x = S[k]
        y = int(nbr[x, rng.integers(nbr.shape[1])]) if rng.random() < 0.5 else \
            int(unl[min(np.searchsorted(cw, rng.random()), len(unl) - 1)])
        return k, x, y

    def delta(x, y):
        aff = np.unique(np.concatenate([[x, y], ridx[rptr[x]:rptr[x + 1]], ridx[rptr[y]:rptr[y + 1]]]))
        inS[x], inS[y] = False, True
        cn = cov(aff)
        inS[x], inS[y] = True, False
        return (score[y] - score[x] + coef * float((w[aff] * (cn - c[aff])).sum())) / B, aff

    ok = lambda y: free[y] and not inS[y]
    probes = []
    for _ in range(200):
        k, x, y = propose()
        if ok(y):
            probes.append(delta(x, y)[0])
    T, alpha = _cooling(probes, iters)
    cur = (float(score[S].sum()) + coef * float((w * c).sum())) / B
    J0, best, bestJ, acc = cur, S.copy(), cur, 0
    for _ in range(iters):
        k, x, y = propose()
        if ok(y):
            dJ, aff = delta(x, y)
            if dJ >= 0 or rng.random() < math.exp(dJ / T):
                inS[x], inS[y] = False, True
                c[aff] = cov(aff)
                S[k] = y
                cur += dJ
                acc += 1
                if cur > bestJ:
                    best, bestJ = S.copy(), cur
        T *= alpha
    return best, dict(J_start=J0, J_best=bestJ, accept=acc / max(iters, 1), changed=float(np.mean(~np.isin(best, S0))))


def state(env, st, B, rng, predict, cols, mult=1.0):
    if not hasattr(env, "geo"):
        env.geo = isg.PoolGeometry(env)
    if st["round_frac"] == 0:
        env.prev_pred = None
    K = max(2, int(round(mult * (len(st["lab"]) + B))))
    cl = isg.kmeans_with_centres(env.pool.n, K, seed=int(rng.integers(1 << 31)))
    S, env.prev_pred = isg.state_signals_v2(
        env, env.geo, st["lab"], st["P"], st["W"], st["round_frac"], cl,
        env.prev_pred, seed=int(rng.integers(1 << 31)))
    raw = predict(S[:, torch.as_tensor(cols, device=DEV)]).float()
    return S, cl, raw


def sa_refine(v, typ, cl, mask, lab, S0, lam1, lam2, iters, rng, pred=None, lab_y=None, lam3=0.0):
    v, typ, cl = (x.cpu().numpy() for x in (v, typ, cl))
    use3 = bool(lam3) and pred is not None
    unl = np.where(mask.cpu().numpy())[0]
    K = int(cl.max()) + 1
    covered = np.zeros(K, bool)
    covered[cl[lab]] = True
    order = np.argsort(cl[unl], kind="stable")
    members = unl[order]
    starts = np.searchsorted(cl[members], np.arange(K + 1))
    S = np.array(S0, dtype=np.int64)
    B = len(S)
    chosen = np.zeros(len(v), bool)
    chosen[S] = True
    cnt = np.bincount(cl[S], minlength=K)
    sv, st_, cov = v[S].sum(), typ[S].sum(), int(((cnt > 0) & ~covered).sum())
    bal = 0.0
    if use3:
        Kp = int(max(pred.max(), np.max(lab_y))) + 1
        n3 = (np.bincount(lab_y, minlength=Kp) + np.bincount(pred[S], minlength=Kp)).astype(np.int64)
        bal = -float((n3.astype(np.float64) ** 2).sum())

    def J(a, b, c, e=0.0):
        return (a + lam1 * b + lam2 * c + lam3 * e) / B

    w = np.maximum(v[unl], 0) + 1e-6
    cw = np.cumsum(w) / w.sum()

    def delta(k, y):
        x = S[k]
        cx, cy = cl[x], cl[y]
        dc = 0
        if cx != cy:
            dc -= (cnt[cx] == 1 and not covered[cx])
            dc += (cnt[cy] == 0 and not covered[cy])
        de = 0.0
        if use3 and pred[x] != pred[y]:
            de = 2.0 * (n3[pred[x]] - n3[pred[y]] - 1)
        return v[y] - v[x], typ[y] - typ[x], dc, de

    def propose():
        k = int(rng.integers(B))
        if rng.random() < 0.5:
            c = cl[S[k]]
            a, b = starts[c], starts[c + 1]
            y = int(members[a + rng.integers(b - a)]) if b > a else -1
        else:
            y = int(unl[min(np.searchsorted(cw, rng.random()), len(unl) - 1)])
        return k, y

    probes = []
    for _ in range(200):
        k, y = propose()
        if y >= 0 and not chosen[y]:
            dv, dt, dc, de = delta(k, y)
            d = abs(J(dv, dt, dc, de))
            if d > 0:
                probes.append(d)
    T = float(np.median(probes)) if probes else 1e-3
    alpha = 0.01 ** (1.0 / max(iters, 1))
    cur = float(J(sv, st_, cov, bal))
    J0 = cur
    best, bestJ, acc = S.copy(), cur, 0
    for _ in range(iters):
        k, y = propose()
        if y >= 0 and not chosen[y]:
            dv, dt, dc, de = delta(k, y)
            dJ = J(dv, dt, dc, de)
            if dJ >= 0 or rng.random() < math.exp(dJ / T):
                x = S[k]
                cnt[cl[x]] -= 1
                cnt[cl[y]] += 1
                if use3:
                    n3[pred[x]] -= 1
                    n3[pred[y]] += 1
                chosen[x], chosen[y] = False, True
                S[k] = y
                sv, st_, cov = sv + dv, st_ + dt, cov + dc
                cur += dJ
                acc += 1
                if cur > bestJ:
                    best, bestJ = S.copy(), cur
        T *= alpha
    return best, J0, bestJ, acc / max(iters, 1)
