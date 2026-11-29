from __future__ import annotations

import torch


@torch.no_grad()
def hvp(W, Xs, P, V, C=1.0):
    Z = Xs @ V
    PZ = P * Z
    R = PZ - P * PZ.sum(1, keepdim=True)
    out = Xs.T @ R
    out[:-1] += V[:-1] / C
    return out


@torch.no_grad()
def val_grad(W, Xv, yv):
    P = torch.softmax(Xv @ W, 1)
    P[torch.arange(len(yv)), yv] -= 1
    return Xv.T @ P / len(yv)


@torch.no_grad()
def cg_solve(W, Xs, P, b, iters=100, tol=1e-6, C=1.0):
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rs = (r * r).sum()
    b2 = rs.clone()
    for _ in range(iters):
        Ap = hvp(W, Xs, P, p, C)
        a = rs / (p * Ap).sum()
        x += a * p
        r -= a * Ap
        rs_new = (r * r).sum()
        if rs_new < tol * tol * b2:
            break
        p = r + rs_new / rs * p
        rs = rs_new
    return x


@torch.no_grad()
def influence_gains(judge, Xs_lab, Xs_cand, y_cand, Xs_val, y_val):
    W = judge.W
    P_lab = torch.softmax(Xs_lab @ W, 1)
    V = cg_solve(W, Xs_lab, P_lab, val_grad(W, Xs_val, y_val), C=judge.C)
    out = []
    for i in range(0, len(Xs_cand), 20000):
        Xc = Xs_cand[i:i + 20000]
        Pc = torch.softmax(Xc @ W, 1)
        Pc[torch.arange(len(Xc)), y_cand[i:i + 20000]] -= 1
        out.append(((Xc @ V) * Pc).sum(1))
    return torch.cat(out)
