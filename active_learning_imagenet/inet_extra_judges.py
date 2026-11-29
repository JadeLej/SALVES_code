from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

import inet_core as ic
import inet_sa_compose as sac

DEV = ic.DEV
K_LP, GAMMA, ALPHA, STEPS = 20, 3.0, 0.99, 30


def _acc(pred, y):
    return round(100.0 * float((pred == y).float().mean()), 3)


@torch.no_grad()
def proto(env, L):
    y = env.y_pool[L]
    P = torch.zeros(env.K, env.pool.n.shape[1], device=DEV).index_add_(0, y, env.pool.n[L].float())
    P = torch.nn.functional.normalize(P, dim=1)
    pred = torch.cat([(env.val.n[i:i + 8192].float() @ P.T).argmax(1) for i in range(0, len(env.y_val), 8192)])
    return _acc(pred, env.y_val)


@torch.no_grad()
def knn(env, L, k=20, temp=0.07):
    XL, y = env.pool.n[L], env.y_pool[L]
    k = min(k, len(L))
    out = []
    for i in range(0, len(env.y_val), 4096):
        v, j = (env.val.n[i:i + 4096] @ XL.T).float().topk(k, 1)
        votes = torch.zeros(len(v), env.K, device=DEV).scatter_add_(1, y[j], torch.exp(v / temp))
        out.append(votes.argmax(1))
    return _acc(torch.cat(out), env.y_val)


def mlp(env, L, seed):
    torch.manual_seed(seed)
    X, y = env.pool.s[L][:, :-1], env.y_pool[L]
    d = X.shape[1]
    net = nn.Sequential(nn.Linear(d, 1024), nn.ReLU(), nn.Linear(1024, env.K)).to(DEV)
    bs = min(1024, len(y))
    steps = int(np.clip(50 * math.ceil(len(y) / bs), 200, 3000))
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    g = torch.Generator(device="cpu").manual_seed(seed)
    for _ in range(steps):
        b = torch.randint(len(y), (bs,), generator=g).to(DEV)
        loss = nn.functional.cross_entropy(net(X[b]), y[b])
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        pred = torch.cat([net(env.val.s[i:i + 16384, :-1]).argmax(1) for i in range(0, len(env.y_val), 16384)])
    return _acc(pred, env.y_val)


@torch.no_grad()
def _lp_setup(env):
    if not hasattr(env, "fl_graph"):
        env.fl_graph = sac.knn_graph(env.pool.n)
    nbr, sim = env.fl_graph[0][:, :K_LP], env.fl_graph[1][:, :K_LP]
    N = len(nbr)
    r = torch.arange(N, device=DEV).repeat_interleave(K_LP)
    c = torch.as_tensor(nbr.reshape(-1), device=DEV)
    w = torch.as_tensor(sim.reshape(-1), device=DEV).float().clamp_min(0) ** GAMMA
    W = torch.sparse_coo_tensor(torch.stack([torch.cat([r, c]), torch.cat([c, r])]), torch.cat([w, w]), (N, N)).coalesce()
    i, v = W.indices(), W.values()
    deg = torch.zeros(N, device=DEV).index_add_(0, i[0], v).clamp_min(1e-12)
    env.lp_S = torch.sparse_coo_tensor(i, v / torch.sqrt(deg[i[0]] * deg[i[1]]), (N, N)).coalesce().to_sparse_csr()
    idx, sm = [], []
    for a in range(0, len(env.y_val), 2048):
        s, j = (env.val.n[a:a + 2048] @ env.pool.n.T).float().topk(K_LP, 1)
        idx.append(j)
        sm.append(s.clamp_min(0) ** GAMMA)
    env.lp_test = (torch.cat(idx), torch.cat(sm))


@torch.no_grad()
def lp(env, L):
    if not hasattr(env, "lp_S"):
        _lp_setup(env)
    y = env.y_pool[L]
    cnt = torch.bincount(y, minlength=env.K).float().clamp_min(1)
    F = torch.zeros(len(env.y_pool), env.K, device=DEV)
    for _ in range(STEPS):
        F = ALPHA * (env.lp_S @ F)
        F[L, y] += (1 - ALPHA) / cnt[y]
    idx, w = env.lp_test
    pred = torch.cat([(F[idx[a:a + 2000]] * w[a:a + 2000, :, None]).sum(1).argmax(1)
                      for a in range(0, len(idx), 2000)])
    del F
    return _acc(pred, env.y_val)


def evaluate(env, lab, seed):
    L = torch.as_tensor(lab, device=DEV)
    return dict(acc_proto=proto(env, L), acc_knn=knn(env, L), acc_mlp=mlp(env, L, seed), acc_lp=lp(env, L))
