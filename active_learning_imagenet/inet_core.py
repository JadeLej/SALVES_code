from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load_features(path):
    f = {s: np.load(os.path.join(path, f"{s}_feats.npy"))
         for s in ("train", "val")}
    y = {s: np.load(os.path.join(path, f"{s}_labels.npy")).astype(np.int64)
         for s in ("train", "val")}
    return f["train"], y["train"], f["val"], y["val"]


def halves(y, seed=0):
    rng = np.random.default_rng(seed)
    A, B = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        A.append(idx[: len(idx) // 2])
        B.append(idx[len(idx) // 2:])
    return np.concatenate(A), np.concatenate(B)


def sample_pool(idx, y, per_class, seed):
    rng = np.random.default_rng(seed)
    out = []
    for c in np.unique(y[idx]):
        cand = idx[y[idx] == c]
        out.append(rng.choice(cand, min(per_class, len(cand)), replace=False))
    return np.concatenate(out)


def lt_pool(idx, y, n_max, ratio, seed):
    rng = np.random.default_rng(seed)
    cls = np.unique(y[idx])
    order = rng.permutation(cls)
    rank = np.zeros(int(cls.max()) + 1, dtype=int)
    out = []
    for r, c in enumerate(order):
        cand = idx[y[idx] == c]
        n = max(1, int(round(n_max * ratio ** (-r / max(len(cls) - 1, 1)))))
        out.append(rng.choice(cand, min(n, len(cand)), replace=False))
        rank[c] = r
    return np.concatenate(out), rank


class Views:
    def __init__(self, X16, mu, sd, need_n=True, chunk=100000):
        N, d = X16.shape
        self.s = torch.ones(N, d + 1, device=DEV)
        self.n = torch.empty(N, d, dtype=torch.float16, device=DEV) \
            if need_n else None
        for i in range(0, N, chunk):
            X = torch.as_tensor(X16[i:i + chunk], device=DEV).float()
            self.s[i:i + chunk, :d] = (X - mu) / sd
            if need_n:
                self.n[i:i + chunk] = F.normalize(X, dim=1).half()


class Judge:
    def __init__(self, d, K, C=1.0):
        self.W = torch.zeros(d + 1, K, device=DEV)
        self.C = C

    def fit(self, Xs, y, max_iter=100, chunk=100000, weight=None):
        W = self.W.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([W], lr=1, max_iter=max_iter,
                                history_size=20,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            total = 0.5 / self.C * (W[:-1] ** 2).sum()
            total.backward()
            total = float(total)
            for i in range(0, len(Xs), chunk):
                loss = F.cross_entropy(Xs[i:i + chunk] @ W, y[i:i + chunk],
                                       weight=weight, reduction="sum")
                loss.backward()
                total += float(loss)
            return torch.tensor(total, device=DEV)

        opt.step(closure)
        self.W = W.detach()
        return self

    @torch.no_grad()
    def proba(self, Xs, chunk=50000):
        return torch.cat([torch.softmax(Xs[i:i + chunk] @ self.W, 1)
                          for i in range(0, len(Xs), chunk)])

    @torch.no_grad()
    def accuracy(self, Xs, y, chunk=50000):
        hits = sum(int(((Xs[i:i + chunk] @ self.W).argmax(1)
                        == y[i:i + chunk]).sum())
                   for i in range(0, len(Xs), chunk))
        return hits / len(y)


@torch.no_grad()
def min_cos_dist(Qn, Rn, chunk=8192):
    out = []
    for i in range(0, len(Qn), chunk):
        out.append(1 - (Qn[i:i + chunk] @ Rn.T).float().max(1).values)
    return torch.cat(out)


@torch.no_grad()
def knn_density(Xn, k=10, chunk=1024):
    out = []
    for i in range(0, len(Xn), chunk):
        s = (Xn[i:i + chunk] @ Xn.T).float()
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
        out.append(1 - s.topk(k, 1).values.mean(1))
    return torch.cat(out)


def quantile(v):
    r = torch.argsort(torch.argsort(v))
    return r.float() / max(len(v) - 1, 1)


@torch.no_grad()
def state_signals(env, lab, P, round_frac):
    top2 = P.topk(2, 1).values
    ent = -(P * torch.log(P + 1e-12)).sum(1)
    margin = top2[:, 0] - top2[:, 1]
    dist_lab = min_cos_dist(env.pool.n, env.pool.n[lab])
    n = len(P)
    return torch.stack([
        quantile(ent), quantile(margin), quantile(dist_lab),
        quantile(env.density), top2[:, 0],
        torch.full((n,), len(lab) / n, device=DEV),
        torch.full((n,), round_frac, device=DEV)], 1)


def unlabelled_mask(n, lab):
    m = torch.ones(n, dtype=torch.bool, device=DEV)
    m[torch.as_tensor(lab, device=DEV)] = False
    return m


def choose_random(env, st, B, rng):
    cand = np.where(st["mask"].cpu().numpy())[0]
    return rng.choice(cand, B, replace=False)


def choose_margin(env, st, B, rng):
    top2 = st["P"].topk(2, 1).values
    s = top2[:, 0] - top2[:, 1]
    s[~st["mask"]] = float("inf")
    return s.topk(B, largest=False).indices.cpu().numpy()


def choose_entropy(env, st, B, rng):
    P = st["P"]
    s = -(P * torch.log(P + 1e-12)).sum(1)
    s[~st["mask"]] = -float("inf")
    return s.topk(B).indices.cpu().numpy()


@torch.no_grad()
def choose_kcenter(env, st, B, rng):
    Xn = env.pool.n
    d = min_cos_dist(Xn, Xn[torch.as_tensor(st["lab"], device=DEV)])
    d[~st["mask"]] = -1
    picked = []
    for _ in range(B):
        i = int(d.argmax())
        picked.append(i)
        d = torch.minimum(d, 1 - (Xn @ Xn[i]).float())
        d[i] = -1
    return np.array(picked)


@torch.no_grad()
def choose_badge(env, st, B, rng):
    P, Xs = st["P"], env.pool.s
    A = P.clone()
    A[torch.arange(len(P)), P.argmax(1)] -= 1
    na, nx = (A * A).sum(1), (Xs * Xs).sum(1)
    norm = na * nx
    gen = torch.Generator(device="cpu").manual_seed(int(rng.integers(1 << 31)))
    cand = st["mask"].clone()
    first = int(torch.where(cand, norm, torch.zeros_like(norm)).argmax())
    picked, d2 = [first], None
    for _ in range(B - 1):
        c = picked[-1]
        dc = (norm + norm[c] - 2 * (A @ A[c]) * (Xs @ Xs[c])).clamp_min(0)
        d2 = dc if d2 is None else torch.minimum(d2, dc)
        w = torch.where(cand, d2, torch.zeros_like(d2))
        w[torch.as_tensor(picked, device=DEV)] = 0
        picked.append(int(torch.multinomial(w.cpu() / w.sum().cpu(), 1,
                                            generator=gen)))
    return np.array(picked)


@torch.no_grad()
def kmeans(Xn, K, iters=20, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = Xn[torch.randperm(len(Xn), generator=g)[:K].to(DEV)].float()
    for _ in range(iters):
        lab = torch.cat([(Xn[i:i + 8192].float() @ C.T).argmax(1)
                         for i in range(0, len(Xn), 8192)])
        C = torch.zeros_like(C).index_add_(0, lab, Xn.float())
        C = F.normalize(C, dim=1)
    return lab


@torch.no_grad()
def choose_typiclust(env, st, B, rng):
    lab = st["lab"]
    K = len(lab) + B
    cl = kmeans(env.pool.n, K, seed=int(rng.integers(1 << 31)))
    size = torch.bincount(cl, minlength=K)
    covered = torch.zeros(K, dtype=torch.bool, device=DEV)
    covered[cl[torch.as_tensor(lab, device=DEV)]] = True
    order = torch.argsort(size.float() - 1e9 * covered.float(),
                          descending=True)
    picked = []
    for c in order.tolist():
        if len(picked) == B:
            break
        members = torch.where((cl == c) & st["mask"])[0]
        if len(members) == 0:
            continue
        Xm = env.pool.n[members]
        s = (Xm @ Xm.T).float()
        k = min(20, len(members) - 1)
        if k < 1:
            picked.append(int(members[0]))
            continue
        s.fill_diagonal_(-2)
        typ = 1 / (1 - s.topk(k, 1).values.mean(1) + 1e-6)
        picked.append(int(members[typ.argmax()]))
    return np.array(picked)


BASELINES = {"random": choose_random, "margin": choose_margin,
             "entropy": choose_entropy, "kcenter": choose_kcenter,
             "badge": choose_badge, "typiclust": choose_typiclust}


class Env:
    def __init__(self, Xtr, ytr, Xva, yva, pool_idx, mu, sd):
        self.pool = Views(Xtr[pool_idx], mu, sd)
        self.y_pool = torch.as_tensor(ytr[pool_idx], device=DEV)
        self.val = Views(Xva, mu, sd)
        self.y_val = torch.as_tensor(yva, device=DEV)
        self.K = int(max(ytr.max(), yva.max()) + 1)
        self.mu, self.sd = mu, sd
        self.density = knn_density(self.pool.n)


def run_episode(env, chooser, B, rounds, seed, start_per_class=1):
    rng = np.random.default_rng(seed)
    y = env.y_pool.cpu().numpy()
    lab = np.concatenate([rng.choice(np.where(y == c)[0], start_per_class,
                                     replace=False) for c in np.unique(y)])
    judge = Judge(env.pool.s.shape[1] - 1, env.K)
    out = []
    for r in range(rounds + 1):
        L = torch.as_tensor(lab, device=DEV)
        judge.fit(env.pool.s[L], env.y_pool[L])
        out.append((len(lab), judge.accuracy(env.val.s, env.y_val)))
        if r == rounds:
            break
        P = judge.proba(env.pool.s)
        st = dict(P=P, lab=lab, mask=unlabelled_mask(len(P), lab),
                  round_frac=r / rounds, W=judge.W)
        batch = np.asarray(chooser(env, st, B, rng))
        assert len(set(batch.tolist())) == B and \
            not np.isin(batch, lab).any(), "chooser returned a bad batch"
        lab = np.concatenate([lab, batch])
    return out
