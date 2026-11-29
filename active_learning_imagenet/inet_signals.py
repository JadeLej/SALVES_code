from __future__ import annotations

import torch
import torch.nn.functional as F

import inet_core as ic

DEV = ic.DEV

NAMES = {
    "base": ["entropy", "margin", "dist_lab", "density", "top1",
             "labelled_frac", "round_frac"],
    "A": ["top5_mass", "eff_classes", "logit_gap", "egl_pred", "egl_expected"],
    "B": ["mean5_dist_lab", "outlierness", "typicality", "cluster_size",
          "cluster_labels", "typicality_rel", "dist_centroid", "coverage_gain",
          "pagerank"],
    "C": ["labels_in_pred", "labels_in_pred2", "pool_pred_count",
          "class_cov_ratio", "class_difficulty", "dist_lab_same_class",
          "dist_lab_class2"],
    "D": ["lab_agree", "lab_entropy", "knn_disagree", "boundary"],
    "E": ["pred_flip", "committee_entropy"],
    "F": ["feat_norm", "dist_mean_dir"],
    "G": ["class_imbalance", "mean_confidence"],
}
FAMILIES = list(NAMES)
ALL_NAMES = [n for f in FAMILIES for n in NAMES[f]]


def columns(families):
    return [ALL_NAMES.index(n) for f in families for n in NAMES[f]]


class PoolGeometry:
    @torch.no_grad()
    def __init__(self, env, k=20, chunk=1024):
        Xn = env.pool.n.float()
        N = len(Xn)
        idx, sim = [], []
        for i in range(0, N, chunk):
            s = Xn[i:i + chunk] @ Xn.T
            s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
            v, j = s.topk(k, 1)
            idx.append(j)
            sim.append(v)
        self.nn_idx = torch.cat(idx)
        self.nn_dist = 1 - torch.cat(sim)
        self.density = self.nn_dist[:, :10].mean(1)
        self.outlier = self.density / self.density[self.nn_idx[:, :10]
                                                    ].mean(1).clamp_min(1e-6)
        src = self.nn_idx[:, :10].reshape(-1)
        dst = torch.arange(N, device=DEV).repeat_interleave(10)
        pr = torch.full((N,), 1.0 / N, device=DEV)
        outdeg = torch.bincount(src, minlength=N).float().clamp_min(1)
        for _ in range(30):
            pr = 0.15 / N + 0.85 * torch.zeros(N, device=DEV).index_add_(
                0, dst, (pr / outdeg)[src])
        self.pagerank = pr
        self.delta = float(self.nn_dist[:, 9].median())
        mean_dir = F.normalize(Xn.mean(0), dim=0)
        self.dist_mean = 1 - (Xn @ mean_dir)
        self.Xf = Xn
        self.feat_norm = torch.linalg.vector_norm(
            env.pool.s[:, :-1] * env.sd + env.mu, dim=1)


@torch.no_grad()
def quantile(v):
    u, inv, cnt = torch.unique(v, return_inverse=True, return_counts=True)
    avg = torch.cumsum(cnt, 0).float() - 1 - (cnt.float() - 1) / 2
    return avg[inv] / max(len(v) - 1, 1)


@torch.no_grad()
def committee_entropy(env, lab, n_models=5, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    L = torch.as_tensor(lab, device=DEV)
    votes = []
    for _ in range(n_models):
        b = L[torch.randint(len(L), (len(L),), generator=g).to(DEV)]
        j = ic.Judge(env.pool.s.shape[1] - 1, env.K)
        with torch.enable_grad():
            j.fit(env.pool.s[b], env.y_pool[b], max_iter=50)
        votes.append(torch.cat([(env.pool.s[i:i + 50000] @ j.W).argmax(1)
                                for i in range(0, len(env.pool.s), 50000)]))
    V = torch.stack(votes, 1)
    same = (V[:, :, None] == V[:, None, :]).float().sum(2)
    return -(torch.log(same / n_models) / n_models).sum(1)


@torch.no_grad()
def state_signals_v2(env, geo, lab, P, W, round_frac, clusters,
                     prev_pred=None, committee=True, seed=0):
    N, K = P.shape
    L = torch.as_tensor(lab, device=DEV)
    yL = env.y_pool[L]
    Xn, Xs = geo.Xf, env.pool.s
    XL = Xn[L]
    out = {}
    top = P.topk(5, 1)
    ent = -(P * torch.log(P + 1e-12)).sum(1)
    out["entropy"] = quantile(ent)
    out["margin"] = quantile(top.values[:, 0] - top.values[:, 1])
    pred, pred2 = top.indices[:, 0], top.indices[:, 1]
    d1, d5, lab10, dsame, d2cls = [], [], [], [], []
    for i in range(0, N, 4096):
        s = Xn[i:i + 4096] @ XL.T
        v, j = s.topk(min(10, len(L)), 1)
        d1.append(1 - v[:, 0])
        d5.append(1 - v[:, :5].mean(1))
        lab10.append(yL[j])
        same = yL[None, :] == pred[i:i + 4096, None]
        dsame.append(1 - torch.where(same, s, torch.full_like(s, -2)).max(1)
                     .values)
        same2 = yL[None, :] == pred2[i:i + 4096, None]
        d2cls.append(1 - torch.where(same2, s, torch.full_like(s, -2))
                     .max(1).values)
    d1, d5, lab10 = torch.cat(d1), torch.cat(d5), torch.cat(lab10)
    out["dist_lab"] = quantile(d1)
    out["density"] = quantile(geo.density)
    out["top1"] = top.values[:, 0]
    out["labelled_frac"] = torch.full((N,), len(L) / N, device=DEV)
    out["round_frac"] = torch.full((N,), float(round_frac), device=DEV)
    out["top5_mass"] = quantile(top.values.sum(1))
    out["eff_classes"] = quantile(torch.exp(ent))
    logit_top = torch.cat([(Xs[i:i + 50000] @ W).topk(2, 1).values
                           for i in range(0, N, 50000)])
    out["logit_gap"] = quantile(logit_top[:, 0] - logit_top[:, 1])
    xnorm = torch.linalg.vector_norm(Xs, dim=1)
    p2 = (P * P).sum(1)
    out["egl_pred"] = quantile(xnorm * torch.sqrt(
        (p2 - 2 * top.values[:, 0] + 1).clamp_min(0)))
    out["egl_expected"] = quantile(xnorm * (P * torch.sqrt(
        (p2[:, None] - 2 * P + 1).clamp_min(0))).sum(1))
    cl, cent = clusters
    Kc = len(cent)
    out["mean5_dist_lab"] = quantile(d5)
    out["outlierness"] = quantile(geo.outlier)
    same_cl = cl[geo.nn_idx] == cl[:, None]
    nd = torch.where(same_cl, geo.nn_dist, torch.zeros_like(geo.nn_dist))
    cnt = same_cl.float().sum(1)
    typ = torch.where(cnt > 0, cnt / nd.sum(1).clamp_min(1e-6),
                      1 / geo.density.clamp_min(1e-6))
    out["typicality"] = quantile(typ)
    size = torch.bincount(cl, minlength=Kc).float()
    out["cluster_size"] = quantile(size[cl])
    labs_cl = torch.bincount(cl[L], minlength=Kc).float()
    out["cluster_labels"] = quantile(labs_cl[cl])
    tmax = torch.zeros(Kc, device=DEV).scatter_reduce(0, cl, typ, "amax")
    out["typicality_rel"] = quantile(typ / tmax[cl].clamp_min(1e-6))
    out["dist_centroid"] = quantile(1 - (Xn * cent[cl]).sum(1))
    covered = d1 <= geo.delta
    near = geo.nn_dist <= geo.delta
    out["coverage_gain"] = quantile((near & ~covered[geo.nn_idx]).float()
                                    .sum(1))
    out["pagerank"] = quantile(geo.pagerank)
    nL = torch.bincount(yL, minlength=K).float()
    npred = torch.bincount(pred, minlength=K).float()
    out["labels_in_pred"] = quantile(nL[pred])
    out["labels_in_pred2"] = quantile(nL[pred2])
    out["pool_pred_count"] = quantile(npred[pred])
    out["class_cov_ratio"] = quantile(nL[pred] / npred[pred].clamp_min(1))
    conf_sum = torch.zeros(K, device=DEV).index_add_(0, pred,
                                                     top.values[:, 0])
    out["class_difficulty"] = quantile((conf_sum / npred.clamp_min(1))[pred])
    out["dist_lab_same_class"] = quantile(torch.cat(dsame))
    out["dist_lab_class2"] = quantile(torch.cat(d2cls))
    k10 = lab10.shape[1]
    out["lab_agree"] = quantile((lab10 == pred[:, None]).float().mean(1))
    eq = (lab10[:, :, None] == lab10[:, None, :]).float().sum(2)
    out["lab_entropy"] = quantile(-(torch.log(eq / k10) / k10).sum(1))
    mode = torch.gather(lab10, 1, eq.argmax(1, keepdim=True)).squeeze(1)
    out["knn_disagree"] = quantile((mode != pred).float())
    out["boundary"] = quantile((pred[geo.nn_idx[:, :10]] != pred[:, None])
                               .float().mean(1))
    flip = (pred != prev_pred).float() if prev_pred is not None \
        else torch.zeros(N, device=DEV)
    out["pred_flip"] = quantile(flip)
    out["committee_entropy"] = quantile(
        committee_entropy(env, lab, seed=seed) if committee
        else torch.zeros(N, device=DEV))
    out["feat_norm"] = quantile(geo.feat_norm)
    out["dist_mean_dir"] = quantile(geo.dist_mean)
    out["class_imbalance"] = torch.full(
        (N,), float(nL.std() / nL.mean().clamp_min(1e-6)), device=DEV)
    out["mean_confidence"] = torch.full((N,), float(top.values[:, 0].mean()),
                                        device=DEV)
    return torch.stack([out[n] for n in ALL_NAMES], 1), pred


@torch.no_grad()
def kmeans_with_centres(Xn, K, iters=20, seed=0):
    g = torch.Generator(device="cpu").manual_seed(seed)
    C = Xn[torch.randperm(len(Xn), generator=g)[:K].to(DEV)].float()
    for _ in range(iters):
        lab = torch.cat([(Xn[i:i + 8192].float() @ C.T).argmax(1)
                         for i in range(0, len(Xn), 8192)])
        C = F.normalize(torch.zeros_like(C).index_add_(0, lab, Xn.float()),
                        dim=1)
    return lab, C
