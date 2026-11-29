from __future__ import annotations

import itertools
import os

import numpy as np
from scipy.spatial.distance import cdist
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression

PAIRS = list(itertools.combinations(range(10), 2))
_rng0 = np.random.default_rng(0)
_order = _rng0.permutation(len(PAIRS))
TEST_PAIRS = [PAIRS[i] for i in _order[:9]]
TRAIN_PAIRS = [PAIRS[i] for i in _order[9:]]

CACHES = ["al_results/mnist_cache.npz",
          os.path.join("..", "input_selection", "fs_results",
                       "mnist_cache.npz")]


def load_mnist():
    for c in CACHES:
        if os.path.exists(c):
            z = np.load(c)
            return z["Xtr"], z["ytr"], z["Xte"], z["yte"]
    print("  fetching mnist_784 from OpenML (cached after first run)...",
          flush=True)
    X, y = fetch_openml("mnist_784", version=1, return_X_y=True,
                        as_frame=False, parser="auto")
    X = X.astype(np.float32) / 255.0
    y = y.astype(int)
    Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
    os.makedirs(os.path.dirname(CACHES[0]), exist_ok=True)
    np.savez_compressed(CACHES[0], Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


def load_dataset(name):
    if name == "mnist":
        return load_mnist()
    cache = "al_results/fashion_cache.npz"
    if os.path.exists(cache):
        z = np.load(cache)
        return z["Xtr"], z["ytr"], z["Xte"], z["yte"]
    print("  fetching Fashion-MNIST from OpenML (cached after first "
          "run)...", flush=True)
    X, y = fetch_openml("Fashion-MNIST", version=1, return_X_y=True,
                        as_frame=False, parser="auto")
    X = X.astype(np.float32) / 255.0
    y = y.astype(int)
    Xtr, ytr, Xte, yte = X[:60000], y[:60000], X[60000:], y[60000:]
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, Xtr=Xtr, ytr=ytr, Xte=Xte, yte=yte)
    return Xtr, ytr, Xte, yte


FASHION_PAIRS = [(0, 6), (2, 4), (2, 6), (4, 6), (3, 6), (0, 3), (5, 7),
                 (5, 9), (7, 9)]


def make_pair_env(Xtr, ytr, Xte, yte, a, b, pool_n, val_n, seed):
    rng = np.random.default_rng(seed)
    m = (ytr == a) | (ytr == b)
    Xp, yp = Xtr[m], (ytr[m] == b).astype(int)
    idx = rng.permutation(len(yp))
    pool, val = idx[:pool_n], idx[pool_n:pool_n + val_n]
    mte = (yte == a) | (yte == b)
    return dict(Xpool=Xp[pool], ypool=yp[pool],
                Xval=Xp[val], yval=yp[val],
                Xtest=Xte[mte], ytest=(yte[mte] == b).astype(int),
                emb=PCA(n_components=30, random_state=0)
                    .fit_transform(Xp[pool]).astype(np.float32))


def fit_model(X, y, seed=0, kind="logistic"):
    if kind == "rbf_svm":
        from sklearn.svm import SVC
        return SVC(C=1.0, kernel="rbf", gamma="scale", probability=True,
                   random_state=seed).fit(X, y)
    return LogisticRegression(C=1.0, max_iter=300, random_state=seed).fit(X, y)


def state_features(env, model, labelled):
    p = model.predict_proba(env["Xpool"])[:, 1]
    ent = -(p * np.log(p + 1e-12) + (1 - p) * np.log(1 - p + 1e-12))
    margin = np.abs(p - 0.5)
    dl = cdist(env["emb"], env["emb"][labelled]).min(1)
    d_all = cdist(env["emb"], env["emb"])
    np.fill_diagonal(d_all, np.inf)
    density = np.sort(d_all, axis=1)[:, :10].mean(1)
    return dict(p=p, ent=ent, margin=margin, dist_lab=dl, density=density)


def descriptors(feats, labelled_n, pool_n, round_frac):
    def q(v):
        r = np.argsort(np.argsort(v))
        return r / max(len(v) - 1, 1)
    P = len(feats["p"])
    return np.column_stack([
        q(feats["ent"]), q(feats["margin"]), q(feats["dist_lab"]),
        q(feats["density"]), np.abs(feats["p"] - 0.5),
        np.full(P, labelled_n / pool_n), np.full(P, round_frac),
    ]).astype(np.float32)


FEAT_NAMES = ["q_entropy", "q_margin", "q_dist_lab", "q_density",
              "abs_margin", "labelled_frac", "round_frac"]


def choose_random(env, feats, labelled, B, rng):
    cand = np.setdiff1d(np.arange(len(env["ypool"])), labelled)
    return rng.choice(cand, size=B, replace=False)


def choose_uncertainty(env, feats, labelled, B, rng):
    s = feats["ent"].copy()
    s[labelled] = -np.inf
    return np.argsort(-s)[:B]


def choose_kcenter(env, feats, labelled, B, rng):
    picked = []
    d = cdist(env["emb"], env["emb"][labelled]).min(1)
    d[labelled] = -np.inf
    for _ in range(B):
        i = int(np.argmax(d))
        picked.append(i)
        d = np.minimum(d, cdist(env["emb"], env["emb"][[i]]).ravel())
        d[i] = -np.inf
    return np.array(picked)


def choose_typiclust(env, feats, labelled, B, rng):
    from sklearn.cluster import KMeans
    emb = env["emb"]
    km = KMeans(n_clusters=min(len(labelled) + B, len(emb) // 4),
                n_init=4, random_state=int(rng.integers(1 << 31)))
    labels = km.fit_predict(emb)
    covered = set(labels[labelled])
    sizes = np.bincount(labels, minlength=km.n_clusters)
    picked = []
    for c in np.argsort(-sizes):
        if c in covered or len(picked) == B:
            continue
        idx = np.setdiff1d(np.where(labels == c)[0],
                           np.concatenate([labelled, picked]) if picked
                           else labelled)
        if len(idx) == 0:
            continue
        if len(idx) == 1:
            picked.append(int(idx[0]))
            continue
        K = min(20, len(idx) - 1)
        d = cdist(emb[idx], emb[idx])
        typ = np.sort(d, axis=1)[:, 1:K + 1].mean(1)
        picked.append(int(idx[np.argmin(typ)]))
    cand = np.setdiff1d(np.arange(len(emb)),
                        np.concatenate([labelled, picked]) if picked
                        else labelled)
    while len(picked) < B:
        picked.append(int(rng.choice(np.setdiff1d(cand, picked))))
    return np.array(picked)


def choose_badge(env, feats, labelled, B, rng):
    from sklearn.cluster import kmeans_plusplus
    p, emb = feats["p"], env["emb"]
    g = ((p - (p > 0.5)))[:, None] * emb
    cand = np.setdiff1d(np.arange(len(p)), labelled)
    _, idx = kmeans_plusplus(g[cand].astype(np.float64), n_clusters=B,
                             random_state=int(rng.integers(1 << 31)))
    return cand[idx]


HERD_SIGMA = 1.0
UH_TAUS = np.logspace(-1, 1, 21)
UH_BINS = 15
UH_DUP = 1e-4


def _herd_sq(env):
    if "herd_sq" not in env:
        e = env["emb"].astype(np.float64)
        e = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        env["herd_sq"] = cdist(e, e, "sqeuclidean")
    return env["herd_sq"]


def _herd(K, labelled, w, B):
    k = K[:, labelled].max(1)
    free = np.ones(len(K), bool)
    free[labelled] = False
    picked = []
    for _ in range(B):
        gain = (w[:, None] * np.maximum(K - k[:, None], 0.0)).sum(0)
        gain[~free] = -np.inf
        c = int(np.argmax(gain))
        picked.append(c)
        free[c] = False
        k = np.maximum(k, K[:, c])
    return np.array(picked)


def choose_maxherding(env, feats, labelled, B, rng):
    K = np.exp(-_herd_sq(env) / (2 * HERD_SIGMA ** 2))
    return _herd(K, np.asarray(labelled), np.ones(len(K)), B)


def _uh_ece(z, y, tau):
    p = 1.0 / (1.0 + np.exp(-z / tau))
    conf, hit = np.maximum(p, 1 - p), ((z > 0).astype(int) == y).astype(float)
    b = np.minimum((conf * UH_BINS).astype(int), UH_BINS - 1)
    gap = np.abs(np.bincount(b, weights=hit, minlength=UH_BINS) - np.bincount(b, weights=conf, minlength=UH_BINS))
    return float(gap.sum() / len(z))


def _uh_temperature(env, labelled, rng):
    lab = np.asarray(labelled)
    for _ in range(50):
        p = rng.permutation(len(lab))
        tr, va = lab[p[:len(lab) // 2]], lab[p[len(lab) // 2:]]
        if len(np.unique(env["ypool"][tr])) == 2:
            break
    else:
        return 1.0
    m = fit_model(env["Xpool"][tr], env["ypool"][tr])
    z = m.decision_function(env["Xpool"][va])
    e = [_uh_ece(z, env["ypool"][va], float(t)) for t in UH_TAUS]
    return float(UH_TAUS[int(np.argmin(e))])


def choose_uherding(env, feats, labelled, B, rng):
    labelled = np.asarray(labelled)
    tau = _uh_temperature(env, labelled, rng)
    p = np.clip(feats["p"], 1e-12, 1 - 1e-12)
    z = np.log(p) - np.log(1 - p)
    pt = 1.0 / (1.0 + np.exp(-z / tau))
    w = 1.0 - np.abs(2 * pt - 1)
    w[labelled] = 0.0
    sq = _herd_sq(env)
    d = sq[np.ix_(labelled, labelled)][np.triu_indices(len(labelled), 1)]
    d = d[d > 2 * UH_DUP]
    sigma2 = float(d.min()) if len(d) else 1.0
    return _herd(np.exp(-sq / sigma2), labelled, w, B)


def batch_objective(env, labelled, batch, base_scores, lam=1.0):
    e = env["emb"]
    ref = np.concatenate([labelled, batch])
    spread = 0.0
    for j, i in enumerate(batch):
        others = np.delete(ref, len(labelled) + j)
        spread += cdist(e[[i]], e[others]).min()
    return float(base_scores[batch].mean()) + lam * spread / len(batch)


def choose_sa(env, feats, labelled, B, rng, base_scores, iters=800,
              lam=1.0, in_weights=None):
    pool_n = len(env["ypool"])
    cand = np.setdiff1d(np.arange(pool_n), labelled)
    S = np.argsort(-base_scores[cand])[:B]
    batch = cand[S].copy()
    J = batch_objective(env, labelled, batch, base_scores, lam)
    probe = []
    for _ in range(30):
        nb = batch.copy()
        nb[rng.integers(B)] = rng.choice(np.setdiff1d(cand, nb))
        probe.append(abs(batch_objective(env, labelled, nb, base_scores,
                                         lam) - J))
    T = max(np.median(probe), 1e-6)
    T_min = T / 100.0
    alpha = (T_min / T) ** (1.0 / max(iters, 1))
    if in_weights is not None:
        w = in_weights[cand].astype(np.float64)
        w = np.maximum(w - w.min(), 0) + 1e-9
        w /= w.sum()
    best, bestJ = batch.copy(), J
    for _ in range(iters):
        out = rng.integers(B)
        if in_weights is None:
            new = rng.choice(cand)
        else:
            new = rng.choice(cand, p=w)
        if new in batch:
            continue
        nb = batch.copy()
        nb[out] = new
        nJ = batch_objective(env, labelled, nb, base_scores, lam)
        if nJ > J or rng.random() < np.exp((nJ - J) / T):
            batch, J = nb, nJ
            if J > bestJ:
                best, bestJ = batch.copy(), J
        T *= alpha
    return best


def run_episode(env, chooser, B, rounds, init_n, seed, scorer=None,
                judge="logistic"):
    rng = np.random.default_rng(seed)
    labelled = []
    for c in (0, 1):
        rows = np.where(env["ypool"] == c)[0]
        labelled += list(rng.choice(rows, size=init_n // 2, replace=False))
    labelled = np.array(labelled)
    accs = []
    for r in range(rounds + 1):
        model = fit_model(env["Xpool"][labelled], env["ypool"][labelled],
                          seed, kind=judge)
        accs.append(float(model.score(env["Xtest"], env["ytest"])))
        if r == rounds:
            break
        feats = state_features(env, model, labelled)
        feats["round_frac"] = r / rounds
        if scorer is not None:
            feats["scorer_model"] = scorer
        batch = chooser(env, feats, labelled, B, rng)
        labelled = np.concatenate([labelled, batch])
    return accs
