from __future__ import annotations

import os

import numpy as np
import scipy.io
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import ARDRegression, LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC

SCENES = {
    "indian": ("Indian_pines_corrected.mat", "indian_pines_corrected",
               "Indian_pines_gt.mat", "indian_pines_gt"),
    "salinas": ("Salinas_corrected.mat", "salinas_corrected",
                "Salinas_gt.mat", "salinas_gt"),
    "paviau": ("PaviaU.mat", "paviaU", "PaviaU_gt.mat", "paviaU_gt"),
    "botswana": ("Botswana.mat", None, "Botswana_gt.mat", None),
    "ksc": ("KSC.mat", None, "KSC_gt.mat", None),
}
TRAIN_SCENES = ["indian", "salinas"]
DEPLOY_SCENE = "paviau"

DATA_ROOTS = ["hsi_data"]


def _mat(path, key):
    m = scipy.io.loadmat(path)
    return m[key if key is not None else [k for k in m if not k.startswith("__")][0]]


def load_scene(name):
    df, dk, gf, gk = SCENES[name]
    for root in DATA_ROOTS:
        if os.path.exists(os.path.join(root, df)):
            X = _mat(os.path.join(root, df), dk)
            g = _mat(os.path.join(root, gf), gk)
            X = X.reshape(-1, X.shape[-1]).astype(np.float32)
            g = g.ravel()
            m = g > 0
            X = X[m]
            X = (X - X.min(0)) / np.maximum(X.max(0) - X.min(0), 1e-9)
            return X, g[m].astype(int)
    raise FileNotFoundError(f"{df} not found in {DATA_ROOTS}")


def scene_pairs(y, min_px=250):
    cls = [c for c in np.unique(y) if (y == c).sum() >= min_px]
    return [(a, b) for i, a in enumerate(cls) for b in cls[i + 1:]]


def make_pair_env(X, y, a, b, n_small, rng, val_cap=800, test_cap=800):
    tr, va, te = [], [], []
    for c in (a, b):
        rows = rng.permutation(np.where(y == c)[0])
        k = n_small // 2
        tr += list(rows[:k])
        rest = rows[k:]
        nv = min(val_cap, len(rest) // 2)
        va += list(rest[:nv])
        te += list(rest[nv:nv + test_cap])
    lab = (y == b).astype(int)
    return dict(Xtr=X[tr], ytr=lab[np.array(tr)],
                Xval=X[va], yval=lab[np.array(va)],
                Xte=X[te], yte=lab[np.array(te)])


def fit_judge(X, y, seed=0, kind="logistic"):
    if kind == "cnn1d":
        from hsi_cnn import CNN1DJudge
        return CNN1DJudge(seed=seed).fit(X, y)
    return LogisticRegression(C=1.0, max_iter=500, random_state=seed).fit(X, y)


def _q(v):
    r = np.argsort(np.argsort(v))
    return r / max(len(v) - 1, 1)


def relief_scores(X, y, rng, max_rows=200):
    n, P = X.shape
    idx = rng.choice(n, size=min(n, max_rows), replace=False)
    Z = StandardScaler().fit_transform(X)
    S = np.zeros(P)
    for i in idx:
        d = np.abs(Z - Z[i]).sum(1)
        d[i] = np.inf
        same, diff = (y == y[i]), (y != y[i])
        same[i] = False
        if not same.any() or not diff.any():
            continue
        hit = int(np.argmin(np.where(same, d, np.inf)))
        miss = int(np.argmin(np.where(diff, d, np.inf)))
        S += np.abs(Z[i] - Z[miss]) - np.abs(Z[i] - Z[hit])
    return S / len(idx)


def ard_true_scores(Xs, y, max_p=500):
    P = Xs.shape[1]
    keep = np.arange(P) if P <= max_p else \
        np.argsort(-mutual_info_classif(Xs, y, random_state=0))[:max_p]
    ard = ARDRegression(threshold_lambda=1e5, max_iter=50)
    ard.fit(Xs[:, keep], 2.0 * y - 1.0)
    s = np.zeros(P)
    s[keep] = np.abs(ard.coef_)
    return s


def nl_gap(Xs, y, rng, max_rows=200):
    idx = rng.choice(len(y), size=min(len(y), max_rows), replace=False)
    Xr, yr = Xs[idx], y[idx]
    if yr.min() == yr.max():
        return 0.0
    a_rbf = cross_val_score(SVC(C=1.0, kernel="rbf", gamma="scale"),
                            Xr, yr, cv=3).mean()
    a_lin = cross_val_score(LogisticRegression(C=1.0, max_iter=300),
                            Xr, yr, cv=3).mean()
    return float(a_rbf - a_lin)


def pairmax_scores(Xs, y, rel, rng, n_top=20, n_rand=10):
    P = Xs.shape[1]
    partners = list(np.argsort(-np.abs(rel))[:min(n_top, P)])
    partners += list(rng.choice(P, size=min(n_rand, P), replace=False))
    B = np.sign(Xs)
    yc = (y - y.mean()) / max(y.std(), 1e-9)
    best = np.zeros(P)
    for j in np.unique(partners):
        c = np.abs((B * B[:, [j]] * yc[:, None]).mean(0))
        c[j] = 0.0
        best = np.maximum(best, c)
    return best


FEAT_NAMES_HSI = [
    "q_corr", "q_mi", "q_relief", "q_logw", "q_redmax", "q_redmean",
    "q_var", "log_n_over_P", "log_P", "class_balance", "q_ard_true",
    "q_lsvm", "nl_gap", "q_pairmax", "q_enet",
    "q_pos", "q_adjred", "q_noise"]


def descriptors_hsi(X, y, rng):
    n, P = X.shape
    Xs = StandardScaler().fit_transform(X)
    corr = np.abs((Xs * (y - y.mean())[:, None]).mean(0)) / max(y.std(), 1e-9)
    mi = mutual_info_classif(X, y, random_state=0)
    rel = relief_scores(X, y, rng)
    lg = LogisticRegression(C=1.0, max_iter=1000).fit(Xs, y)
    logw = np.abs(lg.coef_).ravel()
    samp = rng.choice(P, size=min(P, 100), replace=False)
    Cf = np.abs(Xs.T @ Xs[:, samp]) / n
    red_max = np.partition(Cf, -2, axis=1)[:, -2]
    red_mean = Cf.mean(1)
    var = X.var(0)
    ard = ard_true_scores(Xs, y)
    svm = LinearSVC(C=1.0, max_iter=3000, random_state=0).fit(Xs, y)
    lsvm = np.abs(np.ravel(svm.coef_))
    en = LogisticRegression(penalty="elasticnet", solver="saga",
                            l1_ratio=0.5, C=1.0, max_iter=200,
                            random_state=0).fit(Xs, y)
    enet = np.abs(en.coef_).ravel()
    pos = np.arange(P) / max(P - 1, 1)
    adj = np.zeros(P)
    for d in (1, 2):
        c = np.abs((Xs[:, :-d] * Xs[:, d:]).mean(0))
        adj[:-d] += c / 2
        adj[d:] += c / 2
    sm = Xs.copy()
    sm[:, 1:-1] = (Xs[:, :-2] + Xs[:, 2:]) / 2
    noise = ((Xs - sm) ** 2).mean(0)
    D = np.column_stack([
        _q(corr), _q(mi), _q(rel), _q(logw), _q(red_max), _q(red_mean),
        _q(var),
        np.full(P, np.log10(n / P)), np.full(P, np.log10(P)),
        np.full(P, float(np.mean(y))),
        _q(ard), _q(lsvm),
        np.full(P, nl_gap(Xs, y, rng)),
        _q(pairmax_scores(Xs, y, rel, rng)),
        _q(enet),
        pos, _q(adj), _q(noise)])
    return D.astype(np.float32)


def ground_truth(X, y, a, b, rng, top=30, max_rows=4000):
    m = (y == a) | (y == b)
    Xp, yp = X[m], (y[m] == b).astype(int)
    if len(yp) > max_rows:
        idx = rng.choice(len(yp), size=max_rows, replace=False)
        Xp, yp = Xp[idx], yp[idx]
    mi = mutual_info_classif(Xp, yp, random_state=0)
    lab = np.zeros(X.shape[1], dtype=int)
    lab[np.argsort(-mi)[:top]] = 1
    return lab, mi
