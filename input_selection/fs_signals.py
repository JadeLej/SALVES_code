from __future__ import annotations

import warnings

import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import ARDRegression, LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

REGIMES = ("linear", "interaction", "xor", "redundant")
FEAT_NAMES_V3 = ["q_corr", "q_mi", "q_relief", "q_ard", "q_redmax",
                 "q_redmean", "q_var", "log_n_over_P", "log_P",
                 "class_balance", "q_ard_true", "q_lsvm"]


def make_task(regime, rng):
    P = int(rng.choice([50, 100, 200, 500, 1000]))
    n = int(rng.choice([60, 120, 300, 800]))
    s = int(rng.choice([5, 10, 20]))
    s = min(s, P // 5)
    noise = float(rng.uniform(0.05, 0.25))
    X = rng.normal(size=(n, P))
    lab = np.zeros(P, dtype=int)
    sig = rng.choice(P, size=s, replace=False)
    lab[sig] = 1

    if regime == "linear":
        w = rng.normal(size=s) * (1 + rng.random(s))
        z = X[:, sig] @ w
    elif regime == "interaction":
        z = np.zeros(n)
        for i in range(0, s - 1, 2):
            z += X[:, sig[i]] * X[:, sig[i + 1]]
        z += 0.3 * X[:, sig].sum(1)
    elif regime == "xor":
        z = np.zeros(n)
        for i in range(0, s - 1, 2):
            z += np.sign(X[:, sig[i]]) * np.sign(X[:, sig[i + 1]])
    else:
        w = rng.normal(size=s) * (1 + rng.random(s))
        z = X[:, sig] @ w
        n_cop = min(s, P - s)
        cop = rng.choice(np.setdiff1d(np.arange(P), sig), size=n_cop,
                         replace=False)
        for c, o in zip(cop, rng.choice(sig, size=n_cop)):
            X[:, c] = X[:, o] + 0.3 * rng.normal(size=n)
    y = (z + noise * np.ptp(z) * rng.normal(size=n) > np.median(z)).astype(int)
    flip = rng.random(n) < noise / 2
    y[flip] = 1 - y[flip]
    return X, y, lab


def relief_scores(X, y, rng, max_rows=300):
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


def _q(v):
    r = np.argsort(np.argsort(v))
    return r / max(len(v) - 1, 1)


def descriptors(X, y, rng):
    n, P = X.shape
    Xs = StandardScaler().fit_transform(X)
    corr = np.abs((Xs * (y - y.mean())[:, None]).mean(0)) / max(y.std(), 1e-9)
    mi = mutual_info_classif(X, y, random_state=0)
    rel = relief_scores(X, y, rng)
    lg = LogisticRegression(C=1.0, max_iter=2000).fit(Xs, y)
    ard = np.abs(lg.coef_).ravel()
    m = min(P, 300)
    samp = rng.choice(P, size=m, replace=False)
    C = np.abs(np.corrcoef(Xs[:, samp].T))
    red_max = np.zeros(P)
    red_mean = np.zeros(P)
    Cfull = np.abs(Xs.T @ Xs[:, samp]) / n
    red_max = np.partition(Cfull, -2, axis=1)[:, -2]
    red_mean = Cfull.mean(1)
    var = X.var(0)
    D = np.column_stack([
        _q(corr), _q(mi), _q(rel), _q(ard), _q(red_max), _q(red_mean),
        _q(var),
        np.full(P, np.log10(n / P)),
        np.full(P, np.log10(P)),
        np.full(P, float(np.mean(y)))])
    return D.astype(np.float32)


def per_task_auc(model, D, lab, task):
    aucs = []
    for t in np.unique(task):
        m = task == t
        if lab[m].min() == lab[m].max():
            continue
        p = model.predict_proba(D[m])[:, 1]
        aucs.append(roc_auc_score(lab[m], p))
    return float(np.mean(aucs)), len(aucs)


def ard_true_scores(Xs, y, rng, max_p=500, max_iter=50):
    P = Xs.shape[1]
    if P > max_p:
        keep = np.argsort(-mutual_info_classif(Xs, y, random_state=0))[:max_p]
    else:
        keep = np.arange(P)
    ard = ARDRegression(threshold_lambda=1e5, max_iter=max_iter)
    ard.fit(Xs[:, keep], 2.0 * y - 1.0)
    s = np.zeros(P)
    s[keep] = np.abs(ard.coef_)
    return s


def descriptors_v3(X, y, rng):
    n, P = X.shape
    Xs = StandardScaler().fit_transform(X)
    corr = np.abs((Xs * (y - y.mean())[:, None]).mean(0)) / max(y.std(), 1e-9)
    mi = mutual_info_classif(X, y, random_state=0)
    rel = relief_scores(X, y, rng)
    lg = LogisticRegression(C=1.0, max_iter=2000).fit(Xs, y)
    ard = np.abs(lg.coef_).ravel()
    m = min(P, 300)
    samp = rng.choice(P, size=m, replace=False)
    Cfull = np.abs(Xs.T @ Xs[:, samp]) / n
    red_max = np.partition(Cfull, -2, axis=1)[:, -2]
    red_mean = Cfull.mean(1)
    var = X.var(0)
    ard_t = ard_true_scores(Xs, y, rng)
    svm = LinearSVC(C=1.0, max_iter=5000, random_state=0).fit(Xs, y)
    lsvm = np.abs(np.ravel(svm.coef_))
    D = np.column_stack([
        _q(corr), _q(mi), _q(rel), _q(ard), _q(red_max), _q(red_mean),
        _q(var),
        np.full(P, np.log10(n / P)),
        np.full(P, np.log10(P)),
        np.full(P, float(np.mean(y))),
        _q(ard_t), _q(lsvm)])
    return D.astype(np.float32)
