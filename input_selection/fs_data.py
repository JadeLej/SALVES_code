from __future__ import annotations

import warnings
from typing import Optional, Tuple

import numpy as np

_OPENML = {
    "madelon": dict(data_id=1485),
    "gisette": dict(data_id=41026),
    "arcene":  dict(data_id=1458),
}
_GENE_OPENML = {
    "colon":    dict(name="colon", version=1),
    "leukemia": dict(name="leukemia", version=1),
}
_GENE_DATAID = {"colon": 45087, "leukemia": 1104}
warnings.filterwarnings("ignore")


def load_synthetic(
    P: int = 50,
    n_signal: int = 10,
    n_train: int = 500,
    n_val: int = 200,
    seed: int = 0,
    noise: float = 0.5,
    coeff_scale: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_idx = np.sort(rng.choice(P, size=n_signal, replace=False))
    betas = rng.normal(0.0, coeff_scale, size=n_signal)

    X_train = rng.standard_normal((n_train, P))
    X_val   = rng.standard_normal((n_val,   P))

    y_train = X_train[:, true_idx] @ betas + noise * rng.standard_normal(n_train)
    y_val   = X_val[:,   true_idx] @ betas + noise * rng.standard_normal(n_val)

    return X_train, y_train, X_val, y_val, true_idx


def load_synthetic_classification(
    P: int = 50,
    n_signal: int = 10,
    n_train: int = 500,
    n_val: int = 200,
    seed: int = 0,
    coeff_scale: float = 1.0,
    class_balance: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    true_idx = np.sort(rng.choice(P, size=n_signal, replace=False))
    betas = rng.normal(0.0, coeff_scale, size=n_signal)
    bias = np.log(class_balance / (1 - class_balance))

    X_train = rng.standard_normal((n_train, P))
    X_val   = rng.standard_normal((n_val,   P))

    def _y(X):
        logits = X[:, true_idx] @ betas + bias
        p = 1.0 / (1.0 + np.exp(-logits))
        return (rng.random(p.shape) < p).astype(int)

    return X_train, _y(X_train), X_val, _y(X_val), true_idx


def load_openml(
    name: str,
    n_train: Optional[int] = None,
    n_val: Optional[int] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, None]:
    from sklearn.datasets import fetch_openml

    ds = fetch_openml(**_OPENML[name], as_frame=False, parser="auto")
    X = ds.data
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)
    y_raw = np.asarray(ds.target)
    classes = np.unique(y_raw)
    if classes.size != 2:
        raise ValueError(f"{name}: expected binary target, got {classes}")
    y = np.where(y_raw == classes[0], -1.0, 1.0)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(X.shape[0])
    n = X.shape[0]
    n_tr = n_train if n_train is not None else int(0.7 * n)
    n_va = n_val if n_val is not None else n - n_tr
    tr, va = idx[:n_tr], idx[n_tr:n_tr + n_va]

    mu = X[tr].mean(axis=0)
    sd = X[tr].std(axis=0)
    sd[sd < 1e-12] = 1.0
    Xs = (X - mu) / sd
    return Xs[tr], y[tr], Xs[va], y[va], None


def load_dataset(name: str = "synthetic", **kwargs):
    if name == "synthetic":
        return load_synthetic(**kwargs)
    if name == "synthetic_classification":
        return load_synthetic_classification(**kwargs)
    if name in _OPENML:
        return load_openml(name, **kwargs)
    raise ValueError(f"unknown dataset: {name}")


def load_gene(name: str, seed: int = 0, test_frac: float = 0.3
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, None]:
    from sklearn.datasets import fetch_openml
    try:
        ds = fetch_openml(**_GENE_OPENML[name], as_frame=True, parser="auto")
    except Exception:
        ds = fetch_openml(data_id=_GENE_DATAID[name], as_frame=True,
                          parser="auto")
    frame = ds.frame
    y_col = ds.target_names[0] if ds.target_names else frame.columns[-1]
    y_raw = frame[y_col].to_numpy()
    Xdf = frame.drop(columns=[y_col])
    Xdf = Xdf.apply(lambda c: c if np.issubdtype(c.dtype, np.number)
                    else np.nan, axis=0).dropna(axis=1, how="all")
    X = np.asarray(Xdf.to_numpy(), dtype=float)
    classes = np.unique(y_raw)
    if classes.size != 2:
        raise ValueError(f"{name}: expected binary target, got {classes}")
    y = (y_raw == classes[1]).astype(int)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(X.shape[0])
    n_te = max(1, int(test_frac * X.shape[0]))
    te, tr = idx[:n_te], idx[n_te:]
    mu, sd = X[tr].mean(0), X[tr].std(0)
    sd[sd < 1e-12] = 1.0
    Xs = (X - mu) / sd
    return Xs[tr], y[tr], Xs[te], y[te], None


def load(dataset: str, P: int, seed: int):
    if dataset == "synthetic":
        out = load_dataset("synthetic_classification", P=P, n_signal=10,
                           n_train=400, n_val=400, seed=seed)
        X_tr, y_tr, X_val, y_val = out[:4]
        X = np.vstack([X_tr, X_val])
        y = np.concatenate([y_tr, y_val])
    else:
        out = load_dataset(dataset, seed=seed)
        X_tr, y_tr, X_val, y_val = out[:4]
        X = np.vstack([X_tr, X_val])
        y = np.concatenate([y_tr, y_val])
    return X, (y > 0).astype(int) if set(np.unique(y)) - {0, 1} else y.astype(int)


def load_data(dataset):
    import os
    cache = os.path.join("fs_results", "data_cache", f"{dataset}.npz")
    if os.path.exists(cache):
        z = np.load(cache)
        return z["X"].astype(float), z["y"].astype(int)
    if dataset in ("colon", "leukemia"):
        Xtr, ytr, Xte, yte, _ = load_gene(dataset, seed=0, test_frac=0.3)
        return np.vstack([Xtr, Xte]), np.concatenate([ytr, yte])
    return load(dataset, 500, seed=0)[:2]
