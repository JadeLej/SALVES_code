import pickle

import numpy as np

AL, HSI = "../active_learning_digits/al_results/al_scorer_tight", "../band_selection/hsi_results/hsi_scorer"


def forward(z, X):
    n = int(z["n_layers"])
    h = np.asarray(X, np.float64)
    for k in range(n):
        h = h @ z[f"W{k}"] + z[f"b{k}"]
        if k < n - 1:
            h = np.maximum(h, 0)
    h = h.ravel()
    return 1 / (1 + np.exp(-h)) if str(z["out"]) == "logistic" else h


def export(m, path, n_in):
    assert m.activation == "relu" and m.out_activation_ in ("identity", "logistic")
    arrs = {f"W{k}": w for k, w in enumerate(m.coefs_)} | {f"b{k}": b for k, b in enumerate(m.intercepts_)}
    z = dict(arrs, n_layers=len(m.coefs_), out=m.out_activation_)
    X = np.random.default_rng(0).random((500, n_in))
    ref = m.predict_proba(X)[:, 1] if m.out_activation_ == "logistic" else m.predict(X)
    assert np.allclose(forward(z, X), ref, atol=1e-8), "export does not reproduce the scorer"
    np.savez(path, **z)
    print(f"  {path}: {len(m.coefs_)} layers, output {m.out_activation_}, predictions identical")


a = pickle.load(open(AL + ".pkl", "rb"))
kind = max(a["models"], key=lambda k: a["val_rho"][k])
export(a["models"][kind], AL + "_mlp.npz", 7)
h = pickle.load(open(HSI + ".pkl", "rb"))
export(h["models"][h["best"]], HSI + "_mlp.npz", 18)
