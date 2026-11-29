from __future__ import annotations

import numpy as np


def l0_subsets(X, y, ks, num_gamma=5, cv=3, verbose=False):
    import l0learn
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(y).astype(int)
    Xs = np.ascontiguousarray(StandardScaler().fit_transform(np.asarray(X, dtype=float)))
    yy = np.where(y > 0, 1.0, -1.0)
    fit = l0learn.fit(Xs, yy, loss="Logistic", penalty="L0L2", algorithm="CDPSI", max_support_size=int(max(ks)),
                      num_lambda=100, num_gamma=num_gamma, gamma_max=10.0, gamma_min=1e-4)
    ch = fit.characteristics()
    if verbose:
        print(f"  l0learn path: {len(ch)} solutions, columns {list(ch.columns)}", flush=True)
        print(ch.head(8).to_string(), flush=True)
    groups = list(ch.groupby("l2")) if "l2" in ch.columns else [(0.0, ch)]
    corr = np.abs(Xs.T @ (yy - yy.mean())) / len(yy)
    by_corr = np.argsort(-corr)
    coef, out = {}, {}
    for k in ks:
        best = None
        for g, grp in groups:
            ok = grp[grp["support_size"] <= k]
            if not len(ok):
                continue
            r = ok.loc[ok["support_size"].idxmax()]
            key = (float(g), float(r["l0"]))
            if key not in coef:
                b = fit.coeff(lambda_0=key[1], gamma=key[0], include_intercept=False)
                coef[key] = np.asarray(b.todense() if hasattr(b, "todense") else b, dtype=float).ravel()
                assert len(coef[key]) == Xs.shape[1], f"coefficient vector of length {len(coef[key])}, {Xs.shape[1]} expected"
            sel = np.flatnonzero(coef[key])
            sel = np.concatenate([sel, by_corr[~np.isin(by_corr, sel)][:k - len(sel)]])[:k]
            acc = cross_val_score(LogisticRegression(C=1.0, max_iter=500), Xs[:, sel], y, cv=cv).mean()
            if best is None or acc > best[0]:
                best = (acc, sel, int(r["support_size"]), float(g))
        if best is None:
            best = (np.nan, by_corr[:k], 0, np.nan)
        out[k] = np.sort(best[1])
        if verbose:
            print(f"  k={k}: support {best[2]} from the path, ridge weight {best[3]:.4g}, cross-validated accuracy {best[0]:.3f}", flush=True)
    return out
