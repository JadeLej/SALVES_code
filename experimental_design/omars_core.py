from __future__ import annotations

import glob
import os
import warnings

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import numpy as np

LEVELS = (-1, 0, +1)
warnings.filterwarnings("ignore")
HELDOUT = ["N48_K10", "N48_K14", "N66_K10",
           "N24_K10", "N25_K12"]
INIT_DIRS = ["jmp_inits"]


def compute_model_matrix(M):
    n, K = M.shape
    inter = np.array([M[:, i] * M[:, j]
                      for i in range(K) for j in range(i + 1, K)]).T
    quad = M ** 2
    if inter.size == 0:
        return np.hstack([M, quad])
    return np.hstack([M, inter, quad])


def correlation_breakdown(M):
    X = compute_model_matrix(M).astype(float)
    K = M.shape[1]
    n_inter = K * (K - 1) // 2

    col_norms = np.linalg.norm(X, axis=0, keepdims=True)
    Xn = X / np.maximum(col_norms, 1e-12)
    C = np.abs(Xn.T @ Xn)
    np.fill_diagonal(C, 0.0)

    mi = np.arange(K)
    ii = np.arange(K, K + n_inter)
    qi = np.arange(K + n_inter, K + n_inter + K)

    rMM = float(np.sum(C[np.ix_(mi, mi)])) / 2.0
    rMI = float(np.sum(C[np.ix_(mi, ii)])) if n_inter > 0 else 0.0
    rMQ = float(np.sum(C[np.ix_(mi, qi)]))
    rII = float(np.sum(C[np.ix_(ii, ii)])) / 2.0 if n_inter > 1 else 0.0
    rIQ = float(np.sum(C[np.ix_(ii, qi)])) if n_inter > 0 else 0.0
    rQQ = float(np.sum(C[np.ix_(qi, qi)])) / 2.0 if K > 1 else 0.0

    maxMM = float(C[np.ix_(mi, mi)].max()) if K > 1 else 0.0
    maxMI = float(C[np.ix_(mi, ii)].max()) if n_inter > 0 else 0.0
    maxMQ = float(C[np.ix_(mi, qi)].max())
    maxII = float(C[np.ix_(ii, ii)].max()) if n_inter > 1 else 0.0
    maxIQ = float(C[np.ix_(ii, qi)].max()) if n_inter > 0 else 0.0
    maxQQ = float(C[np.ix_(qi, qi)].max()) if K > 1 else 0.0

    return {
        "rMM": rMM, "rMI": rMI, "rMQ": rMQ,
        "rII": rII, "rIQ": rIQ, "rQQ": rQQ,
        "maxMM": maxMM, "maxMI": maxMI, "maxMQ": maxMQ,
        "maxII": maxII, "maxIQ": maxIQ, "maxQQ": maxQQ,
        "C": C,
    }


def _group_sizes(K):
    n_inter = K * (K - 1) // 2
    return {
        "MM": K * (K - 1) // 2,
        "MI": K * n_inter,
        "MQ": K * K,
        "II": n_inter * (n_inter - 1) // 2 if n_inter > 1 else 1,
        "IQ": n_inter * K,
        "QQ": K * (K - 1) // 2,
    }


def _model_matrix_with_intercept(M):
    n, K = M.shape
    intercept = np.ones((n, 1))
    inter = np.array([M[:, i] * M[:, j]
                      for i in range(K) for j in range(i + 1, K)]).T
    quad = M ** 2
    if inter.size == 0:
        return np.hstack([intercept, M, quad])
    return np.hstack([intercept, M, inter, quad])


def d_optimal_objective(M):
    M_full = _model_matrix_with_intercept(M)
    N = M_full.shape[0]
    XtX_over_N = (M_full.T @ M_full) / N
    sign, logdet = np.linalg.slogdet(XtX_over_N)
    if sign <= 0 or not np.isfinite(logdet):
        return 1e6, {"logdet": float("-inf"), "rank_deficient": True}
    return -float(logdet), {"logdet": float(logdet), "rank_deficient": False}


def objective_lex(M, phase, lambda_soft=0.1, cb=None,
                  objective="lex_hybrid", beta=0.3):
    if cb is None:
        cb = correlation_breakdown(M)

    if objective == "d_optimal":
        J, info = d_optimal_objective(M)
        cb["d_logdet"] = info["logdet"]
        cb["d_rank_deficient"] = info["rank_deficient"]
        return J, cb

    K = M.shape[1]
    g = _group_sizes(K)
    avgMM = cb["rMM"] / max(g["MM"], 1)
    avgMI = cb["rMI"] / max(g["MI"], 1)
    avgMQ = cb["rMQ"] / max(g["MQ"], 1)
    avgII = cb.get("rII", 0.0) / max(g["II"], 1)
    avgIQ = cb.get("rIQ", 0.0) / max(g["IQ"], 1)
    avgQQ = cb.get("rQQ", 0.0) / max(g["QQ"], 1)

    if objective == "lex_sum":
        J = (cb["rMM"] + cb["rMQ"] + lambda_soft * cb["rMI"]) if phase == 1 else cb["rMI"]
    elif objective == "lex_avg":
        J = (avgMM + avgMI + avgMQ) if phase == 1 else avgMI
    elif objective == "lex_hybrid":
        if phase == 1:
            J = (avgMM + avgMI + avgMQ) + beta * (cb["maxMM"] + cb["maxMI"] + cb["maxMQ"])
        else:
            J = avgMI + beta * cb["maxMI"]
    elif objective == "single_hybrid":
        J = (avgMM + avgMI + avgMQ) + beta * (cb["maxMM"] + cb["maxMI"] + cb["maxMQ"])
    elif objective == "full_hybrid":
        avg = avgMM + avgMI + avgMQ + avgII + avgIQ + avgQQ
        max_ = (cb["maxMM"] + cb["maxMI"] + cb["maxMQ"]
                + cb.get("maxII", 0.0) + cb.get("maxIQ", 0.0)
                + cb.get("maxQQ", 0.0))
        J = avg + beta * max_
    elif objective == "main_only":
        J = avgMM + beta * cb["maxMM"]
    elif objective == "main_interaction":
        J = (avgMM + avgMI) + beta * (cb["maxMM"] + cb["maxMI"])
    elif objective == "main_quadratic":
        J = (avgMM + avgMQ) + beta * (cb["maxMM"] + cb["maxMQ"])
    elif objective == "interaction_heavy":
        avg = (0.15 * avgMM + 0.4 * avgMI + 0.15 * avgMQ
               + 0.15 * avgII + 0.15 * avgIQ)
        max_ = (0.15 * cb["maxMM"] + 0.4 * cb["maxMI"] + 0.15 * cb["maxMQ"]
                + 0.15 * cb.get("maxII", 0.0) + 0.15 * cb.get("maxIQ", 0.0))
        J = avg + beta * max_
    elif objective == "quadratic_heavy":
        avg = (0.15 * avgMM + 0.15 * avgMI + 0.4 * avgMQ
               + 0.15 * avgIQ + 0.15 * avgQQ)
        max_ = (0.15 * cb["maxMM"] + 0.15 * cb["maxMI"] + 0.4 * cb["maxMQ"]
                + 0.15 * cb.get("maxIQ", 0.0) + 0.15 * cb.get("maxQQ", 0.0))
        J = avg + beta * max_
    else:
        raise ValueError(f"unknown objective: {objective}")
    return J, cb


def load_initial_design(path):
    with open(path, "r") as f:
        first_line = f.readline().strip()

    skip = 1 if any(c.isalpha() for c in first_line) else 0
    delim = "," if "," in first_line else None

    raw = np.genfromtxt(path, delimiter=delim, skip_header=skip,
                        filling_values=np.nan, dtype=float)
    M = np.atleast_2d(raw).astype(float)

    all_nan_cols = np.all(np.isnan(M), axis=0)
    if all_nan_cols.any():
        dropped = np.where(all_nan_cols)[0].tolist()
        print(f"    dropping {len(dropped)} empty column(s) "
              f"(indices {dropped}, likely response/Y not yet filled in)")
        M = M[:, ~all_nan_cols]

    valid_mask = np.array([
        np.all(np.isin(M[~np.isnan(M[:, j]), j], LEVELS))
        and not np.any(np.isnan(M[:, j]))
        for j in range(M.shape[1])
    ])
    if not valid_mask.all():
        dropped = np.where(~valid_mask)[0].tolist()
        print(f"    auto-dropping {len(dropped)} non-design column(s) "
              f"(indices {dropped}, values outside {LEVELS} or contain NaN)")
        M = M[:, valid_mask]

    if M.shape[1] == 0:
        raise ValueError(
            f"after dropping non-design columns, no columns left. "
            f"Check that {path} contains design columns with values in {LEVELS}."
        )

    uniq = np.unique(M)
    if not set(uniq.tolist()).issubset(set(LEVELS)):
        raise ValueError(
            f"design columns contain values outside {LEVELS}: "
            f"unique = {uniq.tolist()}"
        )
    return M


def _inter_pairs(K):
    return [(a, b) for a in range(K) for b in range(a + 1, K)]


def _J_from_blocks(objective, phase, lambda_soft, beta, r, mx, K):
    g = _group_sizes(K)
    avgMM = r["MM"] / max(g["MM"], 1)
    avgMI = r["MI"] / max(g["MI"], 1)
    avgMQ = r["MQ"] / max(g["MQ"], 1)
    avgII = r["II"] / max(g["II"], 1)
    avgIQ = r["IQ"] / max(g["IQ"], 1)
    avgQQ = r["QQ"] / max(g["QQ"], 1)

    if objective == "lex_sum":
        return (r["MM"] + r["MQ"] + lambda_soft * r["MI"]) if phase == 1 else r["MI"]
    if objective == "lex_avg":
        return (avgMM + avgMI + avgMQ) if phase == 1 else avgMI
    if objective == "lex_hybrid":
        if phase == 1:
            return (avgMM + avgMI + avgMQ) + beta * (mx["MM"] + mx["MI"] + mx["MQ"])
        return avgMI + beta * mx["MI"]
    if objective == "single_hybrid":
        return (avgMM + avgMI + avgMQ) + beta * (mx["MM"] + mx["MI"] + mx["MQ"])
    if objective == "full_hybrid":
        avg = avgMM + avgMI + avgMQ + avgII + avgIQ + avgQQ
        max_ = mx["MM"] + mx["MI"] + mx["MQ"] + mx["II"] + mx["IQ"] + mx["QQ"]
        return avg + beta * max_
    if objective == "main_only":
        return avgMM + beta * mx["MM"]
    if objective == "main_interaction":
        return (avgMM + avgMI) + beta * (mx["MM"] + mx["MI"])
    if objective == "main_quadratic":
        return (avgMM + avgMQ) + beta * (mx["MM"] + mx["MQ"])
    if objective == "interaction_heavy":
        avg = (0.15 * avgMM + 0.4 * avgMI + 0.15 * avgMQ
               + 0.15 * avgII + 0.15 * avgIQ)
        max_ = (0.15 * mx["MM"] + 0.4 * mx["MI"] + 0.15 * mx["MQ"]
                + 0.15 * mx["II"] + 0.15 * mx["IQ"])
        return avg + beta * max_
    if objective == "quadratic_heavy":
        avg = (0.15 * avgMM + 0.15 * avgMI + 0.4 * avgMQ
               + 0.15 * avgIQ + 0.15 * avgQQ)
        max_ = (0.15 * mx["MM"] + 0.15 * mx["MI"] + 0.4 * mx["MQ"]
                + 0.15 * mx["IQ"] + 0.15 * mx["QQ"])
        return avg + beta * max_
    raise ValueError(f"unsupported objective for fast path: {objective}")


def all_swaps_objective(M, j, phase, lambda_soft, objective="lex_hybrid",
                        beta=0.3):
    pos = np.where(M[:, j] == +1)[0]
    neg = np.where(M[:, j] == -1)[0]
    if pos.size == 0 or neg.size == 0:
        return None

    K = M.shape[1]
    n_inter = K * (K - 1) // 2
    X = compute_model_matrix(M).astype(float)
    m = X.shape[1]
    norms = np.maximum(np.linalg.norm(X, axis=0), 1e-12)
    S = X.T @ X

    pairs = _inter_pairs(K)
    aff = [j] + [K + i for i, (a, b) in enumerate(pairs) if a == j or b == j]
    aff = np.array(aff, dtype=int)
    una = np.setdiff1d(np.arange(m), aff)

    W = np.empty((len(aff), M.shape[0]))
    W[0] = 1.0
    row = 1
    for i, (a, b) in enumerate(pairs):
        if a == j or b == j:
            W[row] = M[:, b if a == j else a]
            row += 1

    def _btype(idx):
        if idx < K:
            return "M"
        if idx < K + n_inter:
            return "I"
        return "Q"
    _block = {("M", "M"): "MM", ("M", "I"): "MI", ("M", "Q"): "MQ",
              ("I", "M"): "MI", ("I", "I"): "II", ("I", "Q"): "IQ",
              ("Q", "Q"): "QQ", ("I", "Q"): "IQ", ("Q", "I"): "IQ",
              ("Q", "M"): "MQ"}
    lab = np.empty((len(aff), len(una)), dtype="U2")
    for ui, u in enumerate(aff):
        for vi, v in enumerate(una):
            lab[ui, vi] = _block[(_btype(u), _btype(v))]

    C_old = np.abs(S) / np.outer(norms, norms)
    np.fill_diagonal(C_old, 0.0)
    C_old_AU = C_old[np.ix_(aff, una)]

    C_static = C_old.copy()
    C_static[np.ix_(aff, una)] = -1.0
    C_static[np.ix_(una, aff)] = -1.0
    mi_ = np.arange(K)
    ii_ = np.arange(K, K + n_inter)
    qi_ = np.arange(K + n_inter, K + n_inter + K)
    sl = {"MM": (mi_, mi_), "MI": (mi_, ii_), "MQ": (mi_, qi_),
          "II": (ii_, ii_), "IQ": (ii_, qi_), "QQ": (qi_, qi_)}
    cb0 = {}
    static_max, old_sum, masks = {}, {}, {}
    for b, (ri, ci) in sl.items():
        blk = C_old[np.ix_(ri, ci)]
        div = 2.0 if b in ("MM", "II", "QQ") else 1.0
        cb0["r" + b] = blk.sum() / div
        static_max[b] = C_static[np.ix_(ri, ci)].max() if blk.size else 0.0
        masks[b] = lab == b
        old_sum[b] = C_old_AU[masks[b]].sum()

    XU = X[:, una]
    G = W[:, :, None] * XU[None, :, :]
    Gp = G[:, pos, :]
    Gq = G[:, neg, :]
    dS = -2.0 * Gp[:, :, None, :] + 2.0 * Gq[:, None, :, :]
    S_AU = S[np.ix_(aff, una)]
    nAU = np.outer(norms[aff], norms[una])
    C_new = np.abs(S_AU[:, None, None, :] + dS) / nAU[:, None, None, :]

    r, mx = {}, {}
    for b in sl:
        mk = masks[b]
        if mk.any():
            sel = C_new[mk.nonzero()[0], :, :, mk.nonzero()[1]]
            r[b] = cb0["r" + b] - old_sum[b] + sel.sum(axis=0)
            mx[b] = np.maximum(static_max[b], sel.max(axis=0))
        else:
            r[b] = np.full((pos.size, neg.size), cb0["r" + b])
            mx[b] = np.full((pos.size, neg.size), static_max[b])

    J_all = _J_from_blocks(objective, phase, lambda_soft, beta, r, mx, K)
    return pos, neg, J_all


def best_single_swap(M, args):
    best = (np.inf, -1, -1, -1)
    for j in range(M.shape[1]):
        out = all_swaps_objective(M, j, 1, args.lambda_soft,
                                  objective=args.objective, beta=args.beta)
        if out is None:
            continue
        pos, neg, Jall = out
        a, b = np.unravel_index(int(np.argmin(Jall)), Jall.shape)
        if Jall[a, b] < best[0]:
            best = (float(Jall[a, b]), j, int(pos[a]), int(neg[b]))
    return best


def apply_swap(M, j, p, q):
    M2 = M.copy()
    M2[p, j], M2[q, j] = M2[q, j], M2[p, j]
    return M2


class _A:
    objective = "single_hybrid"
    beta = 0.3
    lambda_soft = 0.1


def J_of(M):
    J, _ = objective_lex(M, phase=1, lambda_soft=0.1,
                         cb=correlation_breakdown(M),
                         objective="single_hybrid", beta=0.3)
    return float(J)


def descend(M, max_steps=500):
    cur = J_of(M)
    for _ in range(max_steps):
        Jb, j, p, q = best_single_swap(M, _A)
        if not np.isfinite(Jb) or Jb >= cur - 1e-12:
            break
        M, cur = apply_swap(M, j, p, q), Jb
    return M, cur


def perturbed_start(M0, rng, n_swaps=15):
    M = M0.copy()
    for _ in range(n_swaps):
        K = M.shape[1]
        for _ in range(40):
            j = int(rng.integers(0, K))
            pos = np.where(M[:, j] == +1)[0]
            neg = np.where(M[:, j] == -1)[0]
            if pos.size and neg.size:
                M = apply_swap(M, j, int(rng.choice(pos)),
                               int(rng.choice(neg)))
                break
    return M


def find_inits():
    for d in INIT_DIRS:
        fs = sorted(glob.glob(os.path.join(d, "init_std_*.txt")))
        if fs:
            return fs
    raise FileNotFoundError(f"no init_std_*.txt in {INIT_DIRS}")


def iname(path):
    return os.path.basename(path).replace("init_std_", "").replace(
        ".txt", "")
