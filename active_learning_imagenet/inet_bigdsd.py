from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
from torch import nn

import inet_core as ic
import inet_signals as isg

DEV = ic.DEV

FACTORS = [
    ("depth", "num", (2, 3, 4), "int"),
    ("width", "num", (64, 256, 1024), "int"),
    ("lr", "num", (1e-4, 3e-4, 1e-3), "log"),
    ("wd", "num", (1e-6, 1e-4, 1e-2), "log"),
    ("dropout", "num", (0.0, 0.15, 0.3), "lin"),
    ("batch", "num", (256, 1024, 4096), "int"),
    ("patience", "num", (3, 5, 10), "int"),
    ("activation", "cat", ("relu", "gelu"), None),
    ("layernorm", "cat", (False, True), None),
    ("ensemble", "cat", (1, 3), None),
    ("loss", "cat", ("mse", "rank"), None),
    ("target", "cat", ("z", "rank"), None),
    ("episodes", "num", (2, 4, 6), "int"),
    ("candidates", "num", (2500, 5000, 10000), "int"),
    ("signals", "num", ("base", "base+A", "all"), "set"),
    ("cluster_mult", "num", (0.5, 1.0, 2.0), "log"),
    ("typ_weight", "num", (0.0, 0.5, 1.0), "lin"),
    ("cluster_order", "cat", ("size", "score"), None),
]
DEFAULT = dict(depth=2, width=64, lr=1e-3, wd=1e-4, dropout=0.0, batch=1024,
               patience=5, activation="relu", layernorm=False, ensemble=1,
               loss="mse", target="z", episodes=6, candidates=10000,
               signals="base", cluster_mult=1.0, typ_weight=0.0,
               cluster_order="size")
BEST16 = dict(depth=4, width=1024, lr=1e-4, wd=1e-2, dropout=0.0, batch=256,
              patience=3, activation="gelu", layernorm=True, ensemble=1,
              loss="mse", target="z", episodes=6, candidates=2500,
              signals="all", cluster_mult=2.0, typ_weight=0.5,
              cluster_order="score")
SIGNAL_SETS = {"base": ["base"], "base+A": ["base", "A"],
               "all": list(isg.FAMILIES)}

TYP = isg.ALL_NAMES.index("typicality")


def decode(x):
    cfg = {}
    for (name, kind, lv, scale), v in zip(FACTORS, x):
        if kind == "cat":
            cfg[name] = lv[0] if v < 0 else lv[1]
        elif scale == "set":
            cfg[name] = lv[int(np.clip(np.round(v), -1, 1)) + 1]
        else:
            cfg[name] = decode_level((name, lv[0], lv[1], lv[2],
                                      "lin" if scale == "lin" else
                                      ("int" if scale == "int" else "log")), v)
    return cfg


def encode(cfg):
    x = []
    for name, kind, lv, scale in FACTORS:
        v = cfg[name]
        if kind == "cat" or scale == "set":
            x.append({lv[0]: -1, lv[-1]: 1}.get(v, 0))
        elif scale == "lin":
            x.append((v - lv[1]) / (lv[2] - lv[1]) if v >= lv[1]
                     else (v - lv[1]) / (lv[1] - lv[0]))
        else:
            a, b, c = np.log(lv)
            x.append((np.log(v) - b) / ((c - b) if v >= lv[1] else (b - a)))
    return np.array(x)


def make_net(d_in, cfg):
    layers, d = [], d_in
    for _ in range(cfg["depth"]):
        layers.append(nn.Linear(d, cfg["width"]))
        if cfg["layernorm"]:
            layers.append(nn.LayerNorm(cfg["width"]))
        layers.append(nn.GELU() if cfg["activation"] == "gelu" else nn.ReLU())
        if cfg["dropout"] > 0:
            layers.append(nn.Dropout(cfg["dropout"]))
        d = cfg["width"]
    return nn.Sequential(*layers, nn.Linear(d, 1)).to(DEV)


def select_rows(eid, sid, cfg, train_eps, seed):
    rng = np.random.default_rng(seed)
    keep = []
    for e in train_eps[:cfg["episodes"]]:
        for s in np.unique(sid[eid == e]):
            rows = np.where(sid == s)[0]
            keep.append(rows if cfg["candidates"] >= len(rows) else
                        rng.choice(rows, cfg["candidates"], replace=False))
    return np.concatenate(keep)


def train_one(X, t, sid, tr, va_rows, g, cfg, seed, max_epochs):
    torch.manual_seed(seed)
    net = make_net(X.shape[1], cfg)
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"],
                           weight_decay=cfg["wd"])
    Xt = torch.as_tensor(X, device=DEV)
    T = torch.as_tensor(t, device=DEV)
    Xv = Xt[torch.as_tensor(va_rows, device=DEV)]
    rng = np.random.default_rng(seed)
    by_state = {s: tr[sid[tr] == s] for s in np.unique(sid[tr])}
    states = list(by_state)
    steps = max(1, len(tr) // cfg["batch"])
    best, state, wait = -np.inf, None, 0
    for ep in range(max_epochs):
        net.train()
        if cfg["loss"] == "mse":
            for b in np.array_split(rng.permutation(tr), steps):
                b = torch.as_tensor(b, device=DEV)
                loss = ((net(Xt[b]).squeeze(1) - T[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        else:
            for _ in range(steps):
                rows = by_state[states[rng.integers(len(states))]]
                i = torch.as_tensor(rng.choice(rows, cfg["batch"]), device=DEV)
                j = torch.as_tensor(rng.choice(rows, cfg["batch"]), device=DEV)
                sign = torch.sign(T[i] - T[j])
                keep = sign != 0
                if not bool(keep.any()):
                    continue
                diff = (net(Xt[i]) - net(Xt[j])).squeeze(1)
                loss = nn.functional.softplus(-sign[keep] * diff[keep]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xv).squeeze(1).cpu().numpy()
        rho = per_state_rho(pv, g[va_rows], sid[va_rows])
        if not np.isfinite(rho):
            rho = -1.0
        if state is None or rho > best + 1e-4:
            best, wait, state = rho, 0, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    net.load_state_dict(state)
    return net.eval(), best


def train(corpus, cfg, seed, args):
    S, g, sid, eid = corpus
    cols = isg.columns(SIGNAL_SETS[cfg["signals"]])
    val_eps = np.arange(args.episodes - args.val_episodes, args.episodes)
    train_eps = [e for e in range(args.episodes) if e not in val_eps]
    tr = select_rows(eid, sid, cfg, train_eps, seed)
    va_rows = np.where(np.isin(eid, val_eps))[0]
    if cfg["target"] == "z":
        t = g
    else:
        t = pd.Series(g).groupby(sid).rank(pct=True).values
        t = ((t - 0.5) * np.sqrt(12)).astype(np.float32)
    X = S[:, cols]
    nets, rhos = [], []
    for k in range(cfg["ensemble"]):
        net, rho = train_one(X, t.astype(np.float32), sid, tr, va_rows, g,
                             cfg, seed + 1000 * k, args.max_epochs)
        nets.append(net)
        rhos.append(rho)

    def predict(Z):
        with torch.no_grad():
            return torch.stack([n(Z).squeeze(1) for n in nets]).mean(0)
    with torch.no_grad():
        Xv = torch.as_tensor(X[va_rows], device=DEV)
        rho_ens = per_state_rho(predict(Xv).cpu().numpy(), g[va_rows],
                                sid[va_rows])
    return predict, cols, float(rho_ens if np.isfinite(rho_ens) else -1)


@torch.no_grad()
def pick(score, cl, mask, lab, B, order):
    Kc = int(cl.max()) + 1
    size = torch.bincount(cl, minlength=Kc).float()
    covered = torch.zeros(Kc, dtype=torch.bool, device=DEV)
    covered[cl[torch.as_tensor(lab, device=DEV)]] = True
    sm = torch.where(mask, score, torch.full_like(score, -float("inf")))
    best = torch.full((Kc,), -float("inf"), device=DEV).scatter_reduce(
        0, cl, sm, "amax")
    idx = torch.where((sm == best[cl]) & torch.isfinite(sm))[0]
    c_of = cl[idx]
    o = torch.argsort(c_of, stable=True)
    cs, ids = c_of[o], idx[o]
    first = torch.ones_like(cs, dtype=torch.bool)
    first[1:] = cs[1:] != cs[:-1]
    rep = torch.full((Kc,), -1, dtype=torch.long, device=DEV)
    rep[cs[first]] = ids[first]
    key = size if order == "size" else torch.where(
        torch.isfinite(best), best, torch.full_like(best, -1e9))
    ordr = torch.argsort(key - 1e12 * covered.float(), descending=True)
    picks = rep[ordr]
    picks = picks[picks >= 0][:B]
    if len(picks) < B:
        sm[picks] = -float("inf")
        picks = torch.cat([picks, sm.topk(B - len(picks)).indices])
    return picks.cpu().numpy()


def make_chooser(cfg, predict, cols):
    cols_t = torch.as_tensor(cols, device=DEV)

    @torch.no_grad()
    def ch(env, st, B, rng):
        if not hasattr(env, "geo"):
            env.geo = isg.PoolGeometry(env)
        if st["round_frac"] == 0:
            env.prev_pred = None
        K = max(2, int(round(cfg["cluster_mult"] * (len(st["lab"]) + B))))
        cl = isg.kmeans_with_centres(env.pool.n, K,
                                     seed=int(rng.integers(1 << 31)))
        S, env.prev_pred = isg.state_signals_v2(
            env, env.geo, st["lab"], st["P"], st["W"], st["round_frac"], cl,
            env.prev_pred, seed=int(rng.integers(1 << 31)))
        v = isg.quantile(predict(S[:, cols_t]).float())
        score = v + cfg["typ_weight"] * S[:, TYP]
        return pick(score, cl[0], st["mask"], st["lab"], B,
                    cfg["cluster_order"])
    return ch


def setup(args):
    Xtr, ytr, Xva, yva = ic.load_features(args.features)
    mu = torch.as_tensor(Xtr.mean(0, dtype=np.float64), device=DEV).float()
    sd = torch.as_tensor(Xtr.std(0, dtype=np.float64), device=DEV).float()
    A, Bh = ic.halves(ytr)
    orc = ic.sample_pool(A, ytr, 20, 7)
    rest = np.setdiff1d(A, orc)
    z = np.load("results/inet_corpus_v2.npz")
    corpus = (z["S"], z["g"], z["sid"], z["eid"])
    return Xtr, ytr, Xva, yva, mu, sd, rest, orc, Bh, corpus


def decode_level(spec, x):
    name, lo, mid, hi, scale = spec
    if scale == "lin":
        return mid + x * (hi - mid if x > 0 else mid - lo)
    a, b, c = np.log(lo), np.log(mid), np.log(hi)
    val = float(np.exp(b + x * (c - b if x > 0 else b - a)))
    return int(round(val)) if scale == "int" else val


def per_state_rho(pred, g, sid):
    rhos = []
    for s in np.unique(sid):
        m = sid == s
        a = pd.Series(pred[m]).rank().values
        b = pd.Series(g[m]).rank().values
        rhos.append(np.corrcoef(a, b)[0, 1])
    return float(np.nanmean(rhos))
