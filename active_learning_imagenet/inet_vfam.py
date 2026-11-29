from __future__ import annotations

import copy
import os

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import inet_bigdsd as bd
import inet_core as ic

DEV = ic.DEV
K_NN = 16
MEAN = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)


class ISAB(nn.Module):
    def __init__(self, d, m=32, heads=4):
        super().__init__()
        self.I = nn.Parameter(torch.randn(1, m, d) * 0.1)
        self.a1 = nn.MultiheadAttention(d, heads, batch_first=True)
        self.a2 = nn.MultiheadAttention(d, heads, batch_first=True)
        self.f1 = nn.Sequential(nn.Linear(d, d), nn.ReLU())
        self.f2 = nn.Sequential(nn.Linear(d, d), nn.ReLU())

    def forward(self, X):
        H = self.I + self.a1(self.I, X, X, need_weights=False)[0]
        H = H + self.f1(H)
        Y = X + self.a2(X, H, H, need_weights=False)[0]
        return Y + self.f2(Y)


class SetISAB(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        self.inp = nn.Linear(7, d)
        self.b1, self.b2 = ISAB(d), ISAB(d)
        self.out = nn.Linear(d, 1)

    def forward(self, D, Xn=None):
        h = self.b2(self.b1(self.inp(D).unsqueeze(0)))
        return self.out(h).view(-1)


def spearman_states(pred_by_state, states, idx):
    return bd.per_state_rho(
        np.concatenate([pred_by_state[i] for i in idx]),
        np.concatenate([states[i]["g"] for i in idx]),
        np.concatenate([np.full(len(states[i]["g"]), i) for i in idx]))


@torch.no_grad()
def context(Xn, thumbs=None, chunk=2048):
    nb, sm = [], []
    for i in range(0, len(Xn), chunk):
        s = (Xn[i:i + chunk] @ Xn.T).float()
        s[torch.arange(len(s)), torch.arange(i, i + len(s))] = -2
        v, j = s.topk(K_NN, 1)
        nb.append(j)
        sm.append(v.half())
    th = None if thumbs is None else torch.as_tensor(np.asarray(thumbs), device=DEV)
    return dict(nbr=torch.cat(nb), sim=torch.cat(sm), thumbs=th)


def normed(Xtr, idx):
    return F.normalize(torch.as_tensor(Xtr[idx], device=DEV).float(), dim=1).half()


def load_thumbs(thumb_dir, feat_dir):
    a = open(os.path.join(thumb_dir, "train_names.txt")).read().split()
    b = open(os.path.join(feat_dir, "train_names.txt")).read().split()
    assert a == b, "thumbnail rows are not in feature order"
    return np.load(os.path.join(thumb_dir, "train_feats.npy"), mmap_mode="r")


class MLP7(nn.Module):
    whole = False

    def __init__(self, d=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(7, d), nn.ReLU(), nn.Linear(d, d),
                               nn.ReLU(), nn.Linear(d, 1))

    def forward(self, D, ctx, rows):
        return self.f(D[rows]).view(-1)


class SetTF(nn.Module):
    whole = True

    def __init__(self):
        super().__init__()
        self.net = SetISAB()

    def forward(self, D, ctx, rows):
        out = self.net(D)
        return out if rows is None else out[rows]


class SAGE(nn.Module):
    whole = True

    def __init__(self, d=64, k=10):
        super().__init__()
        self.k = k
        self.l1, self.r1 = nn.Linear(7, d), nn.Linear(7, d, bias=False)
        self.l2, self.r2 = nn.Linear(d, d), nn.Linear(d, d, bias=False)
        self.out = nn.Linear(d, 1)

    def forward(self, D, ctx, rows):
        nb = ctx["nbr"][:, :self.k]
        h = torch.relu(self.l1(D[nb].mean(1)) + self.r1(D))
        h = torch.relu(self.l2(h[nb].mean(1)) + self.r2(h))
        out = self.out(h).view(-1)
        return out if rows is None else out[rows]


class NbrTF(nn.Module):
    whole = False

    def __init__(self, d=64, layers=2, heads=4):
        super().__init__()
        self.inp = nn.Linear(8, d)
        self.pos = nn.Parameter(torch.zeros(1, K_NN + 1, d))
        layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout=0.0,
                                           batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Linear(d, 1)

    def forward(self, D, ctx, rows):
        tok = torch.cat([rows[:, None], ctx["nbr"][rows]], 1)
        sim = torch.cat([torch.ones(len(rows), 1, device=DEV),
                         ctx["sim"][rows].float()], 1)
        x = self.inp(torch.cat([D[tok], sim[..., None]], 2)) + self.pos
        return self.out(self.enc(x)[:, 0]).view(-1)


class ThumbCNN(nn.Module):
    whole = False

    def __init__(self, d=64):
        super().__init__()

        def blk(a, b):
            return [nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                    nn.MaxPool2d(2)]
        self.conv = nn.Sequential(*blk(3, 32), *blk(32, 64), *blk(64, 128),
                                  nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(128 + 7, d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, D, ctx, rows):
        x = ctx["thumbs"][rows].view(-1, 32, 32, 3).permute(0, 3, 1, 2).float() / 255
        x = (x - MEAN.to(x.device)) / STD.to(x.device)
        return self.head(torch.cat([self.conv(x), D[rows]], 1)).view(-1)


MODELS = {"mlp7": MLP7, "settf": SetTF, "gnn": SAGE, "tf": NbrTF, "cnn": ThumbCNN}


def fit(net, states, ctxs, tr, va, args):
    torch.manual_seed(0)
    net = net.to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(0)

    def inputs(i):
        st = states[i]
        return (torch.as_tensor(st["D"], device=DEV).float(), ctxs[st["ep"]],
                torch.as_tensor(st["cand"], device=DEV))

    best, keep, wait = -np.inf, None, 0
    for ep in range(args.max_epochs):
        net.train()
        for i in rng.permutation(tr):
            D, ctx, c = inputs(i)
            g = torch.as_tensor(states[i]["g"], device=DEV)
            parts = ([torch.arange(len(c), device=DEV)] if net.whole else
                     torch.randperm(len(c), device=DEV).split(args.row_batch))
            for b in parts:
                loss = ((net(D, ctx, c[b]) - g[b]) ** 2).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            pv = {i: score(net, *inputs(i)).cpu().numpy() for i in va}
        rho = spearman_states(pv, states, va)
        print(f"    epoch {ep}: val Spearman {rho:.3f}", flush=True)
        if rho > best + 1e-4:
            best, wait, keep = rho, 0, copy.deepcopy(net.state_dict())
        else:
            wait += 1
            if wait >= args.patience:
                break
    net.load_state_dict(keep)
    return net.eval(), best


@torch.no_grad()
def score(net, D, ctx, rows=None, chunk=16384):
    if rows is None:
        if net.whole:
            return net(D, ctx, None)
        rows = torch.arange(len(D), device=DEV)
    if net.whole:
        return net(D, ctx, rows)
    return torch.cat([net(D, ctx, rows[i:i + chunk])
                      for i in range(0, len(rows), chunk)])
