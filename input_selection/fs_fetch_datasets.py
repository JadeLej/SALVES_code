from __future__ import annotations

import argparse
import io
import os
import urllib.request

import numpy as np

DEST = os.path.join("fs_results", "data_cache")
UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/arcene/"
CASI = "https://web.stanford.edu/~hastie/CASI_files/DATA/prostmat.csv"


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    return urllib.request.urlopen(req, timeout=180).read().decode()


def arcene():
    Xtr = np.loadtxt(io.StringIO(get(UCI + "ARCENE/arcene_train.data")))
    ytr = np.loadtxt(io.StringIO(get(UCI + "ARCENE/arcene_train.labels")))
    Xva = np.loadtxt(io.StringIO(get(UCI + "ARCENE/arcene_valid.data")))
    yva = np.loadtxt(io.StringIO(get(UCI + "arcene_valid.labels")))
    X = np.vstack([Xtr, Xva])
    y = (np.concatenate([ytr, yva]) > 0).astype(int)
    return X, y


def prostate():
    lines = get(CASI).strip().splitlines()
    header = [h.strip().strip('"').lower() for h in lines[0].split(",")]
    X = np.array([[float(v) for v in ln.split(",")]
                  for ln in lines[1:]]).T
    y = np.array([0 if h == "control" else 1 for h in header])
    assert X.shape[0] == len(y)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    for name, fn in (("arcene", arcene), ("prostate", prostate)):
        X, y = fn()
        path = os.path.join(DEST, f"{name}.npz")
        print(f"{name}: {X.shape}, classes {np.bincount(y)}")
        if args.check:
            c = np.load(path)
            same = (c["X"].shape == X.shape and np.allclose(c["X"], X)
                    and np.array_equal(c["y"], y))
            print(f"  matches {path}: {same}")
        else:
            os.makedirs(DEST, exist_ok=True)
            np.savez_compressed(path, X=X, y=y)
            print(f"  wrote {path}")


if __name__ == "__main__":
    main()
