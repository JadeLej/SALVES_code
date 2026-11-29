from __future__ import annotations

import argparse
import glob
import io
import os
import tarfile
import time
from multiprocessing import Pool

import numpy as np

CROP, RESIZE = 224, 256
HUB = {"swav_resnet50": ("swav", "resnet50"), "vicreg_resnet50": ("vicreg", "resnet50"),
       "barlowtwins_resnet50": ("barlowtwins", "resnet50")}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def decode(item):
    from PIL import Image
    name, data = item
    im = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = im.size
    s = RESIZE / min(w, h)
    im = im.resize((max(CROP, round(w * s)), max(CROP, round(h * s))),
                   Image.BICUBIC)
    w, h = im.size
    l, t = (w - CROP) // 2, (h - CROP) // 2
    return name, np.asarray(im.crop((l, t, l + CROP, t + CROP)), np.uint8)


def stream(path, skip, limit):
    n = 0
    with tarfile.open(path, "r|gz") as tf:
        for m in tf:
            if not m.isfile():
                continue
            n += 1
            if n <= skip:
                continue
            yield m.name, tf.extractfile(m).read()
            if limit and n >= limit:
                return


def chunks(it, size):
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def thumbs(imgs, size=32, chunk=512):
    f = CROP // size
    out = []
    for i in range(0, len(imgs), chunk):
        a = np.stack(imgs[i:i + chunk]).astype(np.float32)
        a = a.reshape(len(a), size, f, size, f, 3).mean((2, 4))
        out.append(np.round(a).astype(np.uint8).reshape(len(a), -1))
    return np.concatenate(out)


def load_model(kind, device):
    if kind == "thumb32":
        return None
    import torch
    if kind == "dummy":
        m = torch.nn.Sequential(torch.nn.Conv2d(3, 16, 14, 14),
                                torch.nn.AdaptiveAvgPool2d(1),
                                torch.nn.Flatten(), torch.nn.Linear(16, 384))
    else:
        repo, entry = HUB.get(kind, ("dino" if kind.startswith("dino_") else "dinov2", kind))
        base = os.path.join(os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch")), "hub")
        torch.hub.set_dir(os.path.join(base, kind) if kind in HUB else base)
        local = os.path.join(torch.hub.get_dir(),
                             f"facebookresearch_{repo}_main")
        m = (torch.hub.load(local, entry, source="local")
             if os.path.isdir(local) else
             torch.hub.load(f"facebookresearch/{repo}:main", entry,
                            skip_validation=True))
        if isinstance(getattr(m, "fc", None), torch.nn.Linear):
            m.fc = torch.nn.Identity()
    m = m.eval().to(device)
    with torch.inference_mode():
        out = m(torch.zeros(2, 3, CROP, CROP, device=device))
    assert out.ndim == 2, f"{kind}: the model must return one vector per image, got {tuple(out.shape)}"
    print(f"  {kind}: {out.shape[1]} features per image", flush=True)
    return m


def embed(model, imgs, device, batch):
    import torch
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    out = []
    with torch.inference_mode(), torch.autocast(
            device_type="cuda" if device.startswith("cuda") else "cpu",
            dtype=torch.float16, enabled=device.startswith("cuda")):
        for i in range(0, len(imgs), batch):
            x = torch.from_numpy(np.stack(imgs[i:i + batch])).to(device)
            x = (x.permute(0, 3, 1, 2).float() / 255.0 - mean) / std
            out.append(model(x).float().cpu().numpy().astype(np.float16))
    return np.concatenate(out)


def merge(out_dir, split):
    shards = sorted(glob.glob(os.path.join(out_dir, f"{split}_shard_*.npz")))
    feats, names = [], []
    for s in shards:
        with np.load(s) as z:
            feats.append(z["feats"])
            names += list(z["names"])
    feats = np.concatenate(feats)
    wnids = [n.split("/")[-2] for n in names]
    cfile = os.path.join(out_dir, "classes.txt")
    classes = sorted(set(wnids))
    if os.path.exists(cfile):
        known = open(cfile).read().split()
        assert set(classes) <= set(known), "class ids differ between splits"
        classes = known
    else:
        with open(cfile, "w") as f:
            f.write("\n".join(classes) + "\n")
    idx = {c: i for i, c in enumerate(classes)}
    labels = np.array([idx[w] for w in wnids], np.int16)
    np.save(os.path.join(out_dir, f"{split}_feats.npy"), feats)
    np.save(os.path.join(out_dir, f"{split}_labels.npy"), labels)
    with open(os.path.join(out_dir, f"{split}_names.txt"), "w") as f:
        f.write("\n".join(names) + "\n")
    for s in shards:
        os.remove(s)
    return feats.shape, len(classes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tar", required=True)
    ap.add_argument("--split", required=True, choices=["train", "val"])
    ap.add_argument("--out-dir", default="features")
    ap.add_argument("--model", default="dinov2_vits14")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--workers", type=int, default=max(1, os.cpu_count() - 2))
    ap.add_argument("--shard", type=int, default=100000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    done = sorted(glob.glob(os.path.join(args.out_dir,
                                         f"{args.split}_shard_*.npz")))
    if done and not args.resume:
        raise SystemExit(f"{len(done)} shards already in {args.out_dir}; "
                         "use --resume or delete them")
    skip = 0
    for s in done:
        with np.load(s) as z:
            skip += len(z["names"])
    k = len(done)
    print(f"  {args.split}: model {args.model} on {args.device}, "
          f"{args.workers} decode workers, resuming after {skip} images",
          flush=True)

    model = load_model(args.model, args.device)
    t0 = time.time()
    n_new, feats, names = 0, [], []
    with Pool(args.workers) as pool:
        for chunk in chunks(stream(args.tar, skip, args.limit), 4096):
            dec = pool.map(decode, chunk, chunksize=32)
            imgs = [a for _, a in dec]
            feats.append(thumbs(imgs) if model is None else
                         embed(model, imgs, args.device, args.batch))
            names += [n for n, _ in dec]
            n_new += len(dec)
            if len(names) >= args.shard:
                np.savez(os.path.join(args.out_dir,
                                      f"{args.split}_shard_{k:03d}.npz"),
                         feats=np.concatenate(feats), names=np.array(names))
                k, feats, names = k + 1, [], []
            rate = n_new / max(time.time() - t0, 1e-9)
            print(f"  {skip + n_new:>9} images  {rate:6.0f} img/s  "
                  f"[{time.time() - t0:.0f}s]", flush=True)
    if names:
        np.savez(os.path.join(args.out_dir, f"{args.split}_shard_{k:03d}.npz"),
                 feats=np.concatenate(feats), names=np.array(names))
    shape, n_cls = merge(args.out_dir, args.split)
    print(f"  done: {args.split}_feats.npy {shape}, {n_cls} classes, "
          f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
