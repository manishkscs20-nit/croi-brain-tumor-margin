"""Grading experiment: does the crop margin change low-/high-grade classification?"""

import json
import math
import os
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision
from sklearn.metrics import roc_auc_score

from . import config as cfg
from .inference import predict_volume
from .preprocessing import load_patient
from .roi import select_slices
from .utils import check_budget, seed_everything


def g_window(mask2d, mu, H, W):
    """Square crop window of the 2-D ROI."""
    q = np.argwhere(mask2d)
    l, h = q.min(0), q.max(0)
    side = int(min(max(round((1 + 2 * mu) * max(h[0] - l[0], h[1] - l[1], cfg.ROI_MIN_SIZE)), 1), min(H, W)))
    r0 = int(np.clip(round((l[0] + h[0] - side) / 2), 0, H - side))
    c0 = int(np.clip(round((l[1] + h[1] - side) / 2), 0, W - side))
    return r0, c0, side


def g_resize(x):
    return (
        (
            np.stack(
                [
                    cv2.resize(
                        np.ascontiguousarray(c), (cfg.G_SIZE, cfg.G_SIZE), interpolation=cv2.INTER_AREA
                    )
                    for c in x
                ]
            )
            * 255
        )
        .round()
        .astype(np.uint8)
    )


def patient_crops(row, source, seg_net, seg_ck):
    """Crops of one patient at every margin from the reference or predicted mask."""
    vol, brain, reg = load_patient(row)
    gt = reg[0].astype(bool)
    H, W, D = brain.shape
    if source == "pred":
        src = predict_volume(seg_net, seg_ck, vol, brain)[0][0].astype(bool)
    else:
        src = gt
    fallback = int(not src.any())
    if fallback:
        src = brain.copy()
    zs = select_slices(src.sum((0, 1)).astype(float))
    out = {k: [] for k in cfg.G_LABELS}
    miss = {k: [0.0, 0.0] for k in cfg.G_LABELS}
    for z in zs:
        m2 = src[..., z] if src[..., z].any() else brain[..., z]
        g2 = gt[..., z]
        for mu, k in zip(cfg.G_MARGINS, cfg.G_LABELS):
            r0, c0, s = g_window(m2, mu, H, W)
            out[k].append(g_resize(vol[:, r0 : r0 + s, c0 : c0 + s, z]))
            miss[k][0] += g2.sum() - g2[r0 : r0 + s, c0 : c0 + s].sum()
            miss[k][1] += g2.sum()
        if cfg.G_WHOLE:
            out["whole"].append(g_resize(vol[:, :, :, z]))
            miss["whole"][1] += g2.sum()
    return (
        {k: np.stack(v) for k, v in out.items()},
        {k: (a / b if b > 0 else 0.0) for k, (a, b) in miss.items()},
        fallback,
        len(zs),
    )


def build_crop_set(split, source, splits, seg_net, seg_ck):
    """Crops of one cohort at every margin, cached per patient."""
    df = splits[split]
    if split == "external":
        df = df[df["label"].isin(["LGG", "HGG"])].reset_index(drop=True)
    d = os.path.join(cfg.G_CACHE, f"{split}_{source}_S{cfg.G_SIZE}")
    os.makedirs(d, exist_ok=True)
    t0 = time.time()
    n_new = 0
    recs = []
    for i, (_, row) in enumerate(df.iterrows()):
        f = os.path.join(d, f"{row['pid']}.npz")
        if not os.path.exists(f):
            check_budget(f"crops {split}/{source}", need_min=1.0)
            crops, miss, fb, k = patient_crops(row, source, seg_net, seg_ck)
            tmp = f + ".part.npz"
            np.savez_compressed(tmp, **crops, miss=json.dumps(miss), fallback=fb)
            os.replace(tmp, f)
            n_new += 1
        recs.append((row["pid"], int(row["label"] == "HGG"), f))
        if (i + 1) % 50 == 0:
            print(f"  [{split}/{source}] {i + 1}/{len(df)} patients ({time.time() - t0:.0f}s, {n_new} new)")
    X = {k: [] for k in cfg.G_LABELS}
    pidx, ys, pids, qc = [], [], [], []
    for j, (pid, y, f) in enumerate(recs):
        z = np.load(f)
        for k in cfg.G_LABELS:
            X[k].append(z[k])
        n = len(z[cfg.G_LABELS[0]])
        pidx += [j] * n
        ys.append(y)
        pids.append(pid)
        qc.append(
            {
                "pid": pid,
                "y": y,
                "fallback": int(z["fallback"]),
                "n_slices": n,
                **{f"miss_{k}": v for k, v in json.loads(str(z["miss"])).items()},
            }
        )
    X = {k: np.concatenate(v) for k, v in X.items()}
    print(
        f"  [{split}/{source}] {len(pids)} patients ({sum(ys)} HGG / {len(ys) - sum(ys)} LGG), {len(pidx)} slices"
    )
    return dict(X=X, pidx=np.array(pidx), y=np.array(ys), pid=np.array(pids), qc=pd.DataFrame(qc))


def make_grader():
    """ResNet-18 with four input channels."""
    w = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if cfg.G_PRETRAINED else None
    net = torchvision.models.resnet18(weights=w)
    c1 = net.conv1
    new = nn.Conv2d(4, 64, 7, 2, 3, bias=False)
    with torch.no_grad():
        new.weight.copy_(c1.weight.mean(1, keepdim=True).repeat(1, 4, 1, 1))
    net.conv1 = new
    net.fc = nn.Linear(net.fc.in_features, 1)
    return net


def g_norm(x):
    return (x.float() / 255 - 0.5) / 0.25


def g_augment(x):
    if random.random() < 0.5:
        x = x.flip(-1)
    if random.random() < 0.5:
        x = x.flip(-2)
    k = random.randint(0, 3)
    if k:
        x = torch.rot90(x, k, (-2, -1))
    s = torch.empty(x.shape[0], x.shape[1], 1, 1, device=x.device).uniform_(0.9, 1.1)
    return x * s


def auc(y, p):
    return float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan")


@torch.no_grad()
def g_predict(net, C, key, bs=128):
    net.eval()
    X = C["X"][key]
    p = np.zeros(len(X))
    for i in range(0, len(X), bs):
        x = g_norm(torch.from_numpy(X[i : i + bs]).to(cfg.device))
        with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", enabled=cfg.USE_AMP):
            l = (net(x).float() + net(x.flip(-1)).float()) / 2
        p[i : i + bs] = torch.sigmoid(l).squeeze(1).cpu().numpy()
    pp = np.bincount(C["pidx"], weights=p, minlength=len(C["y"])) / np.bincount(
        C["pidx"], minlength=len(C["y"])
    )
    return pp


def train_grader(key, seed, crops):
    """Trains one ResNet-18 and returns its patient-level predictions."""
    f = os.path.join(cfg.G_DIR, f"pred_{key}_seed{seed}.csv")
    if os.path.exists(f):
        return pd.read_csv(f)
    check_budget(f"grader {key} seed {seed}", need_min=3.0)
    seed_everything(seed)
    C = crops["train"]
    X = C["X"][key]
    y_s = C["y"][C["pidx"]].astype(np.float32)
    net = make_grader().to(cfg.device)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.G_LR, weight_decay=1e-4)
    steps = cfg.G_EPOCHS * int(math.ceil(len(X) / cfg.G_BATCH))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.G_LR, total_steps=steps, pct_start=0.1)
    pw = torch.tensor(
        [(y_s == 0).sum() / max((y_s == 1).sum(), 1)], device=cfg.device
    )  # class weight: LGG and HGG count equally
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.USE_AMP)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    for ep in range(cfg.G_EPOCHS):
        net.train()
        perm = rng.permutation(len(X))
        tl = 0.0
        for i in range(0, len(perm), cfg.G_BATCH):
            b = np.sort(perm[i : i + cfg.G_BATCH])
            if len(b) < 2:
                continue
            x = g_augment(g_norm(torch.from_numpy(X[b]).to(cfg.device)))
            yy = torch.from_numpy(y_s[b]).to(cfg.device)
            with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", enabled=cfg.USE_AMP):
                loss = lossf(net(x).float().squeeze(1), yy)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            tl += loss.item() * len(b)
        if ep + 1 in (1, cfg.G_EPOCHS) or (ep + 1) % 10 == 0:
            pv = g_predict(net, crops["val"], key)
            auc_v = auc(crops["val"]["y"], pv)
            print(
                f"  [{key} s{seed}] ep {ep + 1}/{cfg.G_EPOCHS} train loss {tl / len(X):.4f} | val AUC {auc_v:.3f} (monitor only) | {time.time() - t0:.0f}s"
            )
    rows = []
    for s in [k for k in crops if k != "train"]:
        pp = g_predict(net, crops[s], key)
        rows += [
            {"set": s, "pid": a, "y": int(b), "p": float(c)}
            for a, b, c in zip(crops[s]["pid"], crops[s]["y"], pp)
        ]
    out = pd.DataFrame(rows).assign(crop=key, seed=seed)
    out.to_csv(f + ".part", index=False)
    os.replace(f + ".part", f)
    return out


def strat_boot_idx(y, rng):
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
