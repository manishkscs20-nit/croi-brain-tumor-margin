"""Training of the reconstruction prior (step 1) and of the segmentation networks (step 2)."""

import copy
import math
import os
import random
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from . import config as cfg
from .losses import region_probs, seg_loss, signed_distance
from .models import (
    PRIOR_STATES,
    FrozenPrior,
    TumorPriorNet,
    build_model,
    count_params,
    uses_prior,
)
from .preprocessing import get_slices
from .utils import atomic_torch_save, check_budget, saved_file, seed_everything, torch_load


def augment(x, y):
    if random.random() < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if random.random() < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = random.randint(0, 3)
    if k:
        x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    B, C = x.shape[:2]
    scale = 1 + 0.2 * (torch.rand(B, C, 1, 1, device=x.device) - 0.5)
    shift = 0.1 * (torch.rand(B, C, 1, 1, device=x.device) - 0.5)
    gamma = torch.exp(0.3 * (torch.rand(B, 1, 1, 1, device=x.device) - 0.5))
    return (x.clamp(0, 1) ** gamma) * scale + shift, y


@torch.no_grad()
def tta_probs(net, x, nested, tta=cfg.TTA):
    net.eval()
    f = lambda z: region_probs(net(z), nested)
    p = f(x)
    if tta in ("hflip", "flip4"):
        p = p + f(x.flip(-1)).flip(-1)
    if tta == "flip4":
        p = p + f(x.flip(-2)).flip(-2) + f(x.flip(-1, -2)).flip(-1, -2)
    return p / {"none": 1, "hflip": 2, "flip4": 4}[tta]


def val_dice(net, X, Y, nested, thresholds=(0.5,), tta="none", bs=32):
    """Pooled slice Dice per region for each threshold, shape (len(thresholds), 3)."""
    inter = np.zeros((len(thresholds), 3))
    tot = np.zeros((len(thresholds), 3))
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i : i + bs]).to(cfg.device).float().div_(255)
        y = torch.from_numpy(Y[i : i + bs]).to(cfg.device).float()
        p = tta_probs(net, x, nested, tta)
        for t, th in enumerate(thresholds):
            pb = (p > th).float()
            inter[t] += (pb * y).sum((0, 2, 3)).cpu().numpy()
            tot[t] += (pb.sum((0, 2, 3)) + y.sum((0, 2, 3))).cpu().numpy()
    return 2 * inter / (tot + 1e-6)


def model_file(name, net):
    """Path of the final weights of a model."""
    suffix = f"_prior{cfg.PRIOR_VERSION}.pth" if uses_prior(net) else ".pth"
    return saved_file(cfg.MODEL_DIR, name, suffix)


def prior_file(ctx, prompt):
    return f"{cfg.PRIOR_DIR}/TumourPrior_{cfg.PRIOR_VERSION}_{prompt}_c{ctx}.pth"


def prior_target(x, y, ctx=cfg.SEG_CONTEXT, prompt=cfg.PRIOR_PROMPT):
    """Center slice of the four sequences multiplied by the tumor prompt."""
    n = 2 * ctx + 1
    img = x[:, [m * n + ctx for m in range(4)]].clamp(0, 1)
    wt = y[:, :1]
    if prompt == "paired":
        return torch.cat([img[:, :2] * y[:, 1:2], img[:, 2:] * wt], 1)
    if prompt == "box":
        rows, cols = wt.amax(3, keepdim=True), wt.amax(2, keepdim=True)  # (B,1,H,1), (B,1,1,W)
        wt = rows * cols
    return img * wt


def prior_loss(p, t, reduction="mean"):
    """MSE over all pixels plus weighted MSE over the prompt pixels."""
    m = (t > 0).any(1, keepdim=True).float().expand_as(t)
    se = (p - t) ** 2
    if reduction == "sum":
        return (
            se.sum().item(),
            (se * m).sum().item(),
            m.sum().item(),
            (t * t * m).sum().item(),
            (t * t).sum().item(),
        )
    fg = (se * m).sum() / m.sum().clamp_min(1.0)
    return se.mean() + cfg.PRIOR_FG_WEIGHT * fg


def train_prior(splits, ctx=cfg.SEG_CONTEXT, prompt=cfg.PRIOR_PROMPT):
    """Trains or loads the reconstruction prior (step 1 of PE-Net)."""
    final = prior_file(ctx, prompt)
    if os.path.exists(final):
        ck = torch_load(final)
        if ck.get("version") == cfg.PRIOR_VERSION:
            PRIOR_STATES[(ctx, prompt)] = ck["state_dict"]
            print(f"[prior] loaded {final} (val fg-MSE {ck['val_fg']:.4f} vs all-zero {ck['zero_fg']:.4f})")
            return
        print(f"[prior] ignoring {final}: wrong version tag")
    Xtr, Ytr, Xva, Yva = get_slices(splits, ctx)
    net = TumorPriorNet(4 * (2 * ctx + 1)).to(cfg.device)
    seed_everything(cfg.SEED)
    rng = np.random.default_rng(cfg.SEED)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.PRIOR_LR, weight_decay=cfg.WEIGHT_DECAY)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.USE_AMP)
    ckpt = final + ".ckpt"
    start, best, best_sd, best_ep, ep_min, last = 0, 1e9, None, 0, 0.0, time.time()
    if os.path.exists(ckpt):
        c = torch_load(ckpt)
        if c.get("version") == cfg.PRIOR_VERSION:
            net.load_state_dict(c["net"])
            opt.load_state_dict(c["opt"])
            scaler.load_state_dict(c["scaler"])
            start, best, best_sd, best_ep = (
                c["epoch"] + 1,
                c["best"],
                c["best_sd"],
                c.get("best_ep", c["epoch"] + 1),
            )
            rng.bit_generator.state = c["rng"]
            print(f"[prior] resumed after epoch {start}/{cfg.SEG_EPOCHS}")

    def save_ckpt(ep):
        atomic_torch_save(
            {
                "epoch": ep,
                "net": net.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "version": cfg.PRIOR_VERSION,
                "best": best,
                "best_sd": best_sd,
                "best_ep": best_ep,
                "rng": rng.bit_generator.state,
            },
            ckpt,
        )

    @torch.no_grad()
    def val_stats(bs=32):
        """Validation MSE (all pixels, prompt pixels) of the network and of an all-zero output."""
        net.eval()
        se = sfg = nfg = zfg = zall = 0.0
        for i in range(0, len(Xva), bs):
            x = torch.from_numpy(Xva[i : i + bs]).to(cfg.device).float().div_(255)
            y = torch.from_numpy(Yva[i : i + bs]).to(cfg.device).float()
            a, b, c, d, e = prior_loss(
                torch.sigmoid(net(x).float()), prior_target(x, y, ctx, prompt), reduction="sum"
            )
            se += a
            sfg += b
            nfg += c
            zfg += d
            zall += e
        n = len(Xva) * 4 * cfg.SEG_SIZE**2
        nfg = max(nfg, 1.0)
        return se / n, sfg / nfg, zall / n, zfg / nfg

    @torch.no_grad()
    def save_preview(tag):
        """Saves input, target and reconstruction of four validation slices."""
        area = Yva[:, 0].reshape(len(Yva), -1).sum(1)
        idx = np.sort(np.argsort(-area)[:4])
        idx = idx[area[idx] > 0]  # 4 largest tumors
        if len(idx) == 0:
            return
        net.eval()
        x = torch.from_numpy(Xva[idx]).to(cfg.device).float().div_(255)
        y = torch.from_numpy(Yva[idx]).to(cfg.device).float()
        t = prior_target(x, y, ctx, prompt).cpu().numpy()
        r = torch.sigmoid(net(x).float()).cpu().numpy()
        xf = x[:, 3 * (2 * ctx + 1) + ctx].cpu().numpy()
        fig, ax = plt.subplots(len(idx), 3, figsize=(7.5, 2.5 * len(idx)), squeeze=False)
        for k in range(len(idx)):
            for j, (im, tt) in enumerate(
                [(xf[k], "input FLAIR"), (t[k, -1], "target ch. 4"), (r[k, -1], "reconstruction ch. 4")]
            ):
                ax[k, j].imshow(im, cmap="gray", vmin=0, vmax=1)
                ax[k, j].set_title(tt, fontsize=8)
                ax[k, j].axis("off")
        fig.tight_layout()
        fig.savefig(f"{cfg.FIG_DIR}/prior_preview_{cfg.PRIOR_VERSION}_{prompt}_c{ctx}_{tag}.png", dpi=110)
        plt.close(fig)

    print(
        f"[prior c{ctx} {prompt}] step 1 (reconstruction, prompt={prompt}) on {len(Xtr)} slices | params {count_params(net):.2f} M"
    )
    for ep in range(start, cfg.SEG_EPOCHS):
        check_budget(
            f"prior epoch {ep + 1}",
            need_min=1.3 * ep_min + 2,
            save=(lambda: save_ckpt(ep - 1)) if ep > start else None,
        )
        lr = (
            cfg.PRIOR_LR * (ep + 1) / cfg.SEG_WARMUP
            if ep < cfg.SEG_WARMUP
            else 1e-6
            + 0.5
            * (cfg.PRIOR_LR - 1e-6)
            * (1 + math.cos(math.pi * (ep - cfg.SEG_WARMUP) / max(1, cfg.SEG_EPOCHS - cfg.SEG_WARMUP)))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        net.train()
        perm = rng.permutation(len(Xtr))
        tl = 0.0
        t0 = time.time()
        for i in range(0, len(perm), cfg.SEG_BATCH):
            b = np.sort(perm[i : i + cfg.SEG_BATCH])
            if len(b) < 2:
                continue
            x = torch.from_numpy(Xtr[b]).to(cfg.device).float().div_(255)
            y = torch.from_numpy(Ytr[b]).to(cfg.device).float()
            x, y = augment(x, y)
            with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", enabled=cfg.USE_AMP):
                out = net(x)
            loss = prior_loss(torch.sigmoid(out.float()), prior_target(x, y, ctx, prompt))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(b)
        v_all, v_fg, z_all, z_fg = val_stats()
        v = v_all + cfg.PRIOR_FG_WEIGHT * v_fg
        if v < best:
            best, best_sd, best_ep = v, copy.deepcopy(net.state_dict()), ep + 1
        print(
            f"  [prior] ep {ep + 1}/{cfg.SEG_EPOCHS} train loss {tl / len(Xtr):.4f} | val MSE {v_all:.5f} (all-zero {z_all:.5f}) | "
            f"val MSE in tumor {v_fg:.4f} (all-zero {z_fg:.4f}){' *' if best_ep == ep + 1 else ''} | {time.time() - t0:.0f}s"
        )
        if ep + 1 in (1, cfg.PRIOR_COLLAPSE_EPOCH) or ep + 1 == cfg.SEG_EPOCHS:
            save_preview(f"ep{ep + 1}")
        if ep + 1 >= min(cfg.PRIOR_COLLAPSE_EPOCH, cfg.SEG_EPOCHS) and v_fg > 0.9 * z_fg:
            message = (
                f"[prior c{ctx} {prompt}] COLLAPSED: inside the tumor the reconstruction error {v_fg:.4f} is within 10 % of "
                f"an all-zero output ({z_fg:.4f}), i.e. the network predicts ~0 everywhere. Do not use it. "
                f"Try a smaller PRIOR_LR or a larger PRIOR_FG_WEIGHT, delete {ckpt} and run again."
            )
            if not cfg.SMOKE_TEST:
                raise RuntimeError(message)
            print(message)
        ep_min = (time.time() - t0) / 60
        if (time.time() - last) / 60 >= cfg.CKPT_INTERVAL_MIN:
            save_ckpt(ep)
            last = time.time()
    net.load_state_dict(best_sd)
    v_all, v_fg, z_all, z_fg = val_stats()
    save_preview("best")
    atomic_torch_save(
        {
            "state_dict": best_sd,
            "val_loss": best,
            "val_mse": v_all,
            "val_fg": v_fg,
            "zero_fg": z_fg,
            "best_ep": best_ep,
            "prompt": prompt,
            "version": cfg.PRIOR_VERSION,
            "lr": cfg.PRIOR_LR,
            "fg_weight": cfg.PRIOR_FG_WEIGHT,
        },
        final,
    )
    if os.path.exists(ckpt):
        os.remove(ckpt)
    PRIOR_STATES[(ctx, prompt)] = best_sd
    print(
        f"[prior c{ctx} {prompt}] done | best epoch {best_ep} | val MSE in tumor {v_fg:.4f} vs all-zero {z_fg:.4f} "
        f"({100 * (1 - v_fg / max(z_fg, 1e-12)):.0f} % lower) | preview: {cfg.FIG_DIR}/prior_preview_{cfg.PRIOR_VERSION}_{prompt}_c{ctx}_best.png"
    )


def train_model(name, splits):
    """Trains or loads one segmentation network and tunes its thresholds."""
    _probe = build_model(name)[0]
    final = model_file(name, _probe)
    for m in _probe.modules():
        if isinstance(m, FrozenPrior):
            assert m.key in PRIOR_STATES, (
                f"[{name}] prior {m.key} has not been trained/loaded: call train_prior first"
            )
    if os.path.exists(final):
        ck = torch_load(final)
        net, nested, bnd, ctx = build_model(name)
        net = net.to(cfg.device)
        net.load_state_dict(ck["state_dict"])
        print(f"[{name}] loaded trained weights (val mean Dice {ck['val_dice']:.4f}, thresholds {ck['thr']})")
        return net.eval(), ck
    net, nested, bnd, ctx = build_model(name)
    net = net.to(cfg.device)
    Xtr, Ytr, Xva, Yva = get_slices(splits, ctx)
    lr0 = cfg.LR_OVERRIDE.get(name, cfg.SEG_LR)
    seed_everything(cfg.TRAIN_SEED)
    rng = np.random.default_rng(cfg.TRAIN_SEED)
    opt = torch.optim.AdamW(
        [q for q in net.parameters() if q.requires_grad], lr=lr0, weight_decay=cfg.WEIGHT_DECAY
    )
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.USE_AMP)
    ckpt = final + ".ckpt"
    start, best, best_sd, ep_min, last = 0, -1.0, None, 0.0, time.time()
    hist = []
    if os.path.exists(ckpt):
        c = torch_load(ckpt)
        net.load_state_dict(c["net"])
        opt.load_state_dict(c["opt"])
        scaler.load_state_dict(c["scaler"])
        start, best, best_sd, hist = c["epoch"] + 1, c["best"], c["best_sd"], c["hist"]
        rng.bit_generator.state = c["rng"]
        random.setstate(c["py_rng"])
        torch.set_rng_state(c["torch_rng"].cpu())
        print(f"[{name}] resumed after epoch {start}/{cfg.SEG_EPOCHS} (best val Dice {best:.4f})")

    def save_ckpt(ep):
        atomic_torch_save(
            {
                "epoch": ep,
                "net": net.state_dict(),
                "opt": opt.state_dict(),
                "scaler": scaler.state_dict(),
                "best": best,
                "best_sd": best_sd,
                "hist": hist,
                "rng": rng.bit_generator.state,
                "py_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(),
            },
            ckpt,
        )

    print(
        f"[{name}] training on {len(Xtr)} slices | params {count_params(net):.2f} M | lr {lr0} | nested={nested} boundary={bnd} context={ctx}"
    )
    for ep in range(start, cfg.SEG_EPOCHS):
        check_budget(
            f"{name} epoch {ep + 1}",
            need_min=1.3 * ep_min + 2,
            save=(lambda: save_ckpt(ep - 1)) if ep > start else None,
        )
        lr = (
            lr0 * (ep + 1) / cfg.SEG_WARMUP
            if ep < cfg.SEG_WARMUP
            else 1e-6
            + 0.5
            * (lr0 - 1e-6)
            * (1 + math.cos(math.pi * (ep - cfg.SEG_WARMUP) / max(1, cfg.SEG_EPOCHS - cfg.SEG_WARMUP)))
        )
        for g in opt.param_groups:
            g["lr"] = lr
        beta = cfg.BOUNDARY_MAX_W * min(1.0, ep / max(1, cfg.SEG_EPOCHS // 2)) if bnd else 0.0
        net.train()
        perm = rng.permutation(len(Xtr))
        tl = 0.0
        t0 = time.time()
        for i in range(0, len(perm), cfg.SEG_BATCH):
            b = np.sort(perm[i : i + cfg.SEG_BATCH])
            if len(b) < 2:
                continue
            x = torch.from_numpy(Xtr[b]).to(cfg.device).float().div_(255)
            y = torch.from_numpy(Ytr[b]).to(cfg.device).float()
            x, y = augment(x, y)
            sdf = (
                torch.from_numpy(np.stack([signed_distance(m) for m in y[:, 0].cpu().numpy()])).to(cfg.device)
                if beta > 0
                else None
            )
            with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", enabled=cfg.USE_AMP):
                out = net(x)
            if isinstance(out, tuple):
                main, aux = out
                loss = (
                    seg_loss(main, y, nested, sdf, beta)
                    + 0.5 * seg_loss(aux[0], y, nested)
                    + 0.25 * seg_loss(aux[1], y, nested)
                )
            else:
                loss = seg_loss(out, y, nested, sdf, beta)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_([q for q in net.parameters() if q.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(b)
        d = val_dice(net, Xva, Yva, nested)[0]
        md = float(d.mean())
        if md > best:
            best, best_sd = md, copy.deepcopy(net.state_dict())
        hist.append(
            {
                "epoch": ep + 1,
                "lr": lr,
                "loss": tl / len(Xtr),
                "val_WT": d[0],
                "val_TC": d[1],
                "val_ET": d[2],
                "val_mean": md,
            }
        )
        print(
            f"  [{name}] ep {ep + 1}/{cfg.SEG_EPOCHS} loss {tl / len(Xtr):.4f} | val Dice WT {d[0]:.3f} TC {d[1]:.3f} ET {d[2]:.3f}"
            f"{' *' if md >= best else ''} | {time.time() - t0:.0f}s"
        )
        ep_min = (time.time() - t0) / 60
        if (time.time() - last) / 60 >= cfg.CKPT_INTERVAL_MIN:
            save_ckpt(ep)
            last = time.time()
    net.load_state_dict(best_sd)
    ds = val_dice(net, Xva, Yva, nested, thresholds=cfg.THRESH_GRID, tta=cfg.TTA)  # (n_thr, 3)
    thr = [float(cfg.THRESH_GRID[int(np.argmax(ds[:, r]))]) for r in range(3)]
    if nested:
        thr[1] = max(thr[1], thr[0])
        thr[2] = max(thr[2], thr[1])
    ck = {
        "state_dict": net.state_dict(),
        "thr": thr,
        "val_dice": best,
        "hist": hist,
        "nested": nested,
        "context": ctx,
    }
    atomic_torch_save(ck, final)
    if os.path.exists(ckpt):
        os.remove(ckpt)
    pd.DataFrame(hist).to_csv(f"{cfg.RES_DIR}/history_{name}.csv", index=False)
    print(f"[{name}] done | best val mean Dice {best:.4f} | thresholds (WT, TC, ET) = {thr}")
    return net.eval(), ck
