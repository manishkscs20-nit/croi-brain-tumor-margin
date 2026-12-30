"""Figures: Dice box plots, conformal risk curves, qualitative examples, training curves."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config as cfg
from .inference import predict_volume
from .preprocessing import load_patient
from .results import load_res
from .roi import crc_mu

plt.switch_backend("Agg")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{cfg.FIG_DIR}/{name}", dpi=300, bbox_inches="tight")
    plt.close("all")


def dice_boxplots(models, split="test"):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, R in zip(axes, cfg.REGIONS):
        found = [(m, load_res(m, split)[0]) for m in models]
        found = [(m, d[f"Dice_{R}"].values) for m, d in found if d is not None]
        ax.boxplot([v for _, v in found], showmeans=True)
        ax.set_xticks(range(1, len(found) + 1))
        ax.set_xticklabels([m for m, _ in found], rotation=40, ha="right")
        ax.set_title(f"{R} Dice, internal test")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
    save_fig("Fig_dice_boxplots.png")


def risk_curves(model="PG-NestNet"):
    """Mean missed-tumor fraction against the margin."""
    a = cfg.ALPHA_MISS
    names = {
        "cal": "calibration (BraTS)",
        "test": "internal test (BraTS)",
        "external": "external (UCSF-PDGM)",
    }
    styles = {"cal": ("-", "C0"), "test": ("--", "C1"), "external": (":", "C2")}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.0), sharey=True)
    for ax, kind, title in zip(axes, ("3d", "2d"), ("3-D tumor box", "2-D slice crops")):
        for split, (st, col) in styles.items():
            _, A = load_res(model, split)
            if A is not None:
                L = A[f"miss{kind}"]
                ax.plot(cfg.MU_GRID, L.mean(0), st, color=col, lw=1.8, label=f"{names[split]}, n={len(L)}")
        ax.axhline(a, color="r", lw=1.0, label=rf"$\alpha$ = {a}")
        ax.axvline(cfg.MU_FIXED, color="grey", ls="-.", lw=1.0, label=rf"fixed $\mu$ = {cfg.MU_FIXED}")
        _, C = load_res(model, "cal")
        if C is not None:
            mu, _ = crc_mu(C[f"miss{kind}"], a)
            ax.axvline(mu, color="k", lw=1.0, label=r"calibrated $\hat{\mu}$")
            arrow = dict(arrowstyle="->", lw=0.8)
            ax.annotate(
                rf"$\hat{{\mu}}$ = {mu:.2f}",
                (mu, 0.7 * a),
                (mu + 0.06, 0.8 * a),
                fontsize=10,
                arrowprops=arrow,
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.2 * a)
        ax.set_xlabel(r"relative margin $\mu$")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Mean fraction of tumor\noutside the ROI")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    plt.savefig(f"{cfg.FIG_DIR}/Fig_conformal_risk_curves.png", dpi=300, bbox_inches="tight")
    plt.close("all")


def training_curves(name="PG-NestNet"):
    path = f"{cfg.RES_DIR}/history_{name}.csv"
    if not os.path.exists(path):
        return
    h = pd.read_csv(path)
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    ax[0].plot(h.epoch, h.loss)
    ax[0].set_title("training loss")
    for R in cfg.REGIONS:
        ax[1].plot(h.epoch, h[f"val_{R}"], label=R)
    ax[1].set_title("validation slice Dice")
    ax[1].legend()
    for a in ax:
        a.set_xlabel("epoch")
    save_fig("Fig_training_curves.png")


def disp(a):
    return np.rot90(a)


def qualitative(split, splits, trained, n=3):
    """FLAIR slices with reference and predicted contours and the calibrated crop."""
    d, _ = load_res("PG-NestNet", split)
    df = splits[split]
    if d is None:
        return
    q = d.sort_values("Dice_WT")
    picks = [q.pid.iloc[int(f * (len(q) - 1))] for f in np.linspace(0.1, 0.9, n)]
    _, C = load_res("PG-NestNet", "cal")
    mu2, _ = crc_mu(C["miss2d"], cfg.ALPHA_MISS)
    fig, axes = plt.subplots(n, 3, figsize=(13, 4.4 * n), squeeze=False)
    for r, pid in enumerate(picks):
        row = df[df.pid == pid].iloc[0]
        vol, brain, reg = load_patient(row)
        pred, _ = predict_volume(*trained["PG-NestNet"], vol, brain)
        ra = predict_volume(*trained["RecAttnUNet"], vol, brain)[0] if "RecAttnUNet" in trained else None
        z = int(np.argmax(reg[0].sum((0, 1))))
        fl = disp(vol[3, :, :, z])
        cols = ["yellow", "orange", "red"]
        axes[r, 0].imshow(fl, cmap="gray")
        axes[r, 0].set_title(f"{pid} ({row.label}) FLAIR")
        for k, ax in ((0, axes[r, 1]), (1, axes[r, 2])):
            ax.imshow(fl, cmap="gray")
        for j in range(3):
            if reg[j][..., z].any():
                axes[r, 1].contour(disp(reg[j][..., z]), levels=[0.5], colors=cols[j], linewidths=1)
            if pred[j][..., z].any():
                axes[r, 2].contour(disp(pred[j][..., z]), levels=[0.5], colors=cols[j], linewidths=1)
        if ra is not None and ra[0][..., z].any():
            axes[r, 2].contour(
                disp(ra[0][..., z]), levels=[0.5], colors="cyan", linewidths=0.8, linestyles="dashed"
            )
        dd = d.set_index("pid").loc[pid]
        axes[r, 1].set_title("expert: WT yellow, TC orange, ET red")
        axes[r, 2].set_title(
            f"PG-NestNet (RecAttn U-Net WT cyan) | Dice WT {dd.Dice_WT:.3f} TC {dd.Dice_TC:.3f} ET {dd.Dice_ET:.3f}",
            fontsize=9,
        )
        q2 = np.argwhere(pred[0][..., z])
        if len(q2):
            l, h = q2.min(0), q2.max(0)
            H, W = pred.shape[1:3]
            side = int(
                min(max(round((1 + 2 * mu2) * max(h[0] - l[0], h[1] - l[1], cfg.ROI_MIN_SIZE)), 0), min(H, W))
            )
            r0 = int(np.clip(round((l[0] + h[0] - side) / 2), 0, H - side))
            c0 = int(np.clip(round((l[1] + h[1] - side) / 2), 0, W - side))
            axes[r, 2].add_patch(
                plt.Rectangle((r0 - 0.5, W - c0 - side - 0.5), side, side, fill=False, ec="lime", lw=1.2)
            )
        for a in axes[r]:
            a.axis("off")
    save_fig(f"Fig_qualitative_{split}.png")
