"""Draw the intermediate outputs of PG-NestNet and the C-ROI box for one test and one external patient."""

import argparse
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import ListedColormap

from croi import config as cfg
from croi.datasets import make_splits
from croi.inference import predict_volume
from croi.models import build_model
from croi.preprocessing import load_patient, seg_input
from croi.roi import _window
from croi.training import model_file, train_model, train_prior, tta_probs
from croi.utils import parser, setup

plt.switch_backend("Agg")


def parse_args() -> argparse.Namespace:
    p = parser(__doc__)
    p.add_argument("--test-patient", default="BraTS20_Training_090")
    p.add_argument("--external-patient", default="UCSF-PDGM-0541")
    return p.parse_args()


@torch.no_grad()
def patient_outputs(net, ck, df, pid):
    """Returns the inputs, prior, gates, probabilities, masks and crop boxes of the largest tumor slice."""
    if pid not in set(df["pid"]):
        print(f"{pid} not found, using {df['pid'].iloc[0]}")
        pid = df["pid"].iloc[0]
    row = df[df["pid"] == pid].iloc[0]
    vol, brain, reg = load_patient(row)
    pred, _ = predict_volume(net, ck, vol, brain)
    z = int(np.argmax(reg[0].sum((0, 1))))
    H, W = brain.shape[:2]

    gates = {}

    def hook(name):
        return lambda m, i, o: gates.update({name: torch.sigmoid(o.float())[0].mean(0).cpu().numpy()})

    handles = [
        net.pgate[0].g.register_forward_hook(hook("prior_gate")),
        net.csge[0].gate.register_forward_hook(hook("csge_gate")),
    ]
    x = torch.from_numpy(seg_input(vol, z, ck["context"])[None].astype(np.float32)).to(cfg.device)
    rec = torch.sigmoid(net.prior.net(x).float())[0].cpu().numpy()
    prob = tta_probs(net, x, ck["nested"], tta="none")[0].float().cpu().numpy()
    for h in handles:
        h.remove()

    def up(a):
        return cv2.resize(np.ascontiguousarray(a), (W, H), interpolation=cv2.INTER_LINEAR)

    wt, tc = reg[0][..., z], reg[1][..., z]
    boxes = {}
    q = np.argwhere(pred[0][..., z])
    if len(q):
        lo, hi = q.min(0), q.max(0)
        for mu in (0.0, cfg.MU_FIXED):
            rows = _window(np.array(lo[0]), np.array(hi[0]), mu, H, cfg.ROI_MIN_SIZE)
            cols = _window(np.array(lo[1]), np.array(hi[1]), mu, W, cfg.ROI_MIN_SIZE)
            boxes[mu] = [int(v) for v in (*rows, *cols)]
    return dict(
        label=row["label"],
        vol=vol[..., z],
        target=vol[..., z] * np.stack([tc, tc, wt, wt]),
        rec=np.stack([up(c) for c in rec]),
        prob=np.stack([up(c) for c in prob]),
        prior_gate=up(gates["prior_gate"]),
        csge_gate=up(gates["csge_gate"]),
        pred=pred[..., z],
        ref=reg[..., z],
        brain=brain[..., z],
        boxes=boxes,
    )


def brain_crop(o):
    q = np.argwhere(o["brain"])
    lo, hi = q.min(0), q.max(0)
    return slice(max(lo[0] - 4, 0), hi[0] + 5), slice(max(lo[1] - 4, 0), hi[1] + 5)


def add_box(ax, box, width, **kwargs):
    r0, r1, c0, c1 = box
    ax.add_patch(
        plt.Rectangle((r0 - 0.5, width - 1 - c1 - 0.5), r1 - r0 + 1, c1 - c0 + 1, fill=False, **kwargs)
    )


def pipeline_figure(outputs, path):
    titles = [
        "T1ce",
        "FLAIR",
        "Prompt target\n(T1ce x TC)",
        "Prior reconstruction\n(T1ce channel)",
        "Prior gate\n(level 1, mean)",
        "WT / TC / ET\nprobabilities",
        "PG-NestNet (fill) vs\nreference (lines)",
        "C-ROI box $\\hat\\mu$=0 (green)\npreset $\\mu$=0.25 (dashed)",
    ]
    gray = dict(cmap="gray", vmin=0, vmax=1)
    fig, axes = plt.subplots(len(outputs), 8, figsize=(16.8, 2.3 * len(outputs)), squeeze=False)
    for ax, (name, o) in zip(axes, outputs.items()):
        crop = brain_crop(o)

        def view(a):
            return np.rot90(a[crop])

        for a, im in zip(ax, (o["vol"][1], o["vol"][3], o["target"][1], o["rec"][1])):
            a.imshow(view(im), **gray)
        for a in ax[4:7]:
            a.imshow(view(o["vol"][3]), **gray)
        ax[4].imshow(view(o["prior_gate"]), cmap="magma", alpha=0.6, vmin=0, vmax=1)
        ax[5].imshow(view(np.stack(o["prob"][::-1], -1)), alpha=0.6)
        for r, color in enumerate(("yellow", "orange", "red")):
            m = view(o["pred"][r])
            ax[6].imshow(np.ma.masked_where(m == 0, m), cmap=ListedColormap([color]), alpha=0.45)
            if o["ref"][r].any():
                ax[6].contour(view(o["ref"][r]), levels=[0.5], colors=color, linewidths=0.9)
        ax[7].imshow(np.rot90(o["vol"][3]), **gray)
        width = o["brain"].shape[1]
        if o["boxes"]:
            add_box(ax[7], o["boxes"][0.0], width, ec="lime", lw=1.3)
            add_box(ax[7], o["boxes"][cfg.MU_FIXED], width, ec="cyan", lw=1.1, ls="--")
        ax[0].set_ylabel(f"{name}\n{o['label']}", fontsize=9)
    for a, title in zip(axes[0], titles):
        a.set_title(title, fontsize=8)
    for a in axes.flat:
        a.set_xticks([])
        a.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def prior_figure(o, path):
    crop = brain_crop(o)
    fig, axes = plt.subplots(3, 4, figsize=(8, 6.4))
    for ax, key, label in zip(axes, ("vol", "target", "rec"), ("input", "target", "reconstruction")):
        for a, im in zip(ax, o[key]):
            a.imshow(np.rot90(im[crop]), cmap="gray", vmin=0, vmax=1)
            a.set_xticks([])
            a.set_yticks([])
        ax[0].set_ylabel(label, fontsize=9)
    for a, name in zip(axes[0], ("T1", "T1ce", "T2", "FLAIR")):
        a.set_title(name, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


args = parse_args()
setup(args)
if not os.path.exists(model_file("PG-NestNet", build_model("PG-NestNet")[0])):
    sys.exit(f"No trained PG-NestNet in {cfg.MODEL_DIR}. Run scripts.train first.")
splits = make_splits()
train_prior(splits)
net, ck = train_model("PG-NestNet", splits)
outputs = {
    "Internal": patient_outputs(net, ck, splits["test"], args.test_patient),
    "External": patient_outputs(net, ck, splits["external"], args.external_patient),
}
pipeline_figure(outputs, f"{cfg.FIG_DIR}/Fig_pipeline_real.png")
prior_figure(outputs["Internal"], f"{cfg.FIG_DIR}/Fig_prior_real.png")
print(f"Figures: {cfg.FIG_DIR}")
