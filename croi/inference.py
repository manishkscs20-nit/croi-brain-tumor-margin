"""Slice-wise inference on whole volumes, post-processing and hierarchy enforcement."""

import cv2
import numpy as np
import torch
from scipy import ndimage

from . import config as cfg
from .preprocessing import seg_input
from .training import tta_probs


def postprocess_wt(mask):
    for z in range(mask.shape[-1]):
        if mask[..., z].any():
            mask[..., z] = ndimage.binary_fill_holes(mask[..., z])
    lab, n = ndimage.label(mask)
    if n > 1:
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        mask = np.isin(lab, [k + 1 for k, s in enumerate(sizes) if s >= cfg.POST_KEEP_FRAC * sizes.max()])
    return mask.astype(np.uint8)


@torch.no_grad()
def predict_volume(net, ck, vol, brain, bs=16):
    """Returns the nested mask (3, H, W, D) and the raw hierarchy-violation rate."""
    ctx, nested, thr = ck["context"], ck["nested"], ck["thr"]
    H, W, D = brain.shape
    out = np.zeros((3, H, W, D), np.uint8)
    viol = 0
    raw_pos = 0
    zs = [z for z in range(D) if brain[..., z].any()]
    for i in range(0, len(zs), bs):
        b = zs[i : i + bs]
        x = torch.from_numpy(np.stack([seg_input(vol, z, ctx) for z in b]).astype(np.float32)).to(cfg.device)
        with torch.autocast(device_type="cuda" if cfg.device == "cuda" else "cpu", enabled=cfg.USE_AMP):
            p = tta_probs(net, x, nested)
        p = p.float().cpu().numpy()
        for j, z in enumerate(b):
            pr = np.stack([cv2.resize(p[j, r], (W, H), interpolation=cv2.INTER_LINEAR) for r in range(3)])
            raw = np.stack([pr[r] > thr[r] for r in range(3)]) & brain[None, :, :, z]
            viol += int((raw[1] & ~raw[0]).sum() + (raw[2] & ~raw[1]).sum())
            raw_pos += int(raw[1].sum() + raw[2].sum())
            wt = raw[0]
            tc = raw[1] & wt
            et = raw[2] & tc
            out[:, :, :, z] = np.stack([wt, tc, et])
    out[0] = postprocess_wt(out[0])
    out[1] &= out[0]
    out[2] &= out[1]
    return out, viol / max(raw_pos, 1)
