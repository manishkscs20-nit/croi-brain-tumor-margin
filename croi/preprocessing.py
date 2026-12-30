"""Volume loading, intensity normalization, nested region labels and the 2.5-D slice sets."""

import os
import time

import cv2
import nibabel as nib
import numpy as np

from . import config as cfg

SLICE_SETS = {}


def load_nii(path):
    return np.asanyarray(nib.as_closest_canonical(nib.load(path)).dataobj).astype(np.float32)


def norm_volume(v, brain):
    vals = v[brain]
    if vals.size == 0:
        return np.zeros_like(v)
    lo, hi = np.percentile(vals, [0.5, 99.5])
    return np.clip((v - lo) / (hi - lo + 1e-6), 0, 1) * brain


def regions_from_labels(lab):
    """Converts the label map to the nested regions WT, TC and ET."""
    lab = np.round(lab).astype(np.int16)
    et = (lab == 4) | (lab == 3)
    tc = et | (lab == 1)
    wt = lab > 0
    return np.stack([wt, tc, et]).astype(np.uint8)


def load_patient(row):
    vols = {m: load_nii(row[m]) for m in cfg.MODS}
    brain = np.any(np.stack([vols[m] != 0 for m in cfg.MODS]), axis=0)
    vol = np.stack([norm_volume(vols[m], brain) for m in cfg.MODS])
    reg = regions_from_labels(load_nii(row["seg"])) * brain[None]
    return vol, brain, reg


def resize_stack(x, size, interp=cv2.INTER_LINEAR):
    return np.stack([cv2.resize(np.ascontiguousarray(c), (size, size), interpolation=interp) for c in x])


def seg_input(vol, z, context=cfg.SEG_CONTEXT):
    """(4*(2c+1), S, S): modality-major channels [T1(z-c..z+c), T1ce(...), T2(...), FLAIR(...)]."""
    D = vol.shape[-1]
    zz = [min(max(z + k, 0), D - 1) for k in range(-context, context + 1)]
    return resize_stack(vol[:, :, :, zz].transpose(0, 3, 1, 2).reshape(-1, *vol.shape[1:3]), cfg.SEG_SIZE)


def build_slices(df, tag, context):
    path = os.path.join(
        cfg.LOCAL_CACHE, f"slices_{tag}_S{cfg.SEG_SIZE}_c{context}_n{cfg.SEG_SLICES_PER_PT}.npz"
    )
    if os.path.exists(path):
        z = np.load(path)
        return z["X"], z["Y"]
    rng = np.random.default_rng(cfg.SEED + (0 if tag == "train" else 1))
    X, Y = [], []
    t0 = time.time()
    for i, (_, row) in enumerate(df.iterrows()):
        vol, brain, reg = load_patient(row)
        area = reg[0].sum((0, 1))
        tum = np.where(area > 0)[0]
        empty = np.where((area == 0) & (brain.sum((0, 1)) > 0))[0]
        pick = list(rng.choice(tum, min(cfg.SEG_SLICES_PER_PT, len(tum)), replace=False)) if len(tum) else []
        if len(empty):
            pick += list(
                rng.choice(empty, min(max(1, cfg.SEG_SLICES_PER_PT // 4), len(empty)), replace=False)
            )
        for z in pick:
            X.append((seg_input(vol, z, context) * 255).round().astype(np.uint8))
            Y.append(resize_stack(reg[..., z], cfg.SEG_SIZE, cv2.INTER_NEAREST).astype(np.uint8))
        if (i + 1) % 50 == 0:
            print(f"    {tag}: {i + 1}/{len(df)} patients ({time.time() - t0:.0f}s)")
    X, Y = np.stack(X), np.stack(Y)
    np.savez(path, X=X, Y=Y)
    return X, Y


def get_slices(splits, context):
    if context not in SLICE_SETS:
        Xtr, Ytr = build_slices(splits["train"], "train", context)
        Xva, Yva = build_slices(splits["val"], "val", context)
        SLICE_SETS[context] = (Xtr, Ytr, Xva, Yva)
        print(
            f"  slices (context {context}): train {len(Xtr)} | val {len(Xva)} | RAM {(Xtr.nbytes + Xva.nbytes) / 1e9:.2f} GB"
        )
    return SLICE_SETS[context]


def describe_slices(context):
    """One-line sanity check of the cached slices (shapes, non-zero share, tumor share per region)."""
    Xtr, Ytr, Xva, Yva = SLICE_SETS[context]
    nz = float((Xtr[: min(len(Xtr), 500)] > 0).mean())
    reg = " ".join(f"{r} {100 * Ytr[:, k].mean():.2f}%" for k, r in enumerate(cfg.REGIONS))
    print(
        f"  data check (context {context}): X train {Xtr.shape} {Xtr.dtype} | Y train {Ytr.shape} | X val {Xva.shape} | "
        f"non-zero input pixels {100 * nz:.1f}% | tumor pixels {reg} | slices with tumor {100 * (Ytr[:, 0].reshape(len(Ytr), -1).max(1) > 0).mean():.0f}%"
    )
