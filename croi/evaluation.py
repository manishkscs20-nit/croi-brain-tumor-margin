"""Per-patient evaluation: Dice, HD95, sensitivity, precision and ROI loss curves."""

import os
import time

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from . import config as cfg
from .inference import predict_volume
from .preprocessing import load_patient
from .roi import roi_curves
from .utils import atomic_torch_save, check_budget, saved_file, torch_load


def dice(p, g):
    sp, sg = p.sum(), g.sum()
    return 1.0 if sp + sg == 0 else 2.0 * (p & g).sum() / (sp + sg)


def hd95(p, g, spacing):
    if not p.any() and not g.any():
        return 0.0
    if not p.any() or not g.any():
        return cfg.HD_EMPTY
    u = p | g
    idx = np.where(u)
    sl = tuple(slice(max(a.min() - 2, 0), a.max() + 3) for a in idx)
    p, g = p[sl], g[sl]
    ps = p ^ ndimage.binary_erosion(p)
    gs = g ^ ndimage.binary_erosion(g)
    dg = ndimage.distance_transform_edt(~gs, sampling=spacing)
    dp = ndimage.distance_transform_edt(~ps, sampling=spacing)
    return float(np.percentile(np.concatenate([dg[ps], dp[gs]]), 95))


def models_for(split, trained):
    """Returns the models evaluated on a split."""
    return [
        m
        for m in trained
        if not (split == "external" and m in cfg.ABLATIONS and not cfg.EVAL_ABLATIONS_EXTERNAL)
    ]


def evaluate_split(split, splits, trained):
    """Segments every patient of a split and saves the metrics and the ROI loss curves."""
    df = splits[split]
    todo = [
        m
        for m in models_for(split, trained)
        if not os.path.exists(saved_file(cfg.RES_DIR, m, f"__{split}.npz"))
    ]
    if not todo:
        print(f"[{split}] all models already evaluated")
        return
    part_path = f"{cfg.RES_DIR}/partial__{split}.pt"
    part = torch_load(part_path) if os.path.exists(part_path) else {m: {} for m in todo}
    for m in todo:
        part.setdefault(m, {})
    t_pat = 0.0
    t_last = time.time()
    for i, (_, row) in enumerate(df.iterrows()):
        need = [m for m in todo if row.pid not in part[m]]
        if not need:
            continue
        check_budget(
            f"evaluation {split} patient {i + 1}/{len(df)}",
            need_min=t_pat * 3 / 60 + 1,
            save=lambda: atomic_torch_save(part, part_path),
        )
        t0 = time.time()
        vol, brain, reg = load_patient(row)
        spacing = tuple(
            float(z) for z in nib.as_closest_canonical(nib.load(row["seg"])).header.get_zooms()[:3]
        )
        for m in need:
            net, ck = trained[m]
            ts = time.time()
            pred, viol = predict_volume(net, ck, vol, brain)
            t_inf = time.time() - ts
            rec = {
                "pid": row.pid,
                "label": row.label,
                "viol_rate": viol,
                "sec_per_case": t_inf,
                "gt_vol_ml": float(reg[0].sum() * np.prod(spacing) / 1000),
                "pred_vol_ml": float(pred[0].sum() * np.prod(spacing) / 1000),
            }
            for r, R in enumerate(cfg.REGIONS):
                p_, g_ = pred[r].astype(bool), reg[r].astype(bool)
                rec[f"Dice_{R}"] = dice(p_, g_)
                rec[f"HD95_{R}"] = hd95(p_, g_, spacing)
                rec[f"Sens_{R}"] = (p_ & g_).sum() / g_.sum() if g_.any() else np.nan
                rec[f"PPV_{R}"] = (p_ & g_).sum() / p_.sum() if p_.any() else np.nan
                rec[f"gt_empty_{R}"] = int(not g_.any())
            rc = roi_curves(pred[0].astype(bool), reg[0].astype(bool), brain)
            rec.update({k: v for k, v in rc.items() if not isinstance(v, np.ndarray)})
            part[m][row.pid] = (
                rec,
                {k: v.astype(np.float32) for k, v in rc.items() if isinstance(v, np.ndarray)},
            )
        t_pat = time.time() - t0
        if (i + 1) % 10 == 0:
            print(f"  [{split}] {i + 1}/{len(df)} patients | {t_pat:.1f}s/patient for {len(need)} models")
        if time.time() - t_last > 60 * cfg.CKPT_INTERVAL_MIN:
            atomic_torch_save(part, part_path)
            t_last = time.time()
    for m in todo:
        recs = [part[m][p][0] for p in df.pid if p in part[m]]
        arrs = [part[m][p][1] for p in df.pid if p in part[m]]
        pd.DataFrame(recs).to_csv(f"{cfg.RES_DIR}/{m}__{split}.csv", index=False)
        np.savez(
            f"{cfg.RES_DIR}/{m}__{split}.npz",
            **{k: np.stack([a[k] for a in arrs]) for k in arrs[0]},
            pid=np.array([r["pid"] for r in recs]),
        )
    if os.path.exists(part_path):
        os.remove(part_path)
    print(f"[{split}] evaluation finished for {len(todo)} models")
