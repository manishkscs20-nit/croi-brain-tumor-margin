"""Conformal ROI (C-ROI): crop windows, missed-tumor loss curves and conformal risk control of the crop margin."""

import numpy as np
import pandas as pd

from . import config as cfg
from .results import boot_ci, load_res


def _window(lo, hi, mu, n, min_side=0):
    """Window of side (1 + 2 mu) * extent, limited to [min_side, n] and shifted inside [0, n)."""
    ext = hi - lo + 1
    side = np.minimum(np.maximum(np.round(ext * (1 + 2 * mu)), min_side), n).astype(int)
    c = (lo + hi + 1) / 2.0
    start = np.clip(np.round(c - side / 2.0), 0, n - side).astype(int)
    return start, start + side - 1


def select_slices(area, k=None):
    """Selects K slices among those with at least 50 % of the maximum tumor area."""
    k = k or cfg.K_SLICES
    if area.max() <= 0:
        return []
    A = np.where(area >= 0.5 * area.max())[0]
    if len(A) >= k:
        return sorted({int(A[int(np.floor(i * (len(A) - 1) / (k - 1) + 0.5))]) for i in range(k)})
    return sorted(int(z) for z in np.argsort(-area)[:k] if area[z] > 0)


def roi_curves(pred_wt, gt_wt, brain):
    """Missed-tumor fraction and size ratio over the margin grid for 3-D and 2-D crops."""
    M = len(cfg.MU_GRID)
    H, W, D = gt_wt.shape
    G = np.argwhere(gt_wt)
    if len(G) == 0:
        return dict(
            miss3d=np.zeros(M),
            ratio3d=np.full(M, np.nan),
            miss2d=np.zeros(M),
            ratio2d=np.full(M, np.nan),
            fallback=0,
            tumorfree_crops=0,
        )
    if len(G) > 100000:
        G = G[np.random.default_rng(0).choice(len(G), 100000, replace=False)]
    src = pred_wt if pred_wt.any() else brain
    fallback = int(not pred_wt.any())
    P = np.argwhere(src)
    lo, hi = P.min(0), P.max(0)
    inside = np.ones((M, len(G)), bool)
    vol = np.ones(M)
    for a, n in enumerate((H, W, D)):
        s, e = _window(lo[a], hi[a], cfg.MU_GRID, n, cfg.ROI_MIN_SIZE if a < 2 else 0)
        inside &= (G[None, :, a] >= s[:, None]) & (G[None, :, a] <= e[:, None])
        vol *= e - s + 1
    miss3d = 1 - inside.mean(1)
    ratio3d = vol / gt_wt.sum()
    area = src.sum((0, 1)).astype(float)
    zs = select_slices(area)
    m2, r2, tf = [], [], 0
    for z in zs:
        g2 = gt_wt[..., z]
        ng = g2.sum()
        q = np.argwhere(src[..., z])
        l, h = q.min(0), q.max(0)
        side = np.minimum(
            np.maximum(np.round((1 + 2 * cfg.MU_GRID) * max(h[0] - l[0], h[1] - l[1], cfg.ROI_MIN_SIZE)), 0),
            min(H, W),
        ).astype(int)
        r0 = np.clip(np.round((l[0] + h[0] - side) / 2), 0, H - side).astype(int)
        c0 = np.clip(np.round((l[1] + h[1] - side) / 2), 0, W - side).astype(int)
        if ng == 0:
            tf += 1
            continue
        gp = np.argwhere(g2)
        ins = (
            (gp[None, :, 0] >= r0[:, None])
            & (gp[None, :, 0] < (r0 + side)[:, None])
            & (gp[None, :, 1] >= c0[:, None])
            & (gp[None, :, 1] < (c0 + side)[:, None])
        ).mean(1)
        m2.append(1 - ins)
        r2.append(side.astype(float) ** 2 / ng)
    miss2d = np.mean(m2, 0) if m2 else np.ones(M)
    ratio2d = np.mean(r2, 0) if r2 else np.full(M, np.nan)
    return dict(
        miss3d=np.minimum.accumulate(miss3d),
        ratio3d=ratio3d,
        miss2d=np.minimum.accumulate(miss2d),
        ratio2d=ratio2d,
        fallback=fallback,
        tumorfree_crops=tf,
        nonmono3d=float(np.max(np.maximum(0, np.diff(miss3d)), initial=0)),
    )


def crc_mu(L, alpha, B=1.0):
    """Smallest margin that satisfies the conformal risk control bound."""
    n = L.shape[0]
    ok = (n / (n + 1)) * L.mean(0) + B / (n + 1) <= alpha
    return (float(cfg.MU_GRID[int(np.argmax(ok))]), True) if ok.any() else (float(cfg.MU_GRID[-1]), False)


def mu_index(mu):
    return int(np.argmin(np.abs(cfg.MU_GRID - mu)))


def roi_summary(m, splits, kind="3d"):
    """Calibrates the margin and evaluates every ROI rule on the test cohorts."""
    _, cal = load_res(m, "cal")
    if cal is None:
        return []
    Lc = cal[f"miss{kind}"]
    mu_a, ok_a = crc_mu(Lc, cfg.ALPHA_MISS)
    mu_d, ok_d = crc_mu((Lc > 1 - cfg.TAU_COVER).astype(float), cfg.DELTA_PATIENT)
    if not (ok_a and ok_d):
        print(
            f"  WARNING [{m}, {kind}]: CRC infeasible on {len(Lc)} calibration patients (alpha={cfg.ALPHA_MISS}, delta={cfg.DELTA_PATIENT}; "
            f"needs alpha > 1/(n+1) = {1 / (len(Lc) + 1):.3f} and a low enough empirical risk) -> mu set to the grid maximum."
        )
    rows = []
    for split in splits:
        _, A = load_res(m, split)
        if A is None:
            continue
        for rule, mu in (
            ("tight (mu=0)", 0.0),
            (f"fixed mu={cfg.MU_FIXED}", cfg.MU_FIXED),
            (f"C-ROI alpha={cfg.ALPHA_MISS}", mu_a),
            (f"C-ROI delta={cfg.DELTA_PATIENT}", mu_d),
        ):
            k = mu_index(mu)
            miss = A[f"miss{kind}"][:, k]
            ratio = A[f"ratio{kind}"][:, k]
            lo, hi = boot_ci(miss)
            rows.append(
                {
                    "model": m,
                    "roi": kind,
                    "split": split,
                    "rule": rule,
                    "mu": mu,
                    "feasible": ok_a if "alpha" in rule else (ok_d if "delta" in rule else True),
                    "mean_missed_frac": miss.mean(),
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "frac_pat_cov_below_tau": (miss > 1 - cfg.TAU_COVER).mean(),
                    "median_roi_to_tumor": np.nanmedian(ratio),
                    "n": len(miss),
                }
            )
    return rows


def recalibrate_external(m, kind="3d"):
    """Site recalibration: repeated random 20/80 calibration/evaluation splits of the external cohort."""
    _, E = load_res(m, "external")
    if E is None:
        return None
    L = E[f"miss{kind}"]
    n = len(L)
    rng = np.random.default_rng(cfg.SEED)
    out = []
    for s in range(cfg.N_RECAL_SPLITS):
        idx = rng.permutation(n)
        c, e = idx[: int(cfg.RECAL_FRACTION * n)], idx[int(cfg.RECAL_FRACTION * n) :]
        mu, _ = crc_mu(L[c], cfg.ALPHA_MISS)
        k = mu_index(mu)
        out.append(
            {"split": s, "mu": mu, "risk": L[e, k].mean(), "ratio": np.nanmedian(E[f"ratio{kind}"][e, k])}
        )
    o = pd.DataFrame(out)
    return {
        "model": m,
        "roi": kind,
        "mu_mean": o.mu.mean(),
        "risk_mean": o.risk.mean(),
        "risk_max": o.risk.max(),
        "frac_splits_risk_le_alpha": (o.risk <= cfg.ALPHA_MISS).mean(),
        "ratio_median": o.ratio.mean(),
    }
