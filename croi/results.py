"""Result tables, bootstrap intervals and paired tests."""

import os

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from . import config as cfg
from .utils import saved_file


def load_res(m, split):
    f = saved_file(cfg.RES_DIR, m, f"__{split}.csv")
    if not os.path.exists(f):
        return None, None
    return pd.read_csv(f), dict(np.load(saved_file(cfg.RES_DIR, m, f"__{split}.npz")))


def boot_ci(x, n=None, seed=cfg.SEED):
    """Percentile bootstrap 95 % interval of the mean over patients."""
    n = n or cfg.N_BOOT
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, (n, len(x)), replace=True).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def seg_table(split, models):
    rows = []
    for m in models:
        d, _ = load_res(m, split)
        if d is None:
            continue
        r = {"model": m, "n": len(d)}
        for R in cfg.REGIONS:
            r[f"Dice_{R}"] = d[f"Dice_{R}"].mean()
            r[f"Dice_{R}_sd"] = d[f"Dice_{R}"].std(ddof=1)
            r[f"Dice_{R}_lo"], r[f"Dice_{R}_hi"] = boot_ci(d[f"Dice_{R}"])
            r[f"HD95_{R}"] = d[f"HD95_{R}"].median()
            r[f"Sens_{R}"] = d[f"Sens_{R}"].mean()
            r[f"PPV_{R}"] = d[f"PPV_{R}"].mean()
        r["Dice_mean"] = np.mean([r[f"Dice_{R}"] for R in cfg.REGIONS])
        r["viol_rate"] = d["viol_rate"].mean()
        r["sec_per_case"] = d["sec_per_case"].median()
        rows.append(r)
    return pd.DataFrame(rows)


def paired_tests(split, others, ref="PG-NestNet"):
    """Wilcoxon signed-rank tests of per-patient differences with Holm correction."""
    a, _ = load_res(ref, split)
    rows = []
    if a is None:
        return pd.DataFrame()
    for R in cfg.REGIONS:
        for metric in ("Dice", "HD95"):
            ps, rr = [], []
            for m in others:
                b, _ = load_res(m, split)
                if b is None:
                    continue
                x = a.set_index("pid")[f"{metric}_{R}"]
                y = b.set_index("pid")[f"{metric}_{R}"].reindex(x.index)
                diff = (x - y).dropna()
                p = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                rr.append(
                    {
                        "split": split,
                        "region": R,
                        "metric": metric,
                        "comparator": m,
                        "mean_diff": diff.mean(),
                        "median_diff": diff.median(),
                        "p_raw": p,
                    }
                )
                ps.append(p)
            if ps:
                adj = multipletests(ps, method="holm")[1]
                for k, q in zip(range(len(rr)), adj):
                    rr[k]["p_holm"] = q
                rows += rr
    return pd.DataFrame(rows)
