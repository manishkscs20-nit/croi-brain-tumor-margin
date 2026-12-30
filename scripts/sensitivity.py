"""Sensitivity and subgroup analyses of the conformal ROI."""

import sys

import numpy as np
import pandas as pd

from croi import config as cfg
from croi.results import load_res
from croi.roi import crc_mu, mu_index
from croi.utils import parser, setup

setup(parser(__doc__).parse_args())
data = {s: load_res("PG-NestNet", s) for s in ("cal", "test", "external")}
if any(d is None for d, _ in data.values()):
    sys.exit("PG-NestNet has not been evaluated yet: run scripts/evaluate.py first.")


def save(rows, name, title):
    df = pd.DataFrame(rows)
    df.to_csv(f"{cfg.TAB_DIR}/{name}.csv", index=False)
    print(f"\n=== {title} ===\n{df.round(4).to_string(index=False)}")


# 1. risk level alpha
rows = []
for kind in ("3d", "2d"):
    for alpha in (0.02, 0.03, 0.04, 0.05, 0.075, 0.10):
        mu, feasible = crc_mu(data["cal"][1][f"miss{kind}"], alpha)
        r = dict(roi=kind, alpha=alpha, feasible=feasible, mu_hat=mu)
        for s in ("test", "external"):
            L, ratio = (data[s][1][f"{q}{kind}"][:, mu_index(mu)] for q in ("miss", "ratio"))
            r.update(
                {
                    f"{s}_risk": L.mean(),
                    f"{s}_frac_gt5": (L > 0.05).mean(),
                    f"{s}_ratio_med": np.nanmedian(ratio),
                }
            )
        rows.append(r)
save(rows, "crc_alpha_sweep", "Risk level")

pool = np.concatenate([data["cal"][1]["miss3d"], data["test"][1]["miss3d"]])
rng = np.random.default_rng(cfg.SEED)
rows = []
for n in (20, 30, 45, 60):
    if n >= len(pool):
        continue
    mus, risks = [], []
    for _ in range(1000):
        idx = rng.permutation(len(pool))
        mu, _ = crc_mu(pool[idx[:n]], cfg.ALPHA_MISS)
        mus.append(mu)
        risks.append(pool[idx[n:], mu_index(mu)].mean())
    mus, risks = np.array(mus), np.array(risks)
    rows.append(
        dict(
            n_cal=n,
            mu_hat_mean=mus.mean(),
            mu_hat_max=mus.max(),
            frac_mu_pos=(mus > 0).mean(),
            test_risk_mean=risks.mean(),
            test_risk_p95=np.percentile(risks, 95),
            frac_splits_risk_gt_alpha=(risks > cfg.ALPHA_MISS).mean(),
        )
    )
save(rows, "crc_cal_size", "Calibration size")

# 3. subgroups: grade and tertiles of the reference tumor volume within each test set
rows = []
for kind in ("3d", "2d"):
    mu_hat, _ = crc_mu(data["cal"][1][f"miss{kind}"], cfg.ALPHA_MISS)
    for s in ("test", "external"):
        d, A = data[s]
        cuts = np.quantile(d["gt_vol_ml"], [1 / 3, 2 / 3])
        tertile = np.digitize(d["gt_vol_ml"], cuts, right=True)
        groups = {g: (d["label"] == g).values for g in ("LGG", "HGG")}
        groups.update({f"volume_{t}": tertile == i for i, t in enumerate(("small", "medium", "large"))})
        for g, m in groups.items():
            for rule, mu in (("calibrated", mu_hat), (f"fixed {cfg.MU_FIXED}", cfg.MU_FIXED)):
                L = A[f"miss{kind}"][m, mu_index(mu)]
                if len(L):
                    dice_tc = d.loc[m, "Dice_TC"].mean()
                    rows.append(
                        dict(
                            roi=kind,
                            set=s,
                            group=g,
                            n=len(L),
                            rule=rule,
                            mu=mu,
                            risk=L.mean(),
                            frac_gt5=(L > 0.05).mean(),
                            Dice_TC=dice_tc,
                        )
                    )
save(rows, "crc_subgroups", "Subgroups")
