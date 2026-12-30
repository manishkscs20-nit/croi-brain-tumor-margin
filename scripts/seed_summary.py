"""Combine the main run with the repeated runs."""

import glob
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from croi import config as cfg
from croi.roi import crc_mu, mu_index
from croi.utils import parser, setup

p = parser(__doc__)
p.add_argument("--models", nargs="+", default=["PG-NestNet", "PE-Net-L"], help="first model = reference")
args = p.parse_args()
setup(args)
splits, metrics = ("test", "external"), ["Dice_WT", "Dice_TC", "Dice_ET", "Dice_mean"]
ref_model, others = args.models[0], args.models[1:]

runs = {cfg.SEED: cfg.RES_DIR}
for d in sorted(glob.glob(os.path.join(cfg.OUT_DIR, "seed_repeats", "seed*", "results"))):
    runs[int(re.search(r"seed(\d+)", os.path.basename(os.path.dirname(d))).group(1))] = d
done = {
    s: d
    for s, d in runs.items()
    if all(os.path.exists(f"{d}/{m}__{sp}.csv") for m in args.models for sp in splits)
}
print("seeds with complete results:", sorted(done), "| incomplete:", sorted(set(runs) - set(done)))
if not done:
    sys.exit("No complete run found.")

rows, patients = [], []
for s, d in done.items():
    for sp in splits:
        for m in args.models:
            t = pd.read_csv(f"{d}/{m}__{sp}.csv")
            t["Dice_mean"] = t[metrics[:3]].mean(axis=1)
            rows.append({"seed": s, "split": sp, "model": m, **t[metrics].mean()})
            patients.append(t[["pid", *metrics]].assign(seed=s, split=sp, model=m))
by_seed, patients = pd.DataFrame(rows), pd.concat(patients)
print(by_seed.groupby(["split", "model"])[metrics].agg(["mean", "std"]).round(4).to_string())

avg = patients.groupby(["split", "model", "pid"])[metrics].mean().reset_index()
tests = []
for sp in splits:
    a = avg[avg["split"] == sp]
    ref = a[a["model"] == ref_model].set_index("pid")
    for metric in metrics:
        block = []
        for m in others:
            diff = (ref[metric] - a[a["model"] == m].set_index("pid").reindex(ref.index)[metric]).dropna()
            pv = stats.wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            block.append(
                dict(
                    split=sp,
                    metric=metric,
                    comparator=m,
                    mean_diff=diff.mean(),
                    median_diff=diff.median(),
                    p_raw=pv,
                )
            )
        if block:
            for b, q in zip(block, multipletests([b["p_raw"] for b in block], method="holm")[1]):
                tests.append({**b, "p_holm": q})
tests = pd.DataFrame(tests)
print(tests.round(4).to_string(index=False))

croi = []
for s, d in done.items():
    if os.path.exists(f"{d}/{ref_model}__cal.npz"):
        mu, _ = crc_mu(np.load(f"{d}/{ref_model}__cal.npz")["miss3d"], cfg.ALPHA_MISS)
        missed = {
            f"{sp}_missed": np.load(f"{d}/{ref_model}__{sp}.npz")["miss3d"][:, mu_index(mu)].mean()
            for sp in splits
        }
        croi.append({"seed": s, "mu_hat": mu, **missed})
croi = pd.DataFrame(croi)
print(croi.round(4).to_string(index=False))
folder = os.path.join(cfg.OUT_DIR, "seed_repeats")
os.makedirs(folder, exist_ok=True)
by_seed.to_csv(f"{folder}/seed_dice_by_model.csv", index=False)
tests.to_csv(f"{folder}/seed_paired_tests.csv", index=False)
croi.to_csv(f"{folder}/seed_croi.csv", index=False)
