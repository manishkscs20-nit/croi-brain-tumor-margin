"""Train the grading network at every crop margin and compare the AUCs."""

import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from statsmodels.stats.multitest import multipletests

from croi import config as cfg
from croi.datasets import make_splits
from croi.grading import auc, build_crop_set, strat_boot_idx, train_grader
from croi.models import build_model
from croi.training import model_file, train_model, train_prior
from croi.utils import parser, setup

plt.switch_backend("Agg")
setup(parser(__doc__).parse_args())
if not os.path.exists(model_file("PG-NestNet", build_model("PG-NestNet")[0])):
    sys.exit(f"No trained PG-NestNet in {cfg.MODEL_DIR}. Run scripts/train.py first.")
os.makedirs(cfg.G_CACHE, exist_ok=True)
splits = make_splits()
train_prior(splits)  # loads the saved prior
net, ck = train_model("PG-NestNet", splits)  # loads the saved network

sets = dict(
    train=("train", "gt"),
    val=("val", "pred"),
    test=("test", "pred"),
    test_gt=("test", "gt"),
    external=("external", "pred"),
)
crops = {k: build_crop_set(split, source, splits, net, ck) for k, (split, source) in sets.items()}
qc_all = pd.concat([c["qc"].assign(set=k) for k, c in crops.items()])
qc_all.to_csv(f"{cfg.G_DIR}/crop_qc.csv", index=False)
PRED = pd.concat([train_grader(k, s, crops) for k in cfg.G_LABELS for s in cfg.G_SEEDS], ignore_index=True)
PRED.to_csv(f"{cfg.G_DIR}/predictions_all.csv", index=False)

ENS = PRED.groupby(["set", "crop", "pid", "y"], as_index=False)["p"].mean()  # average over seeds
res, comp = [], []
for s in sorted(ENS["set"].unique()):
    E = ENS[ENS["set"] == s].pivot(index=["pid", "y"], columns="crop", values="p").reset_index()
    y = E["y"].values
    rng = np.random.default_rng(cfg.SEED)
    B = [strat_boot_idx(y, rng) for _ in range(cfg.G_NBOOT)]
    seed_auc = (
        PRED[PRED["set"] == s]
        .groupby(["crop", "seed"])
        .apply(lambda d: auc(d["y"].values, d["p"].values))
        .unstack()
    )
    boots = {k: np.array([auc(y[b], E[k].values[b]) for b in B]) for k in cfg.G_LABELS}
    qc = qc_all[qc_all["set"] == s]
    for k in cfg.G_LABELS:
        a = auc(y, E[k].values)
        lo, hi = np.percentile(boots[k], [2.5, 97.5])
        res.append(
            {
                "set": s,
                "crop": k,
                "n": len(y),
                "n_LGG": int((y == 0).sum()),
                "AUC": a,
                "AUC_lo": lo,
                "AUC_hi": hi,
                "AUC_seed_mean": seed_auc.loc[k].mean(),
                "AUC_seed_sd": seed_auc.loc[k].std(ddof=1) if len(cfg.G_SEEDS) > 1 else float("nan"),
                "bal_acc_0.5": balanced_accuracy_score(y, (E[k].values >= 0.5).astype(int)),
                "missed_tumor": float(qc[f"miss_{k}"].mean()) if len(qc) else float("nan"),
            }
        )
    for k in cfg.G_LABELS[1:]:
        d = boots[k] - boots[cfg.G_LABELS[0]]
        obs = auc(y, E[k].values) - auc(y, E[cfg.G_LABELS[0]].values)
        p = min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))
        lo, hi = np.percentile(d, [2.5, 97.5])
        comp.append(
            {
                "set": s,
                "crop": k,
                "vs": cfg.G_LABELS[0],
                "dAUC": obs,
                "dAUC_lo": lo,
                "dAUC_hi": hi,
                "p_boot": p,
                "tight_not_worse": bool(hi < cfg.G_NONINF),
            }
        )
RES = pd.DataFrame(res)
COMP = pd.DataFrame(comp)
COMP["p_holm"] = np.nan
for s, g in COMP.groupby("set"):
    COMP.loc[g.index, "p_holm"] = multipletests(g["p_boot"].values, method="holm")[1]
RES.to_csv(f"{cfg.G_DIR}/grading_auc_by_margin.csv", index=False)
COMP.to_csv(f"{cfg.G_DIR}/grading_margin_vs_tight.csv", index=False)
print(RES.round(3).to_string(index=False))
print(COMP.round(4).to_string(index=False))


# figure: AUC vs margin
fig, ax = plt.subplots(1, 1, figsize=(5.2, 3.4))
xs = np.arange(len(cfg.G_LABELS))
for s, mk, lab in (
    ("test", "o", "Internal test (PG-NestNet masks)"),
    ("test_gt", "s", "Internal test (reference masks)"),
    ("external", "^", "External UCSF-PDGM"),
):
    r = RES[RES["set"] == s].set_index("crop").reindex(cfg.G_LABELS)
    if r["AUC"].isna().all():
        continue
    ax.errorbar(
        xs + {"test": -0.12, "test_gt": 0, "external": 0.12}[s],
        r["AUC"],
        yerr=[r["AUC"] - r["AUC_lo"], r["AUC_hi"] - r["AUC"]],
        fmt=mk + "-",
        capsize=3,
        lw=1.2,
        ms=5,
        label=lab,
    )
ax.set_xticks(xs)
ax.set_xticklabels(
    [k.replace("mu", r"$\mu$=") if k != "whole" else "Whole slice" for k in cfg.G_LABELS], fontsize=8
)
ax.set_ylabel("Patient-level AUC (LGG vs HGG)")
ax.set_xlabel("Crop margin")
ax.grid(alpha=0.3)
ax.legend(fontsize=7, loc="lower center", bbox_to_anchor=(0.5, -0.55), ncol=2, frameon=False)
plt.tight_layout()
plt.savefig(f"{cfg.FIG_DIR}/Fig_grading_vs_margin.png", dpi=200, bbox_inches="tight")
plt.close("all")

design = dict(
    margins=cfg.G_LABELS, seeds=cfg.G_SEEDS, epochs=cfg.G_EPOCHS, size=cfg.G_SIZE, noninferiority=cfg.G_NONINF
)
with open(f"{cfg.G_DIR}/grading_summary.json", "w") as f:
    json.dump(
        dict(design=design, results=RES.to_dict("records"), comparisons=COMP.to_dict("records")),
        f,
        indent=1,
        default=float,
    )
