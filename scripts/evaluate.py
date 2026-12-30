"""Segment the calibration, test and external patients and write all tables and figures."""

import json
import os
import sys

import pandas as pd

from croi import config as cfg
from croi import plots
from croi.datasets import make_splits
from croi.evaluation import evaluate_split
from croi.models import FrozenPrior, build_model
from croi.results import paired_tests, seg_table
from croi.roi import recalibrate_external, roi_summary
from croi.training import model_file, train_model, train_prior
from croi.utils import parser, setup

p = parser(__doc__)
p.add_argument("--models", nargs="+", default=cfg.ALL_MODELS, choices=cfg.ALL_MODELS, metavar="NAME")
p.add_argument("--seed", type=int, default=cfg.SEED, help="training seed of the networks to evaluate")
args = p.parse_args()
setup(args, args.seed)

nets = {name: build_model(name)[0] for name in args.models}
missing = [name for name, net in nets.items() if not os.path.exists(model_file(name, net))]
if missing:
    sys.exit(f"No trained weights in {cfg.MODEL_DIR} for: {', '.join(missing)}. Run scripts/train.py first.")
splits = make_splits()
for ctx, prompt in sorted(
    {m.key for net in nets.values() for m in net.modules() if isinstance(m, FrozenPrior)}
):
    train_prior(splits, ctx, prompt)  # loads the saved prior
trained = {name: train_model(name, splits) for name in args.models}  # loads the saved networks

for split in ("cal", "test", "external"):
    evaluate_split(split, splits, trained)

main = [m for m in args.models if m not in cfg.ABLATIONS]
ablations = [m for m in args.models if m in cfg.ABLATIONS]
others = [m for m in main if m != "PG-NestNet"]
tests = ("test", "external")
show = [
    "model",
    "n",
    "Dice_WT",
    "Dice_TC",
    "Dice_ET",
    "Dice_mean",
    "HD95_WT",
    "HD95_TC",
    "HD95_ET",
    "viol_rate",
]


def report(df, name, title, columns=None):
    df.to_csv(f"{cfg.TAB_DIR}/{name}.csv", index=False)
    if len(df):
        print(f"\n=== {title} ===\n{(df[columns] if columns else df).round(4).to_string(index=False)}")
    return df


seg = {s: report(seg_table(s, main), f"seg_{s}", f"Segmentation, {s}", show) for s in ("cal", *tests)}
if "PG-NestNet" in main and others:
    paired = pd.concat([paired_tests(s, others) for s in tests], ignore_index=True)
    report(paired, "paired_tests", "Paired tests (PG-NestNet - comparator)")
if "PG-NestNet" in main and ablations:
    report(seg_table("test", ["PG-NestNet"] + ablations), "ablation_test", "Ablation, internal test", show)
    report(paired_tests("test", ablations), "ablation_tests", "Ablation, paired tests")
roi = pd.DataFrame([r for m in args.models for kind in ("3d", "2d") for r in roi_summary(m, tests, kind)])
report(roi, "conformal_roi", "Conformal ROI")
recal = pd.DataFrame([recalibrate_external(m, kind) for m in main for kind in ("3d", "2d")])
report(recal, "external_recalibration", "External site recalibration")

if main:
    plots.dice_boxplots(main)
if "PG-NestNet" in main:
    plots.risk_curves()
    plots.training_curves()
    for split in tests:
        plots.qualitative(split, splits, trained)
summary = dict(
    splits={k: len(v) for k, v in splits.items()},
    thresholds={m: trained[m][1]["thr"] for m in trained},
    alpha=cfg.ALPHA_MISS,
    delta=cfg.DELTA_PATIENT,
    segmentation={k: v.round(4).to_dict("records") for k, v in seg.items()},
    conformal_roi=roi.round(4).to_dict("records"),
)
with open(f"{cfg.TAB_DIR}/summary.json", "w") as f:
    json.dump(summary, f, indent=1, default=str)
print(f"\nTables: {cfg.TAB_DIR} | figures: {cfg.FIG_DIR}")
