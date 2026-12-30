"""Train the reconstruction priors and the segmentation networks."""

import os
import sys

import pandas as pd

from croi import config as cfg
from croi.datasets import make_splits
from croi.models import FrozenPrior, build_model, count_params, count_trainable, gflops
from croi.preprocessing import describe_slices, get_slices
from croi.training import prior_file, train_model, train_prior
from croi.utils import parser, setup

p = parser(__doc__)
p.add_argument("--models", nargs="+", default=cfg.ALL_MODELS, choices=cfg.ALL_MODELS, metavar="NAME")
p.add_argument("--seed", type=int, default=cfg.SEED, help="training seed (the split seed never changes)")
args = p.parse_args()
setup(args, args.seed)
main_run = args.seed == cfg.SEED

splits = make_splits()
get_slices(splits, cfg.SEG_CONTEXT)
describe_slices(cfg.SEG_CONTEXT)

if main_run:
    cost = []
    for name in args.models:
        net, _, _, ctx = build_model(name)
        flops = gflops(net, ctx)
        cost.append(
            dict(
                model=name,
                params_M=count_params(net),
                trainable_M=count_trainable(net),
                GFLOPs_per_slice=flops,
            )
        )
    cost = pd.DataFrame(cost)
    cost.to_csv(f"{cfg.TAB_DIR}/model_cost.csv", index=False)
    print(cost.round(2).to_string(index=False))

needed = {m.key for n in args.models for m in build_model(n)[0].modules() if isinstance(m, FrozenPrior)}
for ctx, prompt in sorted(needed):
    if not main_run and not os.path.exists(prior_file(ctx, prompt)):
        sys.exit("Repeated runs reuse the priors of the main run: train with --seed 42 first.")
    train_prior(splits, ctx, prompt)
for name in args.models:
    train_model(name, splits)
