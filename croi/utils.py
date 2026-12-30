"""Seeds, checkpoints, session budget and command-line options."""

import argparse
import os
import random
import time

import numpy as np
import torch

from . import config as cfg

_T0 = time.time()


def seed_everything(s=cfg.SEED):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def atomic_torch_save(obj, path):
    tmp = path + ".part"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def saved_file(folder, name, suffix):
    """Path of a saved file of a model; falls back to the model name used in earlier runs."""
    path = f"{folder}/{name}{suffix}"
    legacy = f"{folder}/{cfg.LEGACY_NAMES.get(name, name)}{suffix}"
    return legacy if os.path.exists(legacy) and not os.path.exists(path) else path


def torch_load(path):
    """Loads a checkpoint (trusted files only)."""
    return torch.load(path, map_location=cfg.device, weights_only=False)


def check_budget(where, need_min=0.0, save=None):
    """Saves a checkpoint and exits if the next step does not fit in the session budget."""
    if cfg.BUDGET_HOURS is None:
        return
    left = cfg.BUDGET_HOURS * 60 - 20 - (time.time() - _T0) / 60
    if left >= need_min:
        return
    if save is not None:
        save()
    raise SystemExit(
        f"Session budget reached at {where}. Progress is saved; run the same command again to continue."
    )


def parser(description):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", default="outputs", help="output folder (models, results, tables, figures)")
    p.add_argument(
        "--data", default="data", help="folder with the extracted BraTS 2020 and UCSF-PDGM releases"
    )
    p.add_argument("--cache", help="fast local folder for the slice arrays (default: <out>/local_cache)")
    p.add_argument("--budget-hours", type=float, help="stop cleanly 20 min before this many hours")
    p.add_argument("--smoke", action="store_true", help="code check on small synthetic data (CPU, minutes)")
    return p


def setup(args, train_seed=cfg.SEED):
    """Applies the command-line options and resets the random generators."""
    out = os.path.join(args.out, "smoke") if args.smoke else args.out
    cfg.configure(
        out_dir=out,
        data_dir=os.path.join(out, "synthetic_data") if args.smoke else args.data,
        cache_dir=None if args.smoke else args.cache,
        train_seed=train_seed,
        smoke=args.smoke,
        budget_hours=args.budget_hours,
    )
    seed_everything()
    print(
        f"device={cfg.device} | mixed precision={cfg.USE_AMP} | training seed={cfg.TRAIN_SEED} | output={cfg.OUT_DIR}"
    )
