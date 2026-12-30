"""All settings of the study. The values below are the ones used for the paper."""

import os

import numpy as np

# ---------- data ----------
MODS = ["t1", "t1ce", "t2", "flair"]
REGIONS = ["WT", "TC", "ET"]

# ---------- split (patient level, stratified by LGG/HGG) ----------
SEED = 42  # split, slice sampling, priors, bootstrap
TEST_FRACTION = 0.20
VAL_FRACTION = 0.10  # of development patients: epoch selection and threshold tuning
CAL_FRACTION = 0.15  # of development patients: conformal calibration only

# ---------- segmentation input and training (shared by all models) ----------
TRAIN_SEED = 42  # 42 = main run; 1 and 2 = repeated runs
SEG_SIZE = 192  # in-plane size (native 240)
SEG_CONTEXT = 1  # slices z-1, z, z+1 -> 4 sequences x 3 slices = 12 input channels
SEG_SLICES_PER_PT = 20  # tumor slices per training patient (+25 % tumor-free brain slices)
SEG_EPOCHS = 50
SEG_BATCH = 16
SEG_LR = 1e-3
LR_OVERRIDE = {"SwinUNETR": 3e-4}
SEG_WARMUP = 2
WEIGHT_DECAY = 1e-4
USE_AMP = True
TTA = "flip4"  # identity, horizontal flip, vertical flip, both
THRESH_GRID = (0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)  # tuned per region on validation patients
BOUNDARY_MAX_W = 0.3  # final weight of the boundary loss (linear ramp over the first half of training)
POST_KEEP_FRAC = 0.10  # keep 3-D components of at least 10 % of the largest one

BASELINES = [
    "UNet",
    "AttentionUNet",
    "UNetPlusPlus",
    "SegResNet",
    "SwinUNETR",
    "RecAttnUNet",
    "PE-Net",
    "PE-Net-L",
]
ABLATIONS = {  # name -> PG-NestNet keyword overrides
    "Abl_single_stream": dict(dual=False),
    "Abl_no_gate": dict(exchange="concat"),
    "Abl_flat_head": dict(nested=False),
    "Abl_no_boundary": dict(boundary=False),
    "Abl_no_MDLK": dict(mdlk=False),
    "Abl_2D": dict(context=0),
    "Abl_no_prior": dict(prior=False),
    "Abl_PE_prior": dict(prior="mask"),
    "Abl_no_prior_gate": dict(prior_gate=False),
}
ALL_MODELS = ["PG-NestNet"] + BASELINES + list(ABLATIONS)
LEGACY_NAMES = {"RecAttnUNet": "RAUNet"}  # names used in the files of earlier runs
EVAL_ABLATIONS_EXTERNAL = False

# ---------- tumor-aware reconstruction prior (step 1 of PE-Net) ----------
PRIOR_PROMPT = "paired"  # [T1, T1ce] x TC and [T2, FLAIR] x WT; PE-Net uses "mask" (all sequences x WT)
PRIOR_LR = 1e-4
PRIOR_FG_WEIGHT = 1.0  # loss = MSE(all pixels) + PRIOR_FG_WEIGHT * MSE(prompt pixels)
PRIOR_VERSION = "v2"  # tag in the weight file names
PRIOR_COLLAPSE_EPOCH = 5  # stop if the prior is still all-zero at this epoch

# ---------- ROI extraction and conformal risk control ----------
ROI_MIN_SIZE = 64  # minimum in-plane crop side (voxels)
K_SLICES = 8  # slices per patient for the 2-D crops
MU_GRID = np.round(np.arange(0.0, 2.0001, 0.01), 2)  # candidate relative margins
MU_FIXED = 0.25  # preset margin (reference rule)
ALPHA_MISS = 0.05  # bound on the expected fraction of tumor outside the ROI
DELTA_PATIENT = 0.10  # bound on the fraction of patients with coverage below TAU_COVER
TAU_COVER = 0.95
N_RECAL_SPLITS = 50  # random 20/80 calibration/evaluation splits of the external cohort
RECAL_FRACTION = 0.20

N_BOOT = 2000
HD_EMPTY = 373.13  # BraTS convention for HD95 when exactly one of prediction and reference is empty

# ---------- grading experiment ----------
G_MARGINS = [0.0, 0.10, 0.25, 0.50]
G_WHOLE = True  # also the whole slice (no crop)
G_LABELS = [f"mu{m:.2f}" for m in G_MARGINS] + (["whole"] if G_WHOLE else [])
G_SIZE = 128
G_SEEDS = [0, 1, 2]
G_EPOCHS = 30
G_BATCH = 32
G_LR = 3e-4
G_PRETRAINED = True
G_NONINF = 0.05  # pre-specified non-inferiority margin (AUC)
G_NBOOT = 2000

# ---------- run control ----------
SMOKE_TEST = False
BUDGET_HOURS = None  # optional session limit
CKPT_INTERVAL_MIN = 10
device = "cpu"

# set by configure()
DATA_DIR = OUT_DIR = LOCAL_CACHE = MODEL_DIR = PRIOR_DIR = RES_DIR = FIG_DIR = TAB_DIR = G_DIR = G_CACHE = (
    None
)


def configure(
    out_dir="outputs", data_dir="data", cache_dir=None, train_seed=42, smoke=False, budget_hours=None
):
    """Sets the folders, the device and, for a smoke test, the reduced sizes."""
    import torch

    g = globals()
    if smoke:
        g.update(SEG_SIZE=64, SEG_EPOCHS=2, SEG_SLICES_PER_PT=4, SEG_BATCH=4, ROI_MIN_SIZE=16, K_SLICES=3)
        g.update(N_BOOT=100, N_RECAL_SPLITS=5, USE_AMP=False)
        g.update(G_SIZE=32, G_SEEDS=[0, 1], G_EPOCHS=2, G_BATCH=8, G_PRETRAINED=False, G_NBOOT=200)
    run_dir = out_dir if train_seed == SEED else os.path.join(out_dir, "seed_repeats", f"seed{train_seed}")
    g.update(
        SMOKE_TEST=smoke,
        BUDGET_HOURS=budget_hours,
        TRAIN_SEED=train_seed,
        DATA_DIR=data_dir,
        OUT_DIR=out_dir,
        LOCAL_CACHE=cache_dir or os.path.join(out_dir, "local_cache"),
        PRIOR_DIR=os.path.join(out_dir, "models"),
        MODEL_DIR=os.path.join(run_dir, "models"),
        RES_DIR=os.path.join(run_dir, "results"),
        FIG_DIR=os.path.join(run_dir, "figures"),
        TAB_DIR=os.path.join(run_dir, "tables"),
        G_DIR=os.path.join(out_dir, "grading_margin"),
        G_CACHE=os.path.join(out_dir, "grading_margin", "crop_cache"),
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    g["USE_AMP"] = g["USE_AMP"] and g["device"] == "cuda"
    for d in (LOCAL_CACHE, PRIOR_DIR, MODEL_DIR, RES_DIR, FIG_DIR, TAB_DIR):
        os.makedirs(d, exist_ok=True)
