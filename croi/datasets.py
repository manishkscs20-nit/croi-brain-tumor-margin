"""Patient manifests and patient-level splits."""

import glob
import os
import re

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import config as cfg
from .synthetic import make_synthetic_cohorts


def _find_dirs_with(root, pattern):
    return sorted(
        {os.path.dirname(p) for p in glob.glob(os.path.join(root, "**", pattern), recursive=True)}, key=len
    )


def locate_brats2020(root):
    hits = [
        d
        for d in _find_dirs_with(root, "name_mapping.csv")
        if glob.glob(os.path.join(d, "BraTS20_Training_*"))
    ]
    if not hits:
        raise FileNotFoundError(f"No BraTS 2020 training folder with name_mapping.csv under {root}")
    return hits[0]


def locate_ucsf(root):
    pts = [d for d in glob.glob(os.path.join(root, "**", "UCSF-PDGM-*"), recursive=True) if os.path.isdir(d)]
    if not pts:
        raise FileNotFoundError(f"No UCSF-PDGM patient folders under {root}")
    from collections import Counter

    data_root = Counter(os.path.dirname(d) for d in pts).most_common(1)[0][0]
    metas = [
        p
        for p in glob.glob(os.path.join(root, "**", "*metadata*.csv"), recursive=True)
        if "glossary" not in p.lower()
    ]
    return data_root, (sorted(metas)[-1] if metas else None)


def _first(patterns):
    for p in patterns:
        hits = sorted(glob.glob(p))
        if hits:
            return hits[0]
    return None


def build_brats2020(root):
    nm = pd.read_csv(os.path.join(root, "name_mapping.csv"))
    rows = []
    for _, r in nm.iterrows():
        pid = r["BraTS_2020_subject_ID"]
        d = os.path.join(root, pid)
        if not os.path.isdir(d):
            continue
        f = {m: _first([f"{d}/{pid}_{m}.nii*", f"{d}/*_{m}.nii*"]) for m in cfg.MODS}
        f["seg"] = _first(
            [f"{d}/{pid}_seg.nii*", f"{d}/*_seg*.nii*", f"{d}/*Segm*.nii*"]
        )  # BraTS20_355 mask is mis-named
        rows.append({"pid": pid, "label": r["Grade"], **f})
    return pd.DataFrame(rows)


def build_ucsf(root, meta_csv):
    grade_of = {}
    if meta_csv:
        meta = pd.read_csv(meta_csv)
        icol = next(
            (c for c in meta.columns if re.sub(r"[^a-z]", "", c.lower()) in ("id", "patientid", "subjectid")),
            meta.columns[0],
        )
        gcol = next((c for c in meta.columns if "grade" in c.lower()), None)
        nums = pd.to_numeric(meta[icol].astype(str).str.extract(r"(\d+)\s*$")[0], errors="coerce")
        grade_of = {
            int(n): g for n, g in zip(nums, meta[gcol] if gcol else [np.nan] * len(meta)) if not pd.isna(n)
        }
    pat = {"t1": ["T1"], "t1ce": ["T1c", "T1C", "T1c_bias"], "t2": ["T2"], "flair": ["FLAIR"]}
    rows = []
    for d in sorted(glob.glob(os.path.join(root, "UCSF-PDGM-*"))):
        if not os.path.isdir(d) or "_FU" in os.path.basename(d):
            continue
        num = int(re.search(r"UCSF-PDGM-(\d+)", os.path.basename(d)).group(1))
        f = {k: _first([f"{d}/*_{s}.nii*" for s in v]) for k, v in pat.items()}
        f["seg"] = _first([f"{d}/*_tumor_segmentation.nii*"])
        g = pd.to_numeric(grade_of.get(num, np.nan), errors="coerce")
        rows.append(
            {
                "pid": f"UCSF-PDGM-{num:04d}",
                "label": {2: "LGG", 3: "LGG", 4: "HGG"}.get(int(g), "NA") if not pd.isna(g) else "NA",
                "who_grade": g,
                **f,
            }
        )
    return pd.DataFrame(rows).drop_duplicates("pid")


def finalize(df, cohort):
    df = df.copy()
    df["cohort"] = cohort
    ok = df[cfg.MODS + ["seg"]].notna().all(axis=1)
    if (~ok).any():
        print(f"  [{cohort}] dropping {(~ok).sum()} patients without all sequences + mask")
    return df[ok].reset_index(drop=True)


def make_splits():
    """Returns the patient tables of the fixed train, val, cal, test and external sets."""
    if cfg.SMOKE_TEST and not os.path.isdir(cfg.DATA_DIR):
        make_synthetic_cohorts(cfg.DATA_DIR)
    brats = locate_brats2020(cfg.DATA_DIR)
    ucsf, meta = locate_ucsf(cfg.DATA_DIR)
    if meta is None:
        raise FileNotFoundError(f"No UCSF-PDGM metadata csv under {cfg.DATA_DIR}")

    all_df = finalize(build_brats2020(brats), "BraTS2020")
    all_df = all_df[all_df["label"].isin(["LGG", "HGG"])].reset_index(drop=True)
    all_df["y"] = (all_df["label"] == "HGG").astype(int)

    def split(df, fraction):
        a, b = train_test_split(
            np.arange(len(df)), test_size=fraction, stratify=df["y"], random_state=cfg.SEED
        )
        return df.iloc[a].reset_index(drop=True), df.iloc[b].reset_index(drop=True)

    dev, test = split(all_df, cfg.TEST_FRACTION)
    rest, cal = split(dev, cfg.CAL_FRACTION)
    train, val = split(rest, cfg.VAL_FRACTION / (1 - cfg.CAL_FRACTION))
    splits = {"train": train, "val": val, "cal": cal, "test": test}
    splits["external"] = finalize(build_ucsf(ucsf, meta), "UCSF-PDGM")

    pids = [set(d.pid) for d in splits.values()]
    assert all(not (a & b) for i, a in enumerate(pids) for b in pids[i + 1 :]), (
        "patient overlap between splits"
    )
    table = pd.concat([d.assign(split=k) for k, d in splits.items()])[["pid", "label", "split"]]
    path = f"{cfg.OUT_DIR}/patient_splits.csv"
    if os.path.exists(path):
        old = pd.read_csv(path, keep_default_na=False)[["pid", "label", "split"]]
        same = (
            old.sort_values("pid")
            .reset_index(drop=True)
            .equals(table.sort_values("pid").reset_index(drop=True))
        )
        assert same, f"the patient split differs from {path}"
    else:
        table.to_csv(path, index=False)
    for k, d in splits.items():
        print(f"  {k:9s} {len(d):4d} patients  {dict(d['label'].value_counts())}")
    return splits
