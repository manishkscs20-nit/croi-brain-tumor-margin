"""Small synthetic cohorts with nested sub-regions, used only to check that the code runs."""

import os

import nibabel as nib
import numpy as np
import pandas as pd


def make_synthetic_cohorts(root, n_brats=24, n_ucsf=10, shape=(64, 64, 32), seed=0):
    rng = np.random.default_rng(seed)

    def volume(grade):
        X, Y, Z = np.meshgrid(*[np.arange(s) for s in shape], indexing="ij")
        brain = (
            (X - shape[0] / 2) ** 2 / (0.42 * shape[0]) ** 2
            + (Y - shape[1] / 2) ** 2 / (0.45 * shape[1]) ** 2
            + (Z - shape[2] / 2) ** 2 / (0.48 * shape[2]) ** 2
        ) < 1
        c = rng.uniform(0.38, 0.62, 3) * np.array(shape)
        r = (6 + 2 * grade) * rng.uniform(0.9, 1.1)
        d = np.sqrt((X - c[0]) ** 2 + (Y - c[1]) ** 2 + ((Z - c[2]) * 1.5) ** 2)
        seg = np.zeros(shape, np.uint8)
        seg[d < r] = 2
        seg[d < 0.6 * r] = 4
        seg[d < 0.35 * r] = 1
        seg *= brain
        vols = {}
        for i, m in enumerate(["t1", "t1ce", "t2", "flair"]):
            v = brain * (100 + 10 * i + rng.normal(0, 6, shape))
            boost = {
                "t1": {1: -30, 2: -10, 4: -20},
                "t1ce": {1: -20, 2: 0, 4: 70},
                "t2": {1: 80, 2: 60, 4: 40},
                "flair": {1: 30, 2: 80, 4: 50},
            }[m]
            for lab, b in boost.items():
                v = v + (seg == lab) * b
            vols[m] = v.astype(np.float32)
        return vols, seg

    aff = np.eye(4)
    broot = f"{root}/brats2020/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData"
    os.makedirs(broot, exist_ok=True)
    rows = []
    for i in range(n_brats):
        pid = f"BraTS20_Training_{i + 1:03d}"
        g = "HGG" if i % 4 else "LGG"
        vols, seg = volume(1 if g == "HGG" else 0)
        d = f"{broot}/{pid}"
        os.makedirs(d, exist_ok=True)
        for m, v in vols.items():
            nib.save(nib.Nifti1Image(v, aff), f"{d}/{pid}_{m}.nii.gz")
        nib.save(nib.Nifti1Image(seg, aff), f"{d}/{pid}_seg.nii.gz")
        rows.append({"Grade": g, "BraTS_2020_subject_ID": pid})
    pd.DataFrame(rows).to_csv(f"{broot}/name_mapping.csv", index=False)
    uroot = f"{root}/ucsf_pdgm"
    os.makedirs(uroot, exist_ok=True)
    rows = []
    for i in range(n_ucsf):
        num = i + 4
        grade = [2, 3, 4][i % 3]
        folder = f"{uroot}/UCSF-PDGM-{num:04d}" + ("_nifti" if i % 2 else "")
        os.makedirs(folder, exist_ok=True)
        vols, seg = volume(grade - 2)
        for m, v in vols.items():
            nib.save(
                nib.Nifti1Image(v, aff),
                f"{folder}/UCSF-PDGM-{num:04d}_{ {'t1': 'T1', 't1ce': 'T1c', 't2': 'T2', 'flair': 'FLAIR'}[m] }.nii.gz",
            )
        nib.save(nib.Nifti1Image(seg, aff), f"{folder}/UCSF-PDGM-{num:04d}_tumor_segmentation.nii.gz")
        rows.append({"ID": f"UCSF-PDGM-{num:03d}", "WHO CNS Grade": grade})
    pd.DataFrame(rows).to_csv(f"{uroot}/UCSF-PDGM-metadata_v5.csv", index=False)
