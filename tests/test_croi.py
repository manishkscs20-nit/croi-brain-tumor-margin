"""Unit tests of the crop window, the calibration rule and the data loaders (no images or GPU needed)."""

import numpy as np
import pytest
import torch

from croi import config as cfg
from croi.datasets import build_ucsf
from croi.losses import region_probs
from croi.roi import _window, crc_mu
from croi.utils import saved_file


def test_window_stays_inside_the_image():
    for lo, hi in ((0, 10), (100, 180), (230, 239)):
        for mu in (0.0, 0.25, 2.0):
            start, end = _window(np.array(lo), np.array(hi), mu, 240, cfg.ROI_MIN_SIZE)
            assert 0 <= start <= lo and hi <= end <= 239


def test_crc_returns_the_smallest_valid_margin():
    n, alpha = 45, 0.05
    curve = np.clip(0.2 - cfg.MU_GRID, 0, None)
    losses = np.tile(curve, (n, 1))
    mu, feasible = crc_mu(losses, alpha)
    bound = n / (n + 1) * curve + 1 / (n + 1)
    assert feasible
    assert mu == pytest.approx(cfg.MU_GRID[np.argmax(bound <= alpha)])


def test_crc_is_infeasible_for_a_small_calibration_set():
    _, feasible = crc_mu(np.zeros((10, len(cfg.MU_GRID))), 0.05)
    assert not feasible


def test_nested_probabilities_are_ordered():
    p = region_probs(torch.randn(2, 3, 8, 8), nested=True)
    assert (p[:, 0] >= p[:, 1]).all() and (p[:, 1] >= p[:, 2]).all()


@pytest.mark.parametrize("suffix", ["", "_nifti"])
def test_ucsf_follow_up_scans_are_skipped(tmp_path, suffix):
    for name in ("UCSF-PDGM-0004", "UCSF-PDGM-0391", "UCSF-PDGM-0391_FU016d"):
        folder = tmp_path / (name + suffix)
        folder.mkdir()
        for part in ("T1", "T1_bias", "T1c", "T1c_bias", "T2", "FLAIR", "tumor_segmentation"):
            (folder / f"{name}_{part}.nii.gz").touch()
    meta = tmp_path / "UCSF-PDGM-metadata_v5.csv"
    meta.write_text(
        "ID,WHO CNS Grade\nUCSF-PDGM-004,4\nUCSF-PDGM-391,2\nUCSF-PDGM-391_FU016d,2\n", encoding="utf-8"
    )
    df = build_ucsf(str(tmp_path), str(meta))
    assert list(df["pid"]) == ["UCSF-PDGM-0004", "UCSF-PDGM-0391"]
    assert list(df["label"]) == ["HGG", "LGG"]
    assert all("_FU" not in p and "_bias" not in p for p in df[[*cfg.MODS, "seg"]].to_numpy().ravel())


def test_files_of_earlier_runs_are_found(tmp_path):
    legacy, current = tmp_path / "RAUNet.pth", tmp_path / "RecAttnUNet.pth"
    assert saved_file(str(tmp_path), "RecAttnUNet", ".pth") == str(current)
    legacy.touch()
    assert saved_file(str(tmp_path), "RecAttnUNet", ".pth") == str(legacy)
    current.touch()
    assert saved_file(str(tmp_path), "RecAttnUNet", ".pth") == str(current)
