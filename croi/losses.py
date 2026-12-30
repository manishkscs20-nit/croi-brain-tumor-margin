"""Nested region probabilities, Dice + BCE loss and the boundary (signed-distance) loss."""

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

from . import config as cfg


def region_logprobs(logits, nested):
    """Log-probabilities of WT, TC and ET (Section 3.3 of the paper)."""
    ls = F.logsigmoid(logits.float())
    if not nested:
        return ls
    lwt = ls[:, 0]
    ltc = lwt + ls[:, 1]
    return torch.stack([lwt, ltc, ltc + ls[:, 2]], 1)


def region_probs(logits, nested):
    return region_logprobs(logits, nested).exp()


def signed_distance(mask):
    """Signed distance to the reference boundary, normalized by the image side."""
    m = mask.astype(bool)
    if not m.any():
        return np.zeros(m.shape, np.float32)
    return (
        (ndimage.distance_transform_edt(~m) - (ndimage.distance_transform_edt(m) - 1) * m) / m.shape[0]
    ).astype(np.float32)


def seg_loss(logits, Y, nested, sdf=None, beta=0.0):
    logp = region_logprobs(logits, nested)
    p = logp.exp()
    log1mp = torch.log(-torch.expm1(logp.clamp(max=-1e-6)))
    bce = -(Y * logp + (1 - Y) * log1mp).mean()
    inter = (p * Y).sum((2, 3))
    den = p.sum((2, 3)) + Y.sum((2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1)).mean()
    loss = dice + bce
    if sdf is not None and beta > 0:
        loss = loss + beta * (p[:, 0] * sdf).mean() * cfg.SEG_SIZE / 8  # scaled to O(1)
    return loss
