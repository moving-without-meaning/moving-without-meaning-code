"""Training-time motion augmentation, applied to normalised features on the GPU.

* Mirror (p = 0.5): reflect the body through its sagittal plane and swap left and right joints. For a local rotation R
  the mirror is M R M with M = diag(-1, 1, 1); in the 6D format this flips the signs of channels (y, z) of the first
  column and x of the second, so the whole map (velocities included) is a joint permutation and a sign flip, i.e. an
  affine map in normalised units. Clips whose marked word names a side ("left", "clockwise", ...) are never mirrored.
* Noise (sigma 0.05, normalised units) and frame masking (each frame replaced by the encoder's mask token with
  p = 0.15, the token learned in pretraining).
"""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F

from ..features import JOINTS, N_JOINTS, Normalizer

SIDE_WORDS = {"left", "right", "lefts", "rights", "leftward", "leftwards", "rightward", "rightwards",
              "clockwise", "counterclockwise", "anticlockwise", "counter-clockwise", "anti-clockwise",
              "left-hand", "right-hand", "lefthand", "righthand", "left-handed", "right-handed"}


def mirror_channels() -> tuple[np.ndarray, np.ndarray]:
    """(perm, sign) over the 528 raw channels: mirrored[k] = sign[k] * raw[perm[k]]."""
    swap = {"left_": "right_", "right_": "left_"}
    other = [next((swap[p] + j[len(p):] for p in swap if j.startswith(p)), j) for j in JOINTS]
    jp = np.array([JOINTS.index(o) for o in other])
    sign6 = np.array([1, -1, -1, -1, 1, 1], dtype=np.float64)
    perm = np.array([h * N_JOINTS * 6 + jp[j] * 6 + c for h in (0, 1) for j in range(N_JOINTS) for c in range(6)])
    sign = np.tile(sign6, 2 * N_JOINTS)
    return perm, sign


class Mirror:
    """Left-right mirror of normalised B x T x 528 motion."""

    def __init__(self, normalization, device):
        norm = Normalizer(normalization)
        mean = torch.tensor(norm.mean, dtype=torch.float32, device=device)
        std = torch.tensor(norm.std, dtype=torch.float32, device=device)
        perm, sign = mirror_channels()
        self.perm = torch.from_numpy(perm).to(device)
        sign = torch.tensor(sign, dtype=torch.float32, device=device)
        self.a = sign * std[self.perm] / std                    # x'_k = a_k x_perm(k) + b_k
        self.b = (sign * mean[self.perm] - mean) / std

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return x[..., self.perm] * self.a + self.b

    def some(self, motion: torch.Tensor, targets: list[str], rng: np.random.Generator, p: float) -> torch.Tensor:
        """Mirror each clip with probability p (one draw per clip from the batch generator)."""
        flip = (rng.random(len(targets)) < p) & np.array([t not in SIDE_WORDS for t in targets])
        if flip.any():
            idx = torch.from_numpy(np.flatnonzero(flip)).to(motion.device)
            motion = motion.clone()
            motion[idx] = self(motion[idx])
        return motion


def encode_train(model, motion: torch.Tensor, mask_prob: float, noise: float) -> torch.Tensor:
    """Per-frame unit vectors of noisy, partly masked motion (training only)."""
    if noise > 0:
        motion = motion + noise * torch.randn_like(motion)
    masked = (torch.rand(motion.shape[:2], device=motion.device) < mask_prob) if mask_prob > 0 else None
    return F.normalize(model.motion_encoder(motion, masked), dim=-1)
