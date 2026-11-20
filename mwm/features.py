"""Motion features seen by the judge.

A clip is 4 s of upper-body motion at 15 fps (60 frames). Each frame holds 44 joint rotations (pelvis, spine, neck,
head, collars, shoulders, elbows, wrists and 2 x 15 finger joints) in the 6D rotation format, followed by their
velocities: 44 x 6 + 44 x 6 = 528 channels. The root is expressed relative to the first valid frame, so the judge
never sees global orientation or translation. Lower body, jaw, eyes and face are excluded.

Channels are standardised with statistics fit on the Seamless training clips (``data/normalization.npz``). The same
statistics are used for every dataset and every generator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

FPS = 15.0
FRAMES = 60
N_JOINTS = 44
ROT_DIM = N_JOINTS * 6          # 264 rotation channels; the next 264 are velocities
FEATURE_DIM = 2 * ROT_DIM       # 528

SMPLH_BODY = ("pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee", "spine2", "left_ankle",
              "right_ankle", "spine3", "left_foot", "right_foot", "neck", "left_collar", "right_collar", "head",
              "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
_FINGERS = ("index1", "index2", "index3", "middle1", "middle2", "middle3", "pinky1", "pinky2", "pinky3",
            "ring1", "ring2", "ring3", "thumb1", "thumb2", "thumb3")
LEFT_HAND = tuple(f"left_{f}" for f in _FINGERS)
RIGHT_HAND = tuple(f"right_{f}" for f in _FINGERS)
SMPLH_JOINTS = SMPLH_BODY + LEFT_HAND + RIGHT_HAND                                   # 52
SMPLX_JOINTS = SMPLH_BODY + ("jaw", "left_eye", "right_eye") + LEFT_HAND + RIGHT_HAND  # 55
JOINTS = ("pelvis", "spine1", "spine2", "spine3", "neck", "head", "left_collar", "right_collar", "left_shoulder",
          "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist") + LEFT_HAND + RIGHT_HAND
SMPLH_INDEX = tuple(SMPLH_JOINTS.index(j) for j in JOINTS)
SMPLX_INDEX = tuple(SMPLX_JOINTS.index(j) for j in JOINTS)


@dataclass(frozen=True)
class Canonical:
    """Resampled 6D rotations (T x 264) and a per-frame validity mask."""
    rot6d: np.ndarray
    valid: np.ndarray


def _as_rotvecs(value, joints: int, name: str) -> np.ndarray:
    a = np.asarray(value)
    if joints == 1 and a.ndim == 2 and a.shape[1] == 3:
        a = a[:, None, :]
    elif a.ndim == 2 and a.shape[1] == joints * 3:
        a = a.reshape(len(a), joints, 3)
    elif a.ndim != 3 or a.shape[1:] != (joints, 3):
        raise ValueError(f"{name} must be T x {joints * 3} or T x {joints} x 3, got {a.shape}")
    if len(a) < 1:
        raise ValueError(f"{name} is empty")
    return np.asarray(a, dtype=np.float64)


def _fill_invalid(rotvecs: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Copy the nearest valid frame into invalid ones, only so that SLERP is defined (validity is kept separately)."""
    if valid.all():
        return rotvecs.copy()
    vi = np.flatnonzero(valid); ai = np.arange(len(valid))
    pos = np.searchsorted(vi, ai)
    left = vi[np.maximum(pos - 1, 0)]; right = vi[np.minimum(pos, len(vi) - 1)]
    nearest = np.where(np.abs(right - ai) < np.abs(ai - left), right, left)
    out = rotvecs.copy(); out[~valid] = out[nearest[~valid]]
    return out


def _root_relative(rotvecs: np.ndarray, first_valid: int) -> np.ndarray:
    out = rotvecs.copy()
    ref = Rotation.from_rotvec(out[first_valid, 0]).inv()
    out[:, 0] = (ref * Rotation.from_rotvec(out[:, 0])).as_rotvec()
    return out


def _resample(rotvecs: np.ndarray, valid: np.ndarray, source_fps: float, target_fps: float = FPS):
    if not (math.isfinite(source_fps) and source_fps > 0):
        raise ValueError("source fps must be positive")
    if len(rotvecs) == 1:
        return rotvecs.astype(np.float32), valid.copy()
    src_t = np.arange(len(rotvecs), dtype=np.float64) / source_fps
    n = int(np.floor(src_t[-1] * target_fps + 1e-8)) + 1
    tgt_t = np.minimum(np.arange(n, dtype=np.float64) / target_fps, src_t[-1])
    out = np.empty((n, rotvecs.shape[1], 3), dtype=np.float32)
    for j in range(rotvecs.shape[1]):
        out[:, j] = Slerp(src_t, Rotation.from_rotvec(rotvecs[:, j]))(tgt_t).as_rotvec()
    p = tgt_t * source_fps
    lo = np.clip(np.floor(p + 1e-8).astype(np.int64), 0, len(valid) - 1)
    hi = np.clip(np.ceil(p - 1e-8).astype(np.int64), 0, len(valid) - 1)
    return out, valid[lo] & valid[hi]


def _rot6d(rotvec: np.ndarray) -> np.ndarray:
    m = Rotation.from_rotvec(rotvec.reshape(-1, 3)).as_matrix().reshape(*rotvec.shape[:-1], 3, 3)
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def canonicalize(selected: np.ndarray, valid=None, *, source_fps: float, reject_invalid: bool = False) -> Canonical:
    """44 selected joint rotations (T x 44 x 3 axis-angle) -> root-relative, 15-fps 6D rotations."""
    valid = np.ones(len(selected), bool) if valid is None else np.asarray(valid).squeeze().astype(bool)
    if valid.shape != (len(selected),) or not valid.any():
        raise ValueError("bad validity mask")
    if reject_invalid and not valid.all():
        raise ValueError("motion contains invalid frames")
    if not np.isfinite(selected[valid]).all():
        raise ValueError("non-finite rotations")
    rel = _root_relative(_fill_invalid(selected, valid), int(np.flatnonzero(valid)[0]))
    rs, rv = _resample(rel, valid, source_fps)
    return Canonical(np.ascontiguousarray(_rot6d(rs).reshape(len(rs), -1), dtype=np.float32), rv)


def from_smplx(pose, valid=None, *, fps: float, reject_invalid: bool = False) -> Canonical:
    """SMPL-X axis-angle poses, T x 165 (55 joints incl. jaw and eyes, which are dropped)."""
    return canonicalize(_as_rotvecs(pose, 55, "SMPL-X pose")[:, SMPLX_INDEX], valid, source_fps=fps,
                        reject_invalid=reject_invalid)


def from_smplh(global_orient, body_pose, left_hand_pose, right_hand_pose, valid=None, *, fps: float,
               reject_invalid: bool = False) -> Canonical:
    """SMPL-H arrays: root (T x 3), 21 body joints, 15 + 15 hand joints."""
    parts = [_as_rotvecs(global_orient, 1, "global_orient"), _as_rotvecs(body_pose, 21, "body_pose"),
             _as_rotvecs(left_hand_pose, 15, "left_hand_pose"), _as_rotvecs(right_hand_pose, 15, "right_hand_pose")]
    if len({len(p) for p in parts}) != 1:
        raise ValueError("SMPL-H arrays differ in length")
    return canonicalize(np.concatenate(parts, 1)[:, SMPLH_INDEX], valid, source_fps=fps, reject_invalid=reject_invalid)


def with_velocity(c: Canonical) -> np.ndarray:
    """Append per-frame rotation velocity (x 15 fps); zero at the first frame and around invalid frames."""
    f = np.asarray(c.rot6d, np.float32)
    vel = np.diff(f, axis=0, prepend=f[:1]) * FPS
    vel[~c.valid] = 0.0
    if len(c.valid) > 1:
        vel[1:][~(c.valid[1:] & c.valid[:-1])] = 0.0
    return np.ascontiguousarray(np.concatenate([f, vel], 1))


class Normalizer:
    """Per-channel standardisation with the Seamless training statistics."""

    def __init__(self, path: str | Path):
        with np.load(path, allow_pickle=False) as s:
            self.mean = np.asarray(s["full_mean"], np.float32)
            self.std = np.asarray(s["full_std"], np.float32)
        if self.mean.shape != (FEATURE_DIM,) or self.std.shape != (FEATURE_DIM,) or (self.std <= 0).any():
            raise ValueError(f"bad normalisation file {path}")

    def __call__(self, view: np.ndarray) -> np.ndarray:
        return ((view - self.mean) / self.std).astype(np.float32)


def clip_features(c: Canonical, norm: Normalizer) -> np.ndarray:
    """A 60-frame canonical clip -> normalised 60 x 528 judge input."""
    if len(c.rot6d) != FRAMES or not c.valid.all():
        raise ValueError(f"a judge clip needs {FRAMES} valid frames at {FPS:g} fps, got {len(c.rot6d)}")
    x = norm(with_velocity(c))
    if not np.isfinite(x).all():
        raise ValueError("non-finite features")
    return x


def center(x: np.ndarray, mu_source: np.ndarray, mu_reference: np.ndarray) -> np.ndarray:
    """Shift a generator's mean pose onto the human references' mean pose (rotation channels only).

    Generators and human recordings use different rest-pose conventions (for example flat versus relaxed hands).
    This removes that constant offset without changing the motion; velocities are untouched."""
    y = np.array(x, copy=True)
    y[..., :ROT_DIM] = x[..., :ROT_DIM] - mu_source[:ROT_DIM] + mu_reference[:ROT_DIM]
    return y


def mean_pose(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, np.float64).reshape(-1, x.shape[-1]).mean(0)
