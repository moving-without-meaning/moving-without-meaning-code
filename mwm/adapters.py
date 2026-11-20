"""Reading generator outputs.

A generator is given 8 s of audio for each benchmark window, starting 0.975 s before the human clip. The judge scores
the 4 s from 0.975 s to 4.975 s of the generated motion, the same 4 s as the human clip. Supported files:

* SMPL-X, ``.npz`` with ``poses`` (T x 165 axis-angle, 55 joints) and ``mocap_frame_rate`` (the BEAT2 / EMAGE format);
* SMPL-H, ``.npz`` with ``global_orient``, ``body_pose``, ``left_hand_pose``, ``right_hand_pose`` and a frame rate in
  ``mocap_frame_rate``, ``fps`` or ``frame_rate``.

Only joint rotations are used (no translation, no shape, no face).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .features import Normalizer, clip_features, from_smplh, from_smplx

SCORED = (0.975, 4.975)


def _bounds(start: float, end: float, fps: float, frames: int) -> tuple[int, int]:
    if not (np.isfinite(fps) and fps > 0):
        raise ValueError("frame rate must be positive")
    a, b = int(round(start * fps)), int(round(end * fps))
    if b - a != int(round((end - start) * fps)) or a < 0 or b > frames:
        raise ValueError(f"motion has {frames} frames at {fps:g} fps; cannot cut {start}-{end} s")
    return a, b


def load_generated(path: str | Path, norm: Normalizer, start: float = SCORED[0], end: float = SCORED[1]) -> np.ndarray:
    """One generator output -> 60 x 528 normalised judge input."""
    with np.load(path, allow_pickle=False) as z:
        keys = set(z.files)
        if "poses" in keys:
            pose = np.asarray(z["poses"], np.float32)
            fps = float(np.asarray(z["mocap_frame_rate"]).reshape(-1)[0])
            if pose.ndim != 2 or pose.shape[1] != 165:
                raise ValueError(f"{path}: poses must be T x 165 SMPL-X axis-angle, got {pose.shape}")
            a, b = _bounds(start, end, fps, len(pose))
            c = from_smplx(pose[a:b], np.ones(b - a, bool), fps=fps, reject_invalid=True)
        elif {"global_orient", "body_pose", "left_hand_pose", "right_hand_pose"} <= keys:
            fps = next((float(np.asarray(z[k]).reshape(-1)[0]) for k in ("mocap_frame_rate", "fps", "frame_rate")
                        if k in keys), None)
            if fps is None:
                raise ValueError(f"{path}: no frame rate")
            arr = {k: np.asarray(z[k]) for k in ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose")}
            a, b = _bounds(start, end, fps, len(arr["global_orient"]))
            valid = np.asarray(z["is_valid"])[a:b] if "is_valid" in keys else None
            c = from_smplh(*(arr[k][a:b] for k in ("global_orient", "body_pose", "left_hand_pose", "right_hand_pose")),
                           valid, fps=fps, reject_invalid=True)
        else:
            raise ValueError(f"{path}: expected SMPL-X 'poses' or SMPL-H arrays, found {sorted(keys)}")
    return clip_features(c, norm)
