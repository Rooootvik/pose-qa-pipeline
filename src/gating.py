"""Two-tier confidence gating. A keypoint must clear both tiers to skip review.

Tier 1 looks at one detection: is the detector confident in both views?
Tier 2 looks at consistency: do the views agree (reprojection), and is the
motion smooth (jitter)?
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Thresholds:
    min_confidence: float = 0.6
    max_reprojection_px: float = 6.0
    max_jitter: float = 0.15  # torso lengths


def jitter(frames: list[np.ndarray | None]) -> np.ndarray:
    """Distance of each joint from the midpoint of its neighbouring frames.

    Constant-velocity motion scores zero. The first and last frame, and frames
    next to an unusable one, score zero.
    """
    joints = next((len(f) for f in frames if f is not None), 0)
    scores = np.zeros((len(frames), joints))
    for t in range(1, len(frames) - 1):
        before, now, after = frames[t - 1:t + 2]
        if before is None or now is None or after is None:
            continue
        scores[t] = np.linalg.norm(now - (before + after) / 2, axis=1)
    return scores


def reasons(confidence: float, reprojection_px: float, jitter_score: float,
            limits: Thresholds) -> list[str]:
    found = []
    if confidence < limits.min_confidence:
        found.append("low_confidence")  # typical of occlusion
    if reprojection_px > limits.max_reprojection_px:
        found.append("view_disagreement")
    if jitter_score > limits.max_jitter:
        found.append("jitter")
    return found
