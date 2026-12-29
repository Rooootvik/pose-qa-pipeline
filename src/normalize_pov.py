"""Express 3D keypoints in a body-centred frame, independent of camera view.

Origin: hip midpoint. Unit length: torso. Axes: x from right hip to left hip,
y up the body, z = x cross y.
"""

from __future__ import annotations

import numpy as np

JOINTS = (
    "nose", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee",
    "right_knee", "left_ankle", "right_ankle",
)
INDEX = {name: i for i, name in enumerate(JOINTS)}


def normalize_pov(points: np.ndarray) -> np.ndarray | None:
    """Return (13, 3) body-frame points, or None if the torso is degenerate."""
    left_hip, right_hip = points[INDEX["left_hip"]], points[INDEX["right_hip"]]
    origin = (left_hip + right_hip) / 2
    neck = (points[INDEX["left_shoulder"]] + points[INDEX["right_shoulder"]]) / 2
    torso = np.linalg.norm(neck - origin)
    x = left_hip - right_hip
    if torso < 1e-6 or np.linalg.norm(x) < 1e-6:
        return None
    x = x / np.linalg.norm(x)
    y = neck - origin
    y = y - x * np.dot(x, y)
    if np.linalg.norm(y) < 1e-6:
        return None
    y = y / np.linalg.norm(y)
    basis = np.stack([x, y, np.cross(x, y)])
    return (points - origin) @ basis.T / torso
