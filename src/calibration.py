"""Stereo calibration from 3D-2D correspondences, plus triangulation.

Each camera's 3x4 projection matrix is estimated with the normalized Direct
Linear Transform. Lens distortion is not modeled: inputs must be undistorted.
"""

from __future__ import annotations

import numpy as np


def _homogeneous(points: np.ndarray) -> np.ndarray:
    return np.hstack([points, np.ones((len(points), 1))])


def _normalizer(points: np.ndarray) -> np.ndarray:
    """Similarity transform: zero mean, mean distance sqrt(dim)."""
    dim = points.shape[1]
    mean = points.mean(axis=0)
    scale = np.sqrt(dim) / np.linalg.norm(points - mean, axis=1).mean()
    transform = np.eye(dim + 1) * scale
    transform[:dim, dim] = -scale * mean
    transform[dim, dim] = 1.0
    return transform


def calibrate_camera(points_3d: np.ndarray, points_2d: np.ndarray) -> np.ndarray:
    """Estimate a projection matrix from at least 6 non-coplanar points."""
    if len(points_3d) < 6 or len(points_3d) != len(points_2d):
        raise ValueError("need at least 6 matching 3D and 2D points")
    t3, t2 = _normalizer(points_3d), _normalizer(points_2d)
    world = _homogeneous(points_3d) @ t3.T
    image = _homogeneous(points_2d) @ t2.T
    rows = []
    for x, (u, v, _) in zip(world, image):
        rows.append(np.concatenate([x, np.zeros(4), -u * x]))
        rows.append(np.concatenate([np.zeros(4), x, -v * x]))
    _, singular, vt = np.linalg.svd(np.array(rows))
    if singular[-2] < 1e-8 * singular[0]:
        raise ValueError("degenerate calibration points (are they coplanar?)")
    return np.linalg.inv(t2) @ vt[-1].reshape(3, 4) @ t3


def project(matrix: np.ndarray, points_3d: np.ndarray) -> np.ndarray:
    image = _homogeneous(points_3d) @ matrix.T
    return image[:, :2] / image[:, 2:3]


def triangulate(left: np.ndarray, right: np.ndarray,
                uv_left: np.ndarray, uv_right: np.ndarray) -> np.ndarray:
    """Linear triangulation of matching pixel points, shape (N, 2) -> (N, 3)."""
    result = []
    for (ul, vl), (ur, vr) in zip(uv_left, uv_right):
        a = np.array([ul * left[2] - left[0], vl * left[2] - left[1],
                      ur * right[2] - right[0], vr * right[2] - right[1]])
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        x = np.linalg.svd(a)[2][-1]
        result.append(x[:3] / x[3])
    return np.array(result)


def reprojection_error(left: np.ndarray, right: np.ndarray,
                       uv_left: np.ndarray, uv_right: np.ndarray,
                       points_3d: np.ndarray) -> np.ndarray:
    """Worst of the two per-point pixel errors."""
    return np.maximum(
        np.linalg.norm(project(left, points_3d) - uv_left, axis=1),
        np.linalg.norm(project(right, points_3d) - uv_right, axis=1),
    )
