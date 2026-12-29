"""Run the whole pipeline on a synthetic two-camera sequence.

    uv run python -m src.pipeline
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.calibration import (calibrate_camera, project, reprojection_error,
                             triangulate)
from src.export_label_studio import to_task
from src.gating import Thresholds, jitter, reasons
from src.normalize_pov import INDEX, JOINTS, normalize_pov

SIZE = (1280, 720)
FRAMES = 30
STANDING = np.array([  # metres, y up, one row per joint
    [0.00, 1.65, 0.05], [0.20, 1.45, 0], [-0.20, 1.45, 0], [0.30, 1.15, 0],
    [-0.30, 1.15, 0], [0.33, 0.88, 0.05], [-0.33, 0.88, 0.05], [0.12, 0.95, 0],
    [-0.12, 0.95, 0], [0.13, 0.52, 0.02], [-0.13, 0.52, 0.02], [0.14, 0.08, 0],
    [-0.14, 0.08, 0],
])
OCCLUDED = range(8, 12)   # right wrist hidden from the right camera
GLITCH_FRAME = 20         # left ankle jumps in both cameras


def camera(yaw_degrees: float) -> np.ndarray:
    """Ground-truth pinhole camera 4 m from the subject."""
    yaw = np.radians(yaw_degrees)
    rotation = np.array([[np.cos(yaw), 0, -np.sin(yaw)],
                         [0, -1, 0],
                         [-np.sin(yaw), 0, -np.cos(yaw)]])
    centre = np.array([4 * np.sin(yaw), 1.0, 4 * np.cos(yaw)])
    intrinsics = np.array([[900, 0, 640], [0, 900, 360], [0, 0, 1]])
    return intrinsics @ np.column_stack([rotation, -rotation @ centre])


def synthetic_sequence(seed: int):
    rng = np.random.default_rng(seed)
    truth = [camera(-25), camera(25)]

    # Calibration: surveyed points filling the capture volume, with pixel noise.
    board = rng.uniform([-1, 0, -0.6], [1, 2, 0.6], size=(40, 3))
    matrices = [
        calibrate_camera(board, project(m, board) + rng.normal(0, 0.5, (40, 2)))
        for m in truth
    ]

    views, confidence = [], []
    for t in range(FRAMES):
        pose = STANDING.copy()
        pose[:, 0] += 0.01 * t
        swing = 0.15 * np.sin(2 * np.pi * t / FRAMES)
        pose[[INDEX["left_wrist"], INDEX["right_wrist"]], 2] += [swing, -swing]
        uv = [project(m, pose) + rng.normal(0, 0.8, (len(JOINTS), 2)) for m in truth]
        conf = rng.uniform(0.8, 0.99, (2, len(JOINTS)))
        if t in OCCLUDED:
            wrist = INDEX["right_wrist"]
            uv[1][wrist] += [35, 20]
            conf[1, wrist] = 0.3
        if t == GLITCH_FRAME:
            # A confident, view-consistent jump: only the temporal check sees it.
            ankle = INDEX["left_ankle"]
            shifted = pose[[ankle]] + [0.25, 0.1, 0]
            for view, m in zip(uv, truth):
                view[ankle] = project(m, shifted)[0]
        views.append(uv)
        confidence.append(conf)
    return matrices, views, confidence


def run(seed: int = 0, limits: Thresholds = Thresholds()) -> dict:
    (left, right), views, confidence = synthetic_sequence(seed)
    points = [triangulate(left, right, *uv) for uv in views]
    errors = [reprojection_error(left, right, *uv, p) for uv, p in zip(views, points)]
    body = [normalize_pov(p) for p in points]
    shake = jitter(body)

    tasks = []
    for t in range(FRAMES):
        worst = confidence[t].min(axis=0)
        flags = [reasons(worst[j], errors[t][j], shake[t, j], limits)
                 for j in range(len(JOINTS))]
        if body[t] is None:
            flags = [why + ["degenerate_torso"] for why in flags]
        tasks.append(to_task(t, f"synthetic://left/{t:04d}.png", SIZE, JOINTS,
                             views[t][0], worst, flags))

    flagged_frames = [t["data"]["frame"] for t in tasks if t["data"]["needs_review"]]
    flagged_points = sum(len(t["data"]["review_reasons"]) for t in tasks)
    return {
        "summary": {
            "data": "synthetic",
            "seed": seed,
            "frames": FRAMES,
            "frames_needing_review": flagged_frames,
            "keypoints": FRAMES * len(JOINTS),
            "keypoints_needing_review": flagged_points,
        },
        "tasks": tasks,
    }


def main() -> None:
    result = run()
    examples = Path(__file__).resolve().parent.parent / "examples"
    # Keep the committed sample small: summary plus one clean and two flagged frames.
    sample = {"summary": result["summary"],
              "tasks": [result["tasks"][i] for i in (0, OCCLUDED[1], GLITCH_FRAME)]}
    (examples / "sample_output.json").write_text(
        json.dumps(sample, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
