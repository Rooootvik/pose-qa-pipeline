import unittest

import numpy as np

from src.calibration import calibrate_camera, project, triangulate
from src.normalize_pov import normalize_pov
from src.pipeline import GLITCH_FRAME, OCCLUDED, STANDING, camera, run


class PipelineTests(unittest.TestCase):
    def test_calibrate_and_triangulate_round_trip(self):
        rng = np.random.default_rng(1)
        board = rng.uniform(-1, 1, (20, 3))
        left, right = (calibrate_camera(board, project(camera(a), board)) for a in (-25, 25))
        found = triangulate(left, right, project(camera(-25), STANDING),
                            project(camera(25), STANDING))
        np.testing.assert_allclose(found, STANDING, atol=1e-6)

    def test_coplanar_calibration_rejected(self):
        flat = np.random.default_rng(1).uniform(-1, 1, (20, 3))
        flat[:, 2] = 0
        with self.assertRaises(ValueError):
            calibrate_camera(flat, project(camera(0), flat))

    def test_pov_invariant_to_rotation_scale_translation(self):
        a = np.radians(70)
        rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        moved = STANDING @ rot.T * 2.5 + [3, -1, 7]
        np.testing.assert_allclose(normalize_pov(moved), normalize_pov(STANDING), atol=1e-9)

    def test_injected_faults_are_escalated(self):
        tasks = run()["tasks"]
        for t in OCCLUDED:
            self.assertIn("low_confidence", tasks[t]["data"]["review_reasons"]["right_wrist"])
        self.assertIn("jitter", tasks[GLITCH_FRAME]["data"]["review_reasons"]["left_ankle"])
        self.assertFalse(tasks[0]["data"]["needs_review"])


if __name__ == "__main__":
    unittest.main()
