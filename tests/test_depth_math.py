# ruff: noqa: E402
import numpy as np
import pytest

pytest.importorskip("gymnasium")

from uav_slam.sim.mj_humanoid_env import HumanoidDepthEnv


class _FixedMatcher:
    def __init__(self, disparity_fixed16: np.ndarray):
        self._disp = disparity_fixed16

    def compute(self, _left: np.ndarray, _right: np.ndarray) -> np.ndarray:
        return self._disp


def test_stereo_depth_formula_applies_expected_baseline_fx():
    env = HumanoidDepthEnv.__new__(HumanoidDepthEnv)
    env._fx = 100.0
    env._baseline = 0.2
    disp_values = np.array([[5.0, 0.0], [-1.5, 10.0]], dtype=np.float32)
    # StereoSGBM returns disparities scaled by 16
    disp_fixed16 = (disp_values * 16).astype(np.int16)
    env._matcher = _FixedMatcher(disp_fixed16)

    left = np.zeros((2, 2, 3), dtype=np.uint8)
    depth = env._stereo_depth(left, left)

    expected = (env._fx * env._baseline) / (disp_values + 1e-6)
    expected[disp_values <= 0.0] = 0.0

    assert depth.shape == expected.shape
    assert np.allclose(depth[0, 0], expected[0, 0], atol=1e-4)
    assert depth[1, 1] == pytest.approx(expected[1, 1], rel=1e-4)
    assert np.all(depth[disp_values <= 0.0] == 0.0)
