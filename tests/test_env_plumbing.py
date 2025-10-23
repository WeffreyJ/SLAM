# ruff: noqa: E402
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from uav_slam.common.types import FramePacket, Pose
from uav_slam.sim.mj_humanoid_env import HumanoidDepthEnv


class FakeAdapter:
    fps = 10

    def __init__(self, include_depth: bool = True):
        self.action_dim = 6
        self.torso_vx = 0.5
        self.is_upright = True
        self._include_depth = include_depth
        self._step_count = 0

    def reset(self, rig_cfg_path: str, seconds=None):
        self._step_count = 0

    def apply_action(self, action: np.ndarray) -> None:
        self._last_action = action

    def step(self) -> FramePacket:
        self._step_count += 1
        left = np.tile(np.linspace(0, 255, 32, dtype=np.uint8), (32, 1))
        left_rgb = np.stack((left, left, left), axis=-1)
        right_rgb = left_rgb.copy()
        pose = Pose(R=np.eye(3), t=np.zeros(3))
        depth = np.ones((32, 32), dtype=np.float32) if self._include_depth else None
        return FramePacket(
            t=float(self._step_count) * 0.1,
            img_left=left_rgb,
            img_right=right_rgb,
            pose_gt=pose,
            depth_left_m=depth,
        )


class NoDepthAdapter(FakeAdapter):
    def __init__(self):
        super().__init__(include_depth=False)


def test_env_reset_and_step_with_true_depth():
    env = HumanoidDepthEnv(
        width=32,
        height=32,
        fps=10,
        use_true_depth=True,  # ensure adapter-provided depth is used
        adapter_factory=lambda **_: FakeAdapter(include_depth=True),
    )
    obs, info = env.reset()
    assert set(obs.keys()) == {"rgb", "depth"}
    assert obs["rgb"].dtype == np.uint8
    assert obs["depth"].dtype == np.float32
    assert obs["depth"].shape == (32, 32)

    action = np.zeros(env.action_space.shape, dtype=np.float32)
    obs, reward, terminated, truncated, info = env.step(action)
    assert obs["depth"].shape == (32, 32)
    assert reward > 0.0
    assert terminated is False
    assert truncated is False

    env._adapter.is_upright = False
    obs, reward, terminated, truncated, info = env.step(action)
    assert terminated is True
    env.close()


def test_env_uses_sgbm_when_depth_missing():
    env = HumanoidDepthEnv(
        width=32,
        height=32,
        fps=10,
        use_true_depth=True,
        adapter_factory=lambda **_: NoDepthAdapter(),
    )
    constant_disp = (np.full((32, 32), 8.0, dtype=np.float32) * 16).astype(np.int16)

    class _Matcher:
        def compute(self, left, right):
            return constant_disp

    env._matcher = _Matcher()
    env._fx = 100.0
    env._baseline = 0.2

    obs, _ = env.reset()
    depth = obs["depth"]
    assert depth.dtype == np.float32
    expected = (env._fx * env._baseline) / (8.0 + 1e-6)
    assert np.allclose(depth, expected, atol=1e-3)
    env.close()
