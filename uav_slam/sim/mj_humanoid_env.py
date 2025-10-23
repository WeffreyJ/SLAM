from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Tuple, TYPE_CHECKING

import cv2
import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as exc:  # pragma: no cover - surfaced during import
    raise ImportError(
        "gymnasium is required for HumanoidDepthEnv. Install with `pip install gymnasium`."
    ) from exc

from .rig import load_rig
from ..common.types import FramePacket
from .utils_assets import resolve_humanoid_asset

if TYPE_CHECKING:  # pragma: no cover
    pass


def _build_matcher() -> cv2.StereoSGBM:
    window_size = 5
    num_disparities = 128
    block_size = 5
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * window_size**2,
        P2=32 * 3 * window_size**2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def _safe_baseline(rig) -> float:
    baseline = getattr(rig, "baseline_m", None)
    if baseline is None:
        baseline = getattr(rig, "baseline", None)
    if baseline is None:
        raise AttributeError("Camera rig is missing a baseline entry.")
    return float(baseline)


class HumanoidDepthEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(
        self,
        width: int = 128,
        height: int = 96,
        fps: int = 20,
        model_path: Optional[str] = None,
        use_true_depth: bool = False,
        adapter_factory: Optional[Callable[..., Any]] = None,
    ):
        super().__init__()
        self._width = width
        self._height = height
        self._fps = fps
        self._dt = 1.0 / max(fps, 1)
        self._use_true_depth = use_true_depth
        self._rig_path = "configs/rig_city.yaml"
        self._rig = load_rig(self._rig_path)
        self._fx = float(self._rig.left.fx)
        self._baseline = _safe_baseline(self._rig)

        self._matcher: cv2.StereoSGBM = _build_matcher()
        self._last_time = 0.0

        if adapter_factory is None:
            from .mujoco_adapter import MuJoCoAdapter

            adapter_factory = MuJoCoAdapter

        resolved_model = model_path
        if resolved_model is None:
            resolved = resolve_humanoid_asset()
            if resolved is not None:
                resolved_model = str(resolved)

        self._adapter = adapter_factory(
            fps=fps,
            width=width,
            height=height,
            seconds=None,
            model_path=resolved_model,
            cam_left="cam_left",
            cam_right="cam_right",
            render_depth=use_true_depth,
        )

        self._spawn_adapter()

        depth_box_high = np.finfo(np.float32).max
        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(
                    low=0, high=255, shape=(height, width, 3), dtype=np.uint8
                ),
                "depth": spaces.Box(
                    low=0.0,
                    high=depth_box_high,
                    shape=(height, width),
                    dtype=np.float32,
                ),
            }
        )

        action_dim = int(getattr(self._adapter, "action_dim", 0)) or 10
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(action_dim,), dtype=np.float32
        )

    def _spawn_adapter(self) -> None:
        if hasattr(self._adapter, "reset"):
            self._adapter.reset(rig_cfg_path=self._rig_path, seconds=None)
        else:
            self._adapter.spawn(rig_cfg_path=self._rig_path, seconds=None)  # type: ignore[attr-defined]

    def _stereo_depth(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        disparity = (
            self._matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        )
        depth = (self._fx * self._baseline) / (disparity + 1e-6)
        depth[disparity <= 0.0] = 0.0
        return depth.astype(np.float32)

    def _packet_to_observation(self, pkt: FramePacket) -> Dict[str, np.ndarray]:
        rgb = pkt.img_left
        depth = getattr(pkt, "depth_left_m", None)
        if depth is None or not self._use_true_depth:
            depth = self._stereo_depth(pkt.img_left, pkt.img_right)
        depth = depth.astype(np.float32)
        return {"rgb": rgb, "depth": depth}

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        super().reset(seed=seed)
        if hasattr(self._adapter, "reset"):
            self._adapter.reset(rig_cfg_path=self._rig_path, seconds=None)
        else:
            self._adapter.spawn(rig_cfg_path=self._rig_path, seconds=None)  # type: ignore[attr-defined]
        pkt = self._require_packet()
        self._last_time = pkt.t
        return self._packet_to_observation(pkt), {}

    def _require_packet(self) -> FramePacket:
        pkt = self._adapter.step()
        if pkt is None:
            self._spawn_adapter()
            pkt = self._adapter.step()
            if pkt is None:
                raise RuntimeError("Adapter failed to produce a frame.")
        return pkt

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        if hasattr(self._adapter, "apply_action"):
            self._adapter.apply_action(action)
        pkt = self._require_packet()
        obs = self._packet_to_observation(pkt)

        forward_vx = float(getattr(self._adapter, "torso_vx", 0.0))
        reward = 1.0 * forward_vx - 0.001 * float(np.sum(np.square(action)))
        terminated = not bool(getattr(self._adapter, "is_upright", True))
        truncated = False

        self._last_time = pkt.t

        info = {"v_forward": forward_vx}
        return obs, reward, terminated, truncated, info

    def render(self) -> Optional[np.ndarray]:
        # Rendering handled via reset/step outputs; return last RGB frame if needed.
        return None

    def close(self) -> None:
        if hasattr(self._adapter, "close"):
            self._adapter.close()
        super().close()


def pack_rgbd(
    rgb: np.ndarray, depth_m: np.ndarray, zmax: Optional[float] = None
) -> np.ndarray:
    """Return (H,W,4) float32 in [0,1], depth normalized by zmax or 99th percentile."""
    rgb_norm = rgb.astype(np.float32) / 255.0
    finite = depth_m[np.isfinite(depth_m) & (depth_m > 0.0)]
    if zmax is None:
        zmax = float(np.percentile(finite, 99)) if finite.size > 0 else 1.0
    zmax = max(zmax, 1e-6)
    depth_clipped = np.clip(depth_m, 0.0, zmax) / zmax
    depth_channel = depth_clipped.astype(np.float32)[..., None]
    return np.concatenate([rgb_norm, depth_channel], axis=-1)


def _demo_rollout(steps: int = 200) -> None:
    env = HumanoidDepthEnv()
    obs, _ = env.reset()
    window = "Humanoid RGB | Depth"
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    except cv2.error:
        window = None

    total_reward = 0.0
    for idx in range(steps):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward

        if window:
            depth = obs["depth"]
            finite = depth[np.isfinite(depth) & (depth > 0.0)]
            cap = float(np.percentile(finite, 95)) if finite.size else 1.0
            depth_norm = np.clip(depth, 0.0, cap)
            depth_vis = cv2.normalize(depth_norm, None, 0, 255, cv2.NORM_MINMAX).astype(
                np.uint8
            )
            depth_bgr = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)
            stacked = np.hstack((obs["rgb"], depth_bgr))
            cv2.imshow(window, stacked)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        if terminated or truncated:
            obs, _ = env.reset()

    print(f"Demo finished. Total reward: {total_reward:.3f}")
    if window:
        cv2.destroyWindow(window)
    env.close()


if __name__ == "__main__":  # pragma: no cover - manual demo only
    _demo_rollout()
