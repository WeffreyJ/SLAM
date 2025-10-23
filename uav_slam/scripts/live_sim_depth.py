"""Live MuJoCo stereo depth visualization loop.

Swap in Flightmare by importing `FlightmareAdapter` instead of `MuJoCoAdapter`
and adjusting the spawn/reset call—the remainder of this loop consumes the same
`FramePacket` interface, so the visualization and depth projection stay intact.
"""

from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np

try:
    from uav_slam.sim.rig import load_rig, CameraRig
except ImportError:  # `load_rig` helper not yet available upstream.
    from uav_slam.sim import rig as _rig_module

    CameraRig = _rig_module.CameraRig  # type: ignore[attr-defined]

    def load_rig(path: str) -> CameraRig:
        return _rig_module.CameraRig.from_yaml(path)


from uav_slam.common.types import FramePacket
from uav_slam.sim.mujoco_adapter import MuJoCoAdapter


def _build_matcher() -> cv2.StereoSGBM:
    window_size = 5
    num_disparities = 128  # must be divisible by 16
    block_size = 5
    return cv2.StereoSGBM_create(
        minDisparity=0,
        numDisparities=num_disparities,
        blockSize=block_size,
        P1=8 * 3 * window_size**2,
        P2=32 * 3 * window_size**2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )


def _baseline_meters(rig: CameraRig) -> float:
    baseline = getattr(rig, "baseline_m", None)
    if baseline is None:
        baseline = getattr(rig, "baseline", None)
    if baseline is None:
        raise AttributeError("CameraRig is missing a baseline value.")
    return float(baseline)


def _normalize_depth(depth: np.ndarray) -> np.ndarray:
    finite_depth = depth[np.isfinite(depth) & (depth > 0.0)]
    if finite_depth.size == 0:
        return np.zeros_like(depth, dtype=np.uint8)
    depth_cap = float(np.percentile(finite_depth, 95))
    clipped = np.clip(depth, 0.0, depth_cap)
    norm = cv2.normalize(clipped, None, 0, 255, cv2.NORM_MINMAX)
    return norm.astype(np.uint8)


def main() -> None:
    cfg_path = "configs/rig_city.yaml"
    rig = load_rig(cfg_path)
    width = int(rig.left.width)
    height = int(rig.left.height)

    sim = MuJoCoAdapter(fps=10, width=width, height=height, seconds=3600.0)
    sim.spawn(rig_cfg_path=cfg_path, seconds=3600.0)

    matcher = _build_matcher()
    fx = float(rig.left.fx)
    baseline = _baseline_meters(rig)

    window_name = "Left | Disparity | Depth"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    target_dt = 1.0 / sim.fps if hasattr(sim, "fps") else 0.1
    next_frame_time = time.perf_counter()

    while True:
        pkt: Optional[FramePacket] = sim.step()
        if pkt is None:
            sim.spawn(rig_cfg_path=cfg_path, seconds=3600.0)
            continue

        left = pkt.img_left
        right = pkt.img_right

        left_gray = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        right_gray = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)

        disparity = matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
        depth = (fx * baseline) / (disparity + 1e-6)
        depth[disparity <= 0.0] = 0.0

        disp_vis = cv2.normalize(disparity, None, 0, 255, cv2.NORM_MINMAX)
        disp_vis = disp_vis.astype(np.uint8)
        depth_vis = _normalize_depth(depth)

        disp_bgr = cv2.cvtColor(disp_vis, cv2.COLOR_GRAY2BGR)
        depth_bgr = cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2BGR)

        stacked = np.hstack((left, disp_bgr, depth_bgr))
        cv2.imshow(window_name, stacked)

        # Robot integration hook: consume `left` and `depth` here for control.

        if cv2.waitKey(1) & 0xFF == 27:
            break

        next_frame_time += target_dt
        sleep_dur = next_frame_time - time.perf_counter()
        if sleep_dur > 0:
            time.sleep(sleep_dur)
        else:
            next_frame_time = time.perf_counter()

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
