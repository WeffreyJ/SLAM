"""Interactive RGB(+Depth) viewer for HumanoidDepthEnv.

By default the depth channel comes from stereo SGBM so the tool runs
everywhere. Pass --true-depth to request MuJoCo's native depth buffer
when supported by your installation.
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Optional

import cv2
import numpy as np

from uav_slam.sim.mj_humanoid_env import HumanoidDepthEnv
from uav_slam.sim.utils_assets import resolve_humanoid_asset


def _depth_vis(depth: np.ndarray) -> np.ndarray:
    """Convert a metric depth map to a displayable BGR image."""
    finite = depth[np.isfinite(depth) & (depth > 0.0)]
    if finite.size == 0:
        return np.zeros((*depth.shape, 3), dtype=np.uint8)
    cap = float(np.percentile(finite, 95))
    depth_norm = np.clip(depth, 0.0, cap)
    depth_u8 = cv2.normalize(depth_norm, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(depth_u8, cv2.COLOR_GRAY2BGR)


def run_viewer(
    *,
    width: int,
    height: int,
    fps: int,
    model_path: Optional[str],
    use_true_depth: bool,
    rollout_secs: float,
) -> None:
    resolved_model = model_path
    if resolved_model is None:
        resolved = resolve_humanoid_asset()
        if resolved is not None:
            resolved_model = str(resolved)

    env = HumanoidDepthEnv(
        width=width,
        height=height,
        fps=fps,
        model_path=resolved_model,
        use_true_depth=use_true_depth,
    )
    try:
        obs, _ = env.reset()

        win = "Robot Vision | RGB (left) | Depth"
        try:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        except cv2.error:
            # Headless — silently skip window creation
            print(
                "[viewer] OpenCV window unavailable (headless). Saving a few frames to ./data/vision_debug/"
            )
            os.makedirs("data/vision_debug", exist_ok=True)

        t0 = time.perf_counter()
        dt = 1.0 / max(fps, 1)
        steps = int(rollout_secs * fps)

        for k in range(steps):
            # Random actions just to keep things moving (replace with your policy later)
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)
            rgb = obs["rgb"]  # HxWx3 uint8
            depth = obs["depth"]  # HxW float32 (meters)
            depth_bgr = _depth_vis(depth)

            stacked = np.hstack([rgb, depth_bgr])

            # Show if a window is available; otherwise drop a few debug frames to disk
            try:
                cv2.imshow(win, stacked)
                if cv2.waitKey(1) & 0xFF == 27:  # ESC
                    break
            except cv2.error:
                if k < 10:  # save the first few frames for sanity
                    cv2.imwrite(f"data/vision_debug/rgb_{k:03d}.png", rgb)
                    cv2.imwrite(f"data/vision_debug/depth_{k:03d}.png", depth_bgr)

            if terminated or truncated:
                obs, _ = env.reset()

            # Simple fixed-rate loop
            t0 += dt
            sleep = t0 - time.perf_counter()
            if sleep > 0:
                time.sleep(sleep)
            else:
                t0 = time.perf_counter()

        try:
            cv2.destroyWindow(win)
        except cv2.error:
            pass
    finally:
        env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--width", type=int, default=256, help="Camera width in pixels."
    )
    parser.add_argument(
        "--height", type=int, default=192, help="Camera height in pixels."
    )
    parser.add_argument(
        "--fps", type=int, default=20, help="Simulation frames per second."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Optional MuJoCo humanoid XML. Defaults to bundled Gymnasium asset if available.",
    )
    parser.add_argument(
        "--true-depth",
        action="store_true",
        help="Use MuJoCo depth buffer (requires compatible renderer).",
    )
    parser.add_argument(
        "--rollout-secs",
        type=float,
        default=30.0,
        help="Viewer duration in seconds (Ctrl+C or ESC to stop sooner).",
    )
    args = parser.parse_args()

    run_viewer(
        width=args.width,
        height=args.height,
        fps=args.fps,
        model_path=args.model_path,
        use_true_depth=args.true_depth,
        rollout_secs=args.rollout_secs,
    )


if __name__ == "__main__":
    main()
