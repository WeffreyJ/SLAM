from __future__ import annotations
import numpy as np
from typing import Optional
from .rig import CameraRig
from ..common.types import FramePacket

try:
    pass
except Exception:
    raise ImportError(
        "flightlib not found. After cloning the repo, run: "
        "cd vendor/flightmare/flightlib && pip install .  "
        "Also ensure FLIGHTMARE_PATH is set."
    )


class FlightmareAdapter:
    def __init__(self, fps: int = 20):
        self.dt = 1.0 / fps
        self._fps = fps
        self._rig: Optional[CameraRig] = None
        self._sim = None
        self._cam_left = None
        self._cam_right = None
        self._body_T_left = np.eye(4)
        self._k = 0
        self._N = None

    def spawn(
        self,
        scene: str,
        uav_pose0: np.ndarray,
        rig_cfg_path: str,
        seconds: float = None,
    ):
        # Load rig from YAML
        self._rig = CameraRig.from_yaml(rig_cfg_path)

        # TODO: Initialize Flightmare sim + scene
        # Example (pseudo):
        # import flightmare
        # self._sim = flightmare.Simulator(scene=scene, fps=self._fps)
        # self._sim.reset(world_T_body=uav_pose0)

        # Compute right camera pose in body frame given left reference
        T_right_left = np.eye(4)
        T_right_left[:3, :3] = np.array(self._rig.T_right_left_R).reshape(3, 3)
        T_right_left[:3, 3] = np.array(self._rig.T_right_left_t)
        body_T_left = np.eye(4)  # adjust if your camera is offset from body
        self._body_T_left = body_T_left

        # TODO: Create cameras attached to UAV body with above extrinsics
        # self._cam_left  = self._sim.create_camera(parent="uav", T_body_cam=body_T_left)
        # self._cam_right = self._sim.create_camera(parent="uav", T_body_cam=body_T_right)

        # TODO: Set intrinsics/resolution (use left intrinsics for both)
        # for cam in (self._cam_left, self._cam_right):
        #     cam.set_resolution(self._rig.left.width, self._rig.left.height)
        #     cam.set_intrinsics(fx=self._rig.left.fx, fy=self._rig.left.fy,
        #                        cx=self._rig.left.cx, cy=self._rig.left.cy)

        self._k = 0
        self._N = int(seconds * self._fps) if seconds is not None else None

    def step(self) -> Optional[FramePacket]:
        if self._N is not None and self._k >= self._N:
            return None

        # TODO: Advance sim dt
        # self._sim.step(self.dt)

        # TODO: Render left/right frames to numpy uint8 HxWx3
        # imgL = self._cam_left.render_rgb()
        # imgR = self._cam_right.render_rgb()

        # TODO: Get GT pose. If only world_T_body is available, compose:
        # world_T_body = self._sim.get_body_pose()
        # world_T_left = world_T_body @ self._body_T_left

        # Placeholder to avoid NameError before wiring:
        return None

        # tsec = self._k * self.dt
        # self._k += 1
        # return FramePacket(
        #     t=tsec,
        #     img_left=imgL,
        #     img_right=imgR,
        #     pose_gt=Pose(R=world_T_left[:3,:3], t=world_T_left[:3,3])
        # )
