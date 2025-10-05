from __future__ import annotations
import numpy as np
import mujoco
from typing import Optional
from ..common.types import FramePacket, Pose
from .rig import CameraRig


class MuJoCoAdapter:
    def __init__(
        self, fps: int = 20, width: int = 1280, height: int = 720, seconds: float = 10.0
    ):
        self.dt = 1.0 / fps
        self.fps = fps
        self.width = width
        self.height = height
        self.N = int(seconds * fps)
        self.k = 0

        self.model = None
        self.data = None
        self.renderer = None

        self.cam_left = "cam_left"
        self.cam_right = "cam_right"
        self.rig: Optional[CameraRig] = None

    def _xml(self, baseline: float) -> str:
        # NOTE: offwidth/offheight must be >= requested render size (width/height)
        return f"""
<mujoco model="uav_stereo">
  <visual>
    <global offwidth="{self.width}" offheight="{self.height}"/>
  </visual>
  <option timestep="{self.dt}"/>
  <worldbody>
    <geom name="floor" type="plane" size="50 50 1" rgba="0.7 0.7 0.7 1"/>
    <body name="uav" pos="0 0 5">
      <joint name="uav_free" type="free"/>
      <geom type="box" size="0.2 0.2 0.05" rgba="0.2 0.2 0.8 1"/>
      <camera name="{self.cam_left}"  pos="0 0 0" euler="0 0 0"/>
      <camera name="{self.cam_right}" pos="{baseline} 0 0" euler="0 0 0"/>
    </body>
  </worldbody>
</mujoco>
"""

    def spawn(self, rig_cfg_path: str, seconds: float = None):
        self.rig = CameraRig.from_yaml(rig_cfg_path)
        if seconds is not None:
            self.N = int(seconds * self.fps)
        xml = self._xml(self.rig.baseline_m)
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        # Renderer expects (height, width)
        self.renderer = mujoco.Renderer(self.model, self.height, self.width)
        # init free joint qpos: xyz + quat(w,x,y,z)
        self.data.qpos[:3] = np.array([0.0, 0.0, 5.0])
        self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])
        mujoco.mj_forward(self.model, self.data)

    def _scripted_pose(self, k: int):
        # Analytical pose used only for GT (we're not actually moving the body in MuJoCo)
        ang = 2 * np.pi * (k / max(1, self.N))
        x = 10 * np.cos(ang)
        y = 10 * np.sin(ang)
        z = 5.0
        return np.array([x, y, z])

    def step(self) -> Optional[FramePacket]:
        if self.k >= self.N:
            return None

        # Move body using free joint (xyz in qpos[0:3])
        p = self._scripted_pose(self.k)
        self.data.qpos[:3] = p
        mujoco.mj_forward(self.model, self.data)

        # Render left
        self.renderer.update_scene(self.data, camera=self.cam_left)
        imgL = (self.renderer.render() * 255).astype(np.uint8)

        # Render right
        self.renderer.update_scene(self.data, camera=self.cam_right)
        imgR = (self.renderer.render() * 255).astype(np.uint8)

        # GT pose matches the commanded free-joint position; identity rotation
        R = np.eye(3)

        tsec = self.k * (1.0 / self.fps)
        self.k += 1
        return FramePacket(
            t=tsec, img_left=imgL, img_right=imgR, pose_gt=Pose(R=R, t=p)
        )
