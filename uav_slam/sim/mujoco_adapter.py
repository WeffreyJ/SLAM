from __future__ import annotations

from typing import Iterable, Optional, Tuple

import mujoco
import numpy as np

from ..common.types import FramePacket, Pose
from .rig import CameraRig

_DEFAULT_ACTION_DIM = 10


class MuJoCoAdapter:
    def __init__(
        self,
        fps: int = 20,
        width: int = 1280,
        height: int = 720,
        seconds: Optional[float] = 10.0,
        model_path: Optional[str] = None,
        cam_left: str = "cam_left",
        cam_right: str = "cam_right",
        render_depth: bool = False,
    ):
        self.dt = 1.0 / fps
        self.fps = fps
        self.width = width
        self.height = height
        self.max_steps = int(seconds * fps) if seconds is not None else None
        self.k = 0

        self.model_path = model_path
        self.cam_left = cam_left
        self.cam_right = cam_right
        self._render_depth = render_depth

        self.model: Optional[mujoco.MjModel] = None
        self.data: Optional[mujoco.MjData] = None
        self.renderer: Optional[mujoco.Renderer] = None
        self.rig: Optional[CameraRig] = None

        self._steps_per_frame: int = 1
        self._using_custom_model = model_path is not None
        self._action_dim: int = _DEFAULT_ACTION_DIM
        self._torso_body_id: Optional[int] = None
        self._cached_torso_vx: float = 0.0
        self._cached_is_upright: bool = True
        self._depth_mode: str = "disabled"
        self._ctx: Optional[mujoco.MjrContext] = None
        self._scene: Optional[mujoco.MjvScene] = None
        self._opt: Optional[mujoco.MjvOption] = None
        self._vcam: Optional[mujoco.MjvCamera] = None
        try:
            from mujoco.glfw import glfw as _mj_glfw  # type: ignore

            self._glfw = _mj_glfw
        except Exception:
            try:
                import glfw as _pypi_glfw  # type: ignore

                self._glfw = _pypi_glfw
            except Exception:
                self._glfw = None
        self._glfw_initialized = False
        self._glfw_window: Optional[object] = None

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

    def reset(self, rig_cfg_path: str, seconds: Optional[float] = None) -> None:
        self.spawn(rig_cfg_path=rig_cfg_path, seconds=seconds)

    def spawn(self, rig_cfg_path: str, seconds: Optional[float] = None) -> None:
        if self._depth_mode == "lowlevel":
            self._destroy_lowlevel()
        self.rig = CameraRig.from_yaml(rig_cfg_path)
        if seconds is not None:
            self.max_steps = int(seconds * self.fps)

        if self.model_path:
            self.model = mujoco.MjModel.from_xml_path(self.model_path)
        else:
            xml = self._xml(self.rig.baseline_m)
            self.model = mujoco.MjModel.from_xml_string(xml)

        self.data = mujoco.MjData(self.model)
        mujoco.mj_resetData(self.model, self.data)

        # Renderer expects (height, width)
        self.renderer = mujoco.Renderer(self.model, self.height, self.width)

        if not self._using_custom_model:
            # init free joint qpos: xyz + quat(w,x,y,z)
            self.data.qpos[:3] = np.array([0.0, 0.0, 5.0])
            self.data.qpos[3:7] = np.array([1.0, 0.0, 0.0, 0.0])

        mujoco.mj_forward(self.model, self.data)

        opt_timestep = float(self.model.opt.timestep)
        self._steps_per_frame = (
            max(1, int(round(self.dt / opt_timestep))) if opt_timestep > 0 else 1
        )

        nu = int(getattr(self.model, "nu", 0))
        self._action_dim = nu if nu > 0 else _DEFAULT_ACTION_DIM

        self._torso_body_id = self._find_body_id(["torso", "Torso", "pelvis", "root"])

        self.k = 0
        self._cached_torso_vx = 0.0
        self._cached_is_upright = True
        self._depth_mode = "renderer_kw" if self._render_depth else "disabled"
        self._ctx = None
        self._scene = None
        self._opt = None
        self._vcam = None
        self._glfw_window = None
        self._glfw_initialized = False

    def _find_body_id(self, candidates: Iterable[str]) -> Optional[int]:
        if self.model is None:
            return None
        for name in candidates:
            try:
                return mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            except mujoco.MujocoError:
                continue
        return None

    def _scripted_pose(self, k: int) -> np.ndarray:
        # Analytical pose used only for GT (we're not actually moving the body in MuJoCo)
        max_steps = self.max_steps if self.max_steps not in (None, 0) else 1
        ang = 2 * np.pi * (k / max_steps)
        x = 10 * np.cos(ang)
        y = 10 * np.sin(ang)
        z = 5.0
        return np.array([x, y, z])

    @property
    def action_dim(self) -> int:
        return self._action_dim

    @property
    def torso_vx(self) -> float:
        return self._cached_torso_vx

    @property
    def is_upright(self) -> bool:
        return self._cached_is_upright

    def apply_action(self, action: np.ndarray) -> None:
        if self.model is None or self.data is None:
            return
        nu = int(getattr(self.model, "nu", 0))
        if nu <= 0:
            return
        ctrl = np.asarray(action, dtype=np.float64)
        if ctrl.shape[0] < nu:
            raise ValueError(f"Action dim {ctrl.shape[0]} < required controls {nu}")
        np.copyto(self.data.ctrl[:nu], ctrl[:nu])

    def _depth_from_buffer(self, depth_buffer: np.ndarray) -> np.ndarray:
        if self.model is None:
            return depth_buffer.astype(np.float32)
        near = float(self.model.vis.map.znear)
        far = float(self.model.vis.map.zfar)
        buf = np.clip(np.squeeze(depth_buffer), 0.0, 1.0)
        ndc = 2.0 * buf - 1.0
        denom = far + near - ndc * (far - near)
        denom = np.where(np.abs(denom) < 1e-6, 1e-6, denom)
        depth = (2.0 * near * far) / denom
        return depth.astype(np.float32)

    def _ensure_lowlevel(self) -> None:
        if self.model is None:
            raise RuntimeError("Model must be loaded before rendering.")
        if self._glfw is None:
            raise RuntimeError(
                "GLFW not available; cannot create offscreen context for depth rendering."
            )
        if not self._glfw_initialized:
            if not self._glfw.init():
                raise RuntimeError("glfw.init() failed")
            self._glfw_initialized = True
        if self._glfw_window is None:
            if hasattr(self._glfw, "default_window_hints"):
                self._glfw.default_window_hints()
            self._glfw.window_hint(self._glfw.VISIBLE, self._glfw.FALSE)
            import sys

            if sys.platform == "darwin":
                self._glfw.window_hint(self._glfw.CONTEXT_VERSION_MAJOR, 2)
                self._glfw.window_hint(self._glfw.CONTEXT_VERSION_MINOR, 1)
                prof_any = getattr(self._glfw, "OPENGL_ANY_PROFILE", None)
                if prof_any is not None:
                    self._glfw.window_hint(self._glfw.OPENGL_PROFILE, prof_any)
            else:
                self._glfw.window_hint(self._glfw.CONTEXT_VERSION_MAJOR, 3)
                self._glfw.window_hint(self._glfw.CONTEXT_VERSION_MINOR, 3)
            self._glfw_window = self._glfw.create_window(
                self.width, self.height, "mj-offscreen", None, None
            )
            if not self._glfw_window:
                self._glfw.terminate()
                self._glfw_initialized = False
                raise RuntimeError("glfw.create_window failed")
        self._glfw.make_context_current(self._glfw_window)
        if self._ctx is None:
            self._ctx = mujoco.MjrContext(
                self.model, mujoco.mjtFontScale.mjFONTSCALE_150
            )
        if self._scene is None:
            self._scene = mujoco.MjvScene(self.model, maxgeom=10000)
        if self._opt is None:
            self._opt = mujoco.MjvOption()
        if self._vcam is None:
            self._vcam = mujoco.MjvCamera()

    def _destroy_lowlevel(self) -> None:
        """Tear down GL resources created for low-level depth rendering."""
        try:
            if self._ctx is not None:
                mujoco.mjr_deleteContext(self._ctx)
        except Exception:
            pass
        self._ctx = None
        self._scene = None
        self._opt = None
        self._vcam = None
        if self._glfw and self._glfw_window:
            try:
                self._glfw.destroy_window(self._glfw_window)
            except Exception:
                pass
            self._glfw_window = None
        if self._glfw and self._glfw_initialized:
            try:
                self._glfw.terminate()
            except Exception:
                pass
        self._glfw_initialized = False

    def _render_cam_lowlevel(self, cam_name: str) -> Tuple[np.ndarray, np.ndarray]:
        if self.model is None or self.data is None:
            raise RuntimeError("MuJoCoAdapter must be spawned before rendering.")
        self._ensure_lowlevel()
        assert (
            self._ctx is not None
            and self._scene is not None
            and self._opt is not None
            and self._vcam is not None
        )

        cam_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
        self._vcam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        self._vcam.fixedcamid = cam_id

        try:
            mujoco.mjv_updateScene(
                self.model,
                self.data,
                self._opt,
                None,
                self._vcam,
                mujoco.mjtCatBit.mjCAT_ALL,
                self._scene,
            )
            viewport = mujoco.MjrRect(0, 0, self.width, self.height)
            mujoco.mjr_render(viewport, self._scene, self._ctx)
            rgb = np.empty((self.height, self.width, 3), dtype=np.uint8)
            depth = np.empty((self.height, self.width), dtype=np.float32)
            mujoco.mjr_readPixels(rgb, depth, viewport, self._ctx)
        except Exception as exc:
            raise RuntimeError("Low-level MuJoCo rendering failed") from exc
        depth_m = self._depth_from_buffer(depth)
        return rgb, depth_m

    def _update_metrics(self) -> None:
        if self.model is None or self.data is None or self._torso_body_id is None:
            self._cached_torso_vx = 0.0
            self._cached_is_upright = True
            return

        torso_id = self._torso_body_id
        cvel = getattr(self.data, "cvel", None)
        if cvel is not None and cvel.shape[0] > torso_id:
            self._cached_torso_vx = float(cvel[torso_id, 3])
        else:
            self._cached_torso_vx = 0.0

        xpos = getattr(self.data, "xpos", None)
        xmat = getattr(self.data, "xmat", None)
        if (
            xpos is None
            or xmat is None
            or xpos.shape[0] <= torso_id
            or xmat.shape[0] <= torso_id
        ):
            self._cached_is_upright = True
            return
        height = float(xpos[torso_id, 2])
        mat = xmat[torso_id].reshape(3, 3)
        upright = height > 1.0 and mat[2, 2] > 0.8
        self._cached_is_upright = bool(upright)

    def _estimate_pose(self) -> Pose:
        if self.data is None:
            return Pose(R=np.eye(3), t=np.zeros(3))
        if self.model is not None and self.model.nv >= 6:
            pos = np.array(self.data.qpos[:3])
        else:
            pos = np.zeros(3)
        return Pose(R=np.eye(3), t=pos)

    def _render_with_depth(
        self, cam_name: str
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        if self.renderer is None:
            raise RuntimeError("Renderer unavailable.")

        if self._depth_mode == "renderer_kw":
            try:
                rgb, depth = self.renderer.render(depth=True)
                img = (rgb * 255).astype(np.uint8)
                depth_m = self._depth_from_buffer(depth)
                return img, depth_m
            except (TypeError, AttributeError, Exception):
                self._depth_mode = "lowlevel"

        if self._depth_mode == "lowlevel":
            try:
                self._ensure_lowlevel()
                rgb, depth_m = self._render_cam_lowlevel(cam_name)
                return rgb, depth_m
            except Exception:
                self._depth_mode = "disabled"
                rgb = self.renderer.render()
                return (rgb * 255).astype(np.uint8), None

        # Fallback: render RGB only if depth disabled
        rgb = self.renderer.render()
        return (rgb * 255).astype(np.uint8), None

    def step(self) -> Optional[FramePacket]:
        if self.max_steps is not None and self.k >= self.max_steps:
            return None
        if self.model is None or self.data is None or self.renderer is None:
            raise RuntimeError("MuJoCoAdapter must be spawned before stepping.")

        if self._using_custom_model:
            for _ in range(self._steps_per_frame):
                mujoco.mj_step(self.model, self.data)
        else:
            p = self._scripted_pose(self.k)
            self.data.qpos[:3] = p
            mujoco.mj_forward(self.model, self.data)

        self.renderer.update_scene(self.data, camera=self.cam_left)
        if self._render_depth:
            img_left, depth_left_m = self._render_with_depth(self.cam_left)
        else:
            rgb_left = self.renderer.render()
            img_left = (rgb_left * 255).astype(np.uint8)
            depth_left_m = None

        self.renderer.update_scene(self.data, camera=self.cam_right)
        if self._render_depth:
            img_right, depth_right_m = self._render_with_depth(self.cam_right)
        else:
            rgb_right = self.renderer.render()
            img_right = (rgb_right * 255).astype(np.uint8)
            depth_right_m = None

        self._update_metrics()

        pose = self._estimate_pose()
        tsec = self.k * self.dt
        self.k += 1

        return FramePacket(
            t=tsec,
            img_left=img_left,
            img_right=img_right,
            pose_gt=pose,
            depth_left_m=depth_left_m,
            depth_right_m=depth_right_m,
        )

    def close(self) -> None:
        """Free resources created by this adapter."""
        if self._depth_mode == "lowlevel":
            self._destroy_lowlevel()
        self._depth_mode = "disabled"
