from dataclasses import dataclass
from typing import Optional
import numpy as np


@dataclass
class Pose:
    R: np.ndarray  # (3,3) rotation
    t: np.ndarray  # (3,) translation


@dataclass
class FramePacket:
    t: float
    img_left: "np.ndarray"  # HxWx3 uint8
    img_right: "np.ndarray"  # HxWx3 uint8
    pose_gt: Pose  # GT pose (world_T_cam or world_T_body)
    depth_left_m: Optional["np.ndarray"] = None  # Optional depth map for left cam
    depth_right_m: Optional["np.ndarray"] = None  # Optional depth map for right cam
