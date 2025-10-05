import numpy as np
import cv2
from ..common.types import FramePacket, Pose


class DummyAdapter:
    """No-sim source: circular path + black images with timestamps."""

    def __init__(self, fps=20, width=1280, height=720, radius=10.0, seconds=10.0):
        self.dt = 1.0 / fps
        self.w = width
        self.h = height
        self.N = int(seconds * fps)
        self.k = 0
        self.radius = radius

    def spawn(self, *args, **kwargs):
        self.k = 0

    def step(self):
        if self.k >= self.N:
            return None
        t = self.k * self.dt
        angle = 2 * np.pi * (self.k / self.N)
        x = self.radius * np.cos(angle)
        y = self.radius * np.sin(angle)
        z = 5.0

        imgL = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        imgR = np.zeros_like(imgL)
        cv2.putText(
            imgL,
            f"L t={t:.2f}",
            (40, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (255, 255, 255),
            2,
        )
        cv2.putText(
            imgR,
            f"R t={t:.2f}",
            (40, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            2,
            (255, 255, 255),
            2,
        )

        self.k += 1
        R = np.eye(3)
        tvec = np.array([x, y, z])
        return FramePacket(
            t=t, img_left=imgL, img_right=imgR, pose_gt=Pose(R=R, t=tvec)
        )
