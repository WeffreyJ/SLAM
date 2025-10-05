"""
ORB-SLAM3 runner via subprocess.
Provide: path to stereo binary, vocabulary, and a stereo config YAML.
Parses trajectory text produced by the binary (format tolerant).
"""

from __future__ import annotations
import subprocess
import os
import numpy as np


def _quat_to_R(qx, qy, qz, qw):
    w, x, y, z = float(qw), float(qx), float(qy), float(qz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class ORBSLAM3Runner:
    def __init__(
        self,
        bin_path: str,
        vocab_path: str,
        config_yaml: str,
        traj_filename: str = "KeyFrameTrajectory.txt",
    ):
        self.bin = bin_path
        self.vocab = vocab_path
        self.cfg = config_yaml
        self.traj_filename = traj_filename

    def run_on_kitti(self, seq_dir: str) -> np.ndarray:
        cmd = [self.bin, self.vocab, self.cfg, seq_dir]
        subprocess.run(cmd, check=True)
        traj_path = os.path.join(seq_dir, self.traj_filename)
        if not os.path.exists(traj_path):
            alt = os.path.join(seq_dir, "CameraTrajectory.txt")
            if os.path.exists(alt):
                traj_path = alt
            else:
                raise FileNotFoundError(f"Trajectory file not found: {traj_path}")

        poses = []
        with open(traj_path, "r") as f:
            for line in f:
                if not line.strip():
                    continue
                vals = [float(v) for v in line.split()]
                if len(vals) == 7:
                    tx, ty, tz, qx, qy, qz, qw = vals
                    R = _quat_to_R(qx, qy, qz, qw)
                    T = np.hstack([R, np.array([[tx], [ty], [tz]])])
                elif len(vals) == 12:
                    T = np.array(vals, dtype=float).reshape(3, 4)
                else:
                    T = np.hstack([np.eye(3), np.zeros((3, 1))])
                poses.append(T)
        return np.stack(poses, axis=0)
