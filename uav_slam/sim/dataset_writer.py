import os
import numpy as np
import cv2


class KITTIWriter:
    """Writes KITTI-style stereo sequence."""

    def __init__(self, out_dir: str, overwrite: bool = False):
        self.out = out_dir
        if not overwrite and os.path.exists(out_dir) and os.listdir(out_dir):
            raise FileExistsError(f"{out_dir} exists and is not empty (use a new dir)")
        os.makedirs(os.path.join(out_dir, "image_0"), exist_ok=True)
        os.makedirs(os.path.join(out_dir, "image_1"), exist_ok=True)
        self.t_file = open(os.path.join(out_dir, "times.txt"), "w")
        self.p_file = open(os.path.join(out_dir, "poses.txt"), "w")
        self.idx = 0

    def write_calib_from_yaml(self, yaml_path: str):
        with open(os.path.join(self.out, "calib.txt"), "w") as f:
            f.write(f"YAML: {yaml_path}\n")

    def add(self, t: float, img_left, img_right, world_T_cam: np.ndarray):
        fn = f"{self.idx:06d}.png"
        import os

        p0 = os.path.join(self.out, "image_0", fn)
        p1 = os.path.join(self.out, "image_1", fn)
        ok0 = cv2.imwrite(p0, img_left)
        ok1 = cv2.imwrite(p1, img_right)
        if not (ok0 and ok1):
            raise RuntimeError(f"cv2.imwrite failed: {p0},{p1}")
        self.t_file.write(f"{t:.6f}\n")
        assert world_T_cam.shape == (3, 4)
        row = " ".join([f"{v:.9f}" for v in world_T_cam.reshape(-1)])
        self.p_file.write(row + "\n")
        self.idx += 1

    def close(self):
        self.t_file.close()
        self.p_file.close()
