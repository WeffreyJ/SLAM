import os
import shutil
import numpy as np
import tempfile
from uav_slam.sim.dataset_writer import KITTIWriter


def test_writer_kitti_layout():
    tmp = tempfile.mkdtemp()
    try:
        w = KITTIWriter(tmp, overwrite=True)
        w.write_calib_from_yaml("configs/rig_city.yaml")
        img = 255 * np.ones((32, 48, 3), dtype=np.uint8)
        T = np.hstack([np.eye(3), np.zeros((3, 1))])
        w.add(0.0, img, img, T)
        w.add(0.05, img, img, T)
        w.close()
        assert os.path.exists(os.path.join(tmp, "image_0", "000000.png"))
        assert os.path.exists(os.path.join(tmp, "image_1", "000001.png"))
        assert os.path.exists(os.path.join(tmp, "poses.txt"))
        assert os.path.exists(os.path.join(tmp, "times.txt"))
    finally:
        shutil.rmtree(tmp)
