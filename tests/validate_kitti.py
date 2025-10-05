import sys
import os
import glob

p = sys.argv[1]
req = ["image_0", "image_1", "times.txt", "poses.txt", "calib.txt"]
for r in req:
    path = os.path.join(p, r)
    assert os.path.exists(path), f"Missing {r}"
n0 = len(glob.glob(os.path.join(p, "image_0", "*.png")))
n1 = len(glob.glob(os.path.join(p, "image_1", "*.png")))
assert n0 == n1 and n0 > 0, "Image count mismatch or zero"
print(f"KITTI check: {n0} frames OK")
