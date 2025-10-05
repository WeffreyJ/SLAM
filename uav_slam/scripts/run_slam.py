import argparse
import os
import numpy as np
from ..slam.runner_orbslam3 import ORBSLAM3Runner


def _write_est(seq_dir: str, mats: np.ndarray, name="est_poses.txt"):
    out_path = os.path.join(seq_dir, name)
    with open(out_path, "w") as f:
        for T in mats:
            f.write(" ".join([f"{v:.9f}" for v in T.reshape(-1)]) + "\n")
    print(f"Wrote estimate to {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["mock", "orbslam3"], default="mock")
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--orb_bin", type=str, help="path to ORB-SLAM3 stereo binary")
    ap.add_argument("--orb_vocab", type=str, help="path to ORB vocabulary (ORBvoc.txt)")
    ap.add_argument("--orb_cfg", type=str, help="path to ORB-SLAM3 stereo config YAML")
    args = ap.parse_args()

    if args.engine == "mock":
        poses_gt_path = os.path.join(args.sequence, "poses.txt")
        if os.path.exists(poses_gt_path):
            mats = []
            with open(poses_gt_path, "r") as f:
                for ln in f:
                    ln = ln.strip()
                    if not ln:
                        continue
                    vals = [float(v) for v in ln.split()]
                    mats.append(np.array(vals).reshape(3, 4))
            est = np.stack(mats, axis=0)
        else:
            est = np.tile(
                np.hstack([np.eye(3), np.zeros((3, 1))])[None, :, :], (10, 1, 1)
            )
        _write_est(args.sequence, est)
        return

    if args.engine == "orbslam3":
        if not (args.orb_bin and args.orb_vocab and args.orb_cfg):
            raise SystemExit("orbslam3 requires --orb_bin --orb_vocab --orb_cfg")
        runner = ORBSLAM3Runner(args.orb_bin, args.orb_vocab, args.orb_cfg)
        est = runner.run_on_kitti(args.sequence)
        _write_est(args.sequence, est)
        return


if __name__ == "__main__":
    main()
