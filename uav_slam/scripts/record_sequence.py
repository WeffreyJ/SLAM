import argparse
import os
import numpy as np
from ..sim.dataset_writer import KITTIWriter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--adapter", choices=["dummy", "mujoco", "flightmare"], default="mujoco"
    )
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--scene", type=str, default="City")
    args = ap.parse_args()

    # Instantiate adapter first (so a failure doesn't leave a non-empty output dir)
    if args.adapter == "dummy":
        from ..sim.dummy_adapter import DummyAdapter

        src = DummyAdapter(fps=args.fps, seconds=args.seconds)
        src.spawn()

    elif args.adapter == "mujoco":
        from ..sim.mujoco_adapter import MuJoCoAdapter

        src = MuJoCoAdapter(fps=args.fps, width=1280, height=720, seconds=args.seconds)
        src.spawn(rig_cfg_path=args.config, seconds=args.seconds)

    else:
        from ..sim.flightmare_adapter import FlightmareAdapter

        src = FlightmareAdapter(fps=args.fps)
        world_T_body0 = np.eye(4)
        src.spawn(
            scene=args.scene,
            uav_pose0=world_T_body0,
            rig_cfg_path=args.config,
            seconds=args.seconds,
        )

    # Only now create output dir & writer
    os.makedirs(args.out, exist_ok=True)
    writer = KITTIWriter(args.out, overwrite=False)
    writer.write_calib_from_yaml(args.config)

    while True:
        pkt = src.step()
        if pkt is None:
            break
        world_T_cam = np.hstack([pkt.pose_gt.R, pkt.pose_gt.t.reshape(3, 1)])
        writer.add(pkt.t, pkt.img_left, pkt.img_right, world_T_cam)
    writer.close()


if __name__ == "__main__":
    main()
