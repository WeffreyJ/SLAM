import argparse, os, numpy as np
from ..sim.dataset_writer import KITTIWriter
from ..sim.dummy_adapter import DummyAdapter
from ..sim.flightmare_adapter import FlightmareAdapter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', choices=['dummy','flightmare'], default='dummy')
    ap.add_argument('--config', required=True, help='rig YAML path')
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=10.0)
    ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--scene', type=str, default='City', help='Flightmare scene id/path')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    writer = KITTIWriter(args.out, overwrite=False)
    writer.write_calib_from_yaml(args.config)

    if args.adapter == 'dummy':
        src = DummyAdapter(fps=args.fps, seconds=args.seconds)
        src.spawn()
    else:
        src = FlightmareAdapter(fps=args.fps)
        world_T_body0 = np.eye(4)
        src.spawn(scene=args.scene, uav_pose0=world_T_body0, rig_cfg_path=args.config, seconds=args.seconds)

    while True:
        pkt = src.step()
        if pkt is None: break
        world_T_cam = np.hstack([pkt.pose_gt.R, pkt.pose_gt.t.reshape(3,1)])
        writer.add(pkt.t, pkt.img_left, pkt.img_right, world_T_cam)
    writer.close()

if __name__ == '__main__':
    main()
