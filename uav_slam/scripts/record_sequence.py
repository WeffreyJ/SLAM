import argparse, os, numpy as np
from ..sim.dataset_writer import KITTIWriter
from ..sim.dummy_adapter import DummyAdapter

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--adapter', choices=['dummy'], default='dummy')
    ap.add_argument('--config', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=10.0)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    writer = KITTIWriter(args.out, overwrite=False)
    writer.write_calib_from_yaml(args.config)

    src = DummyAdapter(seconds=args.seconds)
    src.spawn()
    while True:
        pkt = src.step()
        if pkt is None:
            break
        world_T_cam = np.hstack([np.eye(3), pkt.pose_gt.t.reshape(3,1)])
        writer.add(pkt.t, pkt.img_left, pkt.img_right, world_T_cam)
    writer.close()

if __name__ == '__main__':
    main()
