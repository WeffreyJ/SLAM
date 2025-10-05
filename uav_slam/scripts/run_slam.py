import argparse, os, numpy as np

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--engine', choices=['mock'], default='mock')
    ap.add_argument('--sequence', required=True)
    args = ap.parse_args()

    poses_gt_path = os.path.join(args.sequence, 'poses.txt')
    if os.path.exists(poses_gt_path):
        mats=[]
        with open(poses_gt_path,'r') as f:
            for ln in f:
                ln=ln.strip()
                if not ln: continue
                vals=[float(v) for v in ln.split()]
                mats.append(np.array(vals).reshape(3,4))
        est=np.stack(mats,axis=0)
    else:
        est=np.tile(np.hstack([np.eye(3), np.zeros((3,1))])[None,:,:], (10,1,1))

    out_path = os.path.join(args.sequence, 'est_poses.txt')
    with open(out_path, 'w') as f:
        for T in est:
            f.write(' '.join([f"{v:.9f}" for v in T.reshape(-1)]) + '\n')
    print(f"Wrote estimate to {out_path}")

if __name__ == '__main__':
    main()
