import argparse
import os
import numpy as np
from ..eval.traj_align import align_and_ate
from ..eval.plots import plot_traj_xyz


def _read_T_list(path: str) -> np.ndarray:
    mats = []
    with open(path, "r") as f:
        for ln in f:
            if not ln.strip():
                continue
            vals = [float(v) for v in ln.split()]
            mats.append(np.array(vals).reshape(3, 4))
    return np.stack(mats, axis=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sequence", required=True)
    ap.add_argument("--est", required=True)
    args = ap.parse_args()

    Tgt = _read_T_list(os.path.join(args.sequence, "poses.txt"))
    Tes = _read_T_list(args.est)
    n = min(len(Tgt), len(Tes))
    Tgt = Tgt[:n]
    Tes = Tes[:n]

    res = align_and_ate(Tgt, Tes)
    print(f"ATE RMSE: {res['ate_rmse']:.4f} m")

    R, t = res["R"], res["t"]
    Tes_al = Tes.copy()
    for i in range(n):
        p = Tes[i, :3, 3]
        Tes_al[i, :3, 3] = R @ p + t

    out_png = os.path.join(args.sequence, "traj_xy.png")
    plot_traj_xyz(Tgt, Tes_al, out_png)
    print(f"Saved plot to {out_png}")


if __name__ == "__main__":
    main()
