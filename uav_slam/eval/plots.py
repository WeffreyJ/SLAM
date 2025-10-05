import matplotlib.pyplot as plt
import numpy as np


def plot_traj_xyz(T_gt: np.ndarray, T_es: np.ndarray, out_png: str):
    def to_xyz(T):
        return T[:, :3, 3]

    P = to_xyz(T_gt)
    Q = to_xyz(T_es)
    plt.figure()
    plt.plot(P[:, 0], P[:, 1], label="GT")
    plt.plot(Q[:, 0], Q[:, 1], label="EST")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.axis("equal")
    plt.title("Trajectory (xy)")
    plt.savefig(out_png, dpi=150)
    plt.close()
