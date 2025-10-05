import numpy as np


def _to_xyz(T: np.ndarray) -> np.ndarray:
    return T[:, :3, 3]


def horn_align(P: np.ndarray, Q: np.ndarray):
    muP = P.mean(axis=0)
    muQ = Q.mean(axis=0)
    X = P - muP
    Y = Q - muQ
    S = X.T @ Y
    U, _, Vt = np.linalg.svd(S)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    t = muQ - R @ muP
    return R, t


def align_and_ate(T_gt: np.ndarray, T_es: np.ndarray) -> dict:
    P = _to_xyz(T_es)
    Q = _to_xyz(T_gt)
    R, t = horn_align(P, Q)
    P_al = (R @ P.T).T + t
    err = np.linalg.norm(P_al - Q, axis=1)
    return {"R": R, "t": t, "ate_rmse": float(np.sqrt((err**2).mean())), "err": err}
