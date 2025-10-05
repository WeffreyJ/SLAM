import numpy as np
from uav_slam.eval.traj_align import align_and_ate


def test_align_identity_zero_error():
    T = np.tile(np.hstack([np.eye(3), np.zeros((3, 1))])[None, :, :], (5, 1, 1))
    res = align_and_ate(T, T)
    assert res["ate_rmse"] == 0.0


def test_align_translated_zero_after_align():
    Tgt = np.tile(np.hstack([np.eye(3), np.zeros((3, 1))])[None, :, :], (5, 1, 1))
    Tes = Tgt.copy()
    Tes[:, :3, 3] += np.array([1.0, 2.0, 0.5])
    res = align_and_ate(Tgt, Tes)
    assert res["ate_rmse"] == 0.0
