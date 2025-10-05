from uav_slam.sim.dummy_adapter import DummyAdapter


def test_dummy_runs_and_finishes():
    src = DummyAdapter(fps=10, seconds=0.5)
    src.spawn()
    n = 0
    while True:
        pkt = src.step()
        if pkt is None:
            break
        assert pkt.img_left.shape == pkt.img_right.shape
        n += 1
    assert n > 0
