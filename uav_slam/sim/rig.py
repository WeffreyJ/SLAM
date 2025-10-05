from dataclasses import dataclass
import yaml

@dataclass
class CameraIntrinsics:
    fx: float; fy: float; cx: float; cy: float
    width: int; height: int

@dataclass
class CameraRig:
    left: CameraIntrinsics
    right: CameraIntrinsics
    baseline_m: float
    T_right_left_R: list  # 9 values row-major
    T_right_left_t: list  # 3 values

    @staticmethod
    def from_yaml(path: str) -> "CameraRig":
        with open(path, 'r') as f:
            cfg = yaml.safe_load(f)
        w = int(cfg['image']['width']); h = int(cfg['image']['height'])
        l = cfg['left']; r = cfg['right']
        left = CameraIntrinsics(l['fx'], l['fy'], l['cx'], l['cy'], w, h)
        right= CameraIntrinsics(r['fx'], r['fy'], r['cx'], r['cy'], w, h)
        return CameraRig(
            left=left, right=right,
            baseline_m=float(cfg.get('baseline_m', 0.0)),
            T_right_left_R=cfg['T_right_left']['R'],
            T_right_left_t=cfg['T_right_left']['t']
        )
