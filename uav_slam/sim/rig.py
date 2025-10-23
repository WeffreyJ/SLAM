from dataclasses import dataclass
import yaml


@dataclass
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


@dataclass
class CameraRig:
    left: CameraIntrinsics
    right: CameraIntrinsics
    baseline_m: float
    T_right_left_R: list
    T_right_left_t: list

    @staticmethod
    def from_yaml(path: str) -> "CameraRig":
        with open(path) as f:
            cfg = yaml.safe_load(f)
        width, height = int(cfg["image"]["width"]), int(cfg["image"]["height"])
        left_cfg, right_cfg = cfg["left"], cfg["right"]
        return CameraRig(
            left=CameraIntrinsics(
                left_cfg["fx"],
                left_cfg["fy"],
                left_cfg["cx"],
                left_cfg["cy"],
                width,
                height,
            ),
            right=CameraIntrinsics(
                right_cfg["fx"],
                right_cfg["fy"],
                right_cfg["cx"],
                right_cfg["cy"],
                width,
                height,
            ),
            baseline_m=float(cfg.get("baseline_m", 0.0)),
            T_right_left_R=cfg["T_right_left"]["R"],
            T_right_left_t=cfg["T_right_left"]["t"],
        )


def load_rig(path: str) -> CameraRig:
    """Load a stereo camera rig configuration from a YAML file."""
    return CameraRig.from_yaml(path)
