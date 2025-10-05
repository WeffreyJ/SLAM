"""
Generate a minimal ORB-SLAM3 stereo YAML from our rig YAML.
This is a convenience helper—edit as needed for your build.
"""

import argparse
import yaml
from pathlib import Path

TEMPLATE = {
    "Camera.type": "PinHole",
    "Camera.fx": None,
    "Camera.fy": None,
    "Camera.cx": None,
    "Camera.cy": None,
    "Camera.width": None,
    "Camera.height": None,
    "Camera.bf": None,  # fx * baseline
    "Camera.RGB": 1,
    "Stereo.ThDepth": 40.0,
    "ORBextractor.nFeatures": 2000,
    "ORBextractor.scaleFactor": 1.2,
    "ORBextractor.nLevels": 8,
    "ORBextractor.iniThFAST": 20,
    "ORBextractor.minThFAST": 7,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig_yaml", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rig = yaml.safe_load(Path(args.rig_yaml).read_text())
    fx = float(rig["left"]["fx"])
    fy = float(rig["left"]["fy"])
    cx = float(rig["left"]["cx"])
    cy = float(rig["left"]["cy"])
    w = int(rig["image"]["width"])
    h = int(rig["image"]["height"])
    baseline = float(rig.get("baseline_m", 0.0))
    cfg = TEMPLATE.copy()
    cfg["Camera.fx"] = fx
    cfg["Camera.fy"] = fy
    cfg["Camera.cx"] = cx
    cfg["Camera.cy"] = cy
    cfg["Camera.width"] = w
    cfg["Camera.height"] = h
    cfg["Camera.bf"] = fx * baseline
    Path(args.out).write_text(yaml.dump(cfg, sort_keys=False))
    print(f"Wrote ORB-SLAM3 stereo YAML to {args.out}")


if __name__ == "__main__":
    main()
