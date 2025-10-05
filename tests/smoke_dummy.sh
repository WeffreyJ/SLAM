#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
OUT=./data/demo_seq_smoke
rm -rf "$OUT"
python -m uav_slam.scripts.record_sequence --adapter dummy --config configs/rig_city.yaml --out "$OUT" --seconds 3 --fps 10
python -m uav_slam.scripts.run_slam --engine mock --sequence "$OUT"
python -m uav_slam.scripts.eval_slam --sequence "$OUT" --est "$OUT/est_poses.txt"
python tests/validate_kitti.py "$OUT"
echo "Dummy smoke OK."
