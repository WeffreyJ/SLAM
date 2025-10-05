cd /Users/jeffreywalker/Downloads/P.Projects/SLAM

cat > clean_bootstrap_project.sh <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

say(){ printf "\033[1;36m>>> %s\033[0m\n" "$*"; }

ROOT_NAME="uav-slam-starter"
test -d "$ROOT_NAME" || { echo "Missing $ROOT_NAME directory here."; exit 1; }

# 0) Clean duplicate nested folder if present
if [ -d "$ROOT_NAME/$ROOT_NAME" ]; then
  say "Found nested $ROOT_NAME/$ROOT_NAME — flattening"
  rsync -a --ignore-existing "$ROOT_NAME/$ROOT_NAME/" "$ROOT_NAME/"
  rm -rf "$ROOT_NAME/$ROOT_NAME"
fi

cd "$ROOT_NAME"

# 1) Ensure venv
if [ ! -d .venv ]; then
  say "Creating venv"
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip >/dev/null

# 2) Runtime + dev deps
say "Installing runtime + dev dependencies"
pip install -q numpy opencv-python PyYAML matplotlib scipy transforms3d mujoco imageio
pip install -q pytest pytest-cov black==24.10.0 ruff==0.6.9 pre-commit

# 3) Write/normalize project files
say "Writing pyproject, Makefile, hooks, tests"
mkdir -p uav_slam/{common,sim,slam,eval,scripts} configs tests .github

# pyproject with tool configs
cat > pyproject.toml <<'PYT'
[build-system]
requires = ["setuptools", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "uav-slam-starter"
version = "0.1.0"
description = "Modular UAV stereo SLAM starter (macOS-friendly)"
requires-python = ">=3.9"

[tool.black]
line-length = 100
target-version = ["py39"]

[tool.ruff]
line-length = 100
target-version = "py39"
lint.select = ["E","F","I","UP","B"]
lint.ignore = ["E501"]  # keep long lines allowed where needed
format.quote-style = "double"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q --disable-warnings --maxfail=1"
PYT

# Makefile conveniences
cat > Makefile <<'MK'
.ONESHELL:
VENV=.venv
PY=$(VENV)/bin/python
PIP=$(VENV)/bin/pip

init:
	@test -d $(VENV) || python3 -m venv $(VENV)
	. $(VENV)/bin/activate; pip install --upgrade pip
	. $(VENV)/bin/activate; pip install -r requirements.txt
	. $(VENV)/bin/activate; pip install pytest pytest-cov black ruff pre-commit

fmt:
	. $(VENV)/bin/activate; ruff check --fix .
	. $(VENV)/bin/activate; black .

lint:
	. $(VENV)/bin/activate; ruff check .

test:
	. $(VENV)/bin/activate; pytest -q

record:
	. $(VENV)/bin/activate; $(PY) -m uav_slam.scripts.record_sequence --adapter mujoco --config configs/rig_city.yaml --out ./data/mj_seq01 --seconds 3 --fps 20

eval:
	. $(VENV)/bin/activate; $(PY) -m uav_slam.scripts.run_slam --engine mock --sequence ./data/mj_seq01
	. $(VENV)/bin/activate; $(PY) -m uav_slam.scripts.eval_slam --sequence ./data/mj_seq01 --est ./data/mj_seq01/est_poses.txt
MK

# requirements.txt (runtime only)
cat > requirements.txt <<'REQ'
numpy
opencv-python
PyYAML
matplotlib
scipy
transforms3d
mujoco
imageio
REQ

# .pre-commit-config.yaml
cat > .pre-commit-config.yaml <<'PCC'
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.6.9
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
  - repo: https://github.com/psf/black
    rev: 24.10.0
    hooks:
      - id: black
        language_version: python3
PCC

# .gitattributes to mark large binaries for LFS later (if you enable git-lfs)
cat > .gitattributes <<'GATT'
*.ply filter=lfs diff=lfs merge=lfs -text
*.png filter=lfs diff=lfs merge=lfs -text
*.jpg filter=lfs diff=lfs merge=lfs -text
GATT

# Basic README if missing
[ -f README.md ] || cat > README.md <<'RMD'
# UAV Stereo SLAM Starter

- Record stereo sequences to KITTI-style (images, times, poses)
- Run SLAM engine (mock now; ORB-SLAM3 optional later)
- Evaluate (ATE RMSE + plots)

## Quickstart
```bash
make init
make record
make eval
