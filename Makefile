.ONESHELL:
VENV=.venv
PY=$(VENV)/bin/python

init:
	@test -d $(VENV) || python3 -m venv $(VENV)
	. $(VENV)/bin/activate; pip install --upgrade pip
	. $(VENV)/bin/activate; pip install -r requirements.txt
	. $(VENV)/bin/activate; pip install pytest pytest-cov black ruff pre-commit
	. $(VENV)/bin/activate; pre-commit install || true

fmt:
	. $(VENV)/bin/activate; ruff check --fix . || true
	. $(VENV)/bin/activate; black . || true

lint:
	. $(VENV)/bin/activate; ruff check .

test:
	. $(VENV)/bin/activate; PYTHONPATH=. PYTHONPATH=. PYTHONPATH=. pytest -q tests

env-test:
	. $(VENV)/bin/activate; PYTHONPATH=. pytest -q tests/test_depth_math.py tests/test_env_plumbing.py

env-demo:
	. $(VENV)/bin/activate; $(PY) -m uav_slam.sim.mj_humanoid_env

vision:
	. $(VENV)/bin/activate; export MUJOCO_GL=glfw; \
	$(PY) -m uav_slam.scripts.view_robot_vision --true-depth --model-path data/assets/humanoid.xml

record:
	. $(VENV)/bin/activate; MUJOCO_GL=glfw $(PY) -m uav_slam.scripts.record_sequence --adapter mujoco --config configs/rig_city.yaml --out ./data/mj_seq01 --seconds 3 --fps 20

eval:
	. $(VENV)/bin/activate; $(PY) -m uav_slam.scripts.run_slam --engine mock --sequence ./data/mj_seq01
	. $(VENV)/bin/activate; $(PY) -m uav_slam.scripts.eval_slam --sequence ./data/mj_seq01 --est ./data/mj_seq01/est_poses.txt
