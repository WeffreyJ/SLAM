#!/usr/bin/env bash
set -euo pipefail

PROJECT_NAME="uav-slam-starter"
PY="python3"
DO_FLIGHTLIB=0

usage() {
  cat <<USAGE
Usage: $0 [--flightlib]
No flags: sets up MuJoCo path, records, runs mock SLAM, evaluates.
--flightlib: also installs Flightmare's flightlib (no flightgym).
USAGE
}

# Robust arg parsing: ignore empty tokens and handle unknowns nicely.
while [[ $# -gt 0 ]]; do
  case "${1:-}" in
    --flightlib) DO_FLIGHTLIB=1; shift ;;
    -h|--help) usage; exit 0 ;;
    "" ) shift ;;                           # ignore accidental empty args
    * ) echo "Ignoring unknown arg: '$1'"; shift ;;
  esac
done

say() { printf "\033[1;36m>>> %s\033[0m\n" "$*"; }
ensure_venv() {
  if [[ ! -d .venv ]]; then $PY -m venv .venv; fi
  # shellcheck disable=SC1091
  source .venv/bin/activate
  pip install --upgrade pip >/dev/null
}
write_file() { mkdir -p "$(dirname "$1")"; cat > "$1"; }

# 0) Make/reuse project dir
if [[ ! -d "$PROJECT_NAME" ]]; then mkdir -p "$PROJECT_NAME"; fi
cd "$PROJECT_NAME"

# 1) Base skeleton (idempotent)
say "Writing base files"
write_file ".gitignore" <<'GIT'
.venv/
__pycache__/
*.pyc
.DS_Store
.saved_models/
logs/
data/
GIT

write_file "requirements.txt" <<'REQ'
numpy
opencv-python
PyYAML
matplotlib
scipy
transforms3d
REQ

mkdir -p uav_slam/{common,sim,slam,eval,scripts} configs tools

write_file "configs/rig_city.yaml" <<'YAML'
image: { width: 1280, height: 720, fps: 20 }
left:  { fx: 1109.0, fy: 1109.0, cx: 640.0, cy: 360.0 }
right: { fx: 1109.0, fy: 1109.0, cx: 640.0, cy: 360.0 }
baseline_m: 0.5
T_right_left: { R: [1,0,0, 0,1,0, 0,0,1], t: [0.5, 0.0, 0.0] }
YAML

write_file "uav_slam/__init__.py" <<'PY'
__all__ = []
PY

write_file "uav_slam/common/types.py" <<'PY'
from dataclasses import dataclass
import numpy as np
@dataclass
class Pose: R: np.ndarray; t: np.ndarray
@dataclass
class FramePacket:
    t: float; img_left: 'np.ndarray'; img_right: 'np.ndarray'; pose_gt: Pose
PY

write_file "uav_slam/sim/rig.py" <<'PY'
from dataclasses import dataclass
import yaml
@dataclass
class CameraIntrinsics: fx: float; fy: float; cx: float; cy: float; width: int; height: int
@dataclass
class CameraRig:
    left: CameraIntrinsics; right: CameraIntrinsics; baseline_m: float; T_right_left_R: list; T_right_left_t: list
    @staticmethod
    def from_yaml(path: str) -> "CameraRig":
        with open(path) as f: cfg = yaml.safe_load(f)
        w,h = int(cfg['image']['width']), int(cfg['image']['height'])
        l,r = cfg['left'], cfg['right']
        return CameraRig(
            left=CameraIntrinsics(l['fx'],l['fy'],l['cx'],l['cy'],w,h),
            right=CameraIntrinsics(r['fx'],r['fy'],r['cx'],r['cy'],w,h),
            baseline_m=float(cfg.get('baseline_m',0.0)),
            T_right_left_R=cfg['T_right_left']['R'],
            T_right_left_t=cfg['T_right_left']['t'])
PY

write_file "uav_slam/sim/dataset_writer.py" <<'PY'
import os, numpy as np, cv2
class KITTIWriter:
    def __init__(self,out_dir,overwrite=False):
        self.out=out_dir
        if not overwrite and os.path.exists(out_dir) and os.listdir(out_dir):
            raise FileExistsError(f"{out_dir} exists and not empty")
        os.makedirs(os.path.join(out_dir,'image_0'),exist_ok=True)
        os.makedirs(os.path.join(out_dir,'image_1'),exist_ok=True)
        self.t_file=open(os.path.join(out_dir,'times.txt'),'w')
        self.p_file=open(os.path.join(out_dir,'poses.txt'),'w'); self.idx=0
    def write_calib_from_yaml(self,yaml_path):
        with open(os.path.join(self.out,'calib.txt'),'w') as f: f.write(f"YAML: {yaml_path}\n")
    def add(self,t,imgL,imgR,world_T_cam):
        fn=f"{self.idx:06d}.png"
        cv2.imwrite(os.path.join(self.out,'image_0',fn),imgL)
        cv2.imwrite(os.path.join(self.out,'image_1',fn),imgR)
        self.t_file.write(f"{t:.6f}\n")
        assert world_T_cam.shape==(3,4)
        self.p_file.write(' '.join(f"{v:.9f}" for v in world_T_cam.reshape(-1))+"\n")
        self.idx+=1
    def close(self): self.t_file.close(); self.p_file.close()
PY

write_file "uav_slam/eval/traj_align.py" <<'PY'
import numpy as np
def _to_xyz(T): return T[:, :3, 3]
def horn_align(P,Q):
    muP,muQ=P.mean(0),Q.mean(0); X=P-muP; Y=Q-muQ
    U,S,Vt=np.linalg.svd(X.T@Y); R=Vt.T@U.T
    if np.linalg.det(R)<0: Vt[-1]*=-1; R=Vt.T@U.T
    t=muQ-R@muP; return R,t
def align_and_ate(Tgt, Tes):
    P=_to_xyz(Tes); Q=_to_xyz(Tgt); R,t=horn_align(P,Q)
    P_al=(R@P.T).T+t; err=np.linalg.norm(P_al-Q,axis=1)
    return {"R":R,"t":t,"ate_rmse":float(np.sqrt((err**2).mean())),"err":err}
PY

write_file "uav_slam/eval/plots.py" <<'PY'
import matplotlib.pyplot as plt
def plot_traj_xyz(Tgt, Tes, out_png):
    P=Tgt[:, :3, 3]; Q=Tes[:, :3, 3]
    plt.figure(); plt.plot(P[:,0],P[:,1],label='GT'); plt.plot(Q[:,0],Q[:,1],label='EST')
    plt.xlabel('x'); plt.ylabel('y'); plt.legend(); plt.axis('equal'); plt.title('Trajectory (xy)')
    plt.savefig(out_png,dpi=150); plt.close()
PY

write_file "uav_slam/scripts/record_sequence.py" <<'PY'
import argparse, os, numpy as np
from ..sim.dataset_writer import KITTIWriter
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--adapter', choices=['dummy','mujoco','flightmare'], default='mujoco')
    ap.add_argument('--config', required=True); ap.add_argument('--out', required=True)
    ap.add_argument('--seconds', type=float, default=4.0); ap.add_argument('--fps', type=int, default=20)
    ap.add_argument('--scene', type=str, default='City')
    a=ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    w=KITTIWriter(a.out, overwrite=False); w.write_calib_from_yaml(a.config)
    if a.adapter=='dummy':
        from ..sim.dummy_adapter import DummyAdapter
        src=DummyAdapter(fps=a.fps, seconds=a.seconds); src.spawn()
    elif a.adapter=='mujoco':
        from ..sim.mujoco_adapter import MuJoCoAdapter
        src=MuJoCoAdapter(fps=a.fps, width=1280, height=720, seconds=a.seconds); src.spawn(rig_cfg_path=a.config, seconds=a.seconds)
    else:
        from ..sim.flightmare_adapter import FlightmareAdapter
        src=FlightmareAdapter(fps=a.fps); src.spawn(scene=a.scene, uav_pose0=np.eye(4), rig_cfg_path=a.config, seconds=a.seconds)
    while True:
        pkt=src.step()
        if pkt is None: break
        T=np.hstack([pkt.pose_gt.R, pkt.pose_gt.t.reshape(3,1)])
        w.add(pkt.t, pkt.img_left, pkt.img_right, T)
    w.close()
if __name__=='__main__': main()
PY

write_file "uav_slam/scripts/run_slam.py" <<'PY'
import argparse, os, numpy as np
def _write_est(seq_dir, mats, name='est_poses.txt'):
    out=os.path.join(seq_dir,name)
    with open(out,'w') as f:
        for T in mats: f.write(' '.join(f"{v:.9f}" for v in T.reshape(-1))+'\n')
    print("Wrote", out)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--engine', choices=['mock'], default='mock')
    ap.add_argument('--sequence', required=True); a=ap.parse_args()
    P=os.path.join(a.sequence,'poses.txt')
    if os.path.exists(P):
        mats=[]; 
        with open(P) as f:
            for ln in f:
                if not ln.strip(): continue
                v=[float(x) for x in ln.split()]; mats.append(np.array(v).reshape(3,4))
        est=np.stack(mats,0)
    else:
        est=np.tile(np.hstack([np.eye(3), np.zeros((3,1))])[None,:,:], (10,1,1))
    _write_est(a.sequence, est)
if __name__=='__main__': main()
PY

write_file "uav_slam/scripts/eval_slam.py" <<'PY'
import argparse, os, numpy as np
from ..eval.traj_align import align_and_ate
from ..eval.plots import plot_traj_xyz
def _read(path):
    mats=[]; 
    with open(path) as f:
        for ln in f:
            if not ln.strip(): continue
            v=[float(x) for x in ln.split()]; mats.append(np.array(v).reshape(3,4))
    return np.stack(mats,0)
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--sequence', required=True); ap.add_argument('--est', required=True)
    a=ap.parse_args()
    Tgt=_read(os.path.join(a.sequence,'poses.txt')); Tes=_read(a.est)
    n=min(len(Tgt),len(Tes)); Tgt=Tgt[:n]; Tes=Tes[:n]
    res=align_and_ate(Tgt,Tes); print(f"ATE RMSE: {res['ate_rmse']:.4f} m")
    R,t=res['R'],res['t']; Tes_al=Tes.copy()
    for i in range(n): Tes_al[i,:3,3]=R@Tes[i,:3,3]+t
    out=os.path.join(a.sequence,'traj_xy.png'); plot_traj_xyz(Tgt,Tes_al,out); print("Saved", out)
if __name__=='__main__': main()
PY

# MuJoCo adapter
write_file "uav_slam/sim/mujoco_adapter.py" <<'PY'
from __future__ import annotations
import numpy as np, mujoco
from typing import Optional
from ..common.types import FramePacket, Pose
from .rig import CameraRig
class MuJoCoAdapter:
    def __init__(self, fps:int=20, width:int=1280, height:int=720, seconds:float=10.0):
        self.dt=1.0/fps; self.fps=fps; self.width=width; self.height=height
        self.N=int(seconds*fps); self.k=0; self.model=None; self.data=None; self.renderer=None
        self.cam_left="cam_left"; self.cam_right="cam_right"; self.rig: Optional[CameraRig]=None
    def _xml(self, b:float)->str:
        return f'''
<mujoco model="uav_stereo">
  <option timestep="{self.dt}"/>
  <worldbody>
    <geom name="floor" type="plane" size="50 50 1" rgba="0.7 0.7 0.7 1"/>
    <body name="uav" pos="0 0 5">
      <geom type="box" size="0.2 0.2 0.05" rgba="0.2 0.2 0.8 1"/>
      <camera name="{self.cam_left}"  pos="0 0 0" euler="0 0 0"/>
      <camera name="{self.cam_right}" pos="{b} 0 0" euler="0 0 0"/>
    </body>
  </worldbody>
</mujoco>'''
    def spawn(self, rig_cfg_path:str, seconds:float=None):
        self.rig=CameraRig.from_yaml(rig_cfg_path)
        if seconds is not None: self.N=int(seconds*self.fps)
        xml=self._xml(self.rig.baseline_m)
        self.model=mujoco.MjModel.from_xml_string(xml)
        self.data=mujoco.MjData(self.model)
        self.renderer=mujoco.Renderer(self.model, self.height, self.width)
    def _pose(self,k:int):
        ang=2*np.pi*(k/self.N); return np.array([10*np.cos(ang),10*np.sin(ang),5.0])
    def step(self)->Optional[FramePacket]:
        if self.k>=self.N: return None
        bid=self.model.body('uav').id; self.data.xpos[bid]=self._pose(self.k)
        self.renderer.update_scene(self.data, camera=self.cam_left)
        imgL=(self.renderer.render()*255).astype(np.uint8)
        self.renderer.update_scene(self.data, camera=self.cam_right)
        imgR=(self.renderer.render()*255).astype(np.uint8)
        p=self.data.xpos[bid].copy(); R=np.eye(3); tsec=self.k*(1.0/self.fps); self.k+=1
        return FramePacket(t=tsec, img_left=imgL, img_right=imgR, pose_gt=Pose(R=R, t=p))
PY

# 2) venv + base deps
say "Creating/activating venv & installing deps"
ensure_venv
pip install -r requirements.txt

# 3) MuJoCo deps
say "Installing MuJoCo (mac-native)"
pip install mujoco imageio

# 4) (optional) Flightmare flightlib only
if [[ "$DO_FLIGHTLIB" -eq 1 ]]; then
  say "Installing Flightmare flightlib (no flightgym)"
  pip install "git+https://github.com/uzh-rpg/flightmare.git#subdirectory=flightlib" || true
  write_file "tools/flightmare_probe.py" <<'PY'
try:
    import flightlib; print("OK: flightlib imported.")
except Exception as e:
    print("flightlib import failed:", e)
PY
  $PY tools/flightmare_probe.py || true
fi

# 5) Record → Run → Eval
say "Recording MuJoCo sequence"
$PY -m uav_slam.scripts.record_sequence --adapter mujoco --config configs/rig_city.yaml --out ./data/mj_seq01 --seconds 4 --fps 20
say "Running mock SLAM"
$PY -m uav_slam.scripts.run_slam --engine mock --sequence ./data/mj_seq01
say "Evaluating"
$PY -m uav_slam.scripts.eval_slam --sequence ./data/mj_seq01 --est ./data/mj_seq01/est_poses.txt
say "Done. Outputs in ./data/mj_seq01 (images, poses.txt, est_poses.txt, traj_xy.png)"
