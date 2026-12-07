"""Lane TI, decision 18 R2: the robot's reset poses as Play's own reset draws them, for several scales of the arm's reset
noise on chosen joints; the table's pose per env too. Kit-free, ti/reset_table_touch.py then measures robot-table contact.

    p2p_isaac <wt> ti/reset_dump.py --out <dir> --robot-base table --robot-urdf assets/urdf/franka_leap/franka_leap_trainB.urdf \
        --num-envs 512 --scales 1 0.5 0.25 --joints 2 4 [--repeats 2]

The env is built with the training's randomization (not the eval's DR-off), seed 0. For each scale s, the arm reset
noise's per-joint multiplier is s on the listed joints (1-based, panda_jointN) and 1 elsewhere
(env.cfg.reset.reset_dof_pos_random_interval_arm_joint_scale, read at every reset); every env is reset `repeats`
times and its joint positions (canonical order) and the table's root pose are saved: <out>/reset_s<s>.npz.
"""
import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--robot-base", default="table")
ap.add_argument("--robot-urdf", default="assets/urdf/franka_leap/franka_leap_trainB.urdf")
ap.add_argument("--num-envs", type=int, default=512)
ap.add_argument("--scales", type=float, nargs="+", default=[1.0, 0.5, 0.25])
ap.add_argument("--joints", type=int, nargs="+", default=[2, 4])
ap.add_argument("--repeats", type=int, default=1)
AppLauncher.add_app_launcher_args(ap)
args = ap.parse_args()
args.headless = True
app = AppLauncher(args).app

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _fl  # noqa: E402,F401
from _fl import _isaac  # noqa: E402

task = "Isaacsimenvs-PlayFrankaLeap-Direct-v0"
cfg = _isaac.load_cfg(task, args.num_envs, {"env.assets.robot_urdf": args.robot_urdf, "env.robot_base": args.robot_base,
                                            "env.assets.object_set": "blocks"}, eval_dr_off=False, seed=0)
env = _isaac.make_env(task, cfg, render=False)
out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
robot = env.robot
lab = list(robot.data.joint_names)
canon = list(env.robot_spec.joint_names_canonical)
perm = [lab.index(j) for j in canon]
origins = env.scene.env_origins
meta = {"robot_base": args.robot_base, "robot_urdf": args.robot_urdf, "num_envs": args.num_envs, "joints": args.joints,
        "repeats": args.repeats, "joint_names": canon,
        "reset_dof_pos_random_interval_arm": float(cfg.reset.reset_dof_pos_random_interval_arm),
        "reset_dof_pos_random_interval_fingers": float(cfg.reset.reset_dof_pos_random_interval_fingers),
        "table_reset_z_range": float(cfg.reset.table_reset_z_range), "files": {}}
for s in args.scales:
    scale = [s if (i + 1) in args.joints else 1.0 for i in range(7)]
    env.cfg.reset.reset_dof_pos_random_interval_arm_joint_scale = tuple(scale)
    q, tp, tq = [], [], []
    for _ in range(args.repeats):
        env.reset()
        q.append(robot.data.joint_pos[:, perm].cpu().numpy().copy())
        tp.append((env.table.data.root_pos_w - origins).cpu().numpy().copy())
        tq.append(env.table.data.root_quat_w.cpu().numpy().copy())
    f = out / f"reset_s{s:g}.npz"
    np.savez(f, joint_pos=np.concatenate(q), table_pos=np.concatenate(tp), table_quat_wxyz=np.concatenate(tq),
             scale=np.array(scale), base_pos=np.array(env.robot_spec.base_pos), base_rot=np.array(env.robot_spec.base_rot))
    meta["files"][f"{s:g}"] = f.name
    print(f"DUMP s={s:g} scale={scale} -> {f}", flush=True)
(out / "meta.json").write_text(json.dumps(meta, indent=1))
print("RESET_DUMP_DONE", flush=True)
env.close()
app.close()
