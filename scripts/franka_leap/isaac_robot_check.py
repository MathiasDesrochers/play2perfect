"""Lane I, step 6 (checks I3, I4, and the robot spec's rows measured in Isaac).

Builds Isaacsimenvs-PlayFrankaLeap-Direct-v0 (its joint check runs in allocate_state_buffers) with one env
per joint, and:
  * reads back what PhysX got: per-DOF max force (the 0.23 N m cap on the hand), stiffness, damping,
    armature, friction, velocity limits, the bodies' masses; the friction combine mode on the stage;
  * the obs / action sizes, Isaac Lab's joint and fingertip-body order, the palm body;
  * the palm body's pose, the palm centre and the 4 pads at the default pose (world, env origin removed);
  * sweeps every joint to both limits under the drive, one joint per env (table and object moved away):
    commanded vs reached (mean of the last 0.25 s of each 3.5 s hold), and the hand's efforts.
Writes a JSON report.

    p2p_isaac $P2P/wt/p2p/franka-leap scripts/franka_leap/isaac_robot_check.py --out <report.json>
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaacsimenvs-PlayFrankaLeap-Direct-v0")
p.add_argument("--out", required=True)
p.add_argument("--hold-s", type=float, default=3.5)
p.add_argument("--self-collision", choices=("cfg", "on", "off"), default="cfg",
               help="robot self-collision: as the task cfg sets it (on for franka_leap), or forced on or "
                    "off (off tells contact between the hand's own links from the drive's reach)")
p.add_argument("--extra-filter", default="",
               help="extra self-collision pairs to filter, 'a:b,c:d' (bodies after the merge), to test a change "
                    "to RobotSpec.self_collision_filter without editing it")
p.add_argument("--robot-urdf", default="",
               help="cfg.assets.robot_urdf for this check (e.g. assets/urdf/franka_leap/franka_leap_trainB.urdf); "
                    "default: the task config's")
p.add_argument("--hand-stiffness", type=float, default=-1.0,
               help="cfg.hand_stiffness (decision 20; <= 0: the spec 3.0); PhysX read-back in physx_per_dof")
p.add_argument("--robot-base", default="",
               help="cfg.robot_base (the Franka + LEAP's base, decision 17): table | old; default: the task config's")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
args.enable_cameras = False
t0 = time.time()
app = AppLauncher(args).app

import torch

import isaacsimenvs  # noqa: F401  (registers the tasks)
from evaluation.eval_isaacsim import _instantiate_env, _load_env_cfg

report = {"task": args.task, "kit_boot_s": time.time() - t0}

cfg = _load_env_cfg(args.task)
if args.robot_urdf:
    cfg.assets.robot_urdf = args.robot_urdf
report["robot_urdf"] = cfg.assets.robot_urdf
if args.robot_base:
    cfg.robot_base = args.robot_base
report["robot_base"] = getattr(cfg, "robot_base", None)
if args.hand_stiffness > 0:
    cfg.hand_stiffness = args.hand_stiffness
report["hand_stiffness_cfg"] = getattr(cfg, "hand_stiffness", None)
spec_name = cfg.robot
from isaacsimenvs.tasks.play.robots import get_robot_spec

spec = get_robot_spec(spec_name, getattr(cfg, "robot_base", None))
if args.extra_filter:
    import dataclasses

    from isaacsimenvs.tasks.play import robots as _robots

    filt = {k: set(v) for k, v in spec.self_collision_filter.items()}
    for pair in args.extra_filter.split(","):
        a, b = pair.split(":")
        filt.setdefault(a, set()).add(b)
        filt.setdefault(b, set()).add(a)
    spec = dataclasses.replace(spec, self_collision_filter={k: tuple(sorted(v)) for k, v in sorted(filt.items())})
    _robots.ROBOT_SPECS[spec_name] = spec
report["extra_filter"] = args.extra_filter
N = spec.num_joints
cfg.scene.num_envs = N
cfg.scene.env_spacing = 3.0
cfg.assets.num_assets_per_type = 1
if args.self_collision != "cfg":
    cfg.robot_self_collision = args.self_collision == "on"
report["robot_self_collision"] = bool(cfg.robot_self_collision)
# TL0's overlap queries read PhysX's scene-query structures, which Isaac Lab leaves off (queries then find nothing).
cfg.sim.physx.enable_scene_query_support = True
t1 = time.time()
env = _instantiate_env(args.task, cfg)
env.reset()
report["env_build_s"] = time.time() - t1
robot = env.robot
dev = env.device
report["sizes"] = {
    "action_space": int(cfg.action_space), "observation_space": int(cfg.observation_space),
    "state_space": int(cfg.state_space), "num_fingertips": len(env._fingertip_body_ids),
}
lab_joints = list(robot.data.joint_names)
lab_bodies = list(robot.data.body_names)
report["lab_joint_order"] = lab_joints
report["lab_body_order"] = lab_bodies
report["fingertip_bodies_in_obs_order"] = [lab_bodies[i] for i in env._fingertip_body_ids]
report["fingertip_offsets_in_obs_order"] = [list(o) for o in env._fingertip_offsets]
report["palm_body"] = lab_bodies[env._palm_body_id]

# --- What PhysX got.
view = robot.root_physx_view
def _get(name):
    try:
        v = getattr(view, name)()
        return v[0].cpu().tolist() if hasattr(v, "cpu") else None
    except Exception as e:  # API differences between versions
        return f"n/a ({type(e).__name__})"
physx = {k: _get(k) for k in ("get_dof_max_forces", "get_dof_stiffnesses", "get_dof_dampings", "get_dof_armatures",
                              "get_dof_friction_coefficients", "get_dof_max_velocities", "get_dof_limits")}
physx["masses"] = _get("get_masses")
physx["get_dof_friction_properties"] = _get("get_dof_friction_properties")
try:
    physx["lab_joint_friction_coeff"] = robot.data.joint_friction_coeff[0].cpu().tolist()
except Exception as e:
    physx["lab_joint_friction_coeff"] = f"n/a ({type(e).__name__})"
report["physx_per_dof"] = {"joints": lab_joints, **physx}
hand_ids = [lab_joints.index(j) for j in spec.hand_joint_names]
mf = physx["get_dof_max_forces"]
report["I4_hand_max_force_setting"] = [mf[i] for i in hand_ids] if isinstance(mf, list) else mf

# Friction combine mode: every physics material on the stage, and the sim's default material.
from pxr import PhysxSchema, Usd, UsdPhysics

import isaaclab.sim as sim_utils

stage = sim_utils.get_current_stage()
modes = {}
for prim in stage.Traverse():
    if prim.HasAPI(UsdPhysics.MaterialAPI):
        a = PhysxSchema.PhysxMaterialAPI(prim).GetFrictionCombineModeAttr() if prim.HasAPI(PhysxSchema.PhysxMaterialAPI) else None
        v = a.Get() if a and a.HasAuthoredValue() else "unauthored (PhysX default: average)"
        modes[str(v)] = modes.get(str(v), 0) + 1
report["friction_combine_modes_on_stage"] = modes
pm = getattr(cfg.sim, "physics_material", None)
report["sim_default_material"] = {"friction_combine_mode": getattr(pm, "friction_combine_mode", None),
                                  "static": getattr(pm, "static_friction", None), "dynamic": getattr(pm, "dynamic_friction", None)}
mats = view.get_material_properties()
report["robot_material_static_dynamic_restitution_unique"] = torch.unique(mats[0], dim=0).tolist()

# --- TL0 (decision 17): the robot against the table at reset, before the table moves away. The robot held at its
# default pose for 0.5 s with the table where the reset put it; PhysX overlap queries of the table's box, grown by
# a margin m on every side, list the robot's shapes inside it (m = 0.002 is PhysX's contact offset here: no robot
# shape within it means no contact); the largest m with none bounds the robot-table clearance from below.
import carb
from omni.physx import get_physx_scene_query_interface

default0 = robot.data.default_joint_pos.clone()
robot.write_joint_state_to_sim(default0, torch.zeros_like(default0))
robot.set_joint_position_target(default0)
for _ in range(60):
    env.scene.write_data_to_sim()
    env.sim.step(render=False)
    env.scene.update(env.physics_dt)
tpos = env.table.data.root_pos_w[0].tolist()
tq = env.table.data.root_quat_w[0].tolist()  # wxyz
TABLE_HALF = (0.2375, 0.2, 0.15)  # assets/urdf/table_narrow.urdf's box 0.475 x 0.4 x 0.3, centred on the root
robot_prefix = "/World/envs/env_0/Robot"
def _robot_hits(margin, dz=0.0, everything=False):
    hits = set()
    def _rep(hit):
        path = str(hit.rigid_body)
        if everything:
            hits.add(path)
        elif path.startswith(robot_prefix):
            hits.add(path[len(robot_prefix):] or "/")
        return True
    get_physx_scene_query_interface().overlap_box(
        carb.Float3(*(h + margin for h in TABLE_HALF)), carb.Float3(tpos[0], tpos[1], tpos[2] + dz),
        carb.Float4(tq[1], tq[2], tq[3], tq[0]), _rep, False)
    return sorted(hits)
margins = (0.002, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4)
table_check = {"table_root_world": [tpos[i] - origins_i for i, origins_i in enumerate(env.scene.env_origins[0].tolist())],
               "table_quat_wxyz": tq, "table_half_extents_m": TABLE_HALF,
               "robot_shapes_in_table_box_plus_margin": {str(m): _robot_hits(m) for m in margins},
               # the table's DR (table_reset_z_range 0.01 m): the box raised to its highest reset
               "robot_shapes_in_table_box_raised_1cm_plus_0.002": _robot_hits(0.002, dz=0.01),
               "joint_pos_minus_default_max_abs_rad": float((robot.data.joint_pos[0] - default0[0]).abs().max()),
               # sanity: every body the 0.002 query meets, any env (the table itself and the block resting on it)
               "all_bodies_in_table_box_plus_0.002": _robot_hits(0.002, everything=True)}
free = [m for m in margins if not table_check["robot_shapes_in_table_box_plus_margin"][str(m)]]
table_check["contact_at_reset"] = bool(table_check["robot_shapes_in_table_box_plus_margin"]["0.002"]) or bool(
    table_check["robot_shapes_in_table_box_raised_1cm_plus_0.002"])
table_check["clearance_at_least_m"] = max((m for m in free if all(x in free for x in margins if x <= m)), default=0.0)
report["TL0_table_at_reset"] = table_check

# --- Move the table and the object out of the way.
origins = env.scene.env_origins
far = torch.zeros(N, 7, device=dev)
far[:, 0:3] = origins + torch.tensor([0.0, 0.0, -20.0], device=dev)
far[:, 3] = 1.0
for name in ("table", "object"):
    getattr(env, name).write_root_pose_to_sim(far, env_ids=torch.arange(N, device=dev))
    getattr(env, name).write_root_velocity_to_sim(torch.zeros(N, 6, device=dev), env_ids=torch.arange(N, device=dev))

default = robot.data.default_joint_pos.clone()
robot.write_joint_state_to_sim(default, torch.zeros_like(default))
robot.set_joint_position_target(default)
dt = env.physics_dt

def step(n=1, record=None):
    for _ in range(n):
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(dt)
        if record is not None:
            record()

step(60)  # settle 0.5 s at the default pose

# --- The default pose's numbers (env 0).
def pose_rel(i_body):
    st = robot.data.body_state_w[0, i_body, 0:7].clone()
    st[0:3] -= origins[0]
    return st
from isaaclab.utils.math import quat_apply

palm = pose_rel(env._palm_body_id)
pc = palm[0:3] + quat_apply(palm[3:7], torch.tensor(spec.palm_center_offset, device=dev))
pads = {}
for i, (b, o) in enumerate(zip(env._fingertip_body_ids, env._fingertip_offsets)):
    bp = pose_rel(b)
    pads[lab_bodies[b]] = (bp[0:3] + quat_apply(bp[3:7], torch.tensor(o, device=dev, dtype=torch.float32))).tolist()
report["default_pose"] = {
    "joint_pos_reached": dict(zip(lab_joints, robot.data.joint_pos[0].tolist())),
    "palm_body_pose_world": palm.tolist(), "palm_center_world": pc.tolist(), "pads_world": pads,
    "robot_root_world": (robot.data.root_state_w[0, 0:3] - origins[0]).tolist(),
    "robot_root_quat_wxyz": robot.data.root_state_w[0, 3:7].tolist(),
    "arm_default_spec": dict(spec.arm_default_joint_pos),
}

# --- Sweep: env e moves canonical joint e to its lower limit, then its upper, then back.
canon = list(spec.joint_names_canonical)
lim = robot.data.joint_pos_limits[0]  # (J, 2) Lab order
sweep_ids = torch.tensor([lab_joints.index(j) for j in canon], device=dev)
ar = torch.arange(N, device=dev)
hold = int(round(args.hold_s / dt))
tail = int(round(0.25 / dt))
max_hand_applied = torch.zeros(N, len(hand_ids), device=dev)
max_hand_proj = torch.zeros(N, len(hand_ids), device=dev)
proj_ok = True

def rec_effort():
    global proj_ok
    a = robot.data.applied_torque[:, hand_ids].abs()
    torch.maximum(max_hand_applied, a, out=max_hand_applied)
    if proj_ok:
        try:
            f = view.get_dof_projected_joint_forces().to(dev)[:, hand_ids].abs()
            torch.maximum(max_hand_proj, f, out=max_hand_proj)
        except Exception:
            proj_ok = False

results = {}
for phase, col in (("lower", 0), ("upper", 1)):
    tgt = default.clone()
    cmd = lim[sweep_ids, col]
    tgt[ar, sweep_ids] = cmd
    robot.set_joint_position_target(tgt)
    tails = []
    for k in range(hold):
        step(1, rec_effort)
        if k >= hold - tail:
            tails.append(robot.data.joint_pos[ar, sweep_ids].clone())
    reached = torch.stack(tails).mean(0)
    for e, j in enumerate(canon):
        results.setdefault(j, {})[phase] = {"commanded": float(cmd[e]), "reached": float(reached[e]),
                                            "error": float(reached[e] - cmd[e])}
robot.set_joint_position_target(default)
step(120, rec_effort)
report["I3_sweep"] = results
report["I3_max_abs_error_rad"] = {
    "arm": max(abs(results[j][p]["error"]) for j in spec.arm_joint_names for p in ("lower", "upper")),
    "hand": max(abs(results[j][p]["error"]) for j in spec.hand_joint_names for p in ("lower", "upper")),
}
report["I4_sweep_max_hand_applied_torque_Nm"] = float(max_hand_applied.max())
report["I4_sweep_max_hand_projected_joint_force_Nm"] = float(max_hand_proj.max()) if proj_ok else "n/a"
report["I4_sweep_projected_by_joint_Nm"] = dict(zip(spec.hand_joint_names, max_hand_proj.max(0).values.tolist())) if proj_ok else None
report["torch_peak_GB"] = torch.cuda.max_memory_allocated() / 1e9

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(report, indent=1, default=str))
print("CHECK sizes", report["sizes"], flush=True)
print("CHECK fingertips", report["fingertip_bodies_in_obs_order"], "palm", report["palm_body"], flush=True)
print("CHECK self collision", report["robot_self_collision"], "joint friction (Lab)", physx["lab_joint_friction_coeff"], flush=True)
print("CHECK hand max force setting", report["I4_hand_max_force_setting"], flush=True)
print("CHECK combine modes", modes, report["sim_default_material"], flush=True)
print("CHECK default palm centre", [round(x, 4) for x in pc.tolist()], flush=True)
print("CHECK base", report["robot_base"], [round(x, 4) for x in report["default_pose"]["robot_root_world"]],
      [round(x, 5) for x in report["default_pose"]["robot_root_quat_wxyz"]], flush=True)
print("CHECK table at reset: contact", report["TL0_table_at_reset"]["contact_at_reset"], "clearance >=",
      report["TL0_table_at_reset"]["clearance_at_least_m"], "first robot shapes beyond it",
      next((v for v in report["TL0_table_at_reset"]["robot_shapes_in_table_box_plus_margin"].values() if v), []),
      "sanity", report["TL0_table_at_reset"]["all_bodies_in_table_box_plus_0.002"], flush=True)
print("CHECK I3 max |err| rad", report["I3_max_abs_error_rad"], flush=True)
for j in canon:
    r = results[j]
    print(f"CHECK sweep {j:13s} lo {r['lower']['commanded']:+.3f}->{r['lower']['reached']:+.3f}  hi {r['upper']['commanded']:+.3f}->{r['upper']['reached']:+.3f}", flush=True)
print("CHECK I4 applied max", report["I4_sweep_max_hand_applied_torque_Nm"], "projected max", report["I4_sweep_max_hand_projected_joint_force_Nm"], flush=True)
print("CHECK done", flush=True)
sys.stdout.flush()
os._exit(0)
