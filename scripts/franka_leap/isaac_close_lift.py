"""Lane I, step 7 (check I5, I4 during the grasp, deliverable 3, the clip): the scripted close and lift
at the cap in Isaac.

Replays p2p/data/scripted_close_lift_plan.npz (plan_close_lift.py): the Franka + LEAP, built exactly as the
PlayFrankaLeap task builds it (their URDF -> USD pipeline, self-collision filter, drives, materials, the
task's physics settings), Play's table, and task 1's peg (160 x 50 x 40 mm, 128 g) lying on it; one env per
block start. Joint targets at 60 Hz, physics at 120 Hz (decimation 2), as the task.

Measures, per start: the block's slip relative to the palm body (mm, deg) from the start of the lift through
the hold; whether it ends 15 cm+ up; the hand's efforts. Writes p2p/data/scripted_close_lift.npz (the plan
plus the measured paths) and a JSON summary; with --video, an mp4 of start 0 from Isaac's camera.

    p2p_isaac $P2P/wt/p2p/franka-leap scripts/franka_leap/isaac_close_lift.py --out-dir <dir> [--video <mp4>]
"""
import argparse
import json
import os
import sys
import tempfile
import time
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--plan", default=str(REPO_ROOT / "p2p/data/scripted_close_lift_plan.npz"))
p.add_argument("--out-npz", default=str(REPO_ROOT / "p2p/data/scripted_close_lift.npz"))
p.add_argument("--out-dir", required=True)
p.add_argument("--video", default=None)
p.add_argument("--task", default="Isaacsimenvs-PlayFrankaLeap-Direct-v0")
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
args.enable_cameras = bool(args.video)
t0 = time.time()
app = AppLauncher(args).app

import numpy as np
import torch
from pxr import Gf, UsdGeom

import isaaclab.sim as sim_utils
import isaacsimenvs  # noqa: F401
from evaluation.eval_isaacsim import _load_env_cfg
from isaaclab.assets import Articulation, RigidObject, RigidObjectCfg
from isaaclab.sim import SimulationContext
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul, quat_inv
from isaacsimenvs.tasks.play.robots import get_robot_spec
from isaacsimenvs.tasks.play.utils import scene_utils as su

plan = np.load(args.plan)
N = len(plan["block_start_poses"])
cfg = _load_env_cfg(args.task)
spec = get_robot_spec(cfg.robot, "old")  # lane I planned its close-lift from the old base (decision 17 kept it)
cfg.sim.device = "cuda:0"
sim = SimulationContext(cfg.sim)
dt = sim.get_physics_dt()
decim = int(cfg.decimation)
assert abs(dt * decim - float(plan["control_dt"])) < 1e-6, (dt, decim)
stage = sim_utils.get_current_stage()

# --- env prims on a grid
spacing = 2.0
side = int(np.ceil(np.sqrt(N)))
origins = torch.tensor([[(i % side) * spacing, (i // side) * spacing, 0.0] for i in range(N)], device="cuda:0")
for i in range(N):
    xf = UsdGeom.Xform.Define(stage, f"/World/envs/env_{i}")
    xf.AddTranslateOp().Set(Gf.Vec3d(*origins[i].tolist()))

# --- the robot and the table, as setup_scene builds them
work = Path(tempfile.mkdtemp(prefix="p2p_close_lift_"))
usd_dir, bake = work / "usd", work / "baked"
robot_usd = su._convert_urdf_to_usd(str(REPO_ROOT / cfg.assets.robot_urdf), usd_dir, fix_base=True,
                                    self_collision=bool(cfg.robot_self_collision), joint_drive=su._robot_joint_drive_cfg())
if cfg.robot_self_collision:
    su._apply_self_collision_filters(robot_usd, spec.self_collision_filter)
robot_usd = su._bake_usd(robot_usd, bake, "robot", props=dict(
    disable_gravity=True, max_depenetration_velocity=1000.0, enabled_self_collisions=bool(cfg.robot_self_collision),
    solver_position_iterations=8, solver_velocity_iterations=0), apply_physx_articulation=True)
table_usd = su._bake_usd(su._convert_urdf_to_usd(str(REPO_ROOT / cfg.assets.table_urdf), usd_dir, fix_base=False),
                         bake, "table", props=dict(kinematic_enabled=True, disable_gravity=True, articulation_enabled=False))
robot = Articulation(su.build_robot_articulation_usd_cfg(robot_usd, spec=spec))
table_cfg = su.build_rigid_object_cfg("/World/envs/env_.*/Table", [table_usd])
table_cfg.init_state.pos = (float(cfg.reset.table_reset_xy[0]), float(cfg.reset.table_reset_xy[1]), float(cfg.reset.table_reset_z))
table = RigidObject(table_cfg)
# --- task 1's peg (tasks spec section 3): a box, 128 g
size = tuple(float(x) for x in plan["block_size"])
block = RigidObject(RigidObjectCfg(
    prim_path="/World/envs/env_.*/Block",
    spawn=sim_utils.CuboidCfg(
        size=size,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(max_depenetration_velocity=1000.0),
        mass_props=sim_utils.MassPropertiesCfg(mass=float(plan["block_mass"])),
        collision_props=sim_utils.CollisionPropertiesCfg(contact_offset=0.002, rest_offset=0.0),
        physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.5, dynamic_friction=0.5),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.85, 0.45, 0.15)),
    ),
    init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(plan["block_start_poses"][0][:3].tolist())),
))
su.spawn_ground_plane(prim_path="/World/ground", cfg=su.GroundPlaneCfg())
light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
light.func("/World/Light", light)

camera = None
if args.video:
    from isaaclab.sensors import Camera, CameraCfg

    camera = Camera(CameraCfg(prim_path="/World/envs/env_0/ClipCam", update_period=0, height=720, width=1280,
                              data_types=["rgb"], spawn=sim_utils.PinholeCameraCfg(focal_length=18.0, clipping_range=(0.05, 20.0))))

sim.reset()
build_s = time.time() - t0

# --- materials, as apply_physx_material_properties sets them (fingertips 1.5, robot 0.5, block and table 0.5)
fake = types.SimpleNamespace(cfg=cfg, robot=robot, robot_spec=spec, num_envs=N, table=table, object=block)
su.apply_physx_material_properties(fake)

lab = list(robot.data.joint_names)
canon = [str(x) for x in plan["joint_names"]]
assert set(lab) == set(canon)
perm = torch.tensor([canon.index(n) for n in lab], device="cuda:0")  # lab column <- canonical index
targets = torch.tensor(plan["joint_targets"], dtype=torch.float32, device="cuda:0")[:, perm]  # (T, J) lab order
hand_ids = [lab.index(j) for j in spec.hand_joint_names]
palm_id = robot.find_bodies(spec.palm_body_name)[0][0]
ft_ids = robot.find_bodies(list(spec.fingertip_link_names), preserve_order=True)[0]

# --- initial state
ids = torch.arange(N, device="cuda:0")
root = robot.data.default_root_state.clone()
root[:, 0:3] += origins
robot.write_root_pose_to_sim(root[:, 0:7], ids)
q0 = targets[0].expand(N, -1).clone()
robot.write_joint_state_to_sim(q0, torch.zeros_like(q0), env_ids=ids)
robot.set_joint_position_target(q0)
tb = table.data.default_root_state.clone()
tb[:, 0:3] += origins
table.write_root_pose_to_sim(tb[:, 0:7], ids)
bp = torch.tensor(plan["block_start_poses"], dtype=torch.float32, device="cuda:0").clone()
bp[:, 0:3] += origins
block.write_root_pose_to_sim(bp, ids)
block.write_root_velocity_to_sim(torch.zeros(N, 6, device="cuda:0"), ids)
for a in (robot, table, block):
    a.write_data_to_sim()
sim.step(render=False)
for a in (robot, table, block):
    a.update(dt)

if camera is not None:
    o = origins[0]
    eye = (o + torch.tensor([0.75, -0.55, 0.95], device="cuda:0")).unsqueeze(0)
    look = (o + torch.tensor([0.0, 0.0, 0.62], device="cuda:0")).unsqueeze(0)
    camera.set_world_poses_from_view(eye, look)

T = targets.shape[0]
blk = torch.zeros(T, N, 7, device="cuda:0")
palm = torch.zeros(T, N, 7, device="cuda:0")
qpos = torch.zeros(T, N, len(lab), device="cuda:0")
pads = torch.zeros(T, N, len(ft_ids), 3, device="cuda:0")
max_applied = torch.zeros(N, len(hand_ids), device="cuda:0")
max_proj = torch.zeros(N, len(hand_ids), device="cuda:0")
proj_ok = True
frames = []
offs = torch.tensor(spec.fingertip_offsets, device="cuda:0")
t_loop = time.time()
for k in range(T):
    robot.set_joint_position_target(targets[k].expand(N, -1))
    for _ in range(decim):
        for a in (robot, table, block):
            a.write_data_to_sim()
        sim.step(render=False)
        for a in (robot, table, block):
            a.update(dt)
        torch.maximum(max_applied, robot.data.applied_torque[:, hand_ids].abs(), out=max_applied)
        if proj_ok:
            try:
                f = robot.root_physx_view.get_dof_projected_joint_forces().to("cuda:0")[:, hand_ids].abs()
                torch.maximum(max_proj, f, out=max_proj)
            except Exception:
                proj_ok = False
    s = block.data.root_state_w[:, 0:7].clone()
    s[:, 0:3] -= origins
    blk[k] = s
    pb = robot.data.body_state_w[:, palm_id, 0:7].clone()
    pb[:, 0:3] -= origins
    palm[k] = pb
    qpos[k] = robot.data.joint_pos
    fs = robot.data.body_state_w[:, ft_ids, 0:7]
    pads[k] = fs[..., 0:3] + quat_apply(fs[..., 3:7], offs.expand(N, -1, -1)) - origins[:, None]
    if camera is not None and k % 2 == 0:
        sim.render()
        camera.update(dt * decim)
        frames.append(camera.data.output["rgb"][0, ..., :3].cpu().numpy())
loop_s = time.time() - t_loop

# --- slip, in the palm body's frame, from the lift's start through the hold
ph = plan["phase_times"]
k_lift = int(round(ph[2] / float(plan["control_dt"])))
rel_p = quat_apply_inverse(palm[..., 3:7], blk[..., 0:3] - palm[..., 0:3])  # (T, N, 3)
rel_q = quat_mul(quat_inv(palm[..., 3:7]), blk[..., 3:7])
dp = (rel_p[k_lift:] - rel_p[k_lift]).norm(dim=-1)  # (T', N)
dq = quat_mul(quat_inv(rel_q[k_lift].expand_as(rel_q[k_lift:])), rel_q[k_lift:])
ang = 2 * torch.asin(dq[..., 1:4].norm(dim=-1).clamp(max=1.0))
rise = blk[-1, :, 2] - blk[0, :, 2]
held = rise > 0.15
# The overview's measure (as lane D's): the peg in the palm frame at the end of the hold vs the end of the
# close (= the lift's start); a drop: the peg's bottom less than 5 cm above the table top at the end.
end_mm = dp[-1] * 1e3
end_deg = torch.rad2deg(ang[-1])
table_top = float(cfg.reset.table_reset_z) + 0.15
bottom = blk[-1, :, 2] - float(plan["block_size"][2]) / 2
drops = bottom < table_top + 0.05
res = {
    "starts": N, "kit_and_build_s": build_s, "loop_s": loop_s,
    "slip_mm_max_per_start": (dp.max(0).values * 1e3).tolist(),
    "slip_deg_max_per_start": torch.rad2deg(ang.max(0).values).tolist(),
    "slip_mm_end_per_start": (dp[-1] * 1e3).tolist(),
    "block_rise_m_per_start": rise.tolist(),
    "held_15cm": int(held.sum()),
    "drops": int(drops.sum()),
    "end_vs_close_mm": {"median": float(end_mm.median()), "max": float(end_mm.max()), "per_start": end_mm.tolist()},
    "end_vs_close_deg": {"median": float(end_deg.median()), "max": float(end_deg.max()), "per_start": end_deg.tolist()},
    "I4_max_hand_applied_torque_Nm": float(max_applied.max()),
    "I4_max_hand_projected_joint_force_Nm": float(max_proj.max()) if proj_ok else "n/a",
    "I4_projected_by_joint_Nm": dict(zip(spec.hand_joint_names, max_proj.max(0).values.tolist())) if proj_ok else None,
    "palm_rise_m": float((palm[-1, :, 2] - palm[k_lift, :, 2]).mean()),
}
s = torch.tensor(res["slip_mm_max_per_start"])
res["slip_mm_summary"] = {"median": float(s.median()), "max": float(s.max()), "mean": float(s.mean())}
out = Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
(out / "close_lift.json").write_text(json.dumps(res, indent=1))
npz = dict(plan)
npz.update(
    measured_block_pose=blk.cpu().numpy(), measured_palm_body_pose=palm.cpu().numpy(),
    measured_joint_pos=qpos[:, :, torch.tensor([lab.index(n) for n in canon])].cpu().numpy(),
    measured_pad_pos=pads.cpu().numpy(), palm_body=np.array(spec.palm_body_name),
    fingertip_links=np.array(spec.fingertip_link_names),
    slip_mm=dp.cpu().numpy() * 1e3, sim="isaacsim 5.1 / isaaclab 2.3.2 (PhysX), lane I",
)
Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(args.out_npz, **npz)
if frames:
    import imageio

    imageio.mimwrite(args.video, frames, fps=30, quality=8, macro_block_size=8)
print("CHECK held", res["held_15cm"], "of", N, "drops", res["drops"], flush=True)
print("CHECK end vs close mm", {k: v for k, v in res["end_vs_close_mm"].items() if k != "per_start"},
      "deg", {k: v for k, v in res["end_vs_close_deg"].items() if k != "per_start"}, flush=True)
print("CHECK slip mm (max per start)", [round(x, 1) for x in res["slip_mm_max_per_start"]], flush=True)
print("CHECK slip summary", res["slip_mm_summary"], flush=True)
print("CHECK rise m", [round(x, 3) for x in res["block_rise_m_per_start"]], flush=True)
print("CHECK I4 applied", res["I4_max_hand_applied_torque_Nm"], "projected", res["I4_max_hand_projected_joint_force_Nm"], flush=True)
print("CHECK done", flush=True)
sys.stdout.flush()
os._exit(0)
