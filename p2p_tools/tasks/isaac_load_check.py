"""T3 (Isaac): the new objects load with their own mass and rest right after a drop.

One Kit process per call (Kit can't rebuild a different env in one process):

    # Play env, the block set (or their set, for comparison)
    p2p_isaac <wt> p2p_tools/tasks/isaac_load_check.py --set blocks --num-envs 64 --out D
    # PreciseAssembly env, one new problem
    p2p_isaac <wt> p2p_tools/tasks/isaac_load_check.py --problem flipblock.tol4mm --num-envs 16 --out D

What it does, robot held still at its reset pose the whole time (no policy):
1. masses (and inertia diagonals) read back from PhysX vs the URDF's;
2. (problems) the env's own start: where reset puts the object (flipblock:
   step up, height above the table) and that the fixture sits on the table;
3. a drop: each object placed at a random orientation 2 cm clear of the table,
   on a free spot of the table away from the hand and the fixture, then 3 s of
   physics; rest height = centre above the table top vs half the box's vertical
   extent at its final orientation (sink, mm), and over the last 0.5 s the
   position range (mm) and peak speed (jitter);
4. stills of a few envs at the end.
"""

from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isaac  # noqa: E402


def urdf_mass_inertia(path):
    root = ET.parse(str(path)).getroot()
    m = float(root.find("link/inertial/mass").get("value"))
    i = root.find("link/inertial/inertia").attrib
    return m, (float(i["ixx"]), float(i["iyy"]), float(i["izz"]))


def urdf_xy_half_diag(path):
    root = ET.parse(str(path)).getroot()
    lo, hi = [1e9, 1e9], [-1e9, -1e9]
    for col in root.findall("link/collision"):
        c = [float(v) for v in col.find("origin").get("xyz").split()]
        s = [float(v) for v in col.find("geometry/box").get("size").split()]
        for k in range(2):
            lo[k] = min(lo[k], c[k] - s[k] / 2)
            hi[k] = max(hi[k], c[k] + s[k] / 2)
    return 0.5 * ((hi[0] - lo[0]) ** 2 + (hi[1] - lo[1]) ** 2) ** 0.5


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help="Play object set: blocks | default")
    ap.add_argument("--problem", default=None, help="PreciseAssembly problem name")
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--settle-s", type=float, default=3.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    tag = args.problem or f"play_{args.set}"

    app = _isaac.boot(cameras=False)
    import torch
    from isaaclab.utils.math import quat_from_angle_axis, random_orientation

    torch.manual_seed(args.seed)
    if args.problem:
        task = _isaac.PA_TASK
        overrides = {"env.precise_assembly.problem": args.problem}
    else:
        task = _isaac.PLAY_TASK
        overrides = {"env.assets.object_set": args.set}
    cfg = _isaac.load_cfg(task, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    if args.problem:
        cfg.precise_assembly.random_goal_fraction = 0.0
    env = _isaac.make_env(task, cfg, render=False)
    env.reset()
    dev = env.device
    n = env.num_envs
    res = {"tag": tag, "task": task, "num_envs": n, "seed": args.seed}

    # --- 1. masses read back --------------------------------------------------
    masses = env.object.root_physx_view.get_masses().reshape(n, -1)[:, 0].cpu()
    inertias = env.object.root_physx_view.get_inertias().reshape(n, -1)[:, [0, 4, 8]].cpu()
    if args.problem:
        urdfs = [env._pih_object_urdf_abs] * n
    else:
        idx = env._object_asset_index_per_env.cpu().tolist()
        urdfs = [env._object_urdf_paths[i] for i in idx]
    um = torch.tensor([urdf_mass_inertia(u)[0] for u in urdfs])
    ui = torch.tensor([urdf_mass_inertia(u)[1] for u in urdfs])
    res["mass"] = {
        "physx_g": [round(float(masses.min()) * 1000, 2), round(float(masses.max()) * 1000, 2)],
        "urdf_g": [round(float(um.min()) * 1000, 2), round(float(um.max()) * 1000, 2)],
        "max_abs_diff_g": round(float((masses - um).abs().max()) * 1000, 4),
        "any_1kg_fallback": bool(((masses - 1.0).abs() < 1e-6).any()),
        "inertia_max_rel_diff": float(((inertias - ui).abs() / ui.clamp_min(1e-12)).max()),
    }
    print("[mass]", res["mass"], flush=True)

    origins = env.scene.env_origins
    table_top = env._table_z_per_env + env._table_half_height  # env-local z
    size = env._object_scale_per_env * env.cfg.reward.object_base_size  # (n,3) metric bbox
    targets = env._cur_targets.clone()
    # Corners of the object's collision boxes in its frame (the stepped block
    # isn't its bounding box): rest height = its lowest corner above the table.
    if args.problem:
        corners = _isaac.box_corners_local(env._pih_object_urdf_abs)
    else:
        import itertools
        sg = torch.tensor(list(itertools.product((-0.5, 0.5), repeat=3)), device=dev)
        corners = sg.unsqueeze(0) * size.unsqueeze(1)  # (n, 8, 3)

    log = _isaac.PoseLog(env, 0)
    nstep = [0]

    def hold_and_step(steps, render_last=False):
        for _ in range(steps):
            env.robot.set_joint_position_target(targets)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(dt=env.physics_dt)
            nstep[0] += 1
            if nstep[0] % 2 == 0:  # 60 Hz pose log of env 0 for the Blender still/clip
                log.add()

    # --- 2. the env's own start (problems) -------------------------------------
    if args.problem:
        pos = env.object.data.root_pos_w - origins
        q = env.object.data.root_quat_w
        from isaaclab.utils.math import matrix_from_quat

        up = matrix_from_quat(q)[:, 2, 2]  # body z . world z
        hole_z = env.hole.data.root_pos_w[:, 2] - origins[:, 2]
        start = {
            "start_height_above_table_mm": [round(float(v) * 1000, 2) for v in ((pos[:, 2] - table_top).min(), (pos[:, 2] - table_top).max())],
            "body_z_dot_world_z": [round(float(up.min()), 4), round(float(up.max()), 4)],
            "fixture_z_minus_table_top_mm": round(float((hole_z - table_top).abs().max()) * 1000, 3),
            "fixture_xy_local": [[round(float(v), 3) for v in env.hole_pos[i, :2]] for i in range(min(n, 4))],
        }
        hold_and_step(int(round(2.0 / env.physics_dt)))
        pos2 = env.object.data.root_pos_w - origins
        q2 = env.object.data.root_quat_w
        low = _isaac.lowest_point_z(pos2, q2, corners) - table_top
        on_tab = (pos2[:, :2].abs() < torch.tensor([0.2375, 0.2], device=dev)).all(-1)
        start["after_2s_lowest_point_above_table_mm"] = [
            round(float(v) * 1000, 2) for v in (low[on_tab].min(), low[on_tab].max())
        ]
        start["after_2s_on_table"] = int(on_tab.sum())
        start["start_no_spot_envs"] = int(getattr(env, "_p2p_start_no_spot", -1))
        start["after_2s_body_z_dot_world_z"] = [round(float(v), 4) for v in (matrix_from_quat(q2)[:, 2, 2].min(), matrix_from_quat(q2)[:, 2, 2].max())]
        start["after_2s_fixture_moved_mm"] = round(float((env.hole.data.root_pos_w[:, 2] - origins[:, 2] - hole_z).abs().max()) * 1000, 4)
        res["env_start"] = start
        print("[env_start]", start, flush=True)

    # --- 3. drop test -----------------------------------------------------------
    ft = env.robot.data.body_pos_w[:, env._fingertip_body_ids, :2].mean(1) - origins[:, :2]
    obj_half_diag = 0.5 * size.norm(dim=-1)
    if args.problem:
        hole_xy = env.hole_pos[:, :2]
        fix_r = urdf_xy_half_diag(env._pih_receptive_urdf_abs)
    spots = torch.zeros(n, 2, device=dev)
    ok = torch.zeros(n, dtype=torch.bool, device=dev)
    for _ in range(400):
        cand = torch.stack(
            (torch.empty(n, device=dev).uniform_(-0.17, 0.17), torch.empty(n, device=dev).uniform_(-0.14, 0.14)), -1
        )
        good = (cand - ft).norm(dim=-1) > 0.16
        if args.problem:
            good &= (cand - hole_xy).norm(dim=-1) > fix_r + obj_half_diag + 0.01
        take = good & ~ok
        spots[take] = cand[take]
        ok |= take
        if bool(ok.all()):
            break
    quat = random_orientation(n, device=dev)
    z = table_top + obj_half_diag + 0.02
    pose = torch.cat([torch.cat([spots, z.unsqueeze(-1)], -1) + origins, quat], -1)
    env.object.write_root_pose_to_sim(pose)
    env.object.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
    total = int(round(args.settle_s / env.physics_dt))
    tail = int(round(0.5 / env.physics_dt))
    hold_and_step(total - tail)
    zs, ps, speed = [], [], torch.zeros(n, device=dev)
    for k in range(tail):
        hold_and_step(1, render_last=(k == tail - 1))
        p = env.object.data.root_pos_w - origins
        ps.append(p.clone())
        speed = torch.maximum(speed, env.object.data.root_lin_vel_w.norm(dim=-1))
    P = torch.stack(ps)  # (tail, n, 3)
    rng = (P.max(0).values - P.min(0).values).norm(dim=-1)
    q = env.object.data.root_quat_w
    rest = _isaac.lowest_point_z(P[-1], q, corners) - table_top  # >0 floating, <0 sunk
    on_table = (P[-1, :, :2].abs() < torch.tensor([0.2375, 0.2], device=dev)).all(-1)
    res["drop"] = {
        "placed_away_from_hand_and_fixture": int(ok.sum()),
        "settle_s": args.settle_s,
        "on_table": int(on_table.sum()),
        "lowest_point_above_table_mm": {
            "min": round(float(rest[on_table].min()) * 1000, 2),
            "max": round(float(rest[on_table].max()) * 1000, 2),
            "mean": round(float(rest[on_table].mean()) * 1000, 3),
        },
        "sunk_more_than_1mm": int((rest[on_table] < -0.001).sum()),
        "last_0p5s_position_range_mm": {"max": round(float(rng.max()) * 1000, 3), "mean": round(float(rng.mean()) * 1000, 4)},
        "last_0p5s_peak_speed_mm_s": {"max": round(float(speed.max()) * 1000, 3)},
        "jittering_over_1mm": int((rng > 0.001).sum()),
    }
    print("[drop]", res["drop"], flush=True)

    # --- 4. env 0's poses through it all, for a Blender still/clip -------------
    fix_urdf = env._pih_receptive_urdf_abs if args.problem else None
    fix_pos = (env.hole_pos[0]).tolist() if args.problem else None
    res["poselog"] = log.save(out / f"poselog_T3_{tag}", urdfs[0], fix_urdf, fix_pos,
                              note=f"T3 {tag}: env start settle (problems) then drop, robot held")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"T3_{tag}.json").write_text(json.dumps(res, indent=2))
    _isaac.emit(res)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
