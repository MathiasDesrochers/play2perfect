"""T5 (Isaac): a PreciseAssembly checkpoint on one problem, N first-episode trials.

    p2p_isaac <wt> p2p_tools/tasks/eval_task.py --problem bigpeg.tol10mm --checkpoint <model.pth> \
        --num-envs 640 --seed 42 --out D [--poselog D/poselog_T5] [--tag name]

Their offline eval's rule (evaluation/eval_offline.py): deterministic, DR off,
each env's first episode one trial; success = every subgoal reached
(pre-insert, then final, within the problem's insertion tolerance); episodes
ending within 100 steps dropped as unstable starts (decision 8: >= 500 valid of
640). Also reported (spec section 5, not part of success): the seated depth,
how far the object's lowest point got below the fixture's rim, mm (max over the
episode, successful episodes).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isaac  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--block-size", type=int, default=None, help="SAPG expl_coef_block_size (unused by the player)")
    ap.add_argument("--over-hole-mm", type=float, default=25.0, help="seated depth only within this xy radius of the fixture axis")
    ap.add_argument("--poselog", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    app = _isaac.boot(cameras=False)
    import torch

    torch.manual_seed(args.seed)
    overrides = {
        "env.precise_assembly.problem": args.problem,
        "env.precise_assembly.goal_mode": "preInsertAndFinal",
        "env.precise_assembly.random_goal_fraction": 0.0,
        "env.precise_assembly.retract_success_tolerance": 0.005,
        "env.termination.force_consecutive_near_goal_steps": True,
    }
    cfg = _isaac.load_cfg(_isaac.PA_TASK, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    env = _isaac.make_env(_isaac.PA_TASK, cfg, render=False)
    player, wrapped = _isaac.make_player(_isaac.PA_TASK, env, args.checkpoint, args.num_envs)
    obs = player.env_reset(wrapped)
    n, dev = env.num_envs, env.device
    origins = env.scene.env_origins

    corners = torch.tensor(_isaac.box_corners_local(env._pih_object_urdf_abs), device=dev)
    import xml.etree.ElementTree as ET

    rim = max(
        float(c.find("origin").get("xyz").split()[2]) + float(c.find("geometry/box").get("size").split()[2]) / 2
        for c in ET.parse(env._pih_receptive_urdf_abs).getroot().iter("collision")
    )

    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    first_len = torch.zeros(n, dtype=torch.long, device=dev)
    full = torch.zeros(n, dtype=torch.bool, device=dev)
    ratio = torch.zeros(n, device=dev)
    depth = torch.full((n,), -1.0, device=dev)  # max depth below the rim, m
    log = _isaac.PoseLog(env, 0) if args.poselog else None
    if log is not None:
        log.add()
    t0 = time.time()
    step = 0
    while step < args.max_steps and not bool(done_once.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done_once & ~dones
        low = _isaac.lowest_point_z(env.object.data.root_pos_w - origins, env.object.data.root_quat_w, corners)
        rim_z = env.hole_pos[:, 2] + rim
        # seated depth counts only while the object is over the opening (its centre within
        # --over-hole-mm of the fixture axis in xy): a peg lying on the table beside the hole
        # (60 mm below the rim) or fallen off it is not inserted
        obj_xy = (env.object.data.root_pos_w - origins)[:, :2]
        over = torch.linalg.norm(obj_xy - env.hole_pos[:, :2], dim=1) < args.over_hole_mm / 1000.0
        depth = torch.where(live & over, torch.maximum(depth, rim_z - low), depth)
        if log is not None and not bool(done_once[0]) and not bool(dones[0]):
            log.add()
        newly = dones & ~done_once
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            succ = env._prev_episode_successes[ids]
            maxg = env.prev_episode_env_max_goals[ids].clamp_min(1)
            first_len[ids] = step + 1
            full[ids] = succ >= env.prev_episode_env_max_goals[ids]
            ratio[ids] = (succ.float() / maxg.float()).clamp(0, 1)
            done_once[ids] = True
        step += 1
    valid = done_once & (first_len >= args.min_episode_steps)
    nv = int(valid.sum())
    dsucc = depth[valid & full]
    res = {
        "problem": args.problem,
        "checkpoint": args.checkpoint,
        "num_envs": n,
        "seed": args.seed,
        "finished_first_episode": int(done_once.sum()),
        "valid": nv,
        "unstable_init_dropped": int((done_once & ~valid).sum()),
        "success_rate": round(float(full[valid].float().mean()), 4) if nv else None,
        "mean_goal_ratio": round(float(ratio[valid].mean()), 4) if nv else None,
        "insertion_tolerance_m": float(env.cfg.precise_assembly.insertion_success_tolerance),
        "seated_depth_rule": f"max over the episode of rim height - object lowest point, only while the object centre is within {args.over_hole_mm} mm of the fixture axis (xy)",
        "seated_depth_mm_successful": (
            {"mean": round(float(dsucc.mean()) * 1000, 1), "min": round(float(dsucc.min()) * 1000, 1),
             "max": round(float(dsucc.max()) * 1000, 1)} if dsucc.numel() else None
        ),
        "steps": step,
        "wall_s": round(time.time() - t0, 1),
    }
    if log is not None:
        res["poselog"] = log.save(args.poselog, env._pih_object_urdf_abs, env._pih_receptive_urdf_abs,
                                  env.hole_pos[0].tolist(), note=f"T5 {args.problem} {Path(args.checkpoint).name}, env 0")
        res["poselog_env0_success"] = bool(full[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"T5_eval_{args.tag or args.problem}.json").write_text(json.dumps(res, indent=2))
    _isaac.emit(res)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
