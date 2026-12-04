"""T6 (Isaac): task 2's success test on scripted placements, and their play policy trying it.

    # A: scripted placements (robot held still, no policy)
    p2p_isaac <wt> p2p_tools/tasks/isaac_flip_scoring.py --mode scripted --num-envs 16 --out D --poselog D/poselog_T6
    # B: their play checkpoint on flipblock.tol4mm (not trained on it)
    p2p_isaac <wt> p2p_tools/tasks/isaac_flip_scoring.py --mode policy --checkpoint <play model.pth> \
        --num-envs 64 --out D --poselog D/poselog_T8

A: the env's own success logic (goal_mode finalGoalOnly, so the final pose is
the only goal; force_consecutive_near_goal_steps, as their eval), env.step with
the robot's targets frozen (``_replay_target_lab_order``). Phase 1: every block
set step down at the goal in its pocket (1 mm up, then let fall) for 1 s.
Phase 2 (after a reset): step up resting in the recess, half at yaw 0 and half
at yaw 180, for 1 s. Pass = the success counter moves in phase 1 in every env
and never in phase 2.

B: the PreciseAssembly env (preInsertAndFinal) with their Stage-1 play
checkpoint, deterministic; one episode per env. Reported: goals reached, and
whether the block ever turned over (body z . world z < -0.9) and when.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _isaac  # noqa: E402

PROBLEM = "flipblock.tol4mm"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("scripted", "policy"), required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--poselog", default=None, help="dir prefix: env 0 pose logs for Blender")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    app = _isaac.boot(cameras=False)
    import torch
    from isaaclab.utils.math import combine_frame_transforms, matrix_from_quat, quat_from_angle_axis

    torch.manual_seed(args.seed)
    goal_mode = "finalGoalOnly" if args.mode == "scripted" else "preInsertAndFinal"
    overrides = {
        "env.precise_assembly.problem": PROBLEM,
        "env.precise_assembly.goal_mode": goal_mode,
        "env.precise_assembly.random_goal_fraction": 0.0,
        "env.termination.force_consecutive_near_goal_steps": True,
    }
    cfg = _isaac.load_cfg(_isaac.PA_TASK, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    env = _isaac.make_env(_isaac.PA_TASK, cfg, render=False)
    n, dev = env.num_envs, env.device
    origins = env.scene.env_origins
    res = {"mode": args.mode, "problem": PROBLEM, "num_envs": n, "seed": args.seed, "goal_mode": goal_mode}

    if args.mode == "scripted":
        from evaluation.problems import PROBLEM_REGISTRY

        prob = PROBLEM_REGISTRY[PROBLEM]
        final = torch.tensor(prob.final_insert_pose_rel_receptive, device=dev)
        final_q_wxyz = torch.cat([final[6:7], final[3:6]])
        zero_act = torch.zeros(n, env.cfg.action_space, device=dev)

        def place_and_run(rel_pos, rel_q_wxyz, label, steps=60):
            env.reset()
            env._replay_target_lab_order = env._cur_targets.clone()
            env._prev_episode_successes[:] = 0
            hole_p = env.hole_pos + origins
            hole_q = env.hole_quat_wxyz
            p, q = combine_frame_transforms(hole_p, hole_q, rel_pos, rel_q_wxyz)
            env.object.write_root_pose_to_sim(torch.cat([p, q], -1))
            env.object.write_root_velocity_to_sim(torch.zeros(n, 6, device=dev))
            log = _isaac.PoseLog(env, 0) if args.poselog else None
            if log is not None:
                log.add()
            succ_max = torch.zeros(n, dtype=torch.long, device=dev)
            kp_min = torch.full((n,), 1e9, device=dev)
            first_success = torch.full((n,), -1, dtype=torch.long, device=dev)
            done_any = torch.zeros(n, dtype=torch.bool, device=dev)
            p_last = p.clone()
            up_last = torch.ones(n, device=dev)
            for k in range(steps):
                _o, _r, term, trunc, _x = env.step(zero_act)
                done = (term | trunc).bool()
                # A success can end the episode in the same step (their retract rule:
                # the hand is already away), and the auto-reset zeroes _successes;
                # the env keeps the finished episode's count in _prev_episode_successes.
                s_now = torch.where(done, env._prev_episode_successes.long(), env._successes.long())
                s_now = torch.where(done_any, torch.zeros_like(s_now), s_now)
                newly = (s_now >= 1) & (first_success < 0)
                first_success[newly] = k + 1
                succ_max = torch.maximum(succ_max, s_now)
                kp_min = torch.where(done_any, kp_min, torch.minimum(kp_min, env._keypoints_max_dist))
                live = ~(done_any | done)
                p_last = torch.where(live.unsqueeze(-1), env.object.data.root_pos_w, p_last)
                up_last = torch.where(live, matrix_from_quat(env.object.data.root_quat_w)[:, 2, 2], up_last)
                done_any |= done
                if log is not None and not bool(done_any[0]):
                    log.add()
            moved = ((p_last - p).norm(dim=-1))  # up to each env's episode end
            up = up_last
            if log is not None:
                res.setdefault("poselogs", []).append(log.save(
                    f"{args.poselog}_{label}", env._pih_object_urdf_abs, env._pih_receptive_urdf_abs,
                    env.hole_pos[0].tolist(), camera_eye=(0.32, -0.38, 0.28), camera_lookat=(0.0, 0.0, 0.03),
                    note=f"T6 scripted {label}, env 0, robot held"))
            return {
                "label": label,
                "envs_with_success": int((succ_max >= 1).sum()),
                "first_success_step": [int(first_success.max()), int(first_success.min())] if bool((first_success >= 0).any()) else None,
                "episodes_ended": int(done_any.sum()),
                "of": n,
                "min_keypoint_dist_mm": [round(float(kp_min.min()) * 1000, 2), round(float(kp_min.max()) * 1000, 2)],
                "tolerance_mm": round(float(env._keypoint_success_tolerance_m()[0]) * 1000, 2),
                "settled_displacement_mm": round(float(moved.max()) * 1000, 2),
                "body_z_dot_world_z_end": [round(float(up.min()), 3), round(float(up.max()), 3)],
            }

        # Phase 1: step down at the goal, 1 mm up.
        rel_p = final[:3].unsqueeze(0).expand(n, -1).clone()
        rel_p[:, 2] += 0.001
        rel_q = final_q_wxyz.unsqueeze(0).expand(n, -1).contiguous()
        a = place_and_run(rel_p, rel_q, "step_down_at_goal")
        # Phase 2: step up resting on the recess floor (30 mm below the top), yaw 0 / 180.
        rel_p2 = torch.zeros(n, 3, device=dev)
        rel_p2[:, 2] = 0.030 + 0.025 + 0.001
        yaw = torch.where(torch.arange(n, device=dev) % 2 == 0, 0.0, math.pi)
        rel_q2 = quat_from_angle_axis(yaw, torch.tensor([0.0, 0.0, 1.0], device=dev).expand(n, -1))
        b = place_and_run(rel_p2, rel_q2, "step_up_in_recess_yaw0_and_180")
        res["phases"] = [a, b]
        res["pass"] = bool(a["envs_with_success"] == n and b["envs_with_success"] == 0)
    else:
        player, wrapped = _isaac.make_player(_isaac.PA_TASK, env, args.checkpoint, n)
        obs = player.env_reset(wrapped)
        done_once = torch.zeros(n, dtype=torch.bool, device=dev)
        goals = torch.zeros(n, dtype=torch.long, device=dev)
        flipped = torch.zeros(n, dtype=torch.bool, device=dev)
        flip_step = torch.full((n,), -1, dtype=torch.long, device=dev)
        lifted = torch.zeros(n, dtype=torch.bool, device=dev)
        min_up = torch.ones(n, device=dev)
        up_trace0 = []
        log = _isaac.PoseLog(env, 0) if args.poselog else None
        step = 0
        while step < 1500 and not bool(done_once.all()):
            action = player.get_action(obs, is_deterministic=True)
            obs, _r, dones, _i = player.env_step(wrapped, action)
            up = matrix_from_quat(env.object.data.root_quat_w)[:, 2, 2]
            live = ~done_once
            min_up = torch.where(live, torch.minimum(min_up, up), min_up)
            newly_flip = live & (up < -0.9) & ~flipped
            flip_step[newly_flip] = step
            flipped |= newly_flip
            lifted |= live & env._lifted_object
            if not bool(done_once[0]):
                up_trace0.append(round(float(up[0]), 3))
                if log is not None:
                    log.add()
            newly = dones.reshape(-1).to(dev).bool() & ~done_once
            ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
            if ids.numel():
                goals[ids] = env._prev_episode_successes[ids].long()
                done_once[ids] = True
            step += 1
        res.update(
            checkpoint=args.checkpoint,
            episodes=int(done_once.sum()),
            goals_hist={str(k): int((goals == k).sum()) for k in range(0, 3)},
            full_success=int((goals >= 2).sum()),
            ever_lifted=int(lifted.sum()),
            ever_flipped_over=int(flipped.sum()),
            env0={
                "goals": int(goals[0]),
                "flipped": bool(flipped[0]),
                "flip_step": int(flip_step[0]),
                "min_body_z_dot_world_z": round(float(min_up[0]), 3),
                "up_trace_every_30_steps": up_trace0[::30],
            },
        )
    if args.mode == "policy" and log is not None:
        res["poselog"] = log.save(f"{args.poselog}_policy", env._pih_object_urdf_abs, env._pih_receptive_urdf_abs,
                                  env.hole_pos[0].tolist(), camera_eye=(0.5, -0.6, 0.4), camera_lookat=(0.0, 0.0, 0.1),
                                  note="T8 their play checkpoint on flipblock.tol4mm, env 0 first episode")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"T6_{args.mode}.json").write_text(json.dumps(res, indent=2))
    _isaac.emit(res)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
