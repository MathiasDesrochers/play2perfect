"""Lane TI: a peek at a Play checkpoint for a clip. A few envs (T4's eval settings: DR off, deterministic, seed, goal
tolerance held 10 steps), one SAPG id for every env; every env's poses (robot bodies, the block, the goal) recorded
until its first episode ends or --max-steps; the env with the most goals (then the longest) is saved as a pose log
with the goal (rollout_0.npz gets goal_pos / goal_quat: evaluation/blender_render_rollout.py draws a see-through goal).

    TI_ROBOT_URDF=... TI_ROBOT_BASE=table p2p_isaac <wt> ti/peek_play.py --checkpoint <pth> --num-envs 16 --seed 42 \
        --sapg-id 0 --max-steps 1200 --out <dir>
Writes <dir>/peek.json (goals and ending per env) and <dir>/poselog/ (the chosen env).
"""
import argparse
import json
import sys
from pathlib import Path

import _fl  # noqa: F401,E402  (ti/: the Franka + LEAP tasks, the hand's URDF, base and cap from TI_ROBOT_*)
from _fl import _isaac  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--set", default="blocks")
    ap.add_argument("--num-envs", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--sapg-id", type=float, default=None, help="every env on this SAPG id (default: the player's)")
    ap.add_argument("--max-steps", type=int, default=1200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    app = _isaac.boot(cameras=False)
    import numpy as np
    import torch

    torch.manual_seed(args.seed)
    overrides = {
        "env.assets.object_set": args.set,
        "env.termination.success_tolerance": args.tolerance,
        "env.termination.target_success_tolerance": args.tolerance,
        "env.termination.eval_success_tolerance": args.tolerance,
        "env.termination.force_consecutive_near_goal_steps": True,
    }
    cfg = _isaac.load_cfg(_isaac.PLAY_TASK, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    env = _isaac.make_env(_isaac.PLAY_TASK, cfg, render=False)
    player, wrapped = _isaac.make_player(_isaac.PLAY_TASK, env, args.checkpoint, args.num_envs)
    if args.sapg_id is not None:
        e = player.intr_reward_coef_embd
        assert e is not None and e.shape[1] == 1
        player.intr_reward_coef_embd = torch.full_like(e, float(args.sapg_id))
    obs = player.env_reset(wrapped)

    n, dev = env.num_envs, env.device
    o = env.scene.env_origins
    rec = {k: [] for k in ("body_pos", "body_quat", "object_pos", "object_quat", "goal_pos", "goal_quat")}
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    end_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    goals = torch.zeros(n, dtype=torch.long, device=dev)
    ending = ["running"] * n
    step = 0
    while step < args.max_steps and not bool(done_once.all()):
        rec["body_pos"].append((env.robot.data.body_pos_w - o[:, None, :]).cpu().numpy().copy())
        rec["body_quat"].append(env.robot.data.body_quat_w.cpu().numpy().copy())
        rec["object_pos"].append((env.object.data.root_pos_w - o).cpu().numpy().copy())
        rec["object_quat"].append(env.object.data.root_quat_w.cpu().numpy().copy())
        rec["goal_pos"].append((env.goal_viz.data.root_pos_w - o).cpu().numpy().copy())
        rec["goal_quat"].append(env.goal_viz.data.root_quat_w.cpu().numpy().copy())
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        newly = dones.reshape(-1).to(dev).bool() & ~done_once
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            goals[ids] = env._prev_episode_successes[ids].long()
            end_step[ids] = step + 1
            for k, v in getattr(env, "_termination_reasons", {}).items():
                for i in ids.tolist():
                    if bool(v[i]):
                        ending[i] = k
            done_once[ids] = True
        step += 1
    running = ~done_once
    goals[running] = env._successes[running].long()
    end_step[running] = step
    g, L = goals.cpu().tolist(), end_step.cpu().tolist()
    best = max(range(n), key=lambda i: (g[i], L[i]))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    clip = _isaac.PoseLog(env, best)
    clip.rec = {k: [a[s][best] for s in range(L[best])] for k, a in rec.items()}
    obj_urdf = env._object_urdf_paths[int(env._object_asset_index_per_env[best])]
    clip.save(out / "poselog", obj_urdf, camera_eye=(0.55, -0.7, 0.45), camera_lookat=(0.0, 0.0, 0.15),
              note=f"lane TI peek: env {best} of {n}, first episode, SAPG id {args.sapg_id}, {g[best]} goals, {L[best]} steps")
    res = {"checkpoint": args.checkpoint, "num_envs": n, "seed": args.seed, "tolerance_m": args.tolerance,
           "sapg_id": args.sapg_id, "steps": step, "goals_per_env": g, "steps_per_env": L, "ending_per_env": ending,
           "chosen_env": best, "chosen_goals": g[best], "chosen_steps": L[best],
           "mean_goals": round(float(np.mean(g)), 3), "poselog": str(out / "poselog")}
    (out / "peek.json").write_text(json.dumps(res, indent=1))
    _isaac.emit(res)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
