"""T4 (Isaac): their play checkpoint on an object set, N first-episode trials (default 640 envs: >= 500 valid, decision 8).

    p2p_isaac <wt> p2p_tools/tasks/eval_play.py --set blocks --checkpoint <play model.pth> \
        --num-envs 640 --seed 42 --out D [--poselog D/poselog]

Their eval conventions (evaluation/eval_offline.py): deterministic policy, DR
off (EVAL_DR_OFF_OVERRIDES), each env's FIRST episode is one i.i.d. trial; the
success test is their keypoint rule held ``success_steps`` (10) steps in a
row, at the spec's eval tolerance 0.01 m (their target_success_tolerance).
Reported: first-goal success (>= 1 goal in the episode), mean goals per
episode, and the same excluding episodes that ended within 100 steps (their
"unstable init" filter). Env i gets pool entry i % pool size, so N envs see the
first N objects of the shuffled pool.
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
    ap.add_argument("--set", required=True, help="blocks | default")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--poselog", default=None, help="dir: env 0's first episode, for Blender")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    app = _isaac.boot(cameras=False)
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
    obs = player.env_reset(wrapped)

    n, dev = env.num_envs, env.device
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    first_len = torch.zeros(n, dtype=torch.long, device=dev)
    first_goals = torch.zeros(n, dtype=torch.long, device=dev)
    reasons = {}
    clip = _isaac.PoseLog(env, 0) if args.poselog else None
    t0 = time.time()
    step = 0
    while step < args.max_steps and not bool(done_once.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        if clip is not None and not bool(done_once[0]):
            clip.add()
        newly = dones.reshape(-1).to(dev).bool() & ~done_once
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            first_goals[ids] = env._prev_episode_successes[ids].long()
            first_len[ids] = step + 1
            for k, v in getattr(env, "_termination_reasons", {}).items():
                reasons[k] = reasons.get(k, 0) + int(v[ids].sum())
            done_once[ids] = True
        step += 1
    wall = time.time() - t0
    # A reached goal restarts their episode timer, so a few envs may still be in
    # their first episode at max_steps: count them at their current goals (a
    # lower bound) and report how many.
    unfinished = ~done_once
    first_goals[unfinished] = env._successes[unfinished].long()
    first_len[unfinished] = step
    counted = torch.ones_like(done_once)

    def stats(mask):
        m = int(mask.sum())
        if m == 0:
            return {"n": 0}
        g = first_goals[mask].float()
        return {
            "n": m,
            "first_goal_success": round(float((g >= 1).float().mean()), 4),
            "mean_goals_per_episode": round(float(g.mean()), 3),
            "median_goals": float(g.median()),
            "max_goals": int(g.max()),
        }

    valid = counted & (first_len >= args.min_episode_steps)
    res = {
        "set": args.set,
        "checkpoint": args.checkpoint,
        "num_envs": n,
        "seed": args.seed,
        "tolerance_m": args.tolerance,
        "episode_length_steps": int(env.max_episode_length),
        "finished_first_episode": int(done_once.sum()),
        "unfinished_at_max_steps": int(unfinished.sum()),
        "all": stats(counted),
        "excluding_short": stats(valid),
        "short_episodes": int((counted & ~valid).sum()),
        "termination_reasons_first_episode": reasons,
        "steps": step,
        "wall_s": round(wall, 1),
    }
    if clip is not None:
        res["poselog"] = clip.save(args.poselog, env._object_urdf_paths[int(env._object_asset_index_per_env[0])],
                                   camera_eye=(0.55, -0.7, 0.45), camera_lookat=(0.0, 0.0, 0.15),
                                   note=f"T4 play checkpoint on {args.set}, env 0 first episode")
        res["poselog_env0_goals"] = int(first_goals[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"T4_play_{args.set}.json").write_text(json.dumps(res, indent=2))
    _isaac.emit(res)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
