"""T4 (Isaac): their play checkpoint on an object set, N first-episode trials.

    p2p_isaac <wt> p2p_tools/tasks/eval_play.py --set blocks --checkpoint <play model.pth> \
        --num-envs 500 --seed 42 --out D [--clip D/clip.mp4]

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
    ap.add_argument("--num-envs", type=int, default=500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--clip", default=None, help="mp4 path: env 0's first episode")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    app = _isaac.boot(cameras=bool(args.clip))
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
    if args.clip:
        _isaac.set_camera(cfg, eye=(0.75, -0.75, 1.0), lookat=(0.0, 0.0, 0.6))
    env = _isaac.make_env(_isaac.PLAY_TASK, cfg, render=bool(args.clip))
    player, wrapped = _isaac.make_player(_isaac.PLAY_TASK, env, args.checkpoint, args.num_envs)
    obs = player.env_reset(wrapped)

    n, dev = env.num_envs, env.device
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    first_len = torch.zeros(n, dtype=torch.long, device=dev)
    first_goals = torch.zeros(n, dtype=torch.long, device=dev)
    reasons = {}
    clip = _isaac.Clip(Path(args.clip), fps=30) if args.clip else None
    t0 = time.time()
    step = 0
    while step < args.max_steps and not bool(done_once.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        if clip is not None and not bool(done_once[0]) and step % 2 == 0:
            clip.add(env)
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

    valid = done_once & (first_len >= args.min_episode_steps)
    res = {
        "set": args.set,
        "checkpoint": args.checkpoint,
        "num_envs": n,
        "seed": args.seed,
        "tolerance_m": args.tolerance,
        "episode_length_steps": int(env.max_episode_length),
        "finished_first_episode": int(done_once.sum()),
        "all": stats(done_once),
        "excluding_short": stats(valid),
        "short_episodes": int((done_once & ~valid).sum()),
        "termination_reasons_first_episode": reasons,
        "steps": step,
        "wall_s": round(wall, 1),
    }
    if clip is not None:
        res["clip"] = clip.save()
        res["clip_env0_goals"] = int(first_goals[0])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"T4_play_{args.set}.json").write_text(json.dumps(res, indent=2))
    _isaac.emit(res)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
