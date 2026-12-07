"""Lane CE, CE2: lane T's T4 play eval on many checkpoints of one Play run (ti/eval_play_multi.py's rule, the scene
built once), plus per first episode: whether the block was lifted, the distinct body-region contacts (all, and while
lifted) and the termination reason. The contact sensors run measuring only (contact_explorer.enabled, scale 0), so the
policy, rewards and physics are plain Play's.

T4's rule, unchanged: deterministic, DR off, each env's first episode one trial, goal = the keypoints within
--tolerance held 10 steps, episodes under --min-episode-steps dropped as unstable starts; before each checkpoint the
weights loaded, the player reset, torch seeded with --seed, every env reset.

    p2p_isaac <wt> ce/eval_play_ce.py --ckpts ckpts.txt --num-envs 640 --seed 42 --out-jsonl D/x.jsonl

--ckpts: lines "<path> <epoch> <hours> <env-steps>" (ti/list_ckpts.py). One JSON line per checkpoint (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ti"))
import _fl  # noqa: E402,F401  (lane T's helper, the hand's URDF from $TI_ROBOT_URDF)
from _fl import _isaac  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Isaacsimenvs-PlayFrankaLeap-Direct-v0")
    ap.add_argument("--set", default="blocks")
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    rows = []
    for ln in Path(args.ckpts).read_text().splitlines():
        if ln.strip():
            p, e, h, s = ln.split()[:4]
            rows.append((p, int(e), float(h), int(s)))
    out = Path(args.out_jsonl)
    done = set()
    if out.exists():
        for ln in out.read_text().splitlines():
            if ln.strip():
                done.add(json.loads(ln)["checkpoint"])
    rows = [r for r in rows if r[0] not in done]
    if not rows:
        print("EVAL_PLAY_CE nothing to do", flush=True)
        return 0

    t_boot = time.time()
    app = _isaac.boot(cameras=False)
    import torch
    from rl_games.torch_runner import _load_checkpoint_weights

    torch.manual_seed(args.seed)
    overrides = {
        "env.assets.object_set": args.set,
        "env.termination.success_tolerance": args.tolerance,
        "env.termination.target_success_tolerance": args.tolerance,
        "env.termination.eval_success_tolerance": args.tolerance,
        "env.termination.force_consecutive_near_goal_steps": True,
        "env.contact_explorer.enabled": True,
        "env.contact_explorer.scale": 0.0,
        "env.contact_explorer.gate": "none",
    }
    cfg = _isaac.load_cfg(args.task, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    env = _isaac.make_env(args.task, cfg, render=False)
    player, wrapped = _isaac.make_player(args.task, env, rows[0][0], args.num_envs)
    build_s = round(time.time() - t_boot, 1)
    print(f"EVAL_PLAY_CE built in {build_s} s; {len(rows)} checkpoints", flush=True)
    n, dev = env.num_envs, env.device

    for path, epoch, hours, steps in rows:
        t0 = time.time()
        player.set_weights(_load_checkpoint_weights(player, path))
        player.has_batch_dimension = True
        player.reset()
        torch.manual_seed(args.seed)
        obs = player.env_reset(wrapped)
        done_once = torch.zeros(n, dtype=torch.bool, device=dev)
        first_len = torch.zeros(n, dtype=torch.long, device=dev)
        first_goals = torch.zeros(n, dtype=torch.long, device=dev)
        lifted = torch.zeros(n, dtype=torch.bool, device=dev)
        d_all = torch.zeros(n, device=dev)
        d_lifted = torch.zeros(n, device=dev)
        fell = torch.zeros(n, dtype=torch.bool, device=dev)
        reasons: dict[str, int] = {}
        step = 0
        while step < args.max_steps and not bool(done_once.all()):
            action = player.get_action(obs, is_deterministic=True)
            obs, _r, dones, _i = player.env_step(wrapped, action)
            fin = env.extras["episode_final"]  # computed before the done envs were reset
            newly = dones.reshape(-1).to(dev).bool() & ~done_once
            ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
            if ids.numel():
                first_goals[ids] = env._prev_episode_successes[ids].long()
                first_len[ids] = step + 1
                lifted[ids] = fin["ce_lifted"][ids] > 0.5
                d_all[ids] = fin["ce_distinct_all"][ids]
                d_lifted[ids] = fin["ce_distinct_lifted"][ids]
                for k, v in getattr(env, "_termination_reasons", {}).items():
                    reasons[k] = reasons.get(k, 0) + int(v[ids].sum())
                    if "fall" in k:
                        fell[ids] |= v[ids].bool()
                done_once[ids] = True
            step += 1
        unfinished = ~done_once
        first_goals[unfinished] = env._successes[unfinished].long()
        first_len[unfinished] = step
        lifted[unfinished] = env._lifted_object[unfinished].bool()
        d_all[unfinished] = env._ce_seen_all[unfinished].sum(dim=(1, 2)).float()
        d_lifted[unfinished] = env._ce_seen_lifted[unfinished].sum(dim=(1, 2)).float()

        def stats(mask):
            m = int(mask.sum())
            if m == 0:
                return {"n": 0}
            g = first_goals[mask].float()
            return {
                "n": m,
                "first_goal_success": round(float((g >= 1).float().mean()), 4),
                "mean_goals_per_episode": round(float(g.mean()), 3),
                "max_goals": int(g.max()),
                "lifted": round(float(lifted[mask].float().mean()), 4),
                "fell": round(float(fell[mask].float().mean()), 4),
                "distinct_contacts_all": round(float(d_all[mask].mean()), 2),
                "distinct_contacts_lifted": round(float(d_lifted[mask].mean()), 2),
                "distinct_contacts_lifted_if_lifted": round(float(d_lifted[mask & lifted].mean()), 2)
                if bool((mask & lifted).any()) else None,
            }

        counted = torch.ones_like(done_once)
        valid = counted & (first_len >= args.min_episode_steps)
        res = {
            "checkpoint": path, "epoch": int(epoch), "hours": float(hours), "env_steps": int(steps),
            "set": args.set, "num_envs": n, "seed": args.seed, "tolerance_m": args.tolerance,
            "finished_first_episode": int(done_once.sum()), "unfinished_at_max_steps": int(unfinished.sum()),
            "all": stats(counted), "excluding_short": stats(valid), "short_episodes": int((counted & ~valid).sum()),
            "termination_reasons_first_episode": reasons, "steps": step, "wall_s": round(time.time() - t0, 1),
            "scene_build_s": build_s,
        }
        with open(out, "a") as f:
            f.write(json.dumps(res) + "\n")
        print("RESULT_JSON " + json.dumps(res), flush=True)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
