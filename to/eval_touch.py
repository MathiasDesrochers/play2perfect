"""Lane TO: lane T's T4 Play eval (as ti/eval_play_multi.py) on Play checkpoints, with the touch inputs and lane TO's
measures: lift, drops, goals, how often the thumb sits at its top, and the touch sensors' own checks.

Same rule as ti/eval_play_multi.py (lane TI, T4's): deterministic, DR off, each env's first episode one trial, goal =
the object's keypoints within --tolerance held 10 steps, episodes under --min-episode-steps dropped as unstable starts,
the scene built once, each checkpoint seeded alike. Added, over each env's first episode:
  * lift: the episode's lifted latch (Play's: the block raised 10 cm) ever on; drops: first episodes ended by "fall"
    (the block under z = 0.1 m, on the floor);
  * thumb at its top: the share of steps with th_cmc within 0.01 rad of its upper limit (read from PhysX); hand joints
    at a limit: the share of (step, hand joint) within 0.01 rad of either limit;
  * with --touch on: the clean sensor values (env._to_last_force, env._to_last_effort) against the scene: while the
    block is held (raised >= 5 cm above its start), the share of steps with >= 1 and >= 2 bodies over 0.1 N and the
    median total force; while every pad is > 0.15 m from the block's centre, the share with any force > 0.1 N
    (phantom contacts, should be 0); |effort| and the share of hand joints at the cap with and without contact; and
    the actor's readings (finite, in range, the skin on its 8 levels).

--policy-obs plain (TO1's probe): the env is built with the touch inputs but the policy sees only the plain fields
(they come first), so a checkpoint trained without touch (lane TI's) drives the hand while the sensors are read.

    p2p_isaac <wt> to/eval_touch.py --ckpts ckpts.txt --touch both --num-envs 640 --seed 42 --out-jsonl D/x.jsonl

--ckpts: lines "<path> [<epoch> <hours> <env-steps>]" (ti/list_ckpts.py). One JSON line per checkpoint (resumable).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ti"))
import _fl  # noqa: E402,F401  (lane T's helper on the Franka + LEAP tasks, the hand's URDF from $TI_ROBOT_URDF)
from _fl import _isaac  # noqa: E402

TOUCH = {"none": (False, False), "effort": (True, False), "contact": (False, True), "both": (True, True)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Isaacsimenvs-PlayFrankaLeap-Direct-v0")
    ap.add_argument("--set", default="blocks")
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--touch", choices=sorted(TOUCH), default="none")
    ap.add_argument("--policy-obs", choices=("full", "plain"), default="full")
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tolerance", type=float, default=0.01)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=10000)
    ap.add_argument("--env-override", action="append", default=[], help="k=v, e.g. env.assets.robot_urdf=...")
    ap.add_argument("--out-jsonl", required=True)
    args = ap.parse_args()

    rows = [ln.split() for ln in Path(args.ckpts).read_text().splitlines() if ln.strip() and not ln.startswith("#")]
    rows = [(r + ["-1", "-1", "-1"])[:4] for r in rows]
    out = Path(args.out_jsonl)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        for ln in out.read_text().splitlines():
            try:
                done.add(json.loads(ln)["checkpoint"])
            except Exception:  # noqa: BLE001
                pass
    rows = [r for r in rows if r[0] not in done]
    if not rows:
        print("nothing to evaluate")
        return 0

    t_boot = time.time()
    app = _isaac.boot(cameras=False)
    import gymnasium as gym
    import torch
    from rl_games.torch_runner import _load_checkpoint_weights

    torch.manual_seed(args.seed)
    eff_on, con_on = TOUCH[args.touch]
    overrides = {
        "env.assets.object_set": args.set,
        "env.termination.success_tolerance": args.tolerance,
        "env.termination.target_success_tolerance": args.tolerance,
        "env.termination.eval_success_tolerance": args.tolerance,
        "env.termination.force_consecutive_near_goal_steps": True,
        "env.touch_obs.effort": eff_on,
        "env.touch_obs.contact": con_on,
    }
    for kv in args.env_override:
        k, v = kv.split("=", 1)
        overrides[k] = v
    cfg = _isaac.load_cfg(args.task, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    env = _isaac.make_env(args.task, cfg, render=False)

    # The plain fields' sizes (they come first in both lists).
    from isaacsimenvs.tasks.play.utils.obs_utils import compute_obs_dim

    spec = env.robot_spec
    plain_obs = [f for f in env.cfg.obs.obs_list if f not in ("hand_effort", "touch_force")]
    plain_state = [f for f in env.cfg.obs.state_list if f not in ("hand_effort", "touch_force")]
    n_plain = compute_obs_dim(plain_obs, spec.num_joints, spec.num_fingertips)
    n_plain_state = compute_obs_dim(plain_state, spec.num_joints, spec.num_fingertips)
    n_full = env.single_observation_space["policy"].shape[0]
    if args.policy_obs == "plain":
        env.single_observation_space["policy"] = gym.spaces.Box(-float("inf"), float("inf"), (n_plain,))
        env.single_observation_space["critic"] = gym.spaces.Box(-float("inf"), float("inf"), (n_plain_state,))
    n_pol = n_plain if args.policy_obs == "plain" else n_full
    print(f"EVAL_TOUCH obs: full {n_full}, plain {n_plain}, the policy sees {n_pol}; touch {args.touch}", flush=True)

    player, wrapped = _isaac.make_player(args.task, env, rows[0][0], args.num_envs)
    build_s = round(time.time() - t_boot, 1)
    print(f"EVAL_TOUCH built in {build_s} s; {len(rows)} checkpoints", flush=True)
    n, dev = env.num_envs, env.device

    rob = env.robot
    th = rob.find_joints("th_cmc")[0][0]
    hand_ids = rob.find_joints(list(spec.hand_joint_names), preserve_order=True)[0]
    n_hand = len(hand_ids)
    lim = rob.data.joint_pos_limits  # (N, J, 2)
    th_hi = lim[:, th, 1]
    h_lo, h_hi = lim[:, hand_ids, 0], lim[:, hand_ids, 1]
    origins = env.scene.env_origins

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
        lifted_ever = torch.zeros(n, dtype=torch.bool, device=dev)
        z0 = (env.object.data.root_pos_w[:, 2] - origins[:, 2]).clone()
        acc = {k: torch.zeros((), device=dev, dtype=torch.float64) for k in (
            "steps", "thumb_top", "hand_at_limit",
            "held", "held_ge1", "held_ge2", "far", "far_any", "contact_steps", "free_steps",
            "eff_abs_contact", "eff_abs_free", "eff_cap_contact", "eff_cap_free",
        )}
        held_force = []
        actor_bad = 0
        actor_min, actor_max = float("inf"), float("-inf")
        skin_off_level = 0
        reasons: dict[str, int] = {}
        step = 0
        while step < args.max_steps and not bool(done_once.all()):
            o = obs["obs"] if isinstance(obs, dict) else obs
            # SAPG's player appends its block-id column(s) after the env's observation (rl_games player.py): keep them
            # after the plain fields when the policy sees only those.
            pol_in = torch.cat([o[:, :n_plain], o[:, n_full:]], dim=1) if args.policy_obs == "plain" else o
            action = player.get_action(pol_in, is_deterministic=True)
            obs, _r, dones, _i = player.env_step(wrapped, action)
            o = obs["obs"] if isinstance(obs, dict) else obs
            live = ~done_once  # still in its first episode during this step
            lf = live.float()
            q = rob.data.joint_pos
            acc["steps"] += lf.sum()
            acc["thumb_top"] += ((q[:, th] >= th_hi - 0.01).float() * lf).sum()
            qh = q[:, hand_ids]
            at_lim = ((qh <= h_lo + 0.01) | (qh >= h_hi - 0.01)).float().mean(dim=1)
            acc["hand_at_limit"] += (at_lim * lf).sum()
            lifted_ever |= env._lifted_object.bool() & live
            if eff_on or con_on:
                extra = o[:, n_plain:n_full]
                actor_bad += int((~torch.isfinite(extra)).sum())
                actor_min = min(actor_min, float(extra.min()))
                actor_max = max(actor_max, float(extra.max()))
            if con_on:
                f = env._to_last_force  # (N, 5) N, clean
                touching = f > 0.1
                z = env.object.data.root_pos_w[:, 2] - origins[:, 2]
                held = (z - z0 > 0.05) & live
                far = (env._curr_fingertip_distances.min(dim=1).values > 0.15) & live
                acc["held"] += held.sum()
                acc["held_ge1"] += (held & (touching.sum(1) >= 1)).sum()
                acc["held_ge2"] += (held & (touching.sum(1) >= 2)).sum()
                acc["far"] += far.sum()
                acc["far_any"] += (far & touching.any(1)).sum()
                if bool(held.any()):
                    held_force.append(f[held].sum(1))
                skin = o[:, n_plain + (n_hand if eff_on else 0):n_full]
                skin_off_level += int(((skin * 7 - (skin * 7).round()).abs() > 1e-3).sum())
                if eff_on:
                    e = env._to_last_effort.abs()  # (N, 16), clean, / cap
                    c = touching.any(1) & live
                    fr = (~touching.any(1)) & live
                    acc["contact_steps"] += c.sum()
                    acc["free_steps"] += fr.sum()
                    acc["eff_abs_contact"] += e[c].mean(1).sum() if bool(c.any()) else 0.0
                    acc["eff_abs_free"] += e[fr].mean(1).sum() if bool(fr.any()) else 0.0
                    acc["eff_cap_contact"] += (e[c] > 0.99).float().mean(1).sum() if bool(c.any()) else 0.0
                    acc["eff_cap_free"] += (e[fr] > 0.99).float().mean(1).sum() if bool(fr.any()) else 0.0
            newly = dones.reshape(-1).to(dev).bool() & ~done_once
            ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
            if ids.numel():
                first_goals[ids] = env._prev_episode_successes[ids].long()
                first_len[ids] = step + 1
                for k, v in getattr(env, "_termination_reasons", {}).items():
                    reasons[k] = reasons.get(k, 0) + int(v[ids].sum())
                done_once[ids] = True
            step += 1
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
                "lift_rate": round(float(lifted_ever[mask].float().mean()), 4),
            }

        valid = counted & (first_len >= args.min_episode_steps)
        S = max(float(acc["steps"]), 1.0)
        res = {
            "checkpoint": path, "epoch": int(epoch), "hours": float(hours), "env_steps": int(steps),
            "touch": args.touch, "policy_obs": args.policy_obs, "obs_full": n_full, "obs_policy": n_pol,
            "set": args.set, "num_envs": n, "seed": args.seed, "tolerance_m": args.tolerance,
            "finished_first_episode": int(done_once.sum()), "unfinished_at_max_steps": int(unfinished.sum()),
            "all": stats(counted), "excluding_short": stats(valid), "short_episodes": int((counted & ~valid).sum()),
            "termination_reasons_first_episode": reasons,
            "drop_rate_first_episode": round(reasons.get("fall", 0) / n, 4),
            "thumb_cmc_at_top_share": round(float(acc["thumb_top"]) / S, 4),
            "hand_joints_at_limit_share": round(float(acc["hand_at_limit"]) / S, 4),
            "steps": step, "wall_s": round(time.time() - t0, 1), "scene_build_s": build_s,
        }
        if eff_on or con_on:
            res["actor_touch_nonfinite"] = actor_bad
            res["actor_touch_min_max"] = [round(actor_min, 4), round(actor_max, 4)]
        if con_on:
            hf = torch.cat(held_force) if held_force else torch.zeros(0, device=dev)
            H, F = max(float(acc["held"]), 1.0), max(float(acc["far"]), 1.0)
            res["touch_checks"] = {
                "held_steps": int(acc["held"]),
                "held_share_ge1_body_over_0.1N": round(float(acc["held_ge1"]) / H, 4),
                "held_share_ge2_bodies_over_0.1N": round(float(acc["held_ge2"]) / H, 4),
                "held_total_force_N_p10_p50_p90": [round(float(x), 3) for x in torch.quantile(
                    hf.float(), torch.tensor([0.1, 0.5, 0.9], device=dev))] if hf.numel() else None,
                "far_steps": int(acc["far"]),
                "far_share_any_over_0.1N": round(float(acc["far_any"]) / F, 5),
                "skin_values_off_level": skin_off_level,
            }
            if eff_on:
                C, R = max(float(acc["contact_steps"]), 1.0), max(float(acc["free_steps"]), 1.0)
                res["touch_checks"].update({
                    "contact_steps": int(acc["contact_steps"]), "free_steps": int(acc["free_steps"]),
                    "effort_abs_mean_contact_free": [round(float(acc["eff_abs_contact"]) / C, 4),
                                                     round(float(acc["eff_abs_free"]) / R, 4)],
                    "effort_at_cap_share_contact_free": [round(float(acc["eff_cap_contact"]) / C, 4),
                                                         round(float(acc["eff_cap_free"]) / R, 4)],
                })
        with open(out, "a") as fo:
            fo.write(json.dumps(res) + "\n")
        print("RESULT_JSON " + json.dumps(res), flush=True)
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
