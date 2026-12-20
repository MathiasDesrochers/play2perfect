"""Lane TI (decision 22, the overview on Mathias' remark: "the leap it just pushes it into the hole"): one eval of a
PreciseAssembly checkpoint with lane T's T5 rule (their offline eval's: deterministic, DR off, each env's first episode,
success = every subgoal, episodes under 100 steps dropped), every env's poses kept, then per env:
  * its start: "clear" (the peg on the table, its footprint clear of the fixture's by 5 mm) or "fixture" (resting on
    the fixture, or touching its footprint);
  * whether the peg is ever lifted clear of everything (its lowest point above both the table top and the fixture's
    top, by 2 mm), the first step it is, and its highest clearance;
  * success, episode length.
Then pose logs of chosen envs: --pick K per class, classes success_clear, success_fixture, failure (lowest env ids).

    TI_ROBOT_URDF=... TI_ROBOT_BASE=table p2p_isaac <wt> ti/ft_episodes.py --problem bigpeg.tol10mm --checkpoint <pth> \
        --num-envs 640 --seed 42 --pick 2 --out <dir>
Writes <dir>/episodes.json (per env and per class) and <dir>/ep<k>_<class>/ (plan.json + rollout_0.npz, Blender-ready).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import _fl  # noqa: F401,E402  (ti/: the Franka + LEAP tasks, the hand's URDF and base from TI_ROBOT_*; the eval seed fix)
from _fl import _isaac  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--num-envs", type=int, default=640)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min-episode-steps", type=int, default=100)
    ap.add_argument("--max-steps", type=int, default=1600)
    ap.add_argument("--clear-mm", type=float, default=2.0)
    ap.add_argument("--pick", type=int, default=2)
    ap.add_argument("--pick-envs", type=int, nargs="*", default=[], help="also these env ids (e.g. 0, the Sharpa clip start)")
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
    hole0 = env.hole_pos.clone()  # each env's fixture during its first episode (a reset moves it)
    o = env.scene.env_origins

    corners = torch.tensor(_isaac.box_corners_local(env._pih_object_urdf_abs), device=dev, dtype=torch.float32)
    # the fixture's top (its highest collision box top) and its footprint (the union of its boxes in xy), hole frame
    boxes = []
    for c in ET.parse(env._pih_receptive_urdf_abs).getroot().iter("collision"):
        b = c.find("geometry/box")
        if b is None:
            continue
        xyz = [float(v) for v in c.find("origin").get("xyz").split()] if c.find("origin") is not None else [0.0] * 3
        sz = [float(v) for v in b.get("size").split()]
        boxes.append((xyz, sz))
    rim = max(x[2] + s[2] / 2 for x, s in boxes)
    fx0 = min(x[0] - s[0] / 2 for x, s in boxes); fx1 = max(x[0] + s[0] / 2 for x, s in boxes)
    fy0 = min(x[1] - s[1] / 2 for x, s in boxes); fy1 = max(x[1] + s[1] / 2 for x, s in boxes)
    table_top = env._table_z_per_env + env._table_half_height  # (n,)

    def corners_w():
        from isaaclab.utils.math import quat_apply

        p = env.object.data.root_pos_w - o
        q = env.object.data.root_quat_w
        k = corners.shape[0]
        return p.unsqueeze(1) + quat_apply(q.unsqueeze(1).expand(-1, k, -1).reshape(-1, 4), corners.unsqueeze(0).expand(n, -1, -1).reshape(-1, 3)).reshape(n, k, 3)

    # the start
    cw = corners_w()
    low0 = cw[:, :, 2].min(1).values
    rel = cw[:, :, :2] - env.hole_pos[:, None, :2]
    m = 0.005
    touch_fp = ((rel[:, :, 0].max(1).values > fx0 - m) & (rel[:, :, 0].min(1).values < fx1 + m)
                & (rel[:, :, 1].max(1).values > fy0 - m) & (rel[:, :, 1].min(1).values < fy1 + m))
    on_fixture = low0 > table_top + 0.005
    start_fixture = on_fixture | touch_fp

    T = args.max_steps + 1
    bodies = env.robot.data.body_pos_w.shape[1]
    bpos = torch.zeros(T, n, bodies, 3, device=dev); bquat = torch.zeros(T, n, bodies, 4, device=dev)
    opos = torch.zeros(T, n, 3, device=dev); oquat = torch.zeros(T, n, 4, device=dev)

    def rec(t):
        bpos[t] = env.robot.data.body_pos_w - o[:, None, :]
        bquat[t] = env.robot.data.body_quat_w
        opos[t] = env.object.data.root_pos_w - o
        oquat[t] = env.object.data.root_quat_w

    rec(0)
    done_once = torch.zeros(n, dtype=torch.bool, device=dev)
    length = torch.zeros(n, dtype=torch.long, device=dev)
    full = torch.zeros(n, dtype=torch.bool, device=dev)
    clear_first = torch.full((n,), -1, dtype=torch.long, device=dev)
    clear_max = torch.full((n,), -1.0, device=dev)
    t0 = time.time()
    step = 0
    while step < args.max_steps and not bool(done_once.all()):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        dones = dones.reshape(-1).to(dev).bool()
        live = ~done_once & ~dones
        rec(step + 1)
        low = corners_w()[:, :, 2].min(1).values
        above = low - torch.maximum(table_top, env.hole_pos[:, 2] + rim)
        clear_max = torch.where(live, torch.maximum(clear_max, above), clear_max)
        newc = live & (above > args.clear_mm / 1000.0) & (clear_first < 0)
        clear_first = torch.where(newc, torch.full_like(clear_first, step + 1), clear_first)
        newly = dones & ~done_once
        ids = torch.nonzero(newly, as_tuple=False).reshape(-1)
        if ids.numel():
            succ = env._prev_episode_successes[ids]
            full[ids] = succ >= env.prev_episode_env_max_goals[ids]
            length[ids] = step + 1
            done_once[ids] = True
        step += 1
    length[~done_once] = step
    valid = length >= args.min_episode_steps
    cls = []
    for i in range(n):
        if not bool(valid[i]):
            cls.append("unstable_start")
        elif bool(full[i]):
            cls.append("success_fixture" if bool(start_fixture[i]) else "success_clear")
        else:
            cls.append("failure")
    lifted = (clear_first >= 0).cpu().tolist()
    per_class = {}
    for c in ("success_clear", "success_fixture", "failure", "unstable_start"):
        idx = [i for i in range(n) if cls[i] == c]
        per_class[c] = {"n": len(idx), "lifted_clear": sum(lifted[i] for i in idx),
                        "lifted_clear_share": round(sum(lifted[i] for i in idx) / len(idx), 4) if idx else None}
    nv = int(valid.sum())
    res = {"problem": args.problem, "checkpoint": args.checkpoint, "num_envs": n, "seed": args.seed, "valid": nv,
           "success_rate": round(float(full[valid].float().mean()), 4) if nv else None, "steps": step,
           "wall_s": round(time.time() - t0, 1), "clear_rule_mm": args.clear_mm,
           "start_rule": "fixture = the peg's lowest point > table top + 5 mm, or its footprint within 5 mm of the fixture's",
           "per_class": per_class}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    picks = []
    k = 0
    chosen = [(c, i) for c in ("success_clear", "success_fixture", "failure") for i in [i for i in range(n) if cls[i] == c][: args.pick]]
    chosen += [(cls[i], i) for i in args.pick_envs if all(i != j for _, j in chosen)]
    for c, i in chosen:
        if True:
            k += 1
            L = int(length[i])
            log = _isaac.PoseLog(env, i)
            log.rec = {"body_pos": [bpos[t, i].cpu().numpy() for t in range(L + 1)],
                       "body_quat": [bquat[t, i].cpu().numpy() for t in range(L + 1)],
                       "object_pos": [opos[t, i].cpu().numpy() for t in range(L + 1)],
                       "object_quat": [oquat[t, i].cpu().numpy() for t in range(L + 1)]}
            d = out / f"ep{k}_{c}"
            log.save(d, env._pih_object_urdf_abs, env._pih_receptive_urdf_abs, hole0[i].tolist(),
                     note=f"lane TI {args.problem} {Path(args.checkpoint).name}, env {i}, {c}, seed {args.seed}")
            from isaaclab.utils.math import quat_apply
            size = (corners.max(0).values - corners.min(0).values)
            long_ax = torch.zeros(3, device=dev); long_ax[int(size.argmax())] = 1.0
            a = quat_apply(oquat[: L + 1, i], long_ax.expand(L + 1, 3))
            tilt = torch.rad2deg(torch.acos(a[:, 2].abs().clamp(max=1.0)))
            cwi = opos[: L + 1, i].unsqueeze(1) + quat_apply(oquat[: L + 1, i].unsqueeze(1).expand(-1, corners.shape[0], -1).reshape(-1, 4), corners.repeat(L + 1, 1)).reshape(L + 1, -1, 3)
            clr = cwi[:, :, 2].min(1).values - torch.maximum(table_top[i], hole0[i, 2] + rim)
            axd = torch.linalg.norm(opos[: L + 1, i, :2] - hole0[i, :2], dim=1)
            up = torch.nonzero(tilt < 20).reshape(-1)
            tl = [f"t{t}: tilt {tilt[t]:.0f} deg, clearance {1000 * clr[t]:+.0f} mm, {1000 * axd[t]:.0f} mm from the axis"
                  for t in sorted({0, L // 4, L // 2, 3 * L // 4, L})]
            picks.append({"first_upright_step": int(up[0]) if up.numel() else -1,
                          "closest_to_axis_mm": round(float(axd.min()) * 1000, 1), "timeline": tl,
"k": k, "env": i, "class": c, "steps": L, "success": bool(full[i]),
                          "start_xy_from_axis_mm": round(float(torch.linalg.norm((opos[0, i, :2] - hole0[i, :2]))) * 1000, 1),
                          "start_low_above_table_mm": round(float(low0[i] - table_top[i]) * 1000, 1),
                          "start_on_fixture": bool(on_fixture[i]), "start_touches_fixture_footprint": bool(touch_fp[i]),
                          "lifted_clear": bool(lifted[i]), "first_clear_step": int(clear_first[i]),
                          "max_clearance_mm": round(float(clear_max[i]) * 1000, 1), "poselog": str(d)})
    res["picks"] = picks
    res["per_env"] = {"class": cls, "lifted_clear": lifted, "length": length.cpu().tolist(),
                      "max_clearance_mm": [round(v * 1000, 1) for v in clear_max.cpu().tolist()]}
    (out / "episodes.json").write_text(json.dumps(res, indent=1))
    _isaac.emit({k: v for k, v in res.items() if k != "per_env"})
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
