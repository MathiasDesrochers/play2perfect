"""Lane CE: one Play episode of a checkpoint, recorded for a clip with the bonus's contacts.

Env 0's (or --envs') first episode of a small deterministic eval (lane T's T4 setting: DR off, seed 42), with the contact sensors
measuring only (contact_explorer.enabled, scale 0): the pose log Blender replays (lane T's PoseLog:
plan.json + rollout_0.npz) and, per step, which body touches the block and on which of its regions, as the bonus
sees it (contacts.npz: contact (T, L) bool, region (T, L), lifted (T,), half (3,) the block's half-sizes).

    p2p_isaac <wt> ce/record_contacts.py --checkpoint ck.pth --out DIR [--num-envs 64] [--seed 42]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ti"))
import _fl  # noqa: E402,F401  (lane T's helper, the hand's URDF from $TI_ROBOT_URDF)
from _fl import _isaac  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="Isaacsimenvs-PlayFrankaLeap-Direct-v0")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--num-envs", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-steps", type=int, default=2000)
    ap.add_argument("--envs", default="0", help="comma-separated env ids; more than one: one sub-dir env<k> each")
    args = ap.parse_args()

    app = _isaac.boot(cameras=False)
    import numpy as np
    import torch

    from isaacsimenvs.tasks.play.utils import contact_explorer as cx
    from isaacsimenvs.tasks.play.utils.obs_utils import _apply_local_offset

    torch.manual_seed(args.seed)
    overrides = {
        "env.assets.object_set": "blocks",
        "env.termination.success_tolerance": 0.01,
        "env.termination.target_success_tolerance": 0.01,
        "env.termination.eval_success_tolerance": 0.01,
        "env.termination.force_consecutive_near_goal_steps": True,
        "env.contact_explorer.enabled": True,
        "env.contact_explorer.scale": 0.0,
        "env.contact_explorer.gate": "none",
    }
    cfg = _isaac.load_cfg(args.task, args.num_envs, overrides, eval_dr_off=True, seed=args.seed)
    env = _isaac.make_env(args.task, cfg, render=False)
    player, wrapped = _isaac.make_player(args.task, env, args.checkpoint, args.num_envs)
    obs = player.env_reset(wrapped)
    ce = env.cfg.contact_explorer
    ids = [int(x) for x in args.envs.split(",")]
    clips = {i: _isaac.PoseLog(env, i) for i in ids}
    rec = {i: {"contact": [], "region": [], "lifted": []} for i in ids}
    live = {i: True for i in ids}
    goals, reasons = {}, {}
    for step in range(args.max_steps):
        action = player.get_action(obs, is_deterministic=True)
        obs, _r, dones, _i = player.env_step(wrapped, action)
        d = dones.reshape(-1)
        for i in ids:
            if not live[i]:
                continue
            if bool(d[i]):  # env i was reset inside the step: its state is the next episode's
                live[i] = False
                goals[i] = int(env._prev_episode_successes[i])
                reasons[i] = [k for k, v in getattr(env, "_termination_reasons", {}).items() if bool(v[i])]
                continue
            clips[i].add()
            # the bonus's view of env i this step (contact_explorer.compute_contact_bonus, pads)
            f = torch.stack([s.data.force_matrix_w[i, 0, 0, :] for s in env._ce_sensors], dim=0)
            contact = f.norm(dim=-1) > float(ce.force_threshold)
            bs = env.robot.data.body_state_w[i, env._ce_body_ids, :].unsqueeze(0)
            L = bs.shape[1]
            ref = _apply_local_offset(bs[..., 0:3], bs[..., 3:7], env._ce_ref_offsets, (1, L))
            p = cx.to_block_frame(ref, env.object.data.root_pos_w[i:i + 1], env.object.data.root_quat_w[i:i + 1],
                                  env._ce_box_center[i:i + 1])
            region = cx.face_grid_region(p, env._ce_box_half[i:i + 1].unsqueeze(1), int(ce.grid))[0]
            rec[i]["contact"].append(contact.cpu().numpy())
            rec[i]["region"].append(region.cpu().numpy())
            rec[i]["lifted"].append(bool(env._lifted_object[i]))
        if not any(live.values()):
            break
    out = Path(args.out)
    summary = []
    for i in ids:
        r = rec[i]
        if i not in goals:
            goals[i], reasons[i] = int(env._successes[i]), ["unfinished"]
        sub = out if len(ids) == 1 else out / f"env{i}"
        poselog = clips[i].save(sub, env._object_urdf_paths[int(env._object_asset_index_per_env[i])],
                                camera_eye=(0.55, -0.7, 0.45), camera_lookat=(0.0, 0.0, 0.15),
                                note=f"lane CE: {Path(args.checkpoint).name}, env {i} first episode, contacts in contacts.npz")
        np.savez(sub / "contacts.npz", contact=np.array(r["contact"]), region=np.array(r["region"]),
                 lifted=np.array(r["lifted"]), half=env._ce_box_half[i].cpu().numpy(),
                 bodies=np.array(cx.ce_body_names(env)), grid=int(ce.grid))
        res = {"checkpoint": args.checkpoint, "env": i, "steps": len(r["lifted"]), "goals": goals[i],
               "termination": reasons[i], "lifted_steps": int(sum(r["lifted"])), "poselog": poselog,
               "contact_steps_per_body": np.array(r["contact"]).sum(axis=0).tolist() if r["contact"] else [],
               "distinct_regions": int(len({(b, int(rg)) for c, rr in zip(r["contact"], r["region"])
                                            for b, (cc, rg) in enumerate(zip(c, rr)) if cc}))}
        (sub / "record.json").write_text(json.dumps(res, indent=1, default=str))
        summary.append(res)
        print("RECORD_JSON " + json.dumps(res, default=str), flush=True)
    (out / "records.json").write_text(json.dumps(summary, indent=1, default=str))
    env.close()
    app.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
