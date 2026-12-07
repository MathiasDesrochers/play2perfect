"""Lane I, step 7: plan the scripted close-and-lift (Kit-free; the Isaac run replays it).

The block: task 1's peg (P2P tasks spec section 3), 160 x 50 x 40 mm, 128 g, lying on Play's table, its
centre over the table centre. The hand: palm down at the default orientation; the block's 50 mm width
along the fingers, so the three fingers hook its far long face and the thumb pushes its near one.

  1. Grasp shape, in the palm frame: each finger's (mcp, pip, dip; rot 0) and the thumb's 4 joints so
     their pads sit on the block's faces at mid-height, pad normals into the block (least squares,
     within the joint limits). The targets push past contact (the pads 30 mm inside the block), so
     every closing joint's drive saturates at the 0.23 N m cap (the fingers: the contact shape flexed
     0.4 rad further at each joint; the thumb: its pad 30 mm inside the block, by IK); the preshape
     holds the pads 30 mm outside.
  2. The arm, by IK (palm orientation fixed): above the block 10 cm, down, close, lift 20 cm in 2 s
     (minimum jerk), hold 2 s.
  3. 16 block starts (the overview's protocol, as lane D's): the nominal pose plus uniform offsets, seed 0,
     x and y within +-1 cm, yaw within +-10 deg.

Writes p2p/data/scripted_close_lift_plan.npz (read by isaac_close_lift.py; the README next to it
gives the format).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from build_urdf import ARM_JOINTS
from default_pose import (ArmChain, DEXSUITE_HOME, KUKA_BASE, ik, kuka_reference)  # noqa: F401
from urdf_kin import Urdf, make_tf, mat_to_quat

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "assets/urdf/franka_leap/franka_leap.urdf"
import sys

sys.path.insert(0, str(ROOT / "isaacsimenvs/tasks/play"))
import robots  # noqa: E402  (stdlib only)

SPEC = robots.get_robot_spec("franka_leap", "old")  # lane I planned from the old base, world-aligned (decision 17 kept it)
BASE = np.array(SPEC.base_pos)
BLOCK = np.array([0.160, 0.050, 0.040])  # long, wide, tall
BLOCK_MASS = 0.128
TABLE_TOP_Z = 0.38 + 0.3 / 2
CONTROL_DT = 1.0 / 60.0
FINGERS = {"if": "fingertip", "mf": "fingertip_2", "rf": "fingertip_3"}
PUSH = 0.03  # pads this far past the faces: the targets


def palm_rel(urdf, q):
    T = urdf.fk(q)
    P = np.linalg.inv(T["palm_lower"])
    return {k: P @ v for k, v in T.items()}


def pad_world(T, off):
    return T[:3, :3] @ off + T[:3, 3]


def solve_finger(urdf, prefix, link, off, nrm, target, normal, q0, mcp_min=None):
    names = [f"{prefix}_mcp", f"{prefix}_pip", f"{prefix}_dip"]
    lo = np.array([urdf.joints[n].lower for n in names])
    if mcp_min is not None:  # a flexed knuckle, so the MCP drive squeezes (not a hook on the PIP alone)
        lo[0] = mcp_min
    hi = np.array([urdf.joints[n].upper for n in names])

    def res(x):
        T = palm_rel(urdf, dict(zip(names, x)))[link]
        return np.concatenate([(pad_world(T, off) - target) * 1e3, (T[:3, :3] @ nrm - normal) * 20])

    s = least_squares(res, np.clip(q0, lo, hi), bounds=(lo, hi))
    return dict(zip(names, s.x)), s.fun


def solve_thumb(urdf, off, nrm, target, normal, q0):
    names = ["th_cmc", "th_axl", "th_mcp", "th_ipl"]
    lo = np.array([urdf.joints[n].lower for n in names])
    hi = np.array([urdf.joints[n].upper for n in names])

    def res(x):
        T = palm_rel(urdf, dict(zip(names, x)))["thumb_fingertip"]
        return np.concatenate([(pad_world(T, off) - target) * 1e3, (T[:3, :3] @ nrm - normal) * 20])

    best = None
    rng = np.random.default_rng(0)
    for s0 in [q0] + [rng.uniform(lo, hi) for _ in range(30)]:
        s = least_squares(res, np.clip(s0, lo, hi), bounds=(lo, hi))
        if best is None or s.cost < best.cost:
            best = s
    return dict(zip(names, best.x)), best.fun


def hand_shape(urdf, pads, c, yc, zmid, shift, mcp_min=0.3):
    """Finger pads at x = c + 0.025 - shift, thumb pad at x = c - 0.025 + shift (shift > 0: inside)."""
    q, resid = {}, {}
    for p, link in FINGERS.items():
        off, nrm = np.array(pads[link]["pad_offset_m"]), np.array(pads[link]["pad_normal"])
        y = pad_world(palm_rel(urdf, {})[link], off)[1]  # the pad's own line (rot stays 0)
        qq, r = solve_finger(urdf, p, link, off, nrm, np.array([c + BLOCK[1] / 2 - shift, y, zmid]),
                             np.array([-1.0, 0, 0]), np.array([1.0, 1.0, 0.8]), mcp_min=mcp_min)
        q.update(qq)
        q[f"{p}_rot"] = 0.0
        resid[p] = float(np.abs(r[:3]).max())
    off, nrm = np.array(pads["thumb_fingertip"]["pad_offset_m"]), np.array(pads["thumb_fingertip"]["pad_normal"])
    qq, r = solve_thumb(urdf, off, nrm, np.array([c - BLOCK[1] / 2 + shift, yc, zmid]), np.array([1.0, 0, 0]),
                        np.array([1.2, 0.5, 0.5, 0.5]))
    q.update(qq)
    resid["th"] = float(np.abs(r[:3]).max())
    return q, resid


def palm_underside(urdf):
    """Lowest point (palm frame z) of the palm and the finger bases at the open hand, from their meshes."""
    import trimesh
    import xml.etree.ElementTree as ET
    from urdf_kin import rpy_to_mat

    T = palm_rel(urdf, {})
    zmin = 0.0
    for l in ET.parse(URDF).getroot().findall("link"):
        if l.get("name") not in ("palm_lower", "mcp_joint", "mcp_joint_2", "mcp_joint_3", "pip", "pip_2", "pip_3", "pip_4"):
            continue
        col = l.find("collision")
        o = col.find("origin")
        To = make_tf(rpy_to_mat(*[float(v) for v in o.get("rpy").split()]), [float(v) for v in o.get("xyz").split()])
        m = trimesh.load(URDF.parent / col.find("geometry/mesh").get("filename"), force="mesh")
        V = (T[l.get("name")] @ To @ np.c_[m.vertices, np.ones(len(m.vertices))].T).T[:, :3]
        zmin = min(zmin, V[:, 2].min())
    return zmin


def push_targets(urdf, pads, q_contact, push_rad=0.4):
    """Each digit's targets: its contact shape moved along J^T n (n the pad normal, into the block) until
    its largest joint step is push_rad, clipped to the limits. The drives then press each pad into its
    face, every moving joint far past the 0.077 rad (0.23 / 3.0) where its drive saturates at the cap."""
    digits = {"fingertip": [f"if_{j}" for j in ("mcp", "pip", "dip")],
              "fingertip_2": [f"mf_{j}" for j in ("mcp", "pip", "dip")],
              "fingertip_3": [f"rf_{j}" for j in ("mcp", "pip", "dip")],
              "thumb_fingertip": ["th_cmc", "th_axl", "th_mcp", "th_ipl"]}
    out = dict(q_contact)
    for link, names in digits.items():
        off, nrm = np.array(pads[link]["pad_offset_m"]), np.array(pads[link]["pad_normal"])
        T0 = palm_rel(urdf, q_contact)[link]
        n_palm = T0[:3, :3] @ nrm  # the pad's outward normal = the way it pushes
        p0 = pad_world(T0, off)
        J = []
        for n in names:
            q = dict(q_contact)
            q[n] += 1e-4
            J.append((pad_world(palm_rel(urdf, q)[link], off) - p0) / 1e-4)
        dq = np.array(J) @ n_palm
        dq = dq / np.abs(dq).max() * push_rad
        for n, d in zip(names, dq):
            out[n] = float(np.clip(q_contact[n] + d, urdf.joints[n].lower, urdf.joints[n].upper))
    return out


def min_jerk(s):
    return 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinematics", required=True)
    ap.add_argument("--out", default=str(ROOT / "p2p/data/scripted_close_lift_plan.npz"))
    ap.add_argument("--starts", type=int, default=16)
    ap.add_argument("--contact-dz", type=float, default=-0.010, help="pads this far below the peg's mid-height")
    # 0.8 rad and 25 mm: of the six variants run in Isaac (12-04), held 16/16 with every joint within its
    # limits (15 mm also held 16/16, with the fingers' DIP at its limit; 5 mm and the searched 45 mm dropped).
    ap.add_argument("--push-rad", type=float, default=0.8)
    ap.add_argument("--gap", type=float, default=0.025, help="palm underside to peg top (m); None: searched")
    args = ap.parse_args()
    pads = json.loads(Path(args.kinematics).read_text())["pads"]
    urdf = Urdf(URDF)

    # --- 1. Grasp shape.
    zbot = palm_underside(urdf)
    yc = float(np.mean([pad_world(palm_rel(urdf, {})[l], np.array(pads[l]["pad_offset_m"]))[1] for l in FINGERS.values()]))
    best = None
    for gap in ([args.gap] if args.gap is not None else (0.005, 0.015, 0.025, 0.035, 0.045)):
        zmid_g = zbot - gap - BLOCK[2] / 2
        for c in np.arange(0.0, 0.09, 0.005):
            q, r = hand_shape(urdf, pads, c, yc, zmid_g, 0.0)
            score = max(r.values())
            if best is None or score < best[0] - 0.2:
                best = (score, c, q, r, gap, zmid_g)
    score, c, q_contact, resid, gap, zmid = best
    # Isaac (lane I, 12-04) showed the pads touching 5-9 mm above the planned height and the peg pinched
    # near its top edge: plan the contact args.contact_dz lower on the peg (the palm comes down that much).
    if args.contact_dz:
        q_contact, resid = hand_shape(urdf, pads, c, yc, zmid + args.contact_dz, 0.0)
        zmid_contact = zmid + args.contact_dz
    else:
        zmid_contact = zmid
    print(f"gap palm-block {gap * 1e3:.0f} mm, contact shape", {k: round(v, 3) for k, v in q_contact.items()})
    q_target = push_targets(urdf, pads, q_contact, args.push_rad)
    r_t = {}
    q_pre, r_p = hand_shape(urdf, pads, c, yc, zmid_contact, -PUSH, mcp_min=None)
    print(f"palm underside z {zbot:.4f}; block centre in palm frame ({c:.3f}, {yc:.4f}, {zmid:.4f}); contact residual mm {resid}")
    print("preshape residual mm", r_p, "contact", {k: round(v, 3) for k, v in q_contact.items()})
    hand = list(SPEC.hand_joint_names)

    # --- 2. Arm: palm orientation of the default pose; the block centre's palm-frame point on the block.
    ref = kuka_reference()
    fdir = np.array(ref["fingers_dir_horizontal"])
    # The block's centre sits at the planned height in the palm frame; the pads touch args.contact_dz
    # lower on it, so the block is placed that much higher relative to the palm.
    block_centre_local = np.array([c, yc, zmid_contact - args.contact_dz])
    chain = ArmChain(urdf, block_centre_local)
    block0 = np.array([0.0, 0.0, TABLE_TOP_Z + BLOCK[2] / 2])
    yaw0 = math.atan2(fdir[1], fdir[0]) + math.pi / 2  # the block's long axis along the palm's y
    q_def = np.array([SPEC.arm_default_joint_pos[j] for j in ARM_JOINTS])

    t_settle, t_down, t_close, t_lift, t_hold = 1.0, 1.5, 1.5, 2.0, 2.0
    ts = np.arange(0, t_settle + t_down + t_close + t_lift + t_hold, CONTROL_DT)
    pts = []
    for t in ts:
        if t < t_settle:
            z = 0.10
        elif t < t_settle + t_down:
            z = 0.10 * (1 - min_jerk((t - t_settle) / t_down))
        elif t < t_settle + t_down + t_close:
            z = 0.0
        elif t < t_settle + t_down + t_close + t_lift:
            z = 0.20 * min_jerk((t - t_settle - t_down - t_close) / t_lift)
        else:
            z = 0.20
        pts.append(block0 + np.array([0, 0, z]))
    arm = []
    prev = q_def
    for p in pts:
        qa, pe, ae = ik(chain, BASE, p, finger_dir=fdir, seeds=[prev, q_def], margin=0.0, reg=1e-4)
        assert pe < 0.5 and ae < 0.5, (p, pe, ae)
        arm.append(qa)
        prev = qa
    arm = np.array(arm)
    # Hand: preshape until the close, then ramp to the targets over 0.5 s, then hold.
    t0c = t_settle + t_down
    hand_traj = []
    for t in ts:
        s = np.clip((t - t0c) / 0.5, 0, 1)
        hand_traj.append([(1 - s) * q_pre[j] + s * q_target[j] for j in hand])
    hand_traj = np.array(hand_traj)
    targets = np.concatenate([arm, hand_traj], axis=1)  # canonical order (arm then hand)

    # --- 3. Block starts.
    # The overview's protocol (12-04, shared with lane D): seed 0, x and y within +-1 cm, yaw within +-10 deg.
    rng = np.random.default_rng(0)
    starts = []
    for i in range(args.starts):
        d = np.r_[rng.uniform(-0.01, 0.01, 2), 0.0]
        yaw = yaw0 + math.radians(rng.uniform(-10, 10))
        quat = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
        starts.append(np.r_[block0 + d, quat])
    starts = np.array(starts)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out,
        joint_names=np.array(SPEC.joint_names_canonical),
        t=ts, joint_targets=targets.astype(np.float64),
        phase_times=np.array([t_settle, t_settle + t_down, t_settle + t_down + t_close,
                              t_settle + t_down + t_close + t_lift, ts[-1] + CONTROL_DT]),
        block_size=BLOCK, block_mass=BLOCK_MASS, block_start_poses=starts,
        robot_base=BASE, control_dt=CONTROL_DT,
        hand_preshape=np.array([q_pre[j] for j in hand]), hand_contact=np.array([q_contact[j] for j in hand]),
        hand_target=np.array([q_target[j] for j in hand]),
        block_centre_in_palm_lower=block_centre_local,
    )
    print("wrote", out, targets.shape, "hand target", {j: round(q_target[j], 3) for j in hand})


if __name__ == "__main__":
    main()
