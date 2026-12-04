"""Lane I: the Franka + LEAP's default arm pose, its robot base, and the reach check (Kit-free, by IK).

  * The KUKA + Sharpa's palm centre at their default pose (robot base at (0, 0.8, 0)): the target.
  * The Franka's default arm pose: the LEAP's palm facing the table (palm normal = world -z), its
    fingers pointing the way the Sharpa's point (horizontal), its palm centre on the KUKA's.
  * Reach: palm facing down (yaw free) at every point of a grid over Play's goal volume
    (target_volume_*), the object starts (table centre +- reset_position_noise, at the resting
    height) and PreciseAssembly's hole range (hole_x/y_range around the table centre, palm centre
    5-15 cm over the table top). If part is out of reach from (0, 0.8, 0), the base moves
    (never the table or the goals).
  * The palm's pose, the palm centre and the 4 pad centres at the default pose, in the world.

Usage: python scripts/franka_leap/default_pose.py --kinematics <kinematics.json> --out <default_pose.json>
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from build_urdf import ARM_JOINTS
from urdf_kin import Urdf, axis_angle_mat, make_tf, mat_to_quat, mat_to_rpy, rot_angle_deg

ROOT = Path(__file__).resolve().parents[2]
FRANKA_URDF = ROOT / "assets/urdf/franka_leap/franka_leap.urdf"
KUKA_URDF = ROOT / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
KUKA_BASE = np.array([0.0, 0.8, 0.0])
KUKA_DEFAULT = {"iiwa14_joint_1": -1.571, "iiwa14_joint_2": 1.571, "iiwa14_joint_3": 0.0,
                "iiwa14_joint_4": 1.376, "iiwa14_joint_5": 0.0, "iiwa14_joint_6": 1.485, "iiwa14_joint_7": 1.308}
KUKA_PALM_CENTER = np.array([-0.0, -0.02, 0.16])  # in iiwa14_link_7 (robots.KUKA_SHARPA)
KUKA_FINGERTIPS = ("left_index_DP", "left_middle_DP", "left_ring_DP", "left_thumb_DP", "left_pinky_DP")
#: Spec section 6: DexSuite's `leap` TCP, in the palm body's frame. It lies 9 cm behind the palm
#: (lane I's Q1 to the overview), so the default is PALM_CENTER_KNUCKLE: the Sharpa's palm centre
#: carried over relative to the middle MCP knuckle (their Flexiv + Wuji rule), see sharpa_knuckle_offsets().
PALM_CENTER_SPEC = np.array([0.0, -0.035, 0.09])
#: Spec section 6 since 12-04 (the overview took lane I's Q1 proposal): the knuckle rule's point,
#: rounded to 0.1 mm as the spec writes it.
PALM_CENTER = np.array([-0.0408, -0.0272, -0.0380])
#: The LEAP palm frame: fingers along +x, the palm (grasping side) faces -z (the fingers curl to -z).
PALM_NORMAL_LOCAL = np.array([0.0, 0.0, -1.0])
FINGER_DIR_LOCAL = np.array([1.0, 0.0, 0.0])
DEXSUITE_HOME = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, -0.785])

# Play.yaml / PreciseAssembly.yaml
TABLE_TOP_Z = 0.38 + 0.3 / 2
TARGET_MIN, TARGET_MAX = np.array([-0.35, -0.2, 0.6]), np.array([0.35, 0.2, 0.95])
START_NOISE_XY = 0.1
HOLE_X, HOLE_Y = (-0.1875, 0.1875), (-0.1, 0.1)


class ArmChain:
    """Fast FK from the base to the palm body (palm_lower) of the Franka + LEAP URDF."""

    def __init__(self, urdf: Urdf, palm_center_local: np.ndarray):
        chain = urdf.chain("palm_lower")
        self.steps = [(j.origin, j.axis if j.type == "revolute" else None) for j in chain]
        assert [j.name for j in chain if j.type == "revolute"] == list(ARM_JOINTS)
        self.lower = np.array([urdf.joints[j].lower for j in ARM_JOINTS])
        self.upper = np.array([urdf.joints[j].upper for j in ARM_JOINTS])
        self.c = palm_center_local

    def palm(self, q, base=np.zeros(3)) -> np.ndarray:
        T = make_tf(None, base)
        i = 0
        for origin, axis in self.steps:
            T = T @ origin
            if axis is not None:
                T = T @ make_tf(axis_angle_mat(axis, q[i]))
                i += 1
        return T


def ik(chain: ArmChain, base, target_pos, normal=(0, 0, -1), finger_dir=None, seeds=(), margin=0.02, reg=1e-3, cone_deg=None):
    """Palm centre at target_pos, palm normal along `normal`, fingers along `finger_dir` (None: free).
    Returns (q, pos_err_mm, ang_err_deg)."""
    normal = np.asarray(normal, float)
    lo, hi = chain.lower + margin, chain.upper - margin

    def res(q):
        T = chain.palm(q, base)
        p = T[:3, :3] @ chain.c + T[:3, 3]
        n = T[:3, :3] @ PALM_NORMAL_LOCAL
        if cone_deg is None:
            r = [(p - target_pos) * 1e3, (n - normal) * 57.3]
        else:  # the palm normal anywhere within cone_deg of `normal`
            ang = math.degrees(math.acos(np.clip(n @ normal, -1, 1)))
            r = [(p - target_pos) * 1e3, [max(0.0, ang - cone_deg)]]
        if finger_dir is not None:
            r.append((T[:3, :3] @ FINGER_DIR_LOCAL - finger_dir) * 57.3)
        r.append((q - DEXSUITE_HOME) * reg * 57.3)
        return np.concatenate(r)

    best = None
    for s in seeds:
        sol = least_squares(res, np.clip(s, lo, hi), bounds=(lo, hi), xtol=1e-12, ftol=1e-12, max_nfev=400)
        T = chain.palm(sol.x, base)
        pe = np.linalg.norm(T[:3, :3] @ chain.c + T[:3, 3] - target_pos) * 1e3
        ae = math.degrees(math.acos(np.clip(T[:3, :3] @ PALM_NORMAL_LOCAL @ normal, -1, 1)))
        if cone_deg is not None:
            ae = max(0.0, ae - cone_deg)
        if finger_dir is not None:
            ae = max(ae, math.degrees(math.acos(np.clip(T[:3, :3] @ FINGER_DIR_LOCAL @ finger_dir, -1, 1))))
        if best is None or pe + ae < best[1] + best[2]:
            best = (sol.x, pe, ae)
        if pe < 0.5 and ae < 0.5:
            break
    return best


def kuka_reference():
    u = Urdf(KUKA_URDF)
    T = u.fk(KUKA_DEFAULT, base=make_tf(None, KUKA_BASE))
    T7 = T["iiwa14_link_7"]
    c = T7[:3, :3] @ KUKA_PALM_CENTER + T7[:3, 3]
    tips = np.array([T[n][:3, 3] for n in KUKA_FINGERTIPS])
    f = tips[:4].mean(0) - c  # the four fingers, not the thumb
    f_h = f.copy()
    f_h[2] = 0
    return {
        "palm_center_world": c.tolist(),
        "link7_quat_wxyz": mat_to_quat(T7[:3, :3]).tolist(),
        "fingers_dir_world": (f / np.linalg.norm(f)).tolist(),
        "fingers_dir_horizontal": (f_h / np.linalg.norm(f_h)).tolist(),
        "fingertips_world": tips.tolist(),
    }


def reach_points():
    g = [np.linspace(a, b, 5) for a, b in zip(TARGET_MIN, TARGET_MAX)]
    goals = [np.array(p) for p in itertools.product(*g)]
    starts = [np.array([x, y, TABLE_TOP_Z + 0.03]) for x in np.linspace(-START_NOISE_XY, START_NOISE_XY, 5)
              for y in np.linspace(-START_NOISE_XY, START_NOISE_XY, 5)]
    holes = [np.array([x, y, TABLE_TOP_Z + dz]) for x in np.linspace(*HOLE_X, 5) for y in np.linspace(*HOLE_Y, 3)
             for dz in (0.05, 0.15)]
    return {"goal_volume": goals, "object_starts": starts, "holes": holes}


#: The overview's reach criterion (12-04): starts and holes with the palm within 45 deg of straight down
#: (grasps from above, insertions); goals with the palm anywhere from down to sideways (not facing up).
RELAXED_CONES = {"object_starts": 45.0, "holes": 45.0, "goal_volume": 90.0}


def reach(chain, base, pts, tol_mm=1.0, tol_deg=1.0, early_stop=False, criterion="down"):
    """IK at every point, farthest from the base first; early_stop: return at the first miss.
    criterion "down": palm straight down, yaw free; "relaxed": RELAXED_CONES."""
    rng = np.random.default_rng(0)
    out = {}
    prev = DEXSUITE_HOME.copy()
    for k, ps in pts.items():
        bad, worst_margin, sols = [], np.inf, []
        for p in sorted(ps, key=lambda p: -np.linalg.norm(p - base)):
            seeds = [prev, DEXSUITE_HOME] + [rng.uniform(chain.lower, chain.upper) for _ in range(4)]
            cone = RELAXED_CONES[k] if criterion == "relaxed" else None
            q, pe, ae = ik(chain, base, p, seeds=seeds, cone_deg=cone)
            if pe < tol_mm and ae < tol_deg:
                prev = q
                sols.append(q)
                worst_margin = min(worst_margin, float(np.min(np.minimum(q - chain.lower, chain.upper - q))))
            else:
                bad.append({"point": p.tolist(), "pos_err_mm": pe, "ang_err_deg": ae})
                if early_stop:
                    out[k] = {"points": len(ps), "unreachable": bad, "stopped_early": True}
                    return out
        out[k] = {"points": len(ps), "unreachable": bad, "min_joint_margin_rad": worst_margin,
                  "table_clearance_m": table_clearance(chain, base, sols)}
    return out


#: Play's table box (table_narrow.urdf, 0.475 x 0.4 x 0.3 m, centred at (0, 0, 0.38)).
TABLE_MIN, TABLE_MAX = np.array([-0.2375, -0.2, 0.23]), np.array([0.2375, 0.2, 0.53])


def table_clearance(chain, base, sols, n_per_link=8):
    """Smallest distance from the table box to the arm's centre line over the solutions: the base, the
    link origins panda_link1 .. panda_link6 and points between them (the wrist and the hand have to come
    near the table to grasp, so they're left out); the Panda's links are about 0.06 m in radius."""
    best = np.inf
    for q in sols:
        T = make_tf(None, base)
        pts = [T[:3, 3]]
        i = 0
        for origin, axis in chain.steps:
            T = T @ origin
            if axis is not None:
                T = T @ make_tf(axis_angle_mat(axis, q[i]))
                i += 1
            pts.append(T[:3, 3])
        pts = pts[:7]  # base, panda_link1 .. panda_link6
        seg = []
        for a, b in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, n_per_link):
                seg.append(a + t * (b - a))
        seg = np.array(seg)
        d = np.linalg.norm(np.maximum(0, np.maximum(TABLE_MIN - seg, seg - TABLE_MAX)), axis=1)
        best = min(best, float(d.min()))
    return best


def sharpa_knuckle_offsets():
    """The Sharpa's palm centre relative to its middle MCP joint, at the KUKA's default pose:
    along the middle finger (MCP -> DP origin), along the palm normal (the way the finger curls),
    and across away from the thumb."""
    u = Urdf(KUKA_URDF)
    fk = lambda q: u.fk({**KUKA_DEFAULT, **q}, base=make_tf(None, KUKA_BASE))
    T = fk({})
    T7 = T["iiwa14_link_7"]
    c = T7[:3, :3] @ KUKA_PALM_CENTER + T7[:3, 3]
    j = u.joints["left_3_middle_MCP_FE"]
    m = (T[j.parent] @ j.origin)[:3, 3]
    tip = T["left_middle_DP"][:3, 3]
    f = (tip - m) / np.linalg.norm(tip - m)
    dt = fk({"left_3_middle_MCP_FE": 0.3})["left_middle_DP"][:3, 3] - tip
    n = dt - (dt @ f) * f
    n /= np.linalg.norm(n)
    a = np.cross(f, n)
    thumb = T["left_thumb_DP"][:3, 3] - m
    away = -a if thumb @ a > 0 else a  # across, away from the thumb
    d = c - m
    return {"along_finger": float(d @ f), "palm_side": float(d @ n), "away_from_thumb": float(d @ away)}


def leap_knuckle_palm_center(offs) -> np.ndarray:
    """The same spot on the LEAP, in its palm frame: middle MCP joint `mf_mcp` origin (= the URDF's
    `mcp_joint_2` joint origin), fingers +x, palm side -z, the thumb toward +y."""
    u = Urdf(FRANKA_URDF)
    m = u.joints["mf_mcp"].origin[:3, 3]
    return m + offs["along_finger"] * np.array([1.0, 0, 0]) + offs["palm_side"] * PALM_NORMAL_LOCAL         + offs["away_from_thumb"] * np.array([0.0, -1.0, 0])


def _eval_base(palm_center, base, target, fdir, criterion="down"):
    chain = ArmChain(Urdf(FRANKA_URDF), palm_center)
    r = reach(chain, base, reach_points(), criterion=criterion)
    rng = np.random.default_rng(1)
    d = ik(chain, base, target, finger_dir=fdir, seeds=[DEXSUITE_HOME] + [rng.uniform(chain.lower, chain.upper) for _ in range(10)])
    return base, r, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinematics", required=True, help="check_kinematics.py's report (pad offsets)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", type=float, nargs=3, default=None, help="skip the base search, use this base")
    ap.add_argument("--palm-center", choices=("knuckle", "spec"), default="knuckle")
    ap.add_argument("--ys", type=float, nargs="+", default=[0.8, 0.7, 0.6, 0.5])
    ap.add_argument("--zs", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--criterion", choices=("down", "relaxed"), default="relaxed")
    ap.add_argument("--clearance", type=float, default=0.08, help="arm centre line to table (m): link radius ~0.06 + margin")
    args = ap.parse_args()
    kin = json.loads(Path(args.kinematics).read_text())
    ref = kuka_reference()
    target = np.array(ref["palm_center_world"])
    fdir = np.array(ref["fingers_dir_horizontal"])

    urdf = Urdf(FRANKA_URDF)
    offs = sharpa_knuckle_offsets()
    knuckle = leap_knuckle_palm_center(offs)
    assert np.abs(knuckle - PALM_CENTER).max() < 6e-5, knuckle
    palm_center = PALM_CENTER if args.palm_center == "knuckle" else PALM_CENTER_SPEC
    print("palm centre in palm_lower", np.round(palm_center, 4), "(", args.palm_center, "); knuckle rule unrounded", np.round(knuckle, 6), offs, flush=True)
    chain = ArmChain(urdf, palm_center)
    pts = reach_points()

    # Base: (0, 0.8, 0) unless part of the workspace is out of reach; then, of the candidate bases
    # (x = 0, the table's mid-line), the one that reaches the most points and the default pose,
    # nearest the KUKA's base on ties. Every candidate gets the full count (in parallel).
    candidates = [np.array(args.base)] if args.base else [np.array([0.0, y, z]) for y in args.ys for z in args.zs]
    from multiprocessing import Pool

    with Pool(min(args.jobs, len(candidates))) as pool:
        results = pool.starmap(_eval_base, [(palm_center, b, target, fdir, args.criterion) for b in candidates])
    tried = []
    for b, r, d in results:
        n_bad = sum(len(v["unreachable"]) for v in r.values())
        tried.append({"base": b.tolist(), "unreachable": n_bad,
                      "unreachable_by_set": {k: len(v["unreachable"]) for k, v in r.items()},
                      "min_joint_margin_rad": {k: v.get("min_joint_margin_rad") for k, v in r.items()},
                      "table_clearance_m": {k: v.get("table_clearance_m") for k, v in r.items()},
                      "default_pose_err": [d[1], d[2]], "unreachable_points": r})
        print(f"base {np.round(b, 3)}: unreachable {n_bad} of {sum(len(v) for v in pts.values())} "
              f"{tried[-1]['unreachable_by_set']} clearance {min(v for v in tried[-1]['table_clearance_m'].values() if v is not None):.3f} m; default pose err {d[1]:.2f} mm {d[2]:.2f} deg", flush=True)
    ok = [(t, res) for t, res in zip(tried, results) if t["default_pose_err"][0] < 1.0 and t["default_pose_err"][1] < 1.0]
    if not ok:
        raise SystemExit("no candidate base reaches the default pose")
    if args.criterion == "relaxed":  # the overview's rule: all pass, the lowest base, then the most joint margin
        margin = lambda t: min(v for v in t["min_joint_margin_rad"].values() if v is not None)
        # ...among bases whose arm centre line stays CLEAR m from the table at every solution.
        clear = lambda t: min(v for v in t["table_clearance_m"].values() if v is not None)
        ok = [tr for tr in ok if clear(tr[0]) >= args.clearance] or ok
        t_best, (base, r, (q, pe, ae)) = min(ok, key=lambda tr: (tr[0]["unreachable"], tr[1][0][2], -margin(tr[0])))
    else:
        t_best, (base, r, (q, pe, ae)) = min(ok, key=lambda tr: (tr[0]["unreachable"], np.linalg.norm(tr[1][0] - KUKA_BASE)))
    # Both criteria at the chosen base.
    both = {c: _eval_base(palm_center, base, target, fdir, c)[1] for c in ("down", "relaxed")}
    both = {c: {"reached": sum(v["points"] - len(v["unreachable"]) for v in rr.values()),
                "of": sum(v["points"] for v in rr.values()),
                "by_set": {k: f'{v["points"] - len(v["unreachable"])}/{v["points"]}' for k, v in rr.items()},
                "min_joint_margin_rad": {k: v.get("min_joint_margin_rad") for k, v in rr.items()},
                "table_clearance_m": {k: v.get("table_clearance_m") for k, v in rr.items()}} for c, rr in both.items()}
    print("chosen base", base, "both criteria", both, flush=True)
    for t in tried:
        del t["unreachable_points"]

    # The default pose's world numbers.
    T = urdf.fk(dict(zip(ARM_JOINTS, q)), base=make_tf(None, base))
    Tp = T["palm_lower"]
    T7 = T["panda_link7"]
    centre = Tp[:3, :3] @ palm_center + Tp[:3, 3]
    pads = {}
    for tip, v in kin["pads"].items():
        Tt = T[tip]
        pads[tip] = {
            "offset_in_link": v["pad_offset_m"],
            "world": (Tt[:3, :3] @ np.array(v["pad_offset_m"]) + Tt[:3, 3]).tolist(),
        }
    link7_to_palm = np.linalg.inv(T7) @ Tp
    report = {
        "criterion": args.criterion,
        "chosen_base_both_criteria": both,
        "kuka_reference": ref,
        "base_search": tried,
        "robot_base": base.tolist(),
        "reach": r,
        "default_arm_pose": dict(zip(ARM_JOINTS, [round(float(x), 4) for x in q])),
        "default_pose_ik_err": {"pos_mm": pe, "ang_deg": ae},
        "palm_lower_world": {"pos": Tp[:3, 3].tolist(), "quat_wxyz": mat_to_quat(Tp[:3, :3]).tolist(),
                             "rpy": list(mat_to_rpy(Tp[:3, :3]))},
        "palm_center_world": centre.tolist(),
        "palm_center_minus_kuka_mm": ((centre - target) * 1e3).tolist(),
        "panda_link7_world": {"pos": T7[:3, 3].tolist(), "quat_wxyz": mat_to_quat(T7[:3, :3]).tolist()},
        # Isaac merges palm_lower (and leap_mount) into panda_link7: the palm body is panda_link7.
        "palm_center_offset_in_panda_link7": (link7_to_palm[:3, :3] @ palm_center + link7_to_palm[:3, 3]).tolist(),
        "palm_center_choice": args.palm_center,
        "palm_center_in_palm_lower": palm_center.tolist(),
        "sharpa_knuckle_offsets_m": offs,
        "palm_lower_in_panda_link7": {"pos": link7_to_palm[:3, 3].tolist(), "quat_wxyz": mat_to_quat(link7_to_palm[:3, :3]).tolist()},
        "pads_at_default": pads,
        "joint_margin_rad": {j: float(min(x - lo, hi - x)) for j, x, lo, hi in zip(ARM_JOINTS, q, chain.lower, chain.upper)},
    }
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("KUKA palm centre", np.round(target, 4), "fingers", np.round(fdir, 3))
    print("base", base, "default q", np.round(q, 4), f"err {pe:.3f} mm {ae:.3f} deg")
    print("palm_lower world", np.round(Tp[:3, 3], 4), "quat", np.round(mat_to_quat(Tp[:3, :3]), 4))
    print("palm centre offset in panda_link7", np.round(report["palm_center_offset_in_panda_link7"], 5))
    for k, v in pads.items():
        print("pad", k, np.round(v["world"], 4))


if __name__ == "__main__":
    main()
