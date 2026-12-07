"""Lane I, step 11 (check I9): the Panda's base on the table top (decision 10, amended 12-06), Kit-free.

Mathias, 12-06: both real Frankas are mounted on the table. So the base goes at the table top's
height, x = 0, facing the table (the yaw that turns the Panda's front, panda_link0 +x, toward the
table's centre: -90 deg here; identity is measured too, for the record), at the closest y behind the
table's edge where
  * the base's footprint (panda_link0's collision hull, turned by the yaw) is clear of the table box;
  * decision 10's reach rule holds at all 180 points (default_pose.reach_points / RELAXED_CONES: the
    palm centre on the point within 1 mm, the palm within 45 deg of down at the object starts and over
    the holes and pocket, not facing up across the goal volume);
  * the arm's centre line (the base to panda_link6) stays >= 8 cm from the table at every solution.
For each point the IK tries seeds until a solution meets the rule and the 8 cm (and, if it can, has no
robot self-collision); a point counts as reached when one does.
Then the default arm pose by IK: the palm centre on the KUKA's palm centre, the palm facing down, the
fingers along the Sharpa's horizontal direction, with the largest joint margin (the smallest distance
of any joint to its limit, maximised over the arm's self-motion); the palm and the 4 pads at it.

Reported beside the rule, not part of it: robot self-collision at each solution (MuJoCo on the URDF:
one convex hull per mesh, fixed joints fused, as Isaac Lab's importer; the spec's filter with
decisions 11 and 12), and the arm's hulls (panda_link0 to panda_link6) against the table box.

Assets come from --assets-root (lane I measures on p2p/train-isaac's: `git archive` of the branch);
the code is default_pose.py's, unchanged. Lane I's tools venv (numpy, scipy, mujoco, trimesh):

    python scripts/franka_leap/table_base.py --assets-root <export> --kinematics <kinematics.json> --out <report.json>
"""
from __future__ import annotations

import argparse
import json
import math
import re
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

import default_pose as dp
from build_urdf import ARM_JOINTS
from urdf_kin import Urdf, axis_angle_mat, make_tf, mat_to_quat, mat_to_rpy

CLEAR_M = 0.08
POS_TOL_MM, ANG_TOL_DEG = 1.0, 1.0
SELF_TOL_MM = 1.0  # a robot-robot overlap deeper than this counts as a self-collision
TABLE_CENTRE = (dp.TABLE_MIN + dp.TABLE_MAX) / 2
TABLE_HALF = (dp.TABLE_MAX - dp.TABLE_MIN) / 2
TABLE_TOP = float(dp.TABLE_MAX[2])
FINGERS = (
    ("mcp_joint", "pip", "dip", "fingertip"),
    ("mcp_joint_2", "pip_2", "dip_2", "fingertip_2"),
    ("mcp_joint_3", "pip_3", "dip_3", "fingertip_3"),
    ("pip_4", "thumb_pip", "thumb_dip", "thumb_fingertip"),
)
ARGS = None  # set in main(), inherited by the workers (fork)


def rz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class Base:
    """The robot base: position (x, y, z) and yaw about world z."""

    def __init__(self, y, yaw_deg, x=0.0, z=TABLE_TOP):
        self.p = np.array([x, y, z], float)
        self.yaw_deg = float(yaw_deg)
        self.R = rz(math.radians(yaw_deg))

    def to_base(self, p_w):
        return self.R.T @ (np.asarray(p_w, float) - self.p)

    def dir_to_base(self, v):
        return self.R.T @ np.asarray(v, float)

    def tf(self):
        return make_tf(self.R, self.p)

    def quat_wxyz(self):
        return mat_to_quat(self.R).tolist()


def spec_filter():
    """robots.py's _franka_leap_self_collision_filter() on p2p/train-isaac: each jointed pair, the palm with
    each finger's second body, palm-thumb_dip (decision 11), each finger's mcp_joint-dip (decision 12)."""
    src = (Path(ARGS.assets_root) / "isaacsimenvs/tasks/play/robots.py").read_text()
    assert 'pairs.add((palm, "thumb_dip"))' in src and "pairs.add((chain[0], chain[2]))" in src, "filter changed"
    arm = [f"panda_link{i}" for i in range(8)]
    pairs = {frozenset(p) for p in zip(arm[:-1], arm[1:])}
    for chain in FINGERS:
        links = ("panda_link7", *chain)
        pairs.update(frozenset(p) for p in zip(links[:-1], links[1:]))
        pairs.add(frozenset(("panda_link7", chain[1])))
    pairs.add(frozenset(("panda_link7", "thumb_dip")))
    for chain in FINGERS[:3]:
        pairs.add(frozenset((chain[0], chain[2])))
    return pairs


class Collider:
    """MuJoCo on the URDF, in the base frame (panda_link0 is MuJoCo's world), plus the table box."""

    def __init__(self, urdf: Path):
        import mujoco

        self.mj = mujoco
        txt = urdf.read_text()
        mjx = (f'<mujoco><compiler meshdir="{urdf.parent}" strippath="false" discardvisual="true" '
               'fusestatic="true" balanceinertia="true"/></mujoco>')
        txt = re.sub(r"(<robot[^>]*>)", r"\1" + mjx, txt, count=1)
        txt = re.sub(r'filename="(?!/)([^"]+)"', lambda m: f'filename="{urdf.parent / m.group(1)}"', txt)
        tmp = Path(tempfile.mkdtemp(prefix="lanei_"))
        (tmp / "robot.urdf").write_text(txt)
        m0 = mujoco.MjModel.from_xml_path(str(tmp / "robot.urdf"))
        mujoco.mj_saveLastXML(str(tmp / "robot.xml"), m0)
        spec = mujoco.MjSpec.from_file(str(tmp / "robot.xml"))
        tb = spec.worldbody.add_body()  # a mocap body: MuJoCo keeps world-body geoms where they were compiled
        tb.name, tb.mocap = "table_body", True
        g = tb.add_geom()
        g.name, g.type, g.size = "table", mujoco.mjtGeom.mjGEOM_BOX, TABLE_HALF.tolist()
        g.contype, g.conaffinity = 0, 0  # distances only (mj_geomDistance); no contacts with the table
        self.m = spec.compile()
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
        self.mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table_body")]
        self.arm_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in ARM_JOINTS]
        bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)
        self.gbody = ["panda_link0" if m.geom_bodyid[i] == 0 else bname(m.geom_bodyid[i]) for i in range(m.ngeom)]
        assert self.gbody.count("panda_link0") == 1, self.gbody
        arm_bodies = {f"panda_link{i}" for i in range(7)}
        self.arm_geoms = [i for i in range(m.ngeom) if i != self.tg and self.gbody[i] in arm_bodies]
        self.filtered = spec_filter()
        # contacts within 0 mm only (penetrations); the world body's own geoms never collide (link0, table)

    def check(self, q_arm, base: Base):
        mujoco, m, d = self.mj, self.m, self.d
        d.qpos[:] = 0.0  # the hand at zero, as every reset
        for a, v in zip(self.arm_adr, q_arm):
            d.qpos[a] = v
        d.mocap_pos[self.mocap] = base.R.T @ (TABLE_CENTRE - base.p)
        d.mocap_quat[self.mocap] = mat_to_quat(base.R.T)
        mujoco.mj_forward(m, d)
        self.table_xpos = d.geom_xpos[self.tg].copy()
        selfc = {}
        for c in d.contact[: d.ncon]:
            if self.tg in (c.geom1, c.geom2):
                continue
            a, b = self.gbody[c.geom1], self.gbody[c.geom2]
            if a == b or frozenset((a, b)) in self.filtered:
                continue
            pen = -1000.0 * c.dist
            if pen > SELF_TOL_MM:
                k = " - ".join(sorted((a, b)))
                selfc[k] = round(max(selfc.get(k, 0.0), pen), 1)
        hull = min(mujoco.mj_geomDistance(m, d, g, self.tg, 1.0, None) for g in self.arm_geoms)
        return selfc, float(hull)


_COLLIDER = None


def collider():
    global _COLLIDER
    if _COLLIDER is None:
        _COLLIDER = Collider(dp.FRANKA_URDF)
    return _COLLIDER


def centre_line_clearance(chain, base: Base, q):
    """dp.table_clearance for one solution, with a turned base: the base, panda_link1 .. panda_link6
    and points between them, against the table box (the wrist and hand must come near the table)."""
    T = np.eye(4)
    pts = [T[:3, 3].copy()]
    i = 0
    for origin, axis in chain.steps:
        T = T @ origin
        if axis is not None:
            T = T @ make_tf(axis_angle_mat(axis, q[i]))
            i += 1
        pts.append(T[:3, 3].copy())
    pts = pts[:7]
    seg = np.array([a + t * (b - a) for a, b in zip(pts[:-1], pts[1:]) for t in np.linspace(0, 1, 8)])
    P = seg @ base.R.T + base.p
    d = np.linalg.norm(np.maximum(0, np.maximum(dp.TABLE_MIN - P, P - dp.TABLE_MAX)), axis=1)
    return float(d.min()), float(np.linalg.norm(P[0] - np.clip(P[0], dp.TABLE_MIN, dp.TABLE_MAX)))


def link0_footprint(base: Base):
    """panda_link0's collision hull, turned and placed: its smallest gap to the table box in xy (m,
    negative = overlap; the hull's bottom sits on the table top's plane)."""
    import trimesh

    v = trimesh.load(dp.FRANKA_URDF.parent / "meshes/panda/collision/link0.stl").convex_hull.vertices
    w = v @ base.R.T + base.p
    # separating axes of a convex footprint vs the axis-aligned table rectangle: x, y and the hull's edges
    from scipy.spatial import ConvexHull

    xy = w[:, :2]
    poly = xy[ConvexHull(xy).vertices]
    rect = np.array([[dp.TABLE_MIN[0], dp.TABLE_MIN[1]], [dp.TABLE_MAX[0], dp.TABLE_MIN[1]],
                     [dp.TABLE_MAX[0], dp.TABLE_MAX[1]], [dp.TABLE_MIN[0], dp.TABLE_MAX[1]]])
    axes = [np.array([1.0, 0]), np.array([0, 1.0])]
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        e = b - a
        axes.append(np.array([-e[1], e[0]]) / np.linalg.norm(e))
    gap = -np.inf
    for ax in axes:
        p, r = poly @ ax, rect @ ax
        gap = max(gap, max(r.min() - p.max(), p.min() - r.max()))
    return float(gap), float(w[:, 1].min()), float(w[:, 2].min())


def solve_point(chain, base: Base, p_w, cone, prev, rng):
    """Seeds until a solution meets the rule within tolerance, keeps the 8 cm and, if possible, has no
    self-collision. Returns (tier, record): tier -1 none, 0 rule only, 1 + 8 cm, 2 + no self-collision."""
    tb = base.to_base(p_w)
    seeds = [prev, dp.DEXSUITE_HOME] + [rng.uniform(chain.lower, chain.upper) for _ in range(ARGS.seeds - 2)]
    best = (-1, None)
    for s in seeds:
        q, pe, ae = dp.ik(chain, np.zeros(3), tb, seeds=[s], cone_deg=cone)
        if not (pe < POS_TOL_MM and ae < ANG_TOL_DEG):
            continue
        clear, base_pt = centre_line_clearance(chain, base, q)
        tier, selfc, hull = 0, None, None
        if clear >= CLEAR_M - 1e-9:
            tier = 1
            selfc, hull = collider().check(q, base)
            if not selfc:
                tier = 2
        rec = {"q": q, "pos_err_mm": pe, "ang_err_deg": ae, "centre_line_clearance_m": clear,
               "self_collision_mm": selfc, "arm_hull_to_table_m": hull}
        if tier > best[0] or (tier == best[0] and best[1] is not None and clear > best[1]["centre_line_clearance_m"]):
            best = (tier, rec)
        if tier == 2:
            break
    return best


def eval_base(y, yaw_deg, criterion="relaxed"):
    t0 = time.time()
    base = Base(y, yaw_deg)
    chain = dp.ArmChain(Urdf(dp.FRANKA_URDF), dp.PALM_CENTER)
    rng = np.random.default_rng(0)
    gap, foot_min_y, _ = link0_footprint(base)
    out = {"base": base.p.tolist(), "yaw_deg": yaw_deg, "criterion": criterion, "footprint_gap_m": gap,
           "footprint_min_y_m": foot_min_y, "sets": {}}
    prev = dp.DEXSUITE_HOME.copy()
    tiers_all = []
    worst_margin = np.inf
    min_clear, min_hull, base_pt_clear = np.inf, np.inf, None
    selfc_points = []
    for k, ps in dp.reach_points().items():
        cone = dp.RELAXED_CONES[k] if criterion == "relaxed" else None
        miss, tiers = [], []
        for p in sorted(ps, key=lambda p: -np.linalg.norm(p - base.p)):
            tier, rec = solve_point(chain, base, p, cone, prev, rng)
            tiers.append(tier)
            if tier < 0:
                miss.append([round(float(x), 4) for x in p])
                continue
            prev = rec["q"]
            if tier >= 1:
                q = rec["q"]
                worst_margin = min(worst_margin, float(np.min(np.minimum(q - chain.lower, chain.upper - q))))
                min_clear = min(min_clear, rec["centre_line_clearance_m"])
                min_hull = min(min_hull, rec["arm_hull_to_table_m"])
            if tier == 1:
                selfc_points.append({"set": k, "point": [round(float(x), 4) for x in p], "pairs_mm": rec["self_collision_mm"]})
            if tier == 0:
                miss.append([round(float(x), 4) for x in p] + ["clearance %.3f" % rec["centre_line_clearance_m"]])
        out["sets"][k] = {"points": len(ps), "reached_rule": sum(t >= 0 for t in tiers),
                          "reached_rule_and_8cm": sum(t >= 1 for t in tiers),
                          "and_no_self_collision": sum(t >= 2 for t in tiers), "missed": miss}
        tiers_all += tiers
    _, base_pt_clear = centre_line_clearance(chain, base, dp.DEXSUITE_HOME)
    out.update({
        "points": len(tiers_all),
        "reached_rule": sum(t >= 0 for t in tiers_all),
        "reached_rule_and_8cm": sum(t >= 1 for t in tiers_all),
        "and_no_self_collision": sum(t >= 2 for t in tiers_all),
        "self_collision_points": selfc_points,
        "min_joint_margin_rad": worst_margin,
        "min_centre_line_clearance_m": min_clear,
        "base_point_clearance_m": base_pt_clear,
        "min_arm_hull_to_table_m": min_hull,
        "passes": bool(gap >= 0 and all(t >= 1 for t in tiers_all)),
        "seconds": time.time() - t0,
    })
    return out


def max_margin_pose(base: Base, target_w, fdir_w, n_starts=24):
    """The default arm pose: palm centre on target, palm normal down, fingers along fdir (horizontal);
    among the arm's self-motion, the largest smallest-joint-margin (SLSQP on (q, t): max t, q within
    [lo + t, hi - t], the pose as equality constraints), from IK solutions at random seeds; ties broken
    by the next-smallest margins in order."""
    chain = dp.ArmChain(Urdf(dp.FRANKA_URDF), dp.PALM_CENTER)
    lo, hi = chain.lower, chain.upper
    tb, fb = base.to_base(target_w), base.dir_to_base(fdir_w)
    perp = np.cross([0.0, 0.0, 1.0], fb)

    def pose(q):
        T = chain.palm(q)
        p = T[:3, :3] @ chain.c + T[:3, 3]
        return p, T[:3, :3] @ dp.PALM_NORMAL_LOCAL, T[:3, :3] @ dp.FINGER_DIR_LOCAL

    def eq(x):
        p, n, f = pose(x[:7])
        return np.concatenate([(p - tb) * 1e3, n[:2] * 57.3, [f @ perp * 57.3]])

    def errs(q):
        p, n, f = pose(q)
        return (float(np.linalg.norm(p - tb) * 1e3), math.degrees(math.acos(np.clip(-n[2], -1, 1))),
                math.degrees(math.acos(np.clip(f @ fb, -1, 1))))

    cons = [{"type": "eq", "fun": eq},
            {"type": "ineq", "fun": lambda x: np.concatenate([x[:7] - lo - x[7], hi - x[:7] - x[7]])}]
    rng = np.random.default_rng(2)
    tried, best = [], None
    for _ in range(n_starts):
        q0, pe, ae = dp.ik(chain, np.zeros(3), tb, finger_dir=fb, seeds=[rng.uniform(lo, hi)], margin=0.0)
        if not (pe < 0.01 and ae < 0.01):
            continue
        x0 = np.r_[q0, float(np.min(np.minimum(q0 - lo, hi - q0)))]
        r = minimize(lambda x: -x[7], x0, jac=lambda x: np.r_[np.zeros(7), -1.0], constraints=cons,
                     method="SLSQP", options={"maxiter": 800, "ftol": 1e-12})
        q = r.x[:7]
        e = errs(q)
        m = float(np.min(np.minimum(q - lo, hi - q)))
        tried.append({"start_margin": float(x0[7]), "margin": m, "errs": e, "q": [round(float(v), 4) for v in q]})
        # The largest smallest margin; ties (the arm's mirror postures share it) go to the larger next
        # margins, compared in order (lexicographic on the sorted margins, to 1e-4 rad).
        key = tuple(np.round(np.sort(np.minimum(q - lo, hi - q)), 4))
        if max(e[0], e[1], e[2]) < 0.01 and (best is None or key > best[3]):
            best = (q, m, e, key)
    return (best[:3] if best else None), tried


def default_pose_report(base: Base, kin, ref, n_starts=24):
    (q, margin, e), tried = max_margin_pose(base, np.array(ref["palm_center_world"]), np.array(ref["fingers_dir_horizontal"]), n_starts)
    chain = dp.ArmChain(Urdf(dp.FRANKA_URDF), dp.PALM_CENTER)
    urdf = Urdf(dp.FRANKA_URDF)
    T = urdf.fk(dict(zip(ARM_JOINTS, q)), base=base.tf())
    Tp, T7 = T["palm_lower"], T["panda_link7"]
    centre = Tp[:3, :3] @ dp.PALM_CENTER + Tp[:3, 3]
    pads = {tip: (T[tip][:3, :3] @ np.array(v["pad_offset_m"]) + T[tip][:3, 3]).tolist() for tip, v in kin["pads"].items()}
    clear, _ = centre_line_clearance(chain, base, q)
    selfc, hull = collider().check(q, base)
    margins = {j: float(min(x - l, h - x)) for j, x, l, h in zip(ARM_JOINTS, q, chain.lower, chain.upper)}
    return {
        "default_arm_pose": dict(zip(ARM_JOINTS, [round(float(x), 4) for x in q])),
        "min_joint_margin_rad": margin, "joint_margin_rad": margins,
        "errors_mm_deg_deg": e, "slsqp_starts": tried,
        "palm_lower_world": {"pos": Tp[:3, 3].tolist(), "quat_wxyz": mat_to_quat(Tp[:3, :3]).tolist(),
                             "rpy": list(mat_to_rpy(Tp[:3, :3]))},
        "panda_link7_world": {"pos": T7[:3, 3].tolist(), "quat_wxyz": mat_to_quat(T7[:3, :3]).tolist()},
        "palm_center_world": centre.tolist(),
        "palm_center_minus_kuka_mm": ((centre - np.array(ref["palm_center_world"])) * 1e3).tolist(),
        "pads_world": pads,
        "centre_line_clearance_m": clear, "self_collision_mm": selfc, "arm_hull_to_table_m": hull,
    }


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--assets-root", required=True)
    ap.add_argument("--kinematics", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--yaws", type=float, nargs="+", default=[-90.0, 0.0])
    ap.add_argument("--y-step", type=float, default=0.01)
    ap.add_argument("--y-count", type=int, default=16)
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=10)
    ap.add_argument("--only", type=float, nargs=2, default=None, help="one base: y yaw_deg (timing)")
    ap.add_argument("--margin-ys", type=float, nargs="+", default=None,
                    help="only the default pose's largest joint margin at these y (yaw --margin-yaw)")
    ap.add_argument("--margin-yaw", type=float, default=-90.0)
    ap.add_argument("--report-base", type=float, nargs=2, default=None,
                    help="one chosen base, y yaw_deg: the reach rule, palm straight down, and the default pose")
    ap.add_argument("--starts", type=int, default=24, help="IK starts for the default pose's largest margin")
    ARGS = ap.parse_args()
    root = Path(ARGS.assets_root)
    dp.FRANKA_URDF = root / "assets/urdf/franka_leap/franka_leap.urdf"
    dp.KUKA_URDF = root / "assets/urdf/kuka_sharpa_description/iiwa14_left_sharpa_adjusted_restricted.urdf"
    # The table and the workspace as the assets give them (default_pose's constants must agree).
    box = re.search(r'<collision>.*?<box size="([\d. ]+)"', (root / "assets/urdf/table_narrow.urdf").read_text(), re.S)
    assert np.allclose([float(v) for v in box.group(1).split()], dp.TABLE_MAX - dp.TABLE_MIN), box.group(1)
    for yml in ("PlayFrankaLeap.yaml", "PreciseAssemblyFrankaLeap.yaml"):
        s = (root / "isaacsimenvs/cfg/task" / yml).read_text()
        assert "target_volume_mins: [-0.35, -0.2, 0.6]" in s and "target_volume_maxs: [0.35, 0.2, 0.95]" in s, yml
        assert "table_reset_z: 0.38" in s and "reset_position_noise_x: 0.1" in s and "reset_position_noise_y: 0.1" in s, yml
    s = (root / "isaacsimenvs/cfg/task/PreciseAssemblyFrankaLeap.yaml").read_text()
    assert "hole_x_range: [-0.1875, 0.1875]" in s and "hole_y_range: [-0.1, 0.1]" in s
    kin = json.loads(Path(ARGS.kinematics).read_text())
    ref = dp.kuka_reference()

    if ARGS.report_base:
        y, yaw = ARGS.report_base
        base = Base(y, yaw)
        dpr = default_pose_report(base, kin, ref, ARGS.starts)
        optima = []
        for t in sorted((t for t in dpr["slsqp_starts"] if max(t["errs"]) < 0.01), key=lambda t: -t["margin"]):
            q = np.array(t["q"])
            if all(np.abs(q - np.array(o["q"])).max() > 0.05 for o in optima):
                optima.append({"margin": t["margin"], "q": t["q"], "self_collision_mm": collider().check(q, base)[0]})
        rep = {"base": base.p.tolist(), "yaw_deg": yaw, "base_quat_wxyz": base.quat_wxyz(), "kuka_reference": ref,
               "reach_rule": eval_base(y, yaw, "relaxed"), "palm_down": eval_base(y, yaw, "down"),
               "default_pose": dpr, "default_pose_optima": optima}
        Path(ARGS.out).write_text(json.dumps(rep, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        rr, pdn = rep["reach_rule"], rep["palm_down"]
        print(f"base {np.round(base.p, 4).tolist()} yaw {yaw} quat {np.round(base.quat_wxyz(), 5).tolist()}")
        print(f"reach rule {rr['reached_rule']}/{rr['points']}, +8 cm {rr['reached_rule_and_8cm']}, +no self-coll {rr['and_no_self_collision']}; "
              f"centre line min {rr['min_centre_line_clearance_m']:.3f} m, hulls min {rr['min_arm_hull_to_table_m']:.3f} m, footprint gap {rr['footprint_gap_m']:.4f} m; "
              f"by set {[(k, v['reached_rule_and_8cm'], v['points']) for k, v in rr['sets'].items()]}")
        print(f"palm down {pdn['reached_rule']}/{pdn['points']}, +8 cm {pdn['reached_rule_and_8cm']}, +no self-coll {pdn['and_no_self_collision']}; "
              f"by set {[(k, v['reached_rule'], v['points']) for k, v in pdn['sets'].items()]}")
        print(f"default q {list(dpr['default_arm_pose'].values())} margin {dpr['min_joint_margin_rad']:.4f} "
              f"margins {[round(v, 3) for v in dpr['joint_margin_rad'].values()]} errs {dpr['errors_mm_deg_deg']}; "
              f"clearance {dpr['centre_line_clearance_m']:.3f}, hulls {dpr['arm_hull_to_table_m']:.3f}, self {dpr['self_collision_mm']}")
        print("palm_lower", np.round(dpr["palm_lower_world"]["pos"], 4).tolist(), np.round(dpr["palm_lower_world"]["quat_wxyz"], 4).tolist(),
              "link7", np.round(dpr["panda_link7_world"]["pos"], 4).tolist(), np.round(dpr["panda_link7_world"]["quat_wxyz"], 4).tolist(),
              "palm centre", np.round(dpr["palm_center_world"], 4).tolist(), "minus KUKA mm", np.round(dpr["palm_center_minus_kuka_mm"], 6).tolist())
        print("pads", {k: np.round(v, 4).tolist() for k, v in dpr["pads_world"].items()})
        print(f"IK starts {len(dpr['slsqp_starts'])} converged; distinct optima:")
        for o in optima[:6]:
            print(f"   margin {o['margin']:.4f} q {np.round(o['q'], 4).tolist()} self {o['self_collision_mm']}")
        return
    if ARGS.margin_ys:
        out = []
        for y in ARGS.margin_ys:
            base = Base(y, ARGS.margin_yaw)
            r = default_pose_report(base, kin, ref)
            worst = min(r["joint_margin_rad"], key=r["joint_margin_rad"].get)
            out.append({"y": y, "yaw_deg": ARGS.margin_yaw, **r})
            print(f"y {y:.3f}: margin {r['min_joint_margin_rad']:.3f} rad ({worst}); q {list(r['default_arm_pose'].values())}; "
                  f"clearance {r['centre_line_clearance_m']:.3f} m, hulls {r['arm_hull_to_table_m']:.3f} m, self {r['self_collision_mm']}", flush=True)
        Path(ARGS.out).write_text(json.dumps(out, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
        return
    if ARGS.only:
        r = eval_base(ARGS.only[0], ARGS.only[1])
        print(json.dumps({k: v for k, v in r.items() if k not in ("self_collision_points",)}, indent=1, default=str))
        return

    cands = []
    first_y = {}
    for yaw in ARGS.yaws:
        _, foot_min_y, _ = link0_footprint(Base(0.0, yaw))  # base at y = 0: the hull's reach toward -y
        y0 = float(dp.TABLE_MAX[1] - foot_min_y)  # the footprint just clear
        first_y[yaw] = y0
        start = math.ceil(round(y0 / ARGS.y_step, 6)) * ARGS.y_step
        cands += [(round(start + i * ARGS.y_step, 4), yaw) for i in range(ARGS.y_count)]
    t0 = time.time()
    with Pool(min(ARGS.jobs, len(cands))) as pool:
        results = pool.starmap(eval_base, cands)
    for r in results:
        print(f"yaw {r['yaw_deg']:+5.0f} y {r['base'][1]:.3f}: footprint gap {r['footprint_gap_m'] * 1e3:6.1f} mm; "
              f"rule {r['reached_rule']}/{r['points']}, +8 cm {r['reached_rule_and_8cm']}, +no self-coll "
              f"{r['and_no_self_collision']}; base point {r['base_point_clearance_m'] * 100:.1f} cm, centre line min "
              f"{r['min_centre_line_clearance_m'] * 100:.1f} cm, hulls min {r['min_arm_hull_to_table_m'] * 100:.1f} cm; "
              f"margin {r['min_joint_margin_rad']:.3f}; {'PASS' if r['passes'] else 'fail'} ({r['seconds']:.0f} s)", flush=True)
    chosen = {}
    for yaw in ARGS.yaws:
        rs = sorted([r for r in results if r["yaw_deg"] == yaw], key=lambda r: r["base"][1])
        ok = [r for r in rs if r["passes"]]
        ok2 = [r for r in ok if r["and_no_self_collision"] == r["points"]]
        chosen[yaw] = {"footprint_clear_from_y": first_y[yaw],
                       "closest_passing": ok[0] if ok else None,
                       "closest_passing_without_self_collision": ok2[0] if ok2 else None}
    report = {"assets_root": str(root), "kuka_reference": ref, "rule": {
        "reach": "default_pose.reach_points + RELAXED_CONES (decision 10), within 1 mm and 1 deg",
        "clearance_m": CLEAR_M, "self_collision_tol_mm": SELF_TOL_MM, "seeds_per_point": ARGS.seeds},
        "scan": results, "chosen": chosen, "default_pose": {}, "palm_down_counts": {}, "scan_seconds": time.time() - t0}
    for yaw, c in chosen.items():
        if c["closest_passing"] is None:
            print(f"yaw {yaw}: no passing base in the scan")
            continue
        y = c["closest_passing"]["base"][1]
        base = Base(y, yaw)
        report["default_pose"][str(yaw)] = dict(base=base.p.tolist(), base_quat_wxyz=base.quat_wxyz(),
                                               **default_pose_report(base, kin, ref))
        report["palm_down_counts"][str(yaw)] = eval_base(y, yaw, "down")
        dpr = report["default_pose"][str(yaw)]
        pdc = report["palm_down_counts"][str(yaw)]
        print(f"CHOSEN yaw {yaw:+.0f}: base {np.round(base.p, 4)} quat {np.round(base.quat_wxyz(), 5)}; default q "
              f"{list(dpr['default_arm_pose'].values())} margin {dpr['min_joint_margin_rad']:.3f} rad, errs {np.round(dpr['errors_mm_deg_deg'], 5)}; "
              f"clearance {dpr['centre_line_clearance_m']:.3f}, self {dpr['self_collision_mm']}; palm-down {pdc['reached_rule']}/{pdc['points']} "
              f"(+8 cm {pdc['reached_rule_and_8cm']})", flush=True)
    Path(ARGS.out).write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print("wrote", ARGS.out)


if __name__ == "__main__":
    main()
