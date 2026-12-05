"""Lane I, step 6 (check I3's shortfalls): which of franka_leap's own link pairs overlap, Kit-free.

Isaac imports franka_leap.urdf with Isaac Lab's default collider, one convex hull per collision
mesh (UrdfConverterCfg.collider_type = "convex_hull"), merges the fixed joints (palm_lower and
leap_mount into panda_link7), skips each jointed (parent-child) pair, and filters the pairs of
RobotSpec.self_collision_filter. MuJoCo does the same here: one convex hull per mesh, fixed joints
fused, parent-child contacts off; the filter's extra pairs are dropped after.

For the default pose (arm default, hand all zero, as the env resets) and for every joint at each
limit with the others at the default (the sweep of isaac_robot_check.py), it lists the pairs that
overlap and by how much (mm).

    python scripts/franka_leap/self_collision_pairs.py --out <report.json>   (lane I's tools venv: mujoco, numpy)
"""
from __future__ import annotations

import argparse
import ast
import json
import re
import tempfile
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
URDF = REPO / "assets/urdf/franka_leap/franka_leap.urdf"
ROBOTS = REPO / "isaacsimenvs/tasks/play/robots.py"


def _spec_values():
    """The arm default and the filter, from robots.py without importing Isaac."""
    src = ROBOTS.read_text()
    block = src[src.index("FRANKA_LEAP = RobotSpec("):]
    m = re.search(r"arm_default_joint_pos=(\{.*?\})", block, re.S)
    arm_default = ast.literal_eval(m.group(1))
    fingers = (
        ("mcp_joint", "pip", "dip", "fingertip"),
        ("mcp_joint_2", "pip_2", "dip_2", "fingertip_2"),
        ("mcp_joint_3", "pip_3", "dip_3", "fingertip_3"),
        ("pip_4", "thumb_pip", "thumb_dip", "thumb_fingertip"),
    )
    assert "_LEAP_FINGERS = (" in src and all(f'"{c[0]}"' in src for c in fingers)
    pairs = set()
    arm = [f"panda_link{i}" for i in range(8)]
    pairs.update(frozenset(p) for p in zip(arm[:-1], arm[1:]))
    for chain in fingers:
        links = ("panda_link7", *chain)
        pairs.update(frozenset(p) for p in zip(links[:-1], links[1:]))
        pairs.add(frozenset(("panda_link7", chain[1])))
    return arm_default, pairs


def build_model():
    txt = URDF.read_text()
    mj = (f'<mujoco><compiler meshdir="{URDF.parent}" strippath="false" discardvisual="true" '
          'fusestatic="true" balanceinertia="true"/></mujoco>')
    txt = re.sub(r"(<robot[^>]*>)", r"\1" + mj, txt, count=1)
    # strippath=false keeps the folders; make the paths absolute so the temp file can live anywhere
    txt = re.sub(r'filename="(?!/)([^"]+)"', lambda m: f'filename="{URDF.parent / m.group(1)}"', txt)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        f.write(txt)
    return mujoco.MjModel.from_xml_path(f.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-mm", type=float, default=0.5, help="report overlaps deeper than this")
    args = ap.parse_args()
    arm_default, filtered = _spec_values()
    m = build_model()
    d = mujoco.MjData(m)
    body = lambda i: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i)
    joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
    q0 = np.zeros(m.nq)
    for j, n in enumerate(joints):
        q0[m.jnt_qposadr[j]] = arm_default.get(n, 0.0)

    def overlaps(q):
        d.qpos[:] = q
        mujoco.mj_forward(m, d)
        out = {}
        for c in d.contact[: d.ncon]:
            a, b = body(m.geom_bodyid[c.geom1]), body(m.geom_bodyid[c.geom2])
            if frozenset((a, b)) in filtered or a == b:
                continue
            k = " - ".join(sorted((a, b)))
            out[k] = max(out.get(k, 0.0), -1000.0 * c.dist)
        return {k: round(v, 1) for k, v in sorted(out.items(), key=lambda kv: -kv[1]) if v > args.min_mm}

    rep = {"urdf": str(URDF.relative_to(REPO)), "collider": "convex hull per mesh (MuJoCo), as Isaac Lab's default",
           "filtered_pairs": sorted(" - ".join(sorted(p)) for p in filtered),
           "default_pose": overlaps(q0), "sweep": {}}
    for j, n in enumerate(joints):
        lo, hi = m.jnt_range[j]
        for phase, v in (("lower", lo), ("upper", hi)):
            q = q0.copy()
            q[m.jnt_qposadr[j]] = v
            # pairs that overlap here and not at the default, or deeper than there by > --min-mm
            base = rep["default_pose"]
            new = {k: x for k, x in overlaps(q).items() if x > base.get(k, 0.0) + (args.min_mm if k in base else 0.0)}
            rep["sweep"].setdefault(n, {})[phase] = {"limit": float(v), "new_overlaps_mm": new}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rep, indent=1))
    print("default pose overlaps (mm):", rep["default_pose"])
    for n, r in rep["sweep"].items():
        for phase in ("lower", "upper"):
            if r[phase]["new_overlaps_mm"]:
                print(f"{n:13s} {phase:5s} {r[phase]['limit']:+.3f}: {r[phase]['new_overlaps_mm']}")


if __name__ == "__main__":
    main()
