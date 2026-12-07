"""Lane TI, decision 18 R2 (Kit-free): of the reset poses ti/reset_dump.py saved, how many start with any robot body
touching the table. MuJoCo on the URDF (one convex hull per collision mesh, as Isaac's importer), the robot's base and
each env's table pose from the dump; a reset touches when any robot geom's distance to the table box is <= --touch-mm
(2 mm: the contact offset of their scene, scene_utils._CONTACT_OFFSET). Lane I's tools venv (mujoco, numpy).

    python ti/reset_table_touch.py <dump dir> [--urdf assets/urdf/franka_leap/franka_leap_trainB.urdf]
"""
import argparse
import json
import re
import tempfile
from pathlib import Path

import mujoco
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("dump")
ap.add_argument("--urdf", default=None)
ap.add_argument("--touch-mm", type=float, default=2.0)
a = ap.parse_args()
D = Path(a.dump)
meta = json.loads((D / "meta.json").read_text())
REPO = Path(__file__).resolve().parents[1]
urdf = Path(a.urdf) if a.urdf else REPO / meta["robot_urdf"]
TABLE_HALF = np.array([0.2375, 0.2, 0.15])  # assets/urdf/table_narrow.urdf's box, centred on its root

txt = urdf.read_text()
mjx = (f'<mujoco><compiler meshdir="{urdf.parent}" strippath="false" discardvisual="true" '
       'fusestatic="true" balanceinertia="true"/></mujoco>')
txt = re.sub(r"(<robot[^>]*>)", r"\1" + mjx, txt, count=1)
txt = re.sub(r'filename="(?!/)([^"]+)"', lambda m: f'filename="{urdf.parent / m.group(1)}"', txt)
tmp = Path(tempfile.mkdtemp(prefix="ti_touch_"))
(tmp / "robot.urdf").write_text(txt)
m0 = mujoco.MjModel.from_xml_path(str(tmp / "robot.urdf"))
mujoco.mj_saveLastXML(str(tmp / "robot.xml"), m0)
spec = mujoco.MjSpec.from_file(str(tmp / "robot.xml"))
tb = spec.worldbody.add_body(); tb.name, tb.mocap = "table_body", True
g = tb.add_geom(); g.name, g.type, g.size = "table", mujoco.mjtGeom.mjGEOM_BOX, TABLE_HALF.tolist()
g.contype, g.conaffinity = 0, 0
m = spec.compile(); d = mujoco.MjData(m)
tg = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "table")
mocap = m.body_mocapid[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "table_body")]
bname = lambda b: mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "panda_link0"
robot_geoms = [i for i in range(m.ngeom) if i != tg]
names = meta["joint_names"]
qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in names]


def quat_mat(q):  # wxyz
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def mat_quat(R):
    q = np.empty(4)
    mujoco.mju_mat2Quat(q, R.reshape(-1))
    return q


res = {}
for s, fname in meta["files"].items():
    z = np.load(D / fname)
    Rb, pb = quat_mat(z["base_rot"]), z["base_pos"]  # the robot base in the world; MuJoCo's world = panda_link0
    n = len(z["joint_pos"]); touch = 0; dmin = []; bodies = {}
    for k in range(n):
        d.qpos[:] = 0.0
        for adr, v in zip(qadr, z["joint_pos"][k]):
            d.qpos[adr] = v
        Rt, pt = quat_mat(z["table_quat_wxyz"][k]), z["table_pos"][k]
        d.mocap_pos[mocap] = Rb.T @ (pt - pb)
        d.mocap_quat[mocap] = mat_quat(Rb.T @ Rt)
        mujoco.mj_forward(m, d)
        dist = [(mujoco.mj_geomDistance(m, d, gi, tg, 0.2, None), gi) for gi in robot_geoms]
        dm, gi = min(dist)
        dmin.append(dm)
        if 1000 * dm <= a.touch_mm:
            touch += 1
            for dd, gj in dist:
                if 1000 * dd <= a.touch_mm:
                    b = bname(m.geom_bodyid[gj]); bodies[b] = bodies.get(b, 0) + 1
    dmin = np.array(dmin)
    res[s] = {"resets": n, "touching": touch, "share": touch / n, "scale": z["scale"].tolist(),
              "min_dist_mm_p5_p50": [float(1000 * np.percentile(dmin, 5)), float(1000 * np.median(dmin))],
              "deepest_mm": float(-1000 * dmin.min()) if dmin.min() < 0 else 0.0,
              "bodies_touching": dict(sorted(bodies.items(), key=lambda kv: -kv[1]))}
    print(f"s={s}: {touch}/{n} resets touch the table ({100 * touch / n:.1f} %), deepest {res[s]['deepest_mm']:.1f} mm; "
          f"bodies {res[s]['bodies_touching']}", flush=True)
(D / "touch.json").write_text(json.dumps({"meta": meta, "touch_mm": a.touch_mm, "results": res}, indent=1))
