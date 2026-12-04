"""Lane I's Kit-free checks of assets/urdf/franka_leap/franka_leap.urdf against DexSuite's MJCFs
(P2P robot spec sections 1-3, 6). Writes a JSON report.

  I1  Panda FK (URDF) vs panda_nohand.xml at 20 random poses: every link and the attachment frame.
  I2  LEAP: the 16 joints mapped URDF <-> MJCF (axis, origin, limits), every body's pose at 20 random
      hand poses; the official LEAP URDF's limits vs the spec's.
      Masses: official URDF vs MJCF vs ours.
  Pads: the centre of each soft tip's contact face, in its fingertip link's frame.

Usage (math-desktop, lane I's tools venv): python scripts/franka_leap/check_kinematics.py
    --dexsuite ~/p2p-leap/Dexsuite/dexsuite --leap-urdf <official robot.urdf> --out <report.json>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from build_urdf import ARM_JOINTS, LEAP_JOINTS, LEAP_LINK_TO_BODY, PANDA_LINK_TO_BODY, hand_limits
from urdf_kin import Urdf, quat_to_mat, rot_angle_deg

ROOT = Path(__file__).resolve().parents[2]
URDF = ROOT / "assets/urdf/franka_leap/franka_leap.urdf"
FINGERTIPS = ("fingertip", "fingertip_2", "fingertip_3", "thumb_fingertip")
#: MJCF tip geom per fingertip. The index uses the middle's: right_hand.xml puts if_tip 18 mm off
#: (spec section 1, the bug lane D fixes); every other number of the three fingers is the same.
TIP_GEOM = {"fingertip": "mf_tip", "fingertip_2": "mf_tip", "fingertip_3": "rf_tip", "thumb_fingertip": "th_tip"}
LAST_JOINT = {"fingertip": "if_dip", "fingertip_2": "mf_dip", "fingertip_3": "rf_dip", "thumb_fingertip": "th_ipl"}


def mj_load(path):
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(path))
    return m, mujoco.MjData(m)


def mj_body_poses(m, d, qpos_by_joint: dict[str, float], free_identity: bool):
    import mujoco

    d.qpos[:] = m.qpos0
    if free_identity:
        d.qpos[0:3] = 0
        d.qpos[3:7] = (1, 0, 0, 0)
    for k, v in qpos_by_joint.items():
        d.qpos[m.jnt_qposadr[m.joint(k).id]] = v
    mujoco.mj_kinematics(m, d)
    out = {}
    for b in range(1, m.nbody):
        T = np.eye(4)
        T[:3, :3] = d.xmat[b].reshape(3, 3)
        T[:3, 3] = d.xpos[b]
        out[m.body(b).name] = T
    return out


def check_panda(urdf: Urdf, ds: Path, rng) -> dict:
    m, d = mj_load(ds / "models/manipulators/franka/assets/panda_nohand.xml")
    names = {**PANDA_LINK_TO_BODY, "leap_mount": "attachment"}
    lims = np.array([(urdf.joints[j].lower, urdf.joints[j].upper) for j in ARM_JOINTS])
    mj_lims = np.array([m.jnt_range[m.joint(f"joint{i}").id] for i in range(1, 8)])
    worst_pos, worst_rot = 0.0, 0.0
    for _ in range(20):
        q = rng.uniform(lims[:, 0], lims[:, 1])
        Tu = urdf.fk(dict(zip(ARM_JOINTS, q)))
        Tm = mj_body_poses(m, d, {f"joint{i + 1}": q[i] for i in range(7)}, free_identity=False)
        for lu, bm in names.items():
            worst_pos = max(worst_pos, float(np.linalg.norm(Tu[lu][:3, 3] - Tm[bm][:3, 3])))
            worst_rot = max(worst_rot, rot_angle_deg(Tu[lu][:3, :3], Tm[bm][:3, :3]))
    return {
        "poses": 20,
        "frames_compared": [f"{a}<->{b}" for a, b in names.items()],
        "max_pos_diff_mm": worst_pos * 1e3,
        "max_rot_diff_deg": worst_rot,
        "max_limit_diff_rad": float(np.abs(lims - mj_lims).max()),
        "velocity_limits": [urdf.joints[j].velocity for j in ARM_JOINTS],
        "effort_limits": [urdf.joints[j].effort for j in ARM_JOINTS],
    }


def check_leap(urdf: Urdf, ds: Path, official: Urdf, rng) -> dict:
    m, d = mj_load(ds / "models/grippers/leap/assets/right_hand.xml")
    hand = list(LEAP_JOINTS.values())
    # Joint mapping: axis and origin, in the parent's frame (= the MJCF parent body's frame).
    rows = []
    T0u = urdf.fk({})
    T0m = mj_body_poses(m, d, {}, free_identity=True)
    palm_u = np.linalg.inv(T0u["palm_lower"])
    for off_name, name in LEAP_JOINTS.items():
        ju, jo = urdf.joints[name], official.joints[off_name]
        jid = m.joint(name).id
        body = m.body(m.jnt_bodyid[jid]).name
        child_rel_u = palm_u @ T0u[ju.child]
        axis_u = child_rel_u[:3, :3] @ ju.axis
        axis_m = T0m[body][:3, :3] @ m.jnt_axis[jid]
        pos_m = T0m[body][:3, 3] + T0m[body][:3, :3] @ m.jnt_pos[jid]
        lo, hi = hand_limits(name)
        rows.append({
            "official": off_name, "ours": name, "mjcf": name,
            "child_link": ju.child, "mjcf_body": body,
            "axis_angle_deg": float(np.degrees(np.arccos(np.clip(axis_u @ axis_m, -1, 1)))),
            "origin_diff_mm": float(np.linalg.norm(child_rel_u[:3, 3] - pos_m) * 1e3),
            "official_limits": [jo.lower, jo.upper],
            "spec_limits": [lo, hi],
            "mjcf_limits": [float(x) for x in m.jnt_range[jid]],
            "ours_limits": [ju.lower, ju.upper],
            "ours_vs_mjcf_limit_diff_rad": float(max(abs(ju.lower - m.jnt_range[jid][0]), abs(ju.upper - m.jnt_range[jid][1]))),
            "official_vs_spec_limit_diff_rad": float(max(abs(jo.lower - lo), abs(jo.upper - hi))),
        })
    # Every body's pose relative to the palm, 20 random hand poses.
    lims = np.array([(urdf.joints[j].lower, urdf.joints[j].upper) for j in hand])
    worst_pos, worst_rot = 0.0, 0.0
    for _ in range(20):
        q = rng.uniform(lims[:, 0], lims[:, 1])
        Tu = urdf.fk(dict(zip(hand, q)))
        Tm = mj_body_poses(m, d, dict(zip(hand, q)), free_identity=True)
        Pu = np.linalg.inv(Tu["palm_lower"])
        for lu, bm in LEAP_LINK_TO_BODY.items():
            Rel = Pu @ Tu[lu]
            worst_pos = max(worst_pos, float(np.linalg.norm(Rel[:3, 3] - Tm[bm][:3, 3])))
            worst_rot = max(worst_rot, rot_angle_deg(Rel[:3, :3], Tm[bm][:3, :3]))
    # Masses.
    masses = []
    for lu, bm in LEAP_LINK_TO_BODY.items():
        masses.append({
            "link": lu, "mjcf_body": bm,
            "official_urdf_kg": official.inertials[lu][0],
            "official_urdf_com": official.inertials[lu][1][:3, 3].tolist(),
            "mjcf_kg": float(m.body_mass[m.body(bm).id]),
            "mjcf_com": m.body_ipos[m.body(bm).id].tolist(),
            "ours_kg": urdf.inertials[lu][0],
        })
    return {
        "joints": rows,
        "max_axis_angle_deg": max(r["axis_angle_deg"] for r in rows),
        "max_origin_diff_mm": max(r["origin_diff_mm"] for r in rows),
        "max_ours_vs_mjcf_limit_diff_rad": max(r["ours_vs_mjcf_limit_diff_rad"] for r in rows),
        "max_ours_vs_spec_limit_diff_rad": max(max(abs(r["ours_limits"][0] - r["spec_limits"][0]), abs(r["ours_limits"][1] - r["spec_limits"][1])) for r in rows),
        "body_poses": 20,
        "max_body_pos_diff_mm": worst_pos * 1e3,
        "max_body_rot_diff_deg": worst_rot,
        "masses": masses,
        "mass_sum_official_kg": sum(r["official_urdf_kg"] for r in masses),
        "mass_sum_mjcf_kg": sum(r["mjcf_kg"] for r in masses),
        "mass_sum_ours_kg": sum(r["ours_kg"] for r in masses),
    }


def pad_centres(urdf: Urdf, ds: Path) -> dict:
    """Centre of each soft tip's contact face, in its fingertip link's frame (= the MJCF ds frame).

    The contact face: the tip mesh's triangles facing the way the tip moves when its last joint
    flexes (axis x lever arm), within 45 deg; their area-weighted centroid, moved along that
    direction onto the mesh surface."""
    import trimesh

    m, d = mj_load(ds / "models/grippers/leap/assets/right_hand.xml")
    out = {}
    for tip, gname in TIP_GEOM.items():
        g = m.geom(gname).id
        mid = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        fa, fn = m.mesh_faceadr[mid], m.mesh_facenum[mid]
        R = quat_to_mat(m.geom_quat[g])
        V = (R @ m.mesh_vert[a:a + n].T).T + m.geom_pos[g]
        F = m.mesh_face[fa:fa + fn]
        mesh = trimesh.Trimesh(V, F, process=True)
        jid = m.joint(LAST_JOINT[tip]).id
        axis = m.jnt_axis[jid]
        lever = mesh.centroid - m.jnt_pos[jid]
        nrm = np.cross(axis, lever)
        nrm /= np.linalg.norm(nrm)
        sel = mesh.face_normals @ nrm > math.cos(math.radians(45))
        w = mesh.area_faces[sel]
        c = (mesh.triangles_center[sel] * w[:, None]).sum(0) / w.sum()
        # Onto the surface along the face normal.
        loc, _, _ = mesh.ray.intersects_location([c - nrm * 0.02], [nrm])
        pad = loc[np.argmax(loc @ nrm)] if len(loc) else c
        # The same point on our URDF's fingertip mesh (the official LEAP mesh): distance to its surface.
        link_mesh = None
        import xml.etree.ElementTree as ET

        for l in ET.parse(urdf.path).getroot().findall("link"):
            if l.get("name") == tip:
                col = l.find("collision")
                o = col.find("origin")
                from urdf_kin import make_tf, rpy_to_mat

                To = make_tf(rpy_to_mat(*[float(v) for v in o.get("rpy").split()]), [float(v) for v in o.get("xyz").split()])
                link_mesh = trimesh.load(urdf.path.parent / col.find("geometry/mesh").get("filename"), force="mesh")
                link_mesh.apply_transform(To)
        dist = float(abs(trimesh.proximity.signed_distance(link_mesh, [pad])[0]))
        out[tip] = {
            "mjcf_tip_geom": gname,
            "pad_offset_m": pad.tolist(),
            "pad_normal": nrm.tolist(),
            "faces_in_patch": int(sel.sum()),
            "patch_area_mm2": float(w.sum() * 1e6),
            "dist_to_official_urdf_mesh_mm": dist * 1e3,
            "official_mesh_extent_mm": (link_mesh.extents * 1e3).tolist(),
        }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dexsuite", required=True)
    ap.add_argument("--leap-urdf", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    ds = Path(args.dexsuite)
    urdf = Urdf(URDF)
    report = {
        "urdf": str(URDF.relative_to(ROOT)),
        "I1_panda": check_panda(urdf, ds, rng),
        "I2_leap": check_leap(urdf, ds, Urdf(args.leap_urdf), rng),
        "pads": pad_centres(urdf, ds),
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    p, l = report["I1_panda"], report["I2_leap"]
    print(f"I1 Panda: max pos {p['max_pos_diff_mm']:.2e} mm, rot {p['max_rot_diff_deg']:.2e} deg, limits {p['max_limit_diff_rad']:.1e} rad")
    print(f"I2 LEAP: axes {l['max_axis_angle_deg']:.2e} deg, origins {l['max_origin_diff_mm']:.3f} mm, bodies {l['max_body_pos_diff_mm']:.3f} mm / {l['max_body_rot_diff_deg']:.3f} deg, limits ours-mjcf {l['max_ours_vs_mjcf_limit_diff_rad']:.2f}, ours-spec {l['max_ours_vs_spec_limit_diff_rad']:.1e}")
    for r in l["joints"]:
        print(f"  {r['official']:>2} -> {r['ours']:7} axis {r['axis_angle_deg']:.1e} deg origin {r['origin_diff_mm']:.3f} mm official {r['official_limits']} spec {r['spec_limits']} diff {r['official_vs_spec_limit_diff_rad']:.3f}")
    print(f"  masses: official {l['mass_sum_official_kg']:.3f} mjcf {l['mass_sum_mjcf_kg']:.3f} ours {l['mass_sum_ours_kg']:.3f} kg")
    for k, v in report["pads"].items():
        print(f"  pad {k}: {np.round(v['pad_offset_m'], 4)} n {np.round(v['pad_normal'], 2)} patch {v['faces_in_patch']} faces {v['patch_area_mm2']:.0f} mm2, to official mesh {v['dist_to_official_urdf_mesh_mm']:.2f} mm")


if __name__ == "__main__":
    main()
