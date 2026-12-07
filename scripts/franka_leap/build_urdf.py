"""Build assets/urdf/franka_leap/franka_leap.urdf: Franka Panda arm (no Franka hand) + official LEAP
right hand, joined by DexSuite's `leap` mount (P2P robot spec, sections 1-3).

Sources (pinned in assets/urdf/franka_leap/README.md):
  * the Panda arm: frankaemika/franka_description (ROS 2), robots/fer/fer.urdf.xacro expanded with
    `xacro fer.urdf.xacro hand:=false` ("fer" = Franka Emika Robot = the Panda); links and joints
    renamed fer_* -> panda_*, accelerometer frames, `base` and `fer_link8` dropped;
  * the hand: leap-hand/LEAP_Hand_Sim assets/leap_hand/robot.urdf (the official right hand); joints
    renamed to the MuJoCo Menagerie LEAP's names (if_mcp ... th_ipl), because USD prim names cannot
    start with a digit and so that both sims share one set of names (LEAP_JOINTS below);
  * masses and inertias: the MJCFs DexSuite uses (panda_nohand.xml, right_hand.xml), body by body
    (the link frames are the MJCF body frames: tests/test_franka_leap_kinematics.py checks it);
  * hand joint limits: the robot spec's section 3 (= the official URDF's; right_hand.xml's thumb
    axl and mcp classes differ: lane D overrides them in its fork);
  * mount: link7 -> attachment (0.107 m along z, 135 deg about z) -> 10 mm spacer at the
    attachment frame -> palm_lower at (-0.040, -0.060, 0.017) m, Rz(-90 deg) * Rx(180 deg)
    (the adapter's quat composed with the LEAP MJCF root body's own 180 deg about x, as Genesis
    composes them: measured in Genesis 0.4.3, lane I).

Usage (math-desktop, lane I's tools venv):
  python scripts/franka_leap/build_urdf.py --fer <fer_nohand.urdf> --fer-meshes <.../meshes/robots/fer>
      --leap-urdf <LEAP_Hand_Sim/assets/leap_hand/robot.urdf> --dexsuite <Dexsuite/dexsuite> --out assets/urdf/franka_leap
"""

from __future__ import annotations

import argparse
import copy
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from urdf_kin import mat_to_rpy, quat_to_mat, rpy_to_mat

# --- the robot spec's numbers --------------------------------------------------------------------
ARM_JOINTS = tuple(f"panda_joint{i}" for i in range(1, 8))
ARM_LINKS = tuple(f"panda_link{i}" for i in range(0, 8))
#: Effort (N m) and velocity (rad/s) limits, spec section 4 (Franka datasheet).
ARM_EFFORT = (87.0, 87.0, 87.0, 87.0, 12.0, 12.0, 12.0)
ARM_VELOCITY = (2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61)
ARM_LIMITS = ((-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698),
              (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973))

#: official LEAP URDF joint name -> our name (= the MuJoCo Menagerie MJCF's joint), canonical order.
LEAP_JOINTS = {
    "1": "if_mcp", "0": "if_rot", "2": "if_pip", "3": "if_dip",
    "5": "mf_mcp", "4": "mf_rot", "6": "mf_pip", "7": "mf_dip",
    "9": "rf_mcp", "8": "rf_rot", "10": "rf_pip", "11": "rf_dip",
    "12": "th_cmc", "13": "th_axl", "14": "th_mcp", "15": "th_ipl",
}
#: Spec section 3, by class. The thumb's axl and mcp follow the official LEAP URDF (its joints 13
#: and 14), not right_hand.xml's classes, which are shifted by one joint there (the overview, 12-04).
_CLASS_LIMITS = {
    "mcp": (-0.314, 2.23), "rot": (-1.047, 1.047), "pip": (-0.506, 1.885), "dip": (-0.366, 2.042),
    "cmc": (-0.349, 2.094), "axl": (-0.47, 2.443), "th_mcp": (-1.20, 1.90), "ipl": (-1.34, 1.88),
}


#: Training ranges (decision 13, 12-06; robot spec section 3, "Training ranges"): narrower than the maker's, by their
#: rule for the Sharpa (their *_restricted.urdf): no backward bend at PIP and DIP, the knuckle -10..90 deg, the thumb's
#: backward bends capped. A (main): the side joints +-15 deg; B: +-2 deg, as their Sharpa.
_TRAIN_LIMITS = {
    "A": {
        "mcp": (-0.1745, 1.5708), "rot": (-0.2618, 0.2618), "pip": (0.0, 1.7453), "dip": (0.0, 1.3963),
        "cmc": (-0.1745, 2.094), "axl": (-0.1745, 2.443), "th_mcp": (-0.5236, 1.90), "ipl": (0.0, 1.88),
    },
}
_TRAIN_LIMITS["B"] = {**_TRAIN_LIMITS["A"], "rot": (-0.0349, 0.0349)}
HAND_RANGES = ("maker", "A", "B")
#: one URDF per hand range; the maker's keeps the original name (the reference)
URDF_NAMES = {"maker": "franka_leap.urdf", "A": "franka_leap_trainA.urdf", "B": "franka_leap_trainB.urdf"}


def hand_limits(name: str, ranges: str = "maker") -> tuple[float, float]:
    finger, cls = name.split("_")
    key = "th_mcp" if name == "th_mcp" else cls
    return (_CLASS_LIMITS if ranges == "maker" else _TRAIN_LIMITS[ranges])[key]


HAND_EFFORT = 0.23   # N m, spec section 4 (an estimate)
HAND_VELOCITY = 100.0  # rad/s, spec section 4 (not a hardware limit)

#: official LEAP URDF link -> MJCF body (right_hand.xml)
LEAP_LINK_TO_BODY = {
    "palm_lower": "palm",
    "mcp_joint": "if_bs", "pip": "if_px", "dip": "if_md", "fingertip": "if_ds",
    "mcp_joint_2": "mf_bs", "pip_2": "mf_px", "dip_2": "mf_md", "fingertip_2": "mf_ds",
    "mcp_joint_3": "rf_bs", "pip_3": "rf_px", "dip_3": "rf_md", "fingertip_3": "rf_ds",
    "pip_4": "th_mp", "thumb_pip": "th_bs", "thumb_dip": "th_px", "thumb_fingertip": "th_ds",
}
PANDA_LINK_TO_BODY = {f"panda_link{i}": f"link{i}" for i in range(8)}

# Mount (spec section 2): link7 -> attachment -> spacer -> palm.
ATTACH_XYZ = (0.0, 0.0, 0.107)
ATTACH_QUAT = (0.3826834, 0.0, 0.0, 0.9238795)
SPACER_RADIUS, SPACER_HEIGHT = 0.04, 0.01
#: Genesis' default rigid density (200 kg/m^3) times the spacer's volume; the robot has gravity off.
SPACER_MASS = 200.0 * math.pi * SPACER_RADIUS ** 2 * SPACER_HEIGHT
PALM_XYZ = (-0.040, -0.060, 0.017)
PALM_QUAT_ADAPTER = (0.7071068, 0.0, 0.0, -0.7071068)
LEAP_ROOT_QUAT = (0.0, 1.0, 0.0, 0.0)  # right_hand.xml's <body name="palm" quat="0 1 0 0">


def mount_rotation() -> np.ndarray:
    return quat_to_mat(PALM_QUAT_ADAPTER) @ quat_to_mat(LEAP_ROOT_QUAT)


def _fmt(v) -> str:
    return " ".join(f"{float(x):.10g}" for x in v)


def _origin_el(parent, xyz, R=None):
    o = ET.SubElement(parent, "origin")
    o.set("xyz", _fmt(xyz))
    o.set("rpy", _fmt(mat_to_rpy(R) if R is not None else (0, 0, 0)))
    return o


def _set_inertial(link_el, mass, ipos, iquat, diag):
    for old in link_el.findall("inertial"):
        link_el.remove(old)
    i = ET.SubElement(link_el, "inertial")
    _origin_el(i, ipos, quat_to_mat(iquat))
    ET.SubElement(i, "mass").set("value", f"{mass:.10g}")
    I = ET.SubElement(i, "inertia")
    for k, v in zip(("ixx", "iyy", "izz"), diag):
        I.set(k, f"{v:.10g}")
    for k in ("ixy", "ixz", "iyz"):
        I.set(k, "0")


def mjcf_inertials(xml_path: Path) -> dict[str, tuple]:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(xml_path))
    return {
        m.body(b).name: (float(m.body_mass[b]), m.body_ipos[b].copy(), m.body_iquat[b].copy(), m.body_inertia[b].copy())
        for b in range(1, m.nbody)
    }


def _write_hull(src: Path, dst: Path) -> None:
    """The convex hull of a mesh file, written as a binary STL in the same frame and units."""
    import trimesh

    trimesh.load(str(src), force="mesh").convex_hull.export(str(dst))


def build(args) -> Path:
    out = Path(args.out)
    (out / "meshes" / "panda" / "visual").mkdir(parents=True, exist_ok=True)
    (out / "meshes" / "panda" / "collision").mkdir(parents=True, exist_ok=True)
    (out / "meshes" / "leap_right").mkdir(parents=True, exist_ok=True)
    (out / "meshes" / "leap_right" / "collision").mkdir(parents=True, exist_ok=True)

    ds = Path(args.dexsuite)
    panda_in = mjcf_inertials(ds / "models/manipulators/franka/assets/panda_nohand.xml")
    leap_in = mjcf_inertials(ds / "models/grippers/leap/assets/right_hand.xml")

    robot = ET.Element("robot", name="franka_leap")
    robot.append(ET.Comment(" Generated by scripts/franka_leap/build_urdf.py: do not edit by hand. "))
    if getattr(args, "hand_ranges", "maker") != "maker":
        robot.append(ET.Comment(f" Hand joint limits: training ranges {args.hand_ranges} (decision 13; robot spec section 3, "
                                "Training ranges). franka_leap.urdf keeps the maker's. "))

    # ---- Panda arm ----
    fer = ET.parse(args.fer).getroot()
    fer_meshes = Path(args.fer_meshes)
    for link in fer.findall("link"):
        name = link.get("name")
        if not (name.startswith("fer_link") and name[len("fer_link"):].isdigit() and int(name[8:]) <= 7):
            continue
        new = copy.deepcopy(link)
        new.set("name", name.replace("fer_", "panda_"))
        for el in list(new.iter("visual")) + list(new.iter("collision")):
            if el.get("name"):
                el.set("name", el.get("name").replace("fer_", "panda_"))
        for mesh in new.iter("mesh"):
            src = Path(mesh.get("filename").replace("package://franka_description/meshes/robots/fer/", str(fer_meshes) + "/"))
            sub = src.parent.name  # visual | collision
            shutil.copy2(src, out / "meshes" / "panda" / sub / src.name)
            mesh.set("filename", f"meshes/panda/{sub}/{src.name}")
        mass, ipos, iquat, diag = panda_in[PANDA_LINK_TO_BODY[new.get("name")]]
        _set_inertial(new, mass, ipos, iquat, diag)
        robot.append(new)
    for joint in fer.findall("joint"):
        name = joint.get("name")
        if name not in {f"fer_joint{i}" for i in range(1, 8)}:
            continue
        i = int(name[-1]) - 1
        new = copy.deepcopy(joint)
        new.set("name", ARM_JOINTS[i])
        new.find("parent").set("link", joint.find("parent").get("link").replace("fer_", "panda_"))
        new.find("child").set("link", joint.find("child").get("link").replace("fer_", "panda_"))
        for tag in ("safety_controller", "dynamics"):
            for el in new.findall(tag):
                new.remove(el)
        lim = new.find("limit")
        assert (float(lim.get("lower")), float(lim.get("upper"))) == ARM_LIMITS[i], (name, lim.attrib)
        assert float(lim.get("effort")) == ARM_EFFORT[i] and float(lim.get("velocity")) == ARM_VELOCITY[i], lim.attrib
        # Passive damping goes into the drive (RobotSpec); no joint friction (panda_nohand.xml has none).
        ET.SubElement(new, "dynamics", damping="0.0", friction="0.0")
        robot.append(new)

    # ---- mount: attachment frame + spacer ----
    mount = ET.SubElement(robot, "link", name="leap_mount")
    for tag in ("visual", "collision"):
        g = ET.SubElement(mount, tag)
        _origin_el(g, (0, 0, 0))
        ET.SubElement(ET.SubElement(g, "geometry"), "cylinder", radius=f"{SPACER_RADIUS}", length=f"{SPACER_HEIGHT}")
        if tag == "visual":
            ET.SubElement(ET.SubElement(g, "material", name="spacer_grey"), "color", rgba="0.3 0.3 0.3 1")
    r, h, m = SPACER_RADIUS, SPACER_HEIGHT, SPACER_MASS
    ixx = m * (3 * r * r + h * h) / 12
    _set_inertial(mount, m, (0, 0, 0), (1, 0, 0, 0), (ixx, ixx, m * r * r / 2))
    j = ET.SubElement(robot, "joint", name="panda_to_leap_mount", type="fixed")
    _origin_el(j, ATTACH_XYZ, quat_to_mat(ATTACH_QUAT))
    ET.SubElement(j, "parent", link="panda_link7")
    ET.SubElement(j, "child", link="leap_mount")
    j = ET.SubElement(robot, "joint", name="leap_mount_to_palm", type="fixed")
    _origin_el(j, PALM_XYZ, mount_rotation())
    ET.SubElement(j, "parent", link="leap_mount")
    ET.SubElement(j, "child", link="palm_lower")

    # ---- LEAP right hand ----
    leap_path = Path(args.leap_urdf)
    leap = ET.parse(leap_path).getroot()
    for link in leap.findall("link"):
        new = copy.deepcopy(link)
        for vis in new.findall("visual"):
            for mesh in vis.iter("mesh"):
                src = leap_path.parent / mesh.get("filename")
                shutil.copy2(src, out / "meshes" / "leap_right" / src.name)
                mesh.set("filename", f"meshes/leap_right/{src.name}")
        # Collision: each mesh's convex hull (lane TI, 12-05). The official LEAP URDF collides with its full visual
        # meshes (9-87k triangles each); Isaac's importer reduces each collision mesh to one convex hull anyway
        # (lane I, I3), but the scene keeps every env's copy of the full mesh in host RAM (replicate_physics off):
        # 6,144 envs took 54 GB of hawaii's 60. The hull is the same shape, at 214-1,082 triangles.
        for col in new.findall("collision"):
            for mesh in col.iter("mesh"):
                src = leap_path.parent / mesh.get("filename")
                dst = out / "meshes" / "leap_right" / "collision" / f"{src.stem}_hull.stl"
                if not dst.exists():
                    _write_hull(src, dst)
                mesh.set("filename", f"meshes/leap_right/collision/{dst.name}")
        mass, ipos, iquat, diag = leap_in[LEAP_LINK_TO_BODY[new.get("name")]]
        _set_inertial(new, mass, ipos, iquat, diag)
        robot.append(new)
    for joint in leap.findall("joint"):
        new = copy.deepcopy(joint)
        name = LEAP_JOINTS[joint.get("name")]
        new.set("name", name)
        for el in new.findall("joint_properties") + new.findall("dynamics"):
            new.remove(el)
        lo, hi = hand_limits(name, getattr(args, "hand_ranges", "maker"))
        lim = new.find("limit")
        lim.attrib.clear()
        lim.set("lower", f"{lo}")
        lim.set("upper", f"{hi}")
        lim.set("effort", f"{HAND_EFFORT}")
        lim.set("velocity", f"{HAND_VELOCITY}")
        ET.SubElement(new, "dynamics", damping="0.0", friction="0.0")
        robot.append(new)

    ET.indent(robot, space="  ")
    path = out / URDF_NAMES[getattr(args, "hand_ranges", "maker")]
    ET.ElementTree(robot).write(path, encoding="utf-8", xml_declaration=True)
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fer", required=True)
    ap.add_argument("--fer-meshes", required=True)
    ap.add_argument("--leap-urdf", required=True)
    ap.add_argument("--dexsuite", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hand-ranges", choices=HAND_RANGES + ("all",), default="all",
                    help="the hand's joint limits: the maker's (franka_leap.urdf), training ranges A or B, or all three")
    a = ap.parse_args()
    for r in (HAND_RANGES if a.hand_ranges == "all" else (a.hand_ranges,)):
        a.hand_ranges = r
        print(build(a))
