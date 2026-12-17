"""Kit-free checks for the Franka + LEAP robot (Play2Perfect-LEAP, lane I), and that the KUKA + Sharpa's
observation sizes and order are exactly what they were before the fingertip count became per robot.

Needs numpy and pytest only (no Isaac): robots.py is stdlib; obs_utils is loaded with its Isaac Lab
and torch imports stubbed (only its size tables are read).

    python -m pytest tests/test_franka_leap_spec.py
"""

from __future__ import annotations

import importlib.util
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PLAY = ROOT / "isaacsimenvs/tasks/play"
sys.path.insert(0, str(ROOT / "scripts/franka_leap"))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _packages():
    for pkg in ("isaacsimenvs", "isaacsimenvs.tasks", "isaacsimenvs.tasks.play", "isaacsimenvs.tasks.play.utils"):
        if pkg not in sys.modules:
            m = types.ModuleType(pkg)
            m.__path__ = []
            sys.modules[pkg] = m
    for name in ("torch", "isaaclab", "isaaclab.utils", "isaaclab.utils.math"):
        if name not in sys.modules:
            try:
                __import__(name)
            except Exception:
                m = types.ModuleType(name)
                m.__path__ = []
                for attr in ("convert_quat", "quat_apply", "quat_from_angle_axis", "quat_mul"):
                    setattr(m, attr, None)
                sys.modules[name] = m


_packages()
robots = _load("isaacsimenvs.tasks.play.robots", PLAY / "robots.py")
_load("isaacsimenvs.tasks.play.utils.box_symmetry", PLAY / "utils/box_symmetry.py")  # obs_utils imports it (decision 20)
obs_utils = _load("isaacsimenvs.tasks.play.utils.obs_utils", PLAY / "utils/obs_utils.py")

PLAY_OBS = ["joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "object_rot",
            "fingertip_pos_rel_palm", "keypoints_rel_palm", "keypoints_rel_goal", "object_scales"]
PLAY_STATE = ["joint_pos", "joint_vel", "prev_action_targets", "palm_pos", "palm_rot", "palm_vel",
              "object_rot", "object_vel", "fingertip_pos_rel_palm", "keypoints_rel_palm",
              "keypoints_rel_goal", "object_scales", "closest_keypoint_max_dist",
              "closest_fingertip_dist", "lifted_object", "progress", "successes", "reward"]

#: OBS_FIELD_SIZES at upstream f67ef45 (the released KUKA + Sharpa policies), written out.
UPSTREAM_SIZES = {
    "joint_pos": 29, "joint_vel": 29, "prev_action_targets": 29, "palm_pos": 3, "palm_rot": 4,
    "palm_vel": 6, "object_rot": 4, "object_vel": 6, "fingertip_pos_rel_palm": 15,
    "keypoints_rel_palm": 12, "keypoints_rel_goal": 12, "object_scales": 3,
    "closest_keypoint_max_dist": 1, "closest_fingertip_dist": 5, "lifted_object": 1, "progress": 1,
    "successes": 1, "reward": 1,
}


# --- KUKA + Sharpa unchanged -------------------------------------------------------------------

def test_kuka_obs_sizes_unchanged():
    assert obs_utils.NUM_FINGERTIPS == 5 and obs_utils.NUM_JOINTS == 29
    assert obs_utils.OBS_FIELD_SIZES == UPSTREAM_SIZES
    assert list(obs_utils.OBS_FIELD_SIZES) == list(UPSTREAM_SIZES)  # order too
    k = robots.KUKA_SHARPA
    sizes = obs_utils.obs_field_sizes(k.num_joints, k.num_fingertips)
    assert sizes == UPSTREAM_SIZES
    # What PlayEnv.__init__ computes, and its defaults.
    assert obs_utils.compute_obs_dim(PLAY_OBS, k.num_joints, k.num_fingertips) == 140
    assert obs_utils.compute_obs_dim(PLAY_STATE, k.num_joints, k.num_fingertips) == 162
    assert obs_utils.compute_obs_dim(PLAY_OBS) == 140 and obs_utils.compute_obs_dim(PLAY_STATE) == 162


def test_kuka_spec_keeps_released_behaviour():
    k = robots.KUKA_SHARPA
    assert k.num_fingertips == 5
    assert k.base_pos == (0.0, 0.8, 0.0)
    assert k.arm_effort_limit is None and k.arm_velocity_limit is None and k.arm_armature is None
    assert k.fingertip_order_by_name is False
    assert k.fingertip_offsets == ((0.02, 0.002, 0.0),) * 5
    f = robots.FLEXIV_WUJI_RIGHT_HUMAN_LIKE
    assert f.num_fingertips == 5 and f.base_pos == (0.0, 0.8, 0.0) and f.fingertip_order_by_name is False


# --- Franka + LEAP -----------------------------------------------------------------------------

FL = robots.FRANKA_LEAP
URDF = ROOT / "assets/urdf/franka_leap/franka_leap.urdf"


def test_franka_leap_sizes():
    assert FL.num_joints == 23 and FL.num_fingertips == 4
    sizes = obs_utils.obs_field_sizes(FL.num_joints, FL.num_fingertips)
    assert sizes["fingertip_pos_rel_palm"] == 12 and sizes["closest_fingertip_dist"] == 4
    assert obs_utils.compute_obs_dim(PLAY_OBS, FL.num_joints, FL.num_fingertips) == 119
    assert obs_utils.compute_obs_dim(PLAY_STATE, FL.num_joints, FL.num_fingertips) == 140


def test_franka_leap_spec_numbers():
    """The robot spec's numbers (P2P robot spec sections 3-6)."""
    arm, hand = FL.arm_joint_names, FL.hand_joint_names
    assert list(FL.arm_stiffness.values()) == [4500, 4500, 3500, 3500, 2000, 2000, 2000]
    assert list(FL.arm_damping.values()) == [451, 451, 351, 351, 201, 201, 201]
    assert list(FL.arm_effort_limit.values()) == [87, 87, 87, 87, 12, 12, 12]
    assert set(FL.arm_armature.values()) == {0.1}
    assert set(FL.hand_effort_limit.values()) == {0.23} and len(hand) == 16
    assert set(FL.hand_stiffness.values()) == {3.0} and set(FL.hand_damping.values()) == {0.1}
    assert set(FL.hand_armature.values()) == {0.001} and FL.hand_friction == 0.01
    assert FL.fingertip_link_names[-1] == "thumb_fingertip"


def test_franka_leap_matches_urdf():
    root = ET.parse(URDF).getroot()
    joints = {j.get("name"): j for j in root.findall("joint")}
    movable = [n for n, j in joints.items() if j.get("type") == "revolute"]
    assert set(movable) == set(FL.joint_names_canonical)
    # Bodies after merge_fixed_joints: every link but the fixed children.
    fixed_children = {j.find("child").get("link") for j in joints.values() if j.get("type") == "fixed"}
    bodies = {l.get("name") for l in root.findall("link")} - fixed_children
    names = {n for a, bs in FL.self_collision_filter.items() for n in (a, *bs)}
    assert names <= bodies, names - bodies
    assert set(FL.fingertip_link_names) <= bodies and FL.palm_body_name in bodies
    import re

    assert [n for n in movable if re.fullmatch(FL.arm_joint_regex, n)] == list(arm_joint_names := FL.arm_joint_names)
    assert {n for n in movable if re.fullmatch(FL.hand_joint_regex, n)} == set(FL.hand_joint_names)
    assert sorted(n for n in bodies if re.fullmatch(FL.fingertip_body_regex, n)) == sorted(FL.fingertip_link_names)
    # Hand limits = spec section 3 (thumb axl/mcp from the official URDF, 12-04).
    spec3 = {"mcp": (-0.314, 2.23), "rot": (-1.047, 1.047), "pip": (-0.506, 1.885), "dip": (-0.366, 2.042)}
    thumb = {"th_cmc": (-0.349, 2.094), "th_axl": (-0.47, 2.443), "th_mcp": (-1.20, 1.90), "th_ipl": (-1.34, 1.88)}
    for n in FL.hand_joint_names:
        lim = joints[n].find("limit")
        want = thumb[n] if n.startswith("th_") else spec3[n.split("_")[1]]
        assert (float(lim.get("lower")), float(lim.get("upper"))) == want, n


def test_franka_leap_palm_center_offset():
    """Spec section 6's palm centre in the LEAP palm frame, carried into panda_link7."""
    from build_urdf import ATTACH_QUAT, ATTACH_XYZ, PALM_XYZ, mount_rotation
    from urdf_kin import make_tf, quat_to_mat

    T = make_tf(quat_to_mat(ATTACH_QUAT), ATTACH_XYZ) @ make_tf(mount_rotation(), PALM_XYZ)
    c = T[:3, :3] @ np.array([-0.0408, -0.0272, -0.0380]) + T[:3, 3]
    assert np.allclose(c, FL.palm_center_offset, atol=1e-5), c


def test_franka_leap_default_pose_in_limits():
    root = ET.parse(URDF).getroot()
    for j in root.findall("joint"):
        if j.get("name") in FL.arm_default_joint_pos:
            lim = j.find("limit")
            assert float(lim.get("lower")) < FL.arm_default_joint_pos[j.get("name")] < float(lim.get("upper"))


def test_spec_rejects_bad_fingertips():
    import dataclasses

    with pytest.raises(ValueError):
        dataclasses.replace(FL, fingertip_offset=((0, 0, 0),) * 3)
    with pytest.raises(ValueError):
        dataclasses.replace(FL, fingertip_link_names=("fingertip",) * 4)


def test_franka_leap_bases():
    """Decision 17: the table-mounted base is the default (P2P robot spec sections 5-6); the old base (the
    pilots') stays selectable through the task cfgs' robot_base."""
    import math

    assert FL.base_pos == (0.0, 0.55, 0.53)
    w, x, y, z = FL.base_rot
    assert (x, y) == (0.0, 0.0) and abs(math.degrees(2 * math.atan2(z, w)) + 90.0) < 1e-3
    assert abs(w * w + z * z - 1.0) < 1e-4
    assert [FL.arm_default_joint_pos[f"panda_joint{i}"] for i in range(1, 8)] == [
        1.4779, 1.1025, -1.4798, -2.4115, 1.3064, 1.9718, -1.3369]
    assert robots.get_robot_spec("franka_leap") is FL
    assert robots.get_robot_spec("franka_leap", "table") == FL
    old = robots.get_robot_spec("franka_leap", "old")
    assert old.base_pos == (0.0, 0.4, 0.2) and old.base_rot == (1.0, 0.0, 0.0, 0.0)
    assert [old.arm_default_joint_pos[f"panda_joint{i}"] for i in range(1, 8)] == [
        -0.9077, -0.9044, -0.4547, -2.4091, -0.3525, 1.5582, -0.114]
    assert old.self_collision_filter == FL.self_collision_filter and old.hand_stiffness == FL.hand_stiffness
    assert robots.KUKA_SHARPA.base_rot == (1.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        robots.get_robot_spec("franka_leap", "floor")
    with pytest.raises(ValueError):
        robots.get_robot_spec("kuka_sharpa", "table")
    root = ET.parse(URDF).getroot()
    for j in root.findall("joint"):
        if j.get("name") in old.arm_default_joint_pos:
            lim = j.find("limit")
            assert float(lim.get("lower")) < old.arm_default_joint_pos[j.get("name")] < float(lim.get("upper"))
