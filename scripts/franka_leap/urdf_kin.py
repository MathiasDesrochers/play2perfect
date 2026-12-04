"""Minimal URDF forward kinematics (numpy only), for Kit-free checks of the Franka + LEAP URDF.

Rotations as 3x3 matrices, quaternions wxyz. Revolute, continuous, prismatic and fixed joints.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    """URDF rpy: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def mat_to_rpy(R: np.ndarray) -> tuple[float, float, float]:
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        r = math.atan2(R[2, 1], R[2, 2])
        y = math.atan2(R[1, 0], R[0, 0])
    else:  # gimbal lock: put everything in yaw
        r = 0.0
        y = math.atan2(-R[0, 1], R[1, 1])
    return r, p, y


def quat_to_mat(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def mat_to_quat(R: np.ndarray) -> np.ndarray:
    """wxyz, w >= 0."""
    t = np.trace(R)
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, 0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def axis_angle_mat(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


def make_tf(R=None, p=None) -> np.ndarray:
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = p
    return T


def rot_angle_deg(Ra: np.ndarray, Rb: np.ndarray) -> float:
    c = (np.trace(Ra.T @ Rb) - 1) / 2
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4
    axis: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0]))
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None


def _origin(el) -> np.ndarray:
    o = el.find("origin")
    xyz = [0.0, 0.0, 0.0] if o is None else [float(v) for v in o.get("xyz", "0 0 0").split()]
    rpy = [0.0, 0.0, 0.0] if o is None else [float(v) for v in o.get("rpy", "0 0 0").split()]
    return make_tf(rpy_to_mat(*rpy), xyz)


class Urdf:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        root = ET.parse(self.path).getroot()
        self.links = [l.get("name") for l in root.findall("link")]
        self.joints: dict[str, Joint] = {}
        for j in root.findall("joint"):
            lim = j.find("limit")
            ax = j.find("axis")
            self.joints[j.get("name")] = Joint(
                name=j.get("name"), type=j.get("type"),
                parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                origin=_origin(j),
                axis=np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.array([1.0, 0, 0]),
                lower=float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else None,
                upper=float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else None,
                effort=float(lim.get("effort")) if lim is not None and lim.get("effort") is not None else None,
                velocity=float(lim.get("velocity")) if lim is not None and lim.get("velocity") is not None else None,
            )
        children = {j.child for j in self.joints.values()}
        roots = [l for l in self.links if l not in children]
        assert len(roots) == 1, roots
        self.root = roots[0]
        self.child_joints: dict[str, list[Joint]] = {l: [] for l in self.links}
        for j in self.joints.values():
            self.child_joints[j.parent].append(j)
        self.parent_joint = {j.child: j for j in self.joints.values()}
        self.inertials = {}
        for l in root.findall("link"):
            i = l.find("inertial")
            if i is not None:
                m = float(i.find("mass").get("value"))
                I = i.find("inertia")
                self.inertials[l.get("name")] = (m, _origin(i), {k: float(I.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")})

    @property
    def movable(self) -> list[str]:
        return [n for n, j in self.joints.items() if j.type in ("revolute", "continuous", "prismatic")]

    def fk(self, q: dict[str, float] | None = None, base: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """World 4x4 pose of every link."""
        q = q or {}
        out = {self.root: np.eye(4) if base is None else base}
        stack = [self.root]
        while stack:
            l = stack.pop()
            for j in self.child_joints[l]:
                T = out[l] @ j.origin
                v = q.get(j.name, 0.0)
                if j.type in ("revolute", "continuous"):
                    T = T @ make_tf(axis_angle_mat(j.axis, v))
                elif j.type == "prismatic":
                    T = T @ make_tf(None, j.axis * v)
                out[j.child] = T
                stack.append(j.child)
        return out

    def chain(self, tip: str) -> list[Joint]:
        js = []
        l = tip
        while l in self.parent_joint:
            j = self.parent_joint[l]
            js.append(j)
            l = j.parent
        return js[::-1]
