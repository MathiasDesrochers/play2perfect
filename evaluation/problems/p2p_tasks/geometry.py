"""P2P-LEAP bigger-block tasks: every dimension, in one place (P2P tasks spec 3-4).

All objects and fixtures are built from boxes only (no meshes), so no
convexification can fill a hole. Units: metres and kilograms. Frames:

* big peg: link origin at the box centre, x long (160), y 50, z 40.
* holes and the pocket: origin at the fixture's bottom centre (on the table),
  z up, as their ``hole_tol0p5mm``.
* flip block: link origin at the centre of its 120 x 60 x 50 bounding box; the
  base box (120 x 60 x 30) at the bottom, the step box (60 x 60 x 20) on top of
  the +x half.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Tuple

Vec3 = Tuple[float, float, float]

# Shared ---------------------------------------------------------------------
# The task objects weigh what their print would (spec section 1, 12-05; was 400 kg/m^3): PLA, a 0.8 mm shell on
# every face, 15 % infill; effective density 1240 x (s + f (1 - s)), s = 0.0008 x area / volume, a solid body's
# inertia at that density (the play blocks use the same rule, isaacsimenvs/tasks/play/utils/object_size_distributions.py).
PLA_DENSITY = 1240.0          # kg/m^3, datasheet
PRINT_SHELL = 0.0008          # m
TASK_INFILL = 0.15
BASE_PLATE = 0.010            # their hole's 10 mm base plate
WALL_THICK = 0.030            # spec: 30 mm walls
FIXTURE_MASS = 10.0           # as their hole (kinematic in the env anyway)

# Task 1: the big peg ---------------------------------------------------------
BIGPEG_SIZE: Vec3 = (0.160, 0.050, 0.040)
HOLE_WALL_HEIGHT = 0.050      # 50 mm walls, as theirs
BIGPEG_TOLS_MM = (10, 4, 2)   # clearance per side

# Task 2: the flip block ------------------------------------------------------
FLIP_BASE_SIZE: Vec3 = (0.120, 0.060, 0.030)
FLIP_STEP_SIZE: Vec3 = (0.060, 0.060, 0.020)
FLIP_BBOX: Vec3 = (0.120, 0.060, 0.050)
# Box centres in the block frame (origin = bounding-box centre).
FLIP_BASE_CENTER: Vec3 = (0.0, 0.0, -0.010)     # z -0.025 .. 0.005
FLIP_STEP_CENTER: Vec3 = (0.030, 0.0, 0.015)    # x 0 .. 0.06, z 0.005 .. 0.025
POCKET_TOP = 0.060            # fixture top above the table
POCKET_RECESS_DEPTH = 0.030
POCKET_WELL_DEPTH = 0.020     # below the recess floor, under its -x half
FLIP_TOL_MM = 4


@dataclass(frozen=True)
class Box:
    name: str
    size: Vec3
    center: Vec3

    @property
    def lo(self) -> Vec3:
        return tuple(c - s / 2 for c, s in zip(self.center, self.size))

    @property
    def hi(self) -> Vec3:
        return tuple(c + s / 2 for c, s in zip(self.center, self.size))

    @property
    def volume(self) -> float:
        return self.size[0] * self.size[1] * self.size[2]


# ---------------------------------------------------------------------------
# Geometry builders
# ---------------------------------------------------------------------------

def bigpeg_boxes() -> List[Box]:
    return [Box("peg", BIGPEG_SIZE, (0.0, 0.0, 0.0))]


def hole_opening(tol_mm: float) -> Tuple[float, float]:
    """Opening (x, y) in the hole frame for the peg inserted long axis down.

    With their insert orientation (-90 deg about y) the peg's body z (40 mm)
    lies along the hole's x and its body y (50 mm) along the hole's y.
    """
    t = tol_mm / 1000.0
    return BIGPEG_SIZE[2] + 2 * t, BIGPEG_SIZE[1] + 2 * t


def hole_boxes(tol_mm: float) -> List[Box]:
    wx, wy = hole_opening(tol_mm)
    ox, oy = wx + 2 * WALL_THICK, wy + 2 * WALL_THICK
    zc = BASE_PLATE + HOLE_WALL_HEIGHT / 2
    return [
        Box("base", (ox, oy, BASE_PLATE), (0.0, 0.0, BASE_PLATE / 2)),
        # +/-x walls run the full outer length in y.
        Box("wall_px", (WALL_THICK, oy, HOLE_WALL_HEIGHT), (wx / 2 + WALL_THICK / 2, 0.0, zc)),
        Box("wall_nx", (WALL_THICK, oy, HOLE_WALL_HEIGHT), (-(wx / 2 + WALL_THICK / 2), 0.0, zc)),
        # +/-y walls fill between them.
        Box("wall_py", (wx, WALL_THICK, HOLE_WALL_HEIGHT), (0.0, wy / 2 + WALL_THICK / 2, zc)),
        Box("wall_ny", (wx, WALL_THICK, HOLE_WALL_HEIGHT), (0.0, -(wy / 2 + WALL_THICK / 2), zc)),
    ]


def flip_block_boxes() -> List[Box]:
    return [
        Box("base", FLIP_BASE_SIZE, FLIP_BASE_CENTER),
        Box("step", FLIP_STEP_SIZE, FLIP_STEP_CENTER),
    ]


def pocket_dims(tol_mm: float = FLIP_TOL_MM):
    """Recess (x, y), well x-range and y-width for clearance t per side."""
    t = tol_mm / 1000.0
    rx, ry = FLIP_BBOX[0] + 2 * t, FLIP_BBOX[1] + 2 * t
    # The well sits under the recess's -x half and takes the 60 x 60 step
    # with t per side: x from -rx/2 to -rx/2 + (60 + 2t).
    well_x0 = -rx / 2
    well_x1 = well_x0 + FLIP_STEP_SIZE[0] + 2 * t
    well_y = FLIP_STEP_SIZE[1] + 2 * t
    return rx, ry, (well_x0, well_x1), well_y


def pocket_boxes(tol_mm: float = FLIP_TOL_MM) -> List[Box]:
    rx, ry, (wx0, wx1), wy = pocket_dims(tol_mm)
    assert abs(wy - ry) < 1e-12, "the well spans the recess's full width (both 60 + 2t)"
    ox, oy = rx + 2 * WALL_THICK, ry + 2 * WALL_THICK
    recess_floor = POCKET_TOP - POCKET_RECESS_DEPTH          # 0.030
    well_floor = recess_floor - POCKET_WELL_DEPTH            # 0.010 = base plate top
    assert abs(well_floor - BASE_PLATE) < 1e-12
    wall_h = POCKET_TOP - BASE_PLATE
    zc = BASE_PLATE + wall_h / 2
    fill_h = recess_floor - BASE_PLATE
    fill_x0, fill_x1 = wx1, rx / 2                            # the +x half under the recess
    return [
        Box("base", (ox, oy, BASE_PLATE), (0.0, 0.0, BASE_PLATE / 2)),
        Box("wall_px", (WALL_THICK, oy, wall_h), (rx / 2 + WALL_THICK / 2, 0.0, zc)),
        Box("wall_nx", (WALL_THICK, oy, wall_h), (-(rx / 2 + WALL_THICK / 2), 0.0, zc)),
        Box("wall_py", (rx, WALL_THICK, wall_h), (0.0, ry / 2 + WALL_THICK / 2, zc)),
        Box("wall_ny", (rx, WALL_THICK, wall_h), (0.0, -(ry / 2 + WALL_THICK / 2), zc)),
        Box(
            "floor_fill",
            (fill_x1 - fill_x0, ry, fill_h),
            ((fill_x0 + fill_x1) / 2, 0.0, BASE_PLATE + fill_h / 2),
        ),
    ]


# ---------------------------------------------------------------------------
def boxes_area_volume(boxes: Iterable[Box]):
    """Outer surface area (m^2) and volume (m^3) of axis-aligned boxes that touch face to face and don't
    overlap (the area of every shared face counted out twice)."""
    boxes = list(boxes)
    area = sum(2 * (b.size[0] * b.size[1] + b.size[1] * b.size[2] + b.size[0] * b.size[2]) for b in boxes)
    vol = sum(b.volume for b in boxes)
    for i, a in enumerate(boxes):
        for b in boxes[i + 1:]:
            for k in range(3):
                if abs(a.hi[k] - b.lo[k]) < 1e-9 or abs(b.hi[k] - a.lo[k]) < 1e-9:
                    o = 1.0
                    for j in range(3):
                        if j != k:
                            o *= max(0.0, min(a.hi[j], b.hi[j]) - max(a.lo[j], b.lo[j]))
                    area -= 2 * o
    return area, vol


def printed_density(boxes: Iterable[Box], infill: float = TASK_INFILL) -> float:
    """Effective density (kg/m^3) of a printed object: PLA shell of PRINT_SHELL on every outer face, infill inside."""
    area, vol = boxes_area_volume(boxes)
    shell = min(1.0, PRINT_SHELL * area / vol)
    return PLA_DENSITY * (shell + infill * (1.0 - shell))


# Mass properties (uniform density, boxes, parallel axis)
# ---------------------------------------------------------------------------

def mass_properties(boxes: Iterable[Box], density: float):
    boxes = list(boxes)
    masses = [density * b.volume for b in boxes]
    m = sum(masses)
    com = tuple(sum(mi * b.center[k] for mi, b in zip(masses, boxes)) / m for k in range(3))
    I = [[0.0] * 3 for _ in range(3)]
    for mi, b in zip(masses, boxes):
        lx, ly, lz = b.size
        own = (mi * (ly * ly + lz * lz) / 12, mi * (lx * lx + lz * lz) / 12, mi * (lx * lx + ly * ly) / 12)
        d = [b.center[k] - com[k] for k in range(3)]
        dd = sum(x * x for x in d)
        for r in range(3):
            for c in range(3):
                I[r][c] += mi * ((dd if r == c else 0.0) - d[r] * d[c])
            I[r][r] += own[r]
    return m, com, I


# ---------------------------------------------------------------------------
# URDF emitters
# ---------------------------------------------------------------------------

def _fmt(v: Iterable[float]) -> str:
    return " ".join(f"{x:.6f}" for x in v)


def _box_xml(b: Box, material: str, collision: bool = True) -> str:
    vis = (
        f'    <visual name="{b.name}">\n'
        f'      <origin xyz="{_fmt(b.center)}" rpy="0 0 0"/>\n'
        f'      <geometry><box size="{_fmt(b.size)}"/></geometry>\n'
        f'      <material name="{material}"/>\n'
        f'    </visual>\n'
    )
    col = (
        f'    <collision name="{b.name}">\n'
        f'      <origin xyz="{_fmt(b.center)}" rpy="0 0 0"/>\n'
        f'      <geometry><box size="{_fmt(b.size)}"/></geometry>\n'
        f'    </collision>\n'
    )
    return vis + (col if collision else "")


def urdf_for(
    robot_name: str,
    link_name: str,
    boxes: List[Box],
    material: str,
    rgba: str,
    density: float | None = None,
    fixed_mass: float | None = None,
    comment: str = "",
) -> str:
    if density is not None:
        m, com, I = mass_properties(boxes, density)
        inertial = (
            f'    <inertial>\n'
            f'      <origin xyz="{_fmt(com)}" rpy="0 0 0"/>\n'
            f'      <mass value="{m:.6f}"/>\n'
            f'      <inertia ixx="{I[0][0]:.6e}" ixy="{I[0][1]:.6e}" ixz="{I[0][2]:.6e}" '
            f'iyy="{I[1][1]:.6e}" iyz="{I[1][2]:.6e}" izz="{I[2][2]:.6e}"/>\n'
            f'    </inertial>\n'
        )
    else:
        top = max(b.hi[2] for b in boxes)
        inertial = (
            f'    <inertial>\n'
            f'      <origin xyz="0 0 {top / 2:.6f}" rpy="0 0 0"/>\n'
            f'      <mass value="{fixed_mass:.6f}"/>\n'
            f'      <inertia ixx="0.1" ixy="0" ixz="0" iyy="0.1" iyz="0" izz="0.1"/>\n'
            f'    </inertial>\n'
        )
    body = "".join(_box_xml(b, material) for b in boxes)
    head = f"<!-- {comment} -->\n" if comment else ""
    return (
        f'<?xml version="1.0"?>\n{head}'
        f'<robot name="{robot_name}">\n'
        f'  <material name="{material}"><color rgba="{rgba}"/></material>\n'
        f'  <link name="{link_name}">\n{body}{inertial}  </link>\n</robot>\n'
    )


def tol_tag(tol_mm: float) -> str:
    return f"tol{int(tol_mm)}mm" if float(tol_mm).is_integer() else f"tol{str(tol_mm).replace('.', 'p')}mm"


def quat_xyzw_about(axis: Vec3, angle_rad: float) -> Tuple[float, float, float, float]:
    s = math.sin(angle_rad / 2)
    n = math.sqrt(sum(a * a for a in axis))
    return (axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, math.cos(angle_rad / 2))
