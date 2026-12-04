"""Register the P2P-LEAP bigger-block problems (P2P tasks spec 3-4).

* ``bigpeg.tol10mm``, ``bigpeg.tol4mm``, ``bigpeg.tol2mm``: the 160 x 50 x 40 mm
  peg into box-built holes at 10, 4 and 2 mm per side. Same canonical insert
  orientation as their peg (``_PEG_INSERT_POSE``: -90 deg about y, the long
  axis vertical), same pre-insert-then-final sequence (5 cm above), same start
  (Play's reset: dropped at a random orientation near the table centre).
  Only the insert height differs, for the shorter peg: its bottom 1 mm above
  the base plate, as theirs (0.136 = 0.010 + 0.250 / 2 + 0.001).
* ``flipblock.tol4mm``: the stepped block, starting step up (base down, yaw
  uniform in +/-180 deg); its goal is step down in the pocket, the step in the
  well under the pocket's -x half, its top flush with the pocket's top.
"""

from __future__ import annotations

from pathlib import Path

from evaluation.problems import PROBLEM_REGISTRY, Problem, make_pre_insert_sequence

from . import geometry as g
from .make_assets import REPO_ROOT, asset_paths

_P = asset_paths()


def _rel(p: Path) -> str:
    return str(p.relative_to(REPO_ROOT / "assets"))


# Their canonical insert orientation (peg/problems.py, _PEG_INSERT_POSE), xyzw.
_PEG_INSERT_QUAT = (0.0, -0.70710678, 0.0, 0.70710678)
BIGPEG_INSERT_POSE = (
    0.0, 0.0, g.BASE_PLATE + g.BIGPEG_SIZE[0] / 2 + 0.001,
    *_PEG_INSERT_QUAT,
)

# Step down: 180 deg about the pocket's y, which puts the step (block +x, +z)
# at the pocket's -x, under the base. Same as 180 deg about the block's long x
# axis followed by a half turn in yaw (the start's yaw is uniform anyway).
FLIP_GOAL_QUAT = g.quat_xyzw_about((0.0, 1.0, 0.0), 3.141592653589793)
FLIP_FINAL_POSE = (0.0, 0.0, g.POCKET_TOP - g.FLIP_BBOX[2] / 2, *FLIP_GOAL_QUAT)
FLIP_START_QUAT = (0.0, 0.0, 0.0, 1.0)   # step up
FLIP_START_YAW_DEG = 180.0
FLIP_START_HEIGHT = g.FLIP_BBOX[2] / 2 + 0.002


def _register_all() -> None:
    for t in g.BIGPEG_TOLS_MM:
        tag = g.tol_tag(t)
        name = f"bigpeg.{tag}"
        PROBLEM_REGISTRY[name] = Problem(
            name=name,
            insertion_object_name="bigpeg",
            receptive_urdf=_rel(_P[f"hole_{tag}"]),
            insert_pose_rel_receptive=make_pre_insert_sequence(BIGPEG_INSERT_POSE),
            fixture_on_table=True,
        )

    tag = g.tol_tag(g.FLIP_TOL_MM)
    name = f"flipblock.{tag}"
    PROBLEM_REGISTRY[name] = Problem(
        name=name,
        insertion_object_name="flip_block",
        receptive_urdf=_rel(_P[f"pocket_{tag}"]),
        insert_pose_rel_receptive=make_pre_insert_sequence(FLIP_FINAL_POSE),
        start_quat_xyzw=FLIP_START_QUAT,
        start_yaw_range_deg=FLIP_START_YAW_DEG,
        start_height_above_table=FLIP_START_HEIGHT,
        fixture_on_table=True,
    )


_register_all()
