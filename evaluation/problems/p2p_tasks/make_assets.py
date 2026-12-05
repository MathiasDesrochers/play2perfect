"""Write the P2P-LEAP task URDFs from geometry.py (run once; the URDFs are committed).

    python evaluation/problems/p2p_tasks/make_assets.py

(by path: importing the package registers the objects, which need the URDFs.)

Writes:
  assets/urdf/peg_in_hole_big/bigpeg/bigpeg.urdf
  assets/urdf/peg_in_hole_big/holes/hole_tol{10,4,2}mm/hole_tol{10,4,2}mm.urdf
  assets/urdf/flip_block/block/flip_block.urdf
  assets/urdf/flip_block/pocket_tol4mm/pocket_tol4mm.urdf
"""

from __future__ import annotations

import sys
from pathlib import Path

if __package__:
    from . import geometry as g
else:  # run by path
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import geometry as g  # type: ignore[no-redef]

REPO_ROOT = Path(__file__).resolve().parents[3]
URDF_ROOT = REPO_ROOT / "assets" / "urdf"

PEG_RGBA = "0.8000 0.1569 0.1569 1.0"      # their peg's red
HOLE_RGBA = "0.4706 0.4706 0.4706 1.0"     # their hole's grey
BLOCK_RGBA = "0.1569 0.4000 0.8000 1.0"


def asset_paths() -> dict:
    paths = {
        "bigpeg": URDF_ROOT / "peg_in_hole_big" / "bigpeg" / "bigpeg.urdf",
        "flip_block": URDF_ROOT / "flip_block" / "block" / "flip_block.urdf",
        "pocket_tol4mm": URDF_ROOT / "flip_block" / "pocket_tol4mm" / "pocket_tol4mm.urdf",
    }
    for t in g.BIGPEG_TOLS_MM:
        tag = g.tol_tag(t)
        paths[f"hole_{tag}"] = URDF_ROOT / "peg_in_hole_big" / "holes" / f"hole_{tag}" / f"hole_{tag}.urdf"
    return paths


def build() -> dict:
    p = asset_paths()
    out = {
        "bigpeg": g.urdf_for(
            "bigpeg", "bigpeg", g.bigpeg_boxes(), "peg_red", PEG_RGBA,
            density=g.printed_density(g.bigpeg_boxes()),
            comment="P2P-LEAP task 1 peg: a 160 x 50 x 40 mm box, printed mass (PLA, 0.8 mm shell, 15 % infill; "
                    "tasks spec 1, 3). "
                    "Written by evaluation/problems/p2p_tasks/make_assets.py.",
        ),
        "flip_block": g.urdf_for(
            "flip_block", "flip_block", g.flip_block_boxes(), "block_blue", BLOCK_RGBA,
            density=g.printed_density(g.flip_block_boxes()),
            comment="P2P-LEAP task 2 block: base 120 x 60 x 30 + step 60 x 60 x 20 on the +x half, "
                    "printed mass (PLA, 0.8 mm shell, 15 % infill; tasks spec 1); origin at the bounding-box centre (tasks spec 4). "
                    "Written by evaluation/problems/p2p_tasks/make_assets.py.",
        ),
        "pocket_tol4mm": g.urdf_for(
            "pocket_tol4mm", "pocket", g.pocket_boxes(g.FLIP_TOL_MM), "hole_grey", HOLE_RGBA,
            fixed_mass=g.FIXTURE_MASS,
            comment="P2P-LEAP task 2 pocket, 4 mm per side: top 60 mm above the table, a 30 mm recess "
                    "and a 20 mm deeper well under its -x half; boxes only (tasks spec 4). "
                    "Written by evaluation/problems/p2p_tasks/make_assets.py.",
        ),
    }
    for t in g.BIGPEG_TOLS_MM:
        tag = g.tol_tag(t)
        wx, wy = g.hole_opening(t)
        out[f"hole_{tag}"] = g.urdf_for(
            f"hole_{tag}", "hole", g.hole_boxes(t), "hole_grey", HOLE_RGBA,
            fixed_mass=g.FIXTURE_MASS,
            comment=f"P2P-LEAP task 1 hole, {t} mm per side: opening {wx * 1000:.0f} x {wy * 1000:.0f} mm, "
                    "10 mm base, four 50 mm walls 30 mm thick, boxes only (tasks spec 3). "
                    "Written by evaluation/problems/p2p_tasks/make_assets.py.",
        )
    return {p[k]: v for k, v in out.items()}


def main() -> None:
    for path, text in build().items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f"wrote {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
