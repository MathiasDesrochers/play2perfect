"""T2 and step 3 (Kit-free): the holes and the pocket as specified, read from the URDFs.

Everything is read back from the committed URDFs (XML, collision boxes) and the
registered problems, not from the generator's constants:

* task 1: each hole's opening (x, y) and depth; the peg's size and mass; the peg
  at the problem's final pose: free travel to the walls on each side (= the
  clearance per side), no overlap, seated depth below the rim;
* task 2: the block's size and mass; at the goal pose (step down) its free
  travel on each side for the base (in the recess) and the step (in the well),
  no overlap, top flush with the fixture's top; step up resting in the recess:
  its keypoint distance to the goal's (their keypoint rule, their
  PreciseAssembly.yaml numbers), against the success tolerance.

    python p2p_tools/tasks/check_fixtures.py --out <dir>
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kitfree import urdf_boxes  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

EPS = 1e-9


def quat_xyzw_to_R(q):
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def place(boxes, pos, q):
    """Axis-aligned boxes after a rotation by multiples of 90 deg + translation."""
    R = quat_xyzw_to_R(q)
    assert np.allclose(np.abs(R), np.round(np.abs(R)), atol=1e-6), "only 90-degree rotations"
    out = []
    for name, size, c in boxes:
        size_w = np.abs(R) @ np.array(size)
        c_w = R @ np.array(c) + np.array(pos)
        out.append((name, c_w - size_w / 2, c_w + size_w / 2))
    return out


def overlap(a_lo, a_hi, b_lo, b_hi):
    d = np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo)
    return d  # per-axis overlap (negative = gap)


def max_penetration(moving, fixed):
    worst = 0.0
    for _, alo, ahi in moving:
        for _, blo, bhi in fixed:
            d = overlap(alo, ahi, blo, bhi)
            if np.all(d > 1e-7):
                worst = max(worst, float(d.min()))
    return worst


def free_travel(box, fixed):
    """Free travel (m) of one placed box along -x, +x, -y, +y before hitting a fixed box."""
    _, alo, ahi = box
    res = {}
    for axis, sign, key in ((0, -1, "-x"), (0, 1, "+x"), (1, -1, "-y"), (1, 1, "+y")):
        best = np.inf
        others = [k for k in range(3) if k != axis]
        for _, blo, bhi in fixed:
            d = overlap(alo, ahi, blo, bhi)
            if not all(d[k] > 1e-7 for k in others):
                continue
            gap = (blo[axis] - ahi[axis]) if sign > 0 else (alo[axis] - bhi[axis])
            if gap >= -1e-7:
                best = min(best, gap)
        res[key] = best
    return res


def yaml_number(text, key):
    m = re.search(rf"^\s*{key}:\s*([-\d.eE+]+)\s*$", text, re.M)
    return float(m.group(1))


def yaml_list(text, key):
    m = re.search(rf"^\s*{key}:\s*\[([^\]]*)\]", text, re.M)
    return [float(v) for v in m.group(1).split(",")]


def keypoints(pos, q, offsets):
    R = quat_xyzw_to_R(q)
    return np.array(pos)[None, :] + offsets @ R.T


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from evaluation.objects import NAME_TO_OBJECT
    from evaluation.problems import PROBLEM_REGISTRY

    res = {"task1": {}, "task2": {}}
    mm = lambda v: round(float(v) * 1000.0, 3)  # noqa: E731

    # ---------------- task 1 ----------------
    peg_obj = NAME_TO_OBJECT["bigpeg"]
    peg_boxes, peg_mass, peg_I = urdf_boxes(peg_obj.urdf_path)
    res["task1"]["peg"] = {
        "urdf": str(peg_obj.urdf_path.relative_to(REPO)),
        "size_mm": [mm(v) for v in peg_boxes[0][1]],
        "mass_g": round(peg_mass * 1000, 2),
        "policy_scale": list(peg_obj.scale),
    }
    spec_openings = {10: (60, 70), 4: (48, 58), 2: (44, 54)}  # (x, y) mm, spec: 70x60, 58x48, 54x44
    for t in (10, 4, 2):
        name = f"bigpeg.tol{t}mm"
        prob = PROBLEM_REGISTRY[name]
        hole_path = REPO / "assets" / prob.receptive_urdf
        hb, hmass, _ = urdf_boxes(hole_path)
        by = {n: (np.array(s), np.array(c)) for n, s, c in hb}
        # Opening read from the walls' inner faces.
        ox = (by["wall_px"][1][0] - by["wall_px"][0][0] / 2) - (by["wall_nx"][1][0] + by["wall_nx"][0][0] / 2)
        oy = (by["wall_py"][1][1] - by["wall_py"][0][1] / 2) - (by["wall_ny"][1][1] + by["wall_ny"][0][1] / 2)
        base_top = by["base"][1][2] + by["base"][0][2] / 2
        rim = max(c[2] + s[2] / 2 for s, c in by.values())
        wall_thick = [mm(by[k][0][0 if k.endswith("x") else 1]) for k in ("wall_px", "wall_nx", "wall_py", "wall_ny")]
        fixed = place(hb, (0, 0, 0), (0, 0, 0, 1))
        final = prob.final_insert_pose_rel_receptive
        peg_placed = place(peg_boxes, final[:3], final[3:])
        trav = free_travel(peg_placed[0], fixed)
        peg_bottom = peg_placed[0][1][2]
        pre = prob.insert_pose_rel_receptive[0]
        res["task1"][name] = {
            "urdf": str(hole_path.relative_to(REPO)),
            "opening_x_by_y_mm": [mm(ox), mm(oy)],
            "spec_opening_mm": list(spec_openings[t]),
            "opening_matches_spec": bool(abs(ox * 1000 - spec_openings[t][0]) < 1e-6 and abs(oy * 1000 - spec_openings[t][1]) < 1e-6),
            "hole_depth_mm": mm(rim - base_top),
            "base_plate_mm": mm(base_top),
            "wall_thickness_mm": wall_thick,
            "outer_footprint_mm": [mm(by["base"][0][0]), mm(by["base"][0][1])],
            "peg_at_final": {
                "clearance_per_side_mm": {k: mm(v) for k, v in trav.items()},
                "penetration_mm": mm(max_penetration(peg_placed, fixed)),
                "bottom_above_base_mm": mm(peg_bottom - base_top),
                "seated_depth_below_rim_mm": mm(rim - peg_bottom),
            },
            "pre_insert_above_final_mm": mm(pre[2] - final[2]),
            "insert_quat_xyzw": list(final[3:]),
        }

    # ---------------- task 2 ----------------
    prob = PROBLEM_REGISTRY["flipblock.tol4mm"]
    blk_obj = NAME_TO_OBJECT["flip_block"]
    bb, bmass, bI = urdf_boxes(blk_obj.urdf_path)
    pocket_path = REPO / "assets" / prob.receptive_urdf
    pb, _, _ = urdf_boxes(pocket_path)
    fixed = place(pb, (0, 0, 0), (0, 0, 0, 1))
    blk_lo = np.min([np.array(c) - np.array(s) / 2 for _, s, c in bb], axis=0)
    blk_hi = np.max([np.array(c) + np.array(s) / 2 for _, s, c in bb], axis=0)
    pocket_top = max(b[2][2] for b in fixed)
    final = prob.final_insert_pose_rel_receptive
    placed = place(bb, final[:3], final[3:])
    pdict = {n: (lo, hi) for n, lo, hi in placed}
    step_lo, step_hi = pdict["step"]
    base_lo, base_hi = pdict["base"]
    # Recess and well floors, read as the highest fixture surface under each box.
    def floor_under(lo, hi):
        z = 0.0
        for _, flo, fhi in fixed:
            d = overlap(lo, hi, flo, fhi)
            if d[0] > 1e-7 and d[1] > 1e-7 and fhi[2] <= lo[2] + 1e-7:
                z = max(z, fhi[2])
        return z
    res["task2"]["block"] = {
        "urdf": str(blk_obj.urdf_path.relative_to(REPO)),
        "bbox_mm": [mm(v) for v in (blk_hi - blk_lo)],
        "boxes": {n: {"size_mm": [mm(v) for v in s], "center_mm": [mm(v) for v in c]} for n, s, c in bb},
        "mass_g": round(bmass * 1000, 2),
        "policy_scale": list(blk_obj.scale),
    }
    res["task2"]["pocket"] = {
        "urdf": str(pocket_path.relative_to(REPO)),
        "top_above_table_mm": mm(pocket_top),
        "boxes": {n: {"size_mm": [mm(v) for v in s], "center_mm": [mm(v) for v in c]} for n, s, c in pb},
    }
    res["task2"]["step_down_at_goal"] = {
        "goal_pose": list(final),
        "penetration_mm": mm(max_penetration(placed, fixed)),
        "base_clearance_mm": {k: mm(v) for k, v in free_travel(placed[[n for n, _, _ in placed].index("base")], fixed).items()},
        "step_clearance_mm": {k: mm(v) for k, v in free_travel(placed[[n for n, _, _ in placed].index("step")], fixed).items()},
        "step_x_range_mm": [mm(step_lo[0]), mm(step_hi[0])],
        "step_bottom_gap_to_floor_mm": mm(step_lo[2] - floor_under(step_lo, step_hi)),
        "base_bottom_gap_to_floor_mm": mm(base_lo[2] - floor_under(base_lo, base_hi)),
        "recess_depth_mm": mm(pocket_top - floor_under(base_lo, base_hi)),
        "well_extra_depth_mm": mm(floor_under(base_lo, base_hi) - floor_under(step_lo, step_hi)),
        "top_minus_fixture_top_mm": mm(max(base_hi[2], step_hi[2]) - pocket_top),
    }

    # Keypoint test, their rule with their PreciseAssembly.yaml numbers.
    yml = (REPO / "isaacsimenvs" / "cfg" / "task" / "PreciseAssembly.yaml").read_text()
    kscale = yaml_number(yml, "keypoint_scale")
    fixed_size = np.array(yaml_list(yml, "fixed_size"))
    corners = np.array([(1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)], dtype=float)
    offsets = corners * 0.5 * kscale * fixed_size
    from evaluation.problems import default_insertion_success_tolerance
    tol = default_insertion_success_tolerance("flipblock.tol4mm") * kscale
    goal_kp = keypoints(final[:3], final[3:], offsets)

    def kp_stats(pos, q):
        kp = keypoints(pos, q, offsets)
        d = np.linalg.norm(kp - goal_kp, axis=1)
        return float(d.max()), float(d.min())

    recess_floor = floor_under(base_lo, base_hi)
    half_h = (blk_hi - blk_lo)[2] / 2
    t = 0.004
    cases = {}
    yaw180 = (0.0, 0.0, 1.0, 0.0)
    for label, q in (("step_up_yaw0", (0, 0, 0, 1)), ("step_up_yaw180", yaw180)):
        worst_case = []
        for dx, dy in itertools.product(np.linspace(-t, t, 9), np.linspace(-t, t, 9)):
            pos = (dx, dy, recess_floor + half_h)
            # Step up rests on the recess floor: check it's a real resting pose (no overlap).
            pen = max_penetration(place(bb, pos, q), fixed)
            mx, mn = kp_stats(pos, q)
            worst_case.append((mx, mn, pen))
        arr = np.array(worst_case)
        cases[label] = {
            "rests_in_recess_without_overlap": bool(arr[:, 2].max() < 1e-6),
            "max_keypoint_dist_mm_min_over_xy": mm(arr[:, 0].min()),
            "min_single_keypoint_dist_mm": mm(arr[:, 1].min()),
            "passes_success_test": bool(arr[:, 0].min() <= tol),
        }
    # Step down at the goal, and step down with the wrong end (step over the fill).
    mx, mn = kp_stats(final[:3], final[3:])
    cases["step_down_at_goal"] = {"max_keypoint_dist_mm": mm(mx), "passes_success_test": bool(mx <= tol)}
    q_wrong = (1.0, 0.0, 0.0, 0.0)  # 180 deg about x: step down at +x, over the fill
    fill_top = recess_floor  # the fill under the +x half is flush with the recess floor
    pos_wrong = (0.0, 0.0, fill_top + half_h)  # the step's bottom on the fill (recess-floor level)
    mx, mn = kp_stats(pos_wrong, q_wrong)
    cases["step_down_wrong_end_on_fill"] = {
        "penetration_mm": mm(max_penetration(place(bb, pos_wrong, q_wrong), fixed)),
        "max_keypoint_dist_mm": mm(mx), "passes_success_test": bool(mx <= tol),
    }
    # How close a near-miss has to be: the goal pose shifted 4 mm (the clearance) in x.
    mx, _ = kp_stats((final[0] + t, final[1], final[2]), final[3:])
    cases["step_down_shifted_4mm_x"] = {"max_keypoint_dist_mm": mm(mx), "passes_success_test": bool(mx <= tol)}
    res["task2"]["keypoint_test"] = {
        "rule": "max over 4 keypoints of |kp_obj - kp_goal| <= insertion_success_tolerance * keypoint_scale",
        "keypoint_scale": kscale,
        "fixed_size_m": fixed_size.tolist(),
        "tolerance_mm": mm(tol),
        "cases": cases,
    }

    s = res["task2"]["step_down_at_goal"]
    res["checks"] = {
        "T2_openings_match_spec": all(res["task1"][f"bigpeg.tol{t}mm"]["opening_matches_spec"] for t in (10, 4, 2)),
        "T2_peg_clearance_equals_tol": all(
            all(abs(v - t) < 1e-6 for v in res["task1"][f"bigpeg.tol{t}mm"]["peg_at_final"]["clearance_per_side_mm"].values())
            for t in (10, 4, 2)
        ),
        "T2_hole_depth_50mm": all(abs(res["task1"][f"bigpeg.tol{t}mm"]["hole_depth_mm"] - 50) < 1e-6 for t in (10, 4, 2)),
        "step3_block_fits_4mm_per_side": bool(
            s["penetration_mm"] < 1e-6
            and all(abs(v - 4) < 1e-6 for v in s["base_clearance_mm"].values())
            and all(abs(v - 4) < 1e-6 for v in s["step_clearance_mm"].values())
            and abs(s["top_minus_fixture_top_mm"]) < 1e-6
        ),
        "step3_step_up_at_least_20mm_from_goal": bool(
            min(cases[k]["max_keypoint_dist_mm_min_over_xy"] for k in ("step_up_yaw0", "step_up_yaw180")) >= 20.0
        ),
        "step3_step_up_fails_step_down_passes": bool(
            cases["step_down_at_goal"]["passes_success_test"]
            and not cases["step_up_yaw0"]["passes_success_test"]
            and not cases["step_up_yaw180"]["passes_success_test"]
        ),
    }
    (out / "T2_fixtures.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
