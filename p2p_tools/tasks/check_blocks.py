"""T1 (Kit-free): the block play set as specified (P2P tasks spec 2).

Generates the pool exactly as the Play env does with ``object_set: blocks``
(seed 42, their sampling order and URDF emitter, shuffle on), then reads every
URDF back: box sizes and masses (min, max, histograms), none over 0.4 kg, and
each block's density within the print rule's range for its size (infill 10-15 %,
tasks spec 1, 12-05: masses 15-192 g).

    python p2p_tools/tasks/check_blocks.py --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kitfree import load_play_utils, urdf_boxes  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gen = load_play_utils(REPO, "_p2p_play_utils")
    tmp = Path(tempfile.mkdtemp(prefix="p2p_blocks_"))
    paths, scales = gen.generate_object_set_urdfs(
        object_set="blocks", handle_head_types=("hammer",), num_per_type=100,
        num_blocks=1000, out_dir=tmp, shuffle=True,
    )
    from _p2p_play_utils.object_size_distributions import BLOCK_INFILL_MAX, BLOCK_INFILL_MIN, printed_density

    sizes, masses, dens, kinds, infill = [], [], [], [], []
    for p in paths:
        boxes, m, _ = urdf_boxes(Path(p))
        assert len(boxes) == 1, p
        s = boxes[0][1]
        sizes.append(s)
        masses.append(m)
        dens.append(m / (s[0] * s[1] * s[2]))
        lo, hi = printed_density(s, 0.0), printed_density(s, 1.0)
        infill.append((dens[-1] - lo) / (hi - lo))  # the infill fraction this density implies
        kinds.append(Path(p).name.split("_")[1])
    sizes = np.array(sizes) * 1000.0  # mm
    masses = np.array(masses) * 1000.0  # g
    dens = np.array(dens)
    scales = np.array(scales)
    # object_scales handed to the policy must equal size / 0.04 m.
    scale_err = float(np.abs(scales * 40.0 - sizes).max())

    res = {
        "count": len(paths),
        "types": sorted(set(kinds)),
        "length_mm": [float(sizes[:, 0].min()), float(sizes[:, 0].max())],
        "width_mm": [float(sizes[:, 1].min()), float(sizes[:, 1].max())],
        "height_mm": [float(sizes[:, 2].min()), float(sizes[:, 2].max())],
        "mass_g": [float(masses.min()), float(masses.max())],
        "mass_g_mean": float(masses.mean()),
        "mass_g_median": float(np.median(masses)),
        "density_kg_m3": [float(dens.min()), float(dens.max())],
        "infill_implied": [float(min(infill)), float(max(infill))],
        "over_400g": int((masses > 400.0).sum()),
        "over_300g": int((masses > 300.0).sum()),
        "scale_obs_max_err_mm": scale_err,
        "first_three": [Path(p).name for p in paths[:3]],
        "mass_hist_g": np.histogram(masses, bins=[0, 50, 100, 150, 200, 250, 300, 350, 400])[0].tolist(),
    }
    ok = (
        res["count"] == 1000 and res["types"] == ["block"]
        and 60 <= res["length_mm"][0] and res["length_mm"][1] <= 160
        and 30 <= res["width_mm"][0] and res["width_mm"][1] <= 70
        and 30 <= res["height_mm"][0] and res["height_mm"][1] <= 70
        and BLOCK_INFILL_MIN - 1e-9 <= res["infill_implied"][0] and res["infill_implied"][1] <= BLOCK_INFILL_MAX + 1e-9
        and 14.5 <= res["mass_g"][0] and res["mass_g"][1] <= 192.5
        and res["over_400g"] == 0 and scale_err < 1e-6
    )
    res["pass"] = bool(ok)
    (out / "T1_blocks.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 4, figsize=(16, 3.2))
        for i, (lab, col) in enumerate((("length (mm)", 0), ("width (mm)", 1), ("height (mm)", 2))):
            ax[i].hist(sizes[:, col], bins=20, color="#4a7bd0")
            ax[i].set_xlabel(lab)
        ax[3].hist(masses, bins=30, color="#d0794a")
        ax[3].axvline(400, color="k", ls="--", lw=1)
        ax[3].set_xlabel("mass (g); dashed = 400 g")
        ax[0].set_ylabel("blocks (of 1,000)")
        fig.suptitle("P2P block play set: 1,000 cuboids, seed 42 (generated, read back from the URDFs)")
        fig.tight_layout()
        fig.savefig(out / "T1_blocks_hist.png", dpi=110)
    except Exception as e:  # plotting is a convenience
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
