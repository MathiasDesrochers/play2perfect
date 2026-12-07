"""Lane CE: a clip with the bonus's contact map beside the Blender render of the same episode.

Per frame, the block's 6 faces (its own frame) as 3 x 3 grids, the 54 regions the bonus counts: a region a body
touches now in that body's colour, regions touched earlier in the episode in a pale version of the last body's
colour; with the step, whether the block is lifted, and the distinct body-region contacts so far. The timeline is
blender_render_rollout.py's: --hold-start-s of the first step, one frame per policy step, then the plan's hold.

    python ce/contact_panel.py --rollout DIR --video render.mp4 --out clip.mp4 [--hold-start-s 0.6]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

COLORS = {"fingertip": "#1f77b4", "fingertip_2": "#2ca02c", "fingertip_3": "#ff7f0e",
          "thumb_fingertip": "#d62728", "panda_link7": "#9467bd"}
NAMES = {"fingertip": "index", "fingertip_2": "middle", "fingertip_3": "ring",
         "thumb_fingertip": "thumb", "panda_link7": "palm"}
FACE_NAMES = ["-x end", "+x end", "-y side", "+y side", "-z face", "+z face"]
OTHER = ((1, 2), (0, 2), (0, 1))
AX = "xyz"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollout", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold-start-s", type=float, default=0.6)
    ap.add_argument("--panel-width", type=int, default=560)
    a = ap.parse_args()

    d = np.load(Path(a.rollout) / "contacts.npz")
    contact, region, lifted, half = d["contact"], d["region"], d["lifted"], d["half"]
    bodies = [str(b) for b in d["bodies"]]
    G = int(d["grid"])
    T = len(lifted)
    plan = json.loads((Path(a.rollout) / "plan.json").read_text())
    oz = np.load(Path(a.rollout) / "rollout_0.npz")["object_pos"][:, 2]
    rise_cm = 100.0 * (oz - oz[0])  # the block's height above where it started (Play's lift latch stays on after a drop)

    reader = imageio.get_reader(a.video)
    fps = reader.get_meta_data().get("fps", 60)
    hold = int(round(a.hold_start_s * fps))
    step_frames = fps / plan.get("fps", 60)

    seen: dict[int, str] = {}
    seen_pairs: set[tuple[int, int]] = set()
    seen_upto = -1

    fig = plt.figure(figsize=(a.panel_width / 100, 7.2), dpi=100)
    writer = imageio.get_writer(a.out, fps=fps, codec="libx264", quality=8, macro_block_size=8)
    for j, frame in enumerate(reader):
        t = min(T - 1, max(-1, int((j - hold) // step_frames)))
        while seen_upto < t:
            seen_upto += 1
            for b, name in enumerate(bodies):
                if contact[seen_upto, b]:
                    seen[int(region[seen_upto, b])] = name
                    seen_pairs.add((b, int(region[seen_upto, b])))
        now = {} if t < 0 else {int(region[t, b]): name for b, name in enumerate(bodies) if contact[t, b]}

        fig.clf()
        fig.patch.set_facecolor("white")
        fig.text(0.5, 0.965, "What the contact bonus counts", ha="center", fontsize=13, weight="bold")
        fig.text(0.5, 0.935, "the block's 6 faces (its own frame), 3 x 3 spots each", ha="center", fontsize=9)
        for f in range(6):
            r, c = divmod(f, 2)
            ax = fig.add_axes([0.08 + c * 0.47, 0.665 - r * 0.215, 0.38, 0.17])
            ax.set_xlim(0, G)
            ax.set_ylim(0, G)
            ax.set_aspect("equal")
            ax.axis("off")
            b_ax, c_ax = OTHER[f // 2]
            size = f"{2000 * half[b_ax]:.0f} x {2000 * half[c_ax]:.0f} mm"
            ax.set_title(f"{FACE_NAMES[f]}  ({size})", fontsize=8.5, pad=2)
            for row in range(G):
                for col in range(G):
                    k = f * G * G + row * G + col
                    y = G - 1 - row
                    if k in now:
                        fc, lw, alpha = COLORS[now[k]], 2.5, 1.0
                    elif k in seen:
                        fc, lw, alpha = COLORS[seen[k]], 0.6, 0.30
                    else:
                        fc, lw, alpha = "#f2f2f2", 0.6, 1.0
                    ax.add_patch(Rectangle((col, y), 1, 1, facecolor=fc, alpha=alpha, edgecolor="black", lw=lw))
        for i, name in enumerate(bodies):
            on = t >= 0 and bool(contact[t, i])
            fig.text(0.06 + i * 0.185, 0.125, ("● " if on else "○ ") + NAMES.get(name, name),
                     color=COLORS[name], fontsize=10, weight="bold" if on else "normal")
        tt = max(t, 0)
        state = f"{rise_cm[tt]:+.1f} cm above its start" + (" (in the air)" if rise_cm[tt] > 2.0 else "")
        fig.text(0.06, 0.075, f"step {tt + 1}/{T} ({(tt + 1) / plan.get('fps', 60):.1f} s) · block {state}",
                 fontsize=10)
        fig.text(0.06, 0.03, f"distinct finger-spot contacts so far: {len(seen_pairs)}   (full colour = touching now)",
                 fontsize=9)
        fig.canvas.draw()
        panel = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        h = frame.shape[0]
        if panel.shape[0] != h:
            idx = np.linspace(0, panel.shape[0] - 1, h).astype(int)
            panel = panel[idx]
        writer.append_data(np.concatenate([frame[..., :3], panel], axis=1))
    writer.close()
    print(f"CONTACT_PANEL {a.out}: {j + 1} frames, {T} steps, {len(seen_pairs)} distinct contacts", flush=True)


if __name__ == "__main__":
    main()
