"""T5: read a training run's success curve from its tensorboard summaries.

    p2p_isaac <wt> p2p_tools/tasks/tb_curve.py <run dir> --out D [--plot]

Prints every scalar tag once (so the success tag can be picked), then writes
the chosen tags' (step, wall_s, value) series to <out>/T5_curve.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tags", default="", help="comma-separated substrings of tags to keep")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    files = sorted(Path(a.run).rglob("events.out.tfevents.*"))
    series = {}
    t0 = None
    for f in files:
        ea = EventAccumulator(str(f), size_guidance={"scalars": 0})
        ea.Reload()
        for tag in ea.Tags()["scalars"]:
            for e in ea.Scalars(tag):
                t0 = e.wall_time if t0 is None else min(t0, e.wall_time)
                series.setdefault(tag, []).append((e.step, e.wall_time, e.value))
    print("TAGS", sorted(series))
    keep = [s for s in a.tags.split(",") if s]
    out = {k: [(st, round(w - t0, 1), v) for st, w, v in sorted(vs)] for k, vs in series.items()
           if not keep or any(s in k for s in keep)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "T5_curve.json").write_text(json.dumps(out))
    if a.plot and keep:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(1, len(out), figsize=(5 * len(out), 3.2), squeeze=False)
        for ax, (k, vs) in zip(axs[0], out.items()):
            ax.plot([w / 60 for _, w, _ in vs], [v for *_, v in vs])
            ax.set_title(k, fontsize=8)
            ax.set_xlabel("wall clock (min)")
        fig.tight_layout()
        fig.savefig(Path(a.out) / "T5_curve.png", dpi=110)
    for k, vs in out.items():
        print(k, "last", vs[-1] if vs else None)


if __name__ == "__main__":
    main()
