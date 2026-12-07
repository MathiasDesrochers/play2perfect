"""Lane CE: read a training's tensorboard curves per env-step (rl_games logs every scalar against frames = env-steps).

    python ce/tb_summary.py <summaries_dir> --tags episode_cumulative/lift_bonus_rew,... --marks 0.1,0.2 [--json out]

For each tag: the value at the logged step nearest each mark (billions of env-steps), the mean of the points within
+-5 % of the mark, the last value, its step and the wall-clock span. Missing tags are listed with near names.
"""

from __future__ import annotations

import argparse
import json

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries")
    ap.add_argument("--tags", required=True)
    ap.add_argument("--marks", default="")
    ap.add_argument("--json", default="")
    a = ap.parse_args()
    ea = EventAccumulator(a.summaries, size_guidance={"scalars": 0})
    ea.Reload()
    avail = ea.Tags()["scalars"]
    marks = [float(x) for x in a.marks.split(",") if x]
    out = {}
    for t in a.tags.split(","):
        if t not in avail:
            key = t.split("/")[-1][:8]
            print(f"MISSING {t}; near: {[x for x in avail if key in x][:6]}")
            continue
        ev = ea.Scalars(t)
        rec = {"n": len(ev), "last_step": ev[-1].step, "last": ev[-1].value,
               "wall_h": round((ev[-1].wall_time - ev[0].wall_time) / 3600, 3), "at": {}}
        for m in marks:
            s = m * 1e9
            near = min(ev, key=lambda e: abs(e.step - s))
            win = [e.value for e in ev if abs(e.step - s) <= 0.05 * s]
            rec["at"][m] = {"step": near.step, "value": near.value,
                            "mean_pm5pct": (sum(win) / len(win)) if win else None}
        out[t] = rec
        at = " ".join(f"{m}B:{r['value']:.4g}" for m, r in rec["at"].items())
        print(f"{t}  n={rec['n']}  {at}  last {rec['last_step']/1e9:.4f}B:{rec['last']:.4g}  ({rec['wall_h']} h)")
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
