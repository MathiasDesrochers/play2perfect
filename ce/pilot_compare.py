"""Lane CE, CE2: the pilot's two arms compared per env-step, and decision 17's "earns it" rule.

    python ce/pilot_compare.py --base <base summaries dir> --ce <ce summaries dir> [--evals-base x.jsonl --evals-ce y.jsonl]
                               [--json out.json]

Curves are rl_games' tensorboard scalars against frames (= env-steps), one point per epoch. Per tag: the mean over the
points within +-5 % of each mark. Decision 17 (the overview, 12-07): the bonus earns hermes' long-run slot if, per
env-step, the ce arm starts lifting (lift bonus >= 50 per episode, 50-epoch running mean) at no more than 0.8x the
base arm's env-steps, or reaches more goals by 0.5 B, with falls at most 5 points above the base arm's.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

TAGS = {
    "lift_bonus": "episode_cumulative/lift_bonus_rew",
    "lifting": "episode_cumulative/lifting_rew",
    "keypoint": "episode_cumulative/keypoint_rew",
    "approach": "episode_cumulative/fingertip_delta_rew",
    "goal_bonus": "episode_cumulative/bonus_rew",
    "ce_bonus": "episode_cumulative/ce_bonus_rew",
    "body_contacts": "episode_cumulative/ce_body_contacts",
    "body_contacts_lifted": "episode_cumulative/ce_body_contacts_lifted",
    "distinct_all": "episode_final/ce_distinct_all",
    "distinct_lifted": "episode_final/ce_distinct_lifted",
    "lifted_frac": "episode_final/ce_lifted",
    "cells_visited": "episode_final/ce_cells_visited",
    "falls": "episode_final/done_fall",
    "successes": "episode_final/successes",
}
MARKS = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5)


def load(d: str) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    ea = EventAccumulator(d, size_guidance={"scalars": 0})
    ea.Reload()
    have = set(ea.Tags()["scalars"])
    out = {}
    for k, t in TAGS.items():
        if t in have:
            ev = ea.Scalars(t)
            out[k] = (np.array([e.step for e in ev], float), np.array([e.value for e in ev], float),
                      np.array([e.wall_time for e in ev], float))
    return out


def at(curve, mark_b: float) -> float | None:
    s, v, _ = curve
    m = np.abs(s - mark_b * 1e9) <= 0.05 * mark_b * 1e9
    return float(v[m].mean()) if m.any() else None


def onset(curve, thr: float = 50.0, win: int = 50) -> float | None:
    s, v, _ = curve
    if len(v) < win:
        return None
    rm = np.convolve(v, np.ones(win) / win, mode="valid")
    idx = np.nonzero(rm >= thr)[0]
    return float(s[idx[0] + win - 1]) if idx.size else None


def evals(path: str | None) -> list[dict]:
    if not path:
        return []
    rows = []
    for ln in open(path):
        if ln.strip():
            r = json.loads(ln)
            e = r.get("excluding_short", {})
            rows.append({"epoch": r["epoch"], "env_steps": r["env_steps"], "n": e.get("n"),
                         "first_goal_success": e.get("first_goal_success"), "goals": e.get("mean_goals_per_episode"),
                         "lifted": e.get("lifted"), "fell": e.get("fell"),
                         "distinct_all": e.get("distinct_contacts_all"), "distinct_lifted": e.get("distinct_contacts_lifted")})
    return sorted(rows, key=lambda r: r["env_steps"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--ce", required=True)
    ap.add_argument("--evals-base", default=None)
    ap.add_argument("--evals-ce", default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    arms = {"base": load(a.base), "ce": load(a.ce)}
    res = {"marks_B": list(MARKS), "arms": {}}
    for name, c in arms.items():
        r = {"last_env_steps": float(c["lift_bonus"][0][-1]), "wall_h": float((c["lift_bonus"][2][-1] - c["lift_bonus"][2][0]) / 3600),
             "lift_onset_env_steps": onset(c["lift_bonus"]), "at": {}}
        for k in TAGS:
            if k in c:
                r["at"][k] = [at(c[k], m) for m in MARKS]
                r.setdefault("last", {})[k] = float(c[k][1][-50:].mean())
        res["arms"][name] = r
    b, e = res["arms"]["base"], res["arms"]["ce"]
    ratio = (e["lift_onset_env_steps"] / b["lift_onset_env_steps"]) if (b["lift_onset_env_steps"] and e["lift_onset_env_steps"]) else None
    goals_b, goals_e = b["last"].get("successes"), e["last"].get("successes")
    falls_b, falls_e = b["last"].get("falls"), e["last"].get("falls")
    rule = {
        "lift_onset_ratio": ratio, "onset_ok": ratio is not None and ratio <= 0.8,
        "goals_last50_base": goals_b, "goals_last50_ce": goals_e, "goals_ok": (goals_e or 0) > (goals_b or 0),
        "falls_last50_base": falls_b, "falls_last50_ce": falls_e,
        "falls_points_above": None if falls_b is None else 100 * (falls_e - falls_b),
    }
    rule["falls_ok"] = rule["falls_points_above"] is not None and rule["falls_points_above"] <= 5
    rule["earns"] = (rule["onset_ok"] or rule["goals_ok"]) and rule["falls_ok"]
    res["rule_decision17"] = rule
    res["evals"] = {"base": evals(a.evals_base), "ce": evals(a.evals_ce)}

    def fmt(x):
        return "-" if x is None else f"{x:.3g}"
    print("marks (B env-steps):", " ".join(f"{m:>7}" for m in MARKS))
    for k in TAGS:
        for name in ("base", "ce"):
            if k in res["arms"][name]["at"]:
                print(f"{k:>20} {name:>4}: " + " ".join(f"{fmt(x):>7}" for x in res["arms"][name]["at"][k])
                      + f"   last50 {fmt(res['arms'][name]['last'][k])}")
    for name in ("base", "ce"):
        r = res["arms"][name]
        print(f"{name}: lift onset (50-epoch mean >= 50) at {fmt(r['lift_onset_env_steps'])} env-steps; "
              f"ran {r['last_env_steps'] / 1e9:.3f} B in {r['wall_h']:.1f} h")
    print("decision 17:", json.dumps(rule))
    for name in ("base", "ce"):
        for row in res["evals"][name]:
            print(f"eval {name} {row['env_steps'] / 1e9:.3f}B ep{row['epoch']}: n {row['n']} goal1 {row['first_goal_success']} "
                  f"lifted {row['lifted']} fell {row['fell']} distinct {row['distinct_all']} / lifted {row['distinct_lifted']}")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
