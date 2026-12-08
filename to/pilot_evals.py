"""Lane TO, TO2: the pilot's checkpoint evals (to/eval_touch.py JSON lines) side by side, per env-step."""
import json
import sys
from pathlib import Path

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
ARMS = ["baseline", "effort", "contact", "both"]


def load(arm):
    rows = [json.loads(l) for l in (D / f"{arm}_evals.jsonl").read_text().splitlines() if l.strip()]
    return sorted(rows, key=lambda r: r["env_steps"])


data = {a: load(a) for a in ARMS}
cols = ("env_steps_M", "epoch", "lift", "drop", "goal1", "goals", "thumb_top", "at_limit", "timeout")
for a in ARMS:
    print(f"== {a} ({len(data[a])} checkpoints)")
    print(" ".join(f"{c:>10}" for c in cols))
    for r in data[a]:
        al = r["all"]
        tr = r["termination_reasons_first_episode"]
        print(" ".join(f"{v:>10}" for v in (
            round(r["env_steps"] / 1e6, 1), r["epoch"], al["lift_rate"], r["drop_rate_first_episode"],
            al["first_goal_success"], al["mean_goals_per_episode"], r["thumb_cmc_at_top_share"],
            r["hand_joints_at_limit_share"], round(tr.get("timeout", 0) / r["num_envs"], 4))))
    if any("touch_checks" in r for r in data[a]):
        last = data[a][-1]
        print("   last touch checks:", json.dumps(last.get("touch_checks")), "actor", last.get("actor_touch_min_max"),
              "nonfinite", last.get("actor_touch_nonfinite"))
