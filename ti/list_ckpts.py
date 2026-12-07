"""Lane TI: the checkpoints of one ti/train.sh run, in time order, for the checkpoint evals (Kit-free; torch only).

    python ti/list_ckpts.py <run_out_dir> [--min-gap-h 0.5] > ckpts.txt

One line per checkpoint: <path> <epoch> <hours since launch> <env-steps of this run>. The run's saved checkpoints
are nn/last_*_ep_<E>_*.pth (every 5 k^2 epochs, save_frequency=5) and the final one is <name>/last/model.pth
(written every 200 epochs; the budget's SIGINT leaves the newest). Hours = file mtime minus the launch time in
meta.txt (scene build included). Env-steps = (epoch - first logged epoch + 1) x num_envs x horizon (16), the
first epoch read from train.log (a fine-tune's counter carries on from the checkpoint it loads).
--min-gap-h thins the list: a checkpoint is kept only if it is at least that many hours after the last kept one;
the final checkpoint is always kept. --also <dir> (repeatable): a resumed run's later parts (chain.sh's
play.part1, ...): their checkpoints join the list, and the final one is the last part's.
"""
import argparse
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("run")
ap.add_argument("--min-gap-h", type=float, default=0.0)
ap.add_argument("--horizon", type=int, default=16)
ap.add_argument("--also", action="append", default=[],
                help="a later part of the same run (resumed from its last checkpoint after a crash): its checkpoints "
                "are listed too, hours and env-steps counted from the main run's launch and first epoch")
a = ap.parse_args()
run = Path(a.run)
meta = (run / "meta.txt").read_text()
start = int(re.search(r"\bstart (\d+)", meta).group(1))
n_envs = int(re.search(r"\bnum_envs (\d+)", meta).group(1))
first_epoch = None
log = run / "train.log"
if log.exists():
    with open(log, errors="replace") as f:
        for line in f:
            m = re.match(r"\s*epoch\s*:\s*([\d,]+)\s*/", line)
            if m:
                first_epoch = int(m.group(1).replace(",", ""))
                break
rows = []
parts = [run] + [Path(d) for d in a.also]
for part in parts:
    for p in part.glob("run/*/nn/last_*_ep_*.pth"):
        ep = int(re.search(r"_ep_(\d+)_", p.name).group(1))
        rows.append((p.stat().st_mtime, ep, p))
final = sorted(parts[-1].glob("run/*/last/model.pth"))  # the last part's final checkpoint
if final:
    p = final[0]
    ep = None
    try:
        import torch

        d = torch.load(p, map_location="cpu", weights_only=False)
        d = d[0] if (isinstance(d, dict) and 0 in d and "epoch" not in d) else d  # rl_games saves {0: state} here
        ep = int(d["epoch"])
    except Exception as e:  # noqa: BLE001
        print(f"# could not read the epoch of {p}: {e}", file=sys.stderr)
    rows.append((p.stat().st_mtime, ep if ep is not None else -1, p))
rows.sort(key=lambda r: (r[0], r[1]))
kept, last_h = [], None
for i, (mt, ep, p) in enumerate(rows):
    h = (mt - start) / 3600.0
    is_final = i == len(rows) - 1
    if not is_final and last_h is not None and h - last_h < a.min_gap_h:
        continue
    kept.append((p, ep, h))
    last_h = h
for p, ep, h in kept:
    steps = (ep - first_epoch + 1) * n_envs * a.horizon if (first_epoch is not None and ep >= 0) else -1
    print(f"{p} {ep} {h:.4f} {steps}")
