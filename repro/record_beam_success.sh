#!/bin/bash
# Lane R: find a beam start where both steps succeed (for a "picked: a successful start" clip). Tries step 2's start
# pose from a fixed list (step 1's stays their default) and stops at the first rollout where both steps retract-succeed.
#   bash repro/record_beam_success.sh <out_dir>     (hawaii; source $P2P/env.sh first)
set -u
OUT=$1; WT=$(cd "$(dirname "$0")/.." && pwd); PY="$P2P/envs/isaacsim/bin/python"
mkdir -p "$OUT" "$P2P/share/isaac-home"; cd "$WT"
TRIES=('[-0.06, 0.08, 0.0]' '[-0.04, 0.06, -15.0]' '[-0.08, 0.10, -30.0]' '[0.0, 0.08, 0.0]' '[-0.06, 0.12, 15.0]' '[-0.10, 0.06, 0.0]' '[-0.02, 0.10, -15.0]' '[-0.06, 0.04, -45.0]')
k=0
for s2 in "${TRIES[@]}"; do
  k=$((k+1)); d="$OUT/try$k"
  env -u PYTHONPATH PYTHONNOUSERSITE=1 HOME="$P2P/share/isaac-home" PYTHONPATH="$WT" "$PY" -u evaluation/render_assembly_sequence.py \
    --robot kuka_sharpa --problems beam_assembly_step1 beam_assembly_step2 --policies-dir "$P2P/checkpoints/pretrained_assembly" \
    --record-only --starts "[[-0.05, -0.06, 20.0], $s2]" --out "$d" --python "$PY" > "$d.log" 2>&1
  ok=$(python3 -c "
import json,sys
try: print(int(all(json.load(open('$d/state_%d.json'%i))['retract_succeeded'] for i in (0,1))))
except Exception: print(0)")
  echo "try$k step2_start $s2 both_succeeded $ok" | tee -a "$OUT/tries.txt"
  [ "$ok" = 1 ] && { echo "PICKED try$k" | tee -a "$OUT/tries.txt"; break; }
done
echo BEAM_TRIES_DONE
