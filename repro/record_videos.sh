#!/bin/bash
# Lane R step 4: record one rollout per task with their render_assembly_sequence.py (--record-only, one env,
# their default start and hole pose), then render each with their blender_render_rollout.py (Cycles, GPU).
#   bash repro/record_videos.sh <out_dir> [record|render|both]
# Beam steps 1 and 2 are recorded chained (their script's design), then rendered whole and as two clips.
# Source $P2P/env.sh first (hawaii). Blender: $P2P/bin/blender-4.5*/blender.
set -u
OUT=$1; WHAT=${2:-both}
WT=$(cd "$(dirname "$0")/.." && pwd)
PY="$P2P/envs/isaacsim/bin/python"
BL=$(ls -d "$P2P"/bin/blender-4.5*/ | head -1)blender
mkdir -p "$OUT" "$P2P/share/isaac-home"
cd "$WT"; echo "commit $(git rev-parse --short HEAD) host $(hostname)" > "$OUT/meta.txt"
runp() { env -u PYTHONPATH PYTHONNOUSERSITE=1 HOME="$P2P/share/isaac-home" PYTHONPATH="$WT" "$@"; }
SETS=("tight_insertion" "beam_assembly_step1 beam_assembly_step2" "screwing" "fork_insertion" "plug_insertion")
if [ "$WHAT" != render ]; then
  for s in "${SETS[@]}"; do
    name=$(echo $s | sed 's/ /+/g'); d="$OUT/$name"
    t0=$(date +%s)
    runp "$PY" -u evaluation/render_assembly_sequence.py --robot kuka_sharpa --problems $s \
      --policies-dir "$P2P/checkpoints/pretrained_assembly" --record-only --out "$d" --python "$PY" > "$OUT/$name.record.log" 2>&1
    echo "{\"set\": \"$name\", \"record_rc\": $?, \"record_s\": $(( $(date +%s)-t0 ))}" | tee -a "$OUT/record.jsonl"
    for f in "$d"/state_*.json; do echo "$name $(basename $f) $(cat $f)"; done | tee -a "$OUT/states.txt"
  done
fi
if [ "$WHAT" != record ]; then
  for s in "${SETS[@]}"; do
    name=$(echo $s | sed 's/ /+/g'); d="$OUT/$name"
    [ -f "$d/plan.json" ] || continue
    t0=$(date +%s)
    HOME="$P2P/share/isaac-home" "$BL" -b -P evaluation/blender_render_rollout.py -- --rollout "$d" --out "$OUT/$name.mp4" > "$OUT/$name.render.log" 2>&1
    echo "{\"set\": \"$name\", \"render_rc\": $?, \"render_s\": $(( $(date +%s)-t0 ))}" | tee -a "$OUT/render.jsonl"
  done
fi
echo VIDEOS_DONE
