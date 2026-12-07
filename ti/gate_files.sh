#!/bin/bash
# Lane TI, decision 18: a long chain's start gate: blocks until every file named exists (this machine's round arms
# ended, $P2P/runs/lane-ti-R/ROUND_DONE, and the overview's settings file, $P2P/runs/lane-ti-L/GO.env).
#   bash ti/gate_files.sh <file> [<file> ...]
set -u
POLL_S=${GATE_POLL_S:-60}
echo "waiting for: $*"
n=0
while :; do
  missing=""; for f in "$@"; do [ -e "$f" ] || missing="$missing $f"; done
  [ -z "$missing" ] && break
  n=$((n + 1)); [ $((n % (21600 / POLL_S))) = 0 ] && echo "still waiting for:$missing"
  sleep "$POLL_S"
done
echo "all there"
echo "GATE_OPEN"
