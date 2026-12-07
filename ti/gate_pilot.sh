#!/bin/bash
# Lane TI, decision 17: a long chain's start gate. Blocks until a pilot chain has logged its go line; with stop=1 it
# then stops that pilot chain, so the pilot's next stage never runs.
#   bash ti/gate_pilot.sh <pilot_log> <pilot_tag> <go_regex> <pilot_worktree> <stop 0|1> [<pilot_runs_dir>]
# pilot_tag: the pilot's log prefix inside [...], e.g. "lane-ti A"; go_regex: an extended regex matched after it,
# e.g. " flip (DONE|FAILED)" (hawaii: A's pilot after its flip fine-tune and its evals) or " CHAIN_TI_DONE" (hermes:
# B's pilot at its end). The pilot chain is the `bash ti/chain.sh` process whose cwd is <pilot_worktree>.
# The gate opens when the go line is in the log, or when the pilot chain has been gone for 3 checks in a row (it
# crashed or was stopped by hand). stop=1: it then stops the pilot chain's session (only ours: launched with setsid,
# so its session id is its pid, and never the session this gate runs in), writes one line saying so in the pilot's
# log, and moves aside any stage folder the pilot began after its go line (<runs>/<stage>_DROPPED_dec17).
# Every line it prints goes into the long chain's log (chain.sh prefixes it).
set -u
PLOG=$1; PTAG=$2; GO=$3; PWT=$(readlink -f "$4"); STOP=$5; PRUNS=${6:-}
POLL_S=${GATE_POLL_S:-20}
pilot_pid() {
  local p
  for p in $(pgrep -f "^bash ti/chain.sh"); do
    [ "$(readlink -f /proc/$p/cwd 2>/dev/null)" = "$PWT" ] && { echo "$p"; return; }
  done
}
tagged() { grep -F "[$PTAG] " "$PLOG" 2>/dev/null; }
go_line() { tagged | grep -E "($GO)" | tail -1; }
pid=$(pilot_pid)
echo "pilot chain ${pid:-not running} (cwd $PWT); waiting for its line '[$PTAG] ...$GO' in $PLOG; stop it then: $STOP"
gone=0; n=0
while :; do
  l=$(go_line)
  if [ -n "$l" ]; then echo "go line: $(echo "$l" | cut -c1-250)"; break; fi
  if [ -z "$(pilot_pid)" ]; then
    gone=$((gone + 1))
    [ $gone -ge 3 ] && { echo "the pilot chain is gone and never logged its go line: opening"; break; }
  else gone=0; fi
  n=$((n + 1))
  [ $((n % (7200 / POLL_S))) = 0 ] && echo "still waiting; the pilot's last line: $(tagged | tail -1 | cut -c1-200)"
  sleep "$POLL_S"
done
if [ "$STOP" = 1 ]; then
  pid=$(pilot_pid)
  if [ -n "$pid" ]; then
    sid=$(ps -o sid= -p "$pid" | tr -d ' '); mine=$(ps -o sid= -p $$ | tr -d ' ')
    if [ "$sid" = "$pid" ] && [ "$sid" != "$mine" ]; then
      echo "stopping the pilot chain's session $sid: $(ps -o pid=,args= -s "$sid" | cut -c1-100 | tr '\n' ';')"
      pkill -TERM -s "$sid"; sleep 20; pkill -KILL -s "$sid"
    else
      echo "the pilot chain $pid isn't its own session's leader (session $sid): stopping that process only"
      kill -TERM "$pid"
    fi
    sleep 2
    echo "[$PTAG] $(date '+%F %T') stopped by the long chain's gate (decision 17): its next stage dropped" >> "$PLOG"
  else
    echo "the pilot chain had already ended: nothing to stop"
  fi
  if [ -n "$PRUNS" ]; then
    # stages the pilot began after its go line ("<stage> start:" lines)
    for st in $(tagged | awk -v go="$GO" 'f; $0 ~ go {f=1}' | grep -oE ' [a-z0-9]+ start:' | awk '{print $1}' | sort -u); do
      if [ -e "$PRUNS/$st" ]; then
        mv "$PRUNS/$st" "$PRUNS/${st}_DROPPED_dec17"; [ -e "$PRUNS/$st.train.out" ] && mv "$PRUNS/$st.train.out" "$PRUNS/${st}_DROPPED_dec17.train.out"
        echo "the pilot's $st had begun: moved to $PRUNS/${st}_DROPPED_dec17"
      fi
    done
  fi
fi
echo "GATE_OPEN"
