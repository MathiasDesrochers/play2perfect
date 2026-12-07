#!/bin/bash
# Lane TO, TO1 on one machine, detached: the four smokes (none, effort, contact, both; SMOKE_N envs, SMOKE_EP epochs)
# back to back, then the probe: to/eval_touch.py --touch both --policy-obs plain on PROBE_CKPTS (a Play checkpoint
# trained without touch drives the hand while the sensors are read). Before each job: no other Isaac process of ours
# on the machine (one at a time), the card keeps NEED_MIB free and the host NEED_RAM_MIB available. Each smoke's own
# card guard (TO_CARD_FLOOR_MIB) and RAM guard (6 GB) kill only it.
set -u
WT=$(cd "$(dirname "$0")/.." && pwd)
. "$(cd "$WT/../../.." && pwd)/env.sh"
cd "$WT"; . ti/_run_py.sh
export P2P_CONTAINER=${P2P_CONTAINER:-0} TO_CARD_FLOOR_MIB=${TO_CARD_FLOOR_MIB:-3072}
NICE=${NICE:-10}; SMOKE_N=${SMOKE_N:-1024}; SMOKE_EP=${SMOKE_EP:-20}; TOUCHES=${TOUCHES:-"none effort contact both"}
NEED_MIB=${NEED_MIB:-14000}; NEED_RAM_MIB=${NEED_RAM_MIB:-18000}; PROBE_CKPTS=${PROBE_CKPTS:-}
ONE_AT_A_TIME=${ONE_AT_A_TIME:-1}  # 0: room only (decision 7), beside another Isaac job of ours
PROBE_FLOOR_MIB=${PROBE_FLOOR_MIB:-8192}  # the probe (only it) is killed when the card's free memory drops under this
R=${R:-$P2P/runs/lane-to/to1}; L=${L:-$P2P/logs/lane-to_to1.log}
mkdir -p "$R"
say() { echo "[lane-to TO1] $(date '+%F %T') $*" | tee -a "$L"; }
wait_turn() {
  local n=0 free avail busy
  while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    busy=$(pgrep -u "$(id -u)" -f "p2p-leap/envs/isaacsim/bin/python" | wc -l); [ "$ONE_AT_A_TIME" = 0 ] && busy=0
    [ "$busy" = 0 ] && [ "$free" -ge "$NEED_MIB" ] && [ "$avail" -ge "$NEED_RAM_MIB" ] && return 0
    [ $((n % 20)) = 0 ] && say "waiting: Isaac processes of ours $busy, card $free MiB free (need $NEED_MIB), RAM $avail MiB (need $NEED_RAM_MIB)"
    n=$((n+1)); sleep 30
  done
}
say "start, commit $(git rev-parse --short HEAD), host $(hostname), container $P2P_CONTAINER, smokes [$TOUCHES] at $SMOKE_N envs x $SMOKE_EP epochs, card floor $TO_CARD_FLOOR_MIB MiB, probe [${PROBE_CKPTS:-none}]"
for t in $TOUCHES; do
  wait_turn
  nice -n "$NICE" bash to/smoke.sh "$R/smoke_$t" "$t" "$SMOKE_N" "$SMOKE_EP" > "$R/smoke_$t.out" 2>&1
  say "smoke $t: $(tail -1 "$R/smoke_$t/result.json" 2>/dev/null)"
done
if [ -n "$PROBE_CKPTS" ]; then
  wait_turn
  ( while sleep 5; do cf=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1); echo "$(date +%s) $cf"
      if [ "$cf" -lt "$PROBE_FLOOR_MIB" ]; then echo "$(date -Is) card free $cf MiB < $PROBE_FLOOR_MIB: killed the probe" >> "$R/probe.log"; pkill -KILL -f "out-jsonl $R/probe.jsonl"; fi
    done > "$R/probe_card.txt" ) & mon=$!
  nice -n "$NICE" bash -c "$(declare -f run_py); WT=$WT P2P=$P2P P2P_CONTAINER=$P2P_CONTAINER run_py -u to/eval_touch.py \
    --ckpts $PROBE_CKPTS --touch both --policy-obs plain --num-envs 640 --seed 42 --max-steps 3000 \
    --out-jsonl $R/probe.jsonl" > "$R/probe.log" 2>&1 < /dev/null
  rc=$?; kill $mon 2>/dev/null
  say "probe: rc $rc, card min free $(awk '{print $2}' "$R/probe_card.txt" | sort -n | head -1) MiB; $(tail -1 "$R/probe.jsonl" 2>/dev/null | cut -c1-2500)"
fi
say "TO1_DONE"
