#!/bin/bash
# Lane TO, step 4 (TO2): the pilot, one detached chain. Play from scratch on Franka + LEAP, lane TI's variant A (its
# hand, seed, SAPG config and settings), one arm after another: baseline (plain Play, unless BASELINE_RUN names the run
# shared with lane CE), +effort, +contact, +both. Each arm: ti/train.sh for H_ARM hours (wall clock, no early stop,
# checkpoints every 5 k^2 epochs, all kept), then to/eval_touch.py (lane T's T4 rule + lift, drops, the thumb at its
# top, the touch checks) on its checkpoints at least EVAL_GAP_H apart + the last, 640 envs, seed 42.
#   (setsid nohup) bash to/pilot_chain.sh   with the settings below as environment variables.
# On hormoz (decision 7): P2P_CONTAINER=1 (lane R's Isaac container), TI_NICE=10, and before each job the card keeps
# NEED_* MiB free (our peak + decision 7's 8 GB, lane TD's reserve counted while its chain runs) and the host
# NEED_RAM MiB available; no other Isaac training of ours on the card (one pilot run at a time beside TD, lanes CE and
# TO alike); ti/train.sh's RAM guard (6 GB) and card guard (TI_CARD_GUARD_MIB) kill only our training.
set -u
WT=$(cd "$(dirname "$0")/.." && pwd)
. "$(cd "$WT/../../.." && pwd)/env.sh"   # the machine's p2p-leap/env.sh
cd "$WT"; . ti/_run_py.sh
export TI_ROBOT_URDF=${TI_ROBOT_URDF:-assets/urdf/franka_leap/franka_leap_trainA.urdf}
export P2P_CONTAINER=${P2P_CONTAINER:-0} TI_NICE=${TI_NICE:-0} TI_CARD_GUARD_MIB=${TI_CARD_GUARD_MIB:-0}
R=${R:-$P2P/runs/lane-to/pilot}; L=${L:-$P2P/logs/lane-to_pilot.log}
N=${N:-3072}; B=${B:-512}; H_ARM=${H_ARM:-3}
ARMS=${ARMS:-"baseline effort contact both"}
BASELINE_RUN=${BASELINE_RUN:-}                   # a finished baseline run (lane CE's or ours): not trained again
BASELINE_EXTRA=${BASELINE_EXTRA:-}               # extra overrides for the baseline only (e.g. lane CE's measure-only)
NEED_PLAY=${NEED_PLAY:-22000}; NEED_EVAL=${NEED_EVAL:-14000}; NEED_RAM=${NEED_RAM:-24000}
RESERVE_TD_MIB=${RESERVE_TD_MIB:-0}; TD_CHAIN_PATTERN=${TD_CHAIN_PATTERN:-scripts/p2p/td/chain_td.sh}
EVAL_GAP_H=${EVAL_GAP_H:-0.5}; EVAL_N=${EVAL_N:-640}
mkdir -p "$R" "$(dirname "$L")"
rm -f "$R/CHAIN_TO_DONE"
say() { echo "[lane-to pilot] $(date '+%F %T') $*" | tee -a "$L"; }
td_reserve() {  # lane TI's: MiB still to keep for lane TD's job beyond what it holds now
  [ "$RESERVE_TD_MIB" -gt 0 ] && pgrep -f "$TD_CHAIN_PATTERN" > /dev/null || { echo 0; return; }
  local now=0 pid m
  while IFS=', ' read -r pid m; do
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "p2p-leap/envs/p2p-dexsuite" && now=$((now + m))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  echo $(( RESERVE_TD_MIB > now ? RESERVE_TD_MIB - now : 0 ))
}
other_isaac_training() { pgrep -u "$(id -u)" -f "isaacsimenvs/train.py" > /dev/null; }
wait_room() {  # <MiB free needed on the card>: also NEED_RAM of host RAM, and no other Isaac training of ours
  local need=$1 n=0 free avail busy
  while :; do
    free=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) - $(td_reserve) ))
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    busy=0; other_isaac_training && busy=1
    [ "$free" -ge "$need" ] && [ "$avail" -ge "$NEED_RAM" ] && [ "$busy" = 0 ] && return 0
    [ $((n % 15)) = 0 ] && say "waiting for room: card $free MiB free (TD's reserve counted; need $need), RAM $avail MiB (need $NEED_RAM), another Isaac training of ours: $busy ($(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' '))"
    n=$((n+1)); sleep 60
  done
}
flags() { case $1 in
  baseline) echo "$BASELINE_EXTRA" ;;
  effort) echo "env.touch_obs.effort=True" ;;
  contact) echo "env.touch_obs.contact=True" ;;
  both) echo "env.touch_obs.effort=True env.touch_obs.contact=True" ;;
esac; }
touch_of() { case $1 in baseline) echo none ;; *) echo "$1" ;; esac; }

say "chain start, commit $(git rev-parse --short HEAD), host $(hostname), hand $TI_ROBOT_URDF, container $P2P_CONTAINER, nice $TI_NICE, arms [$ARMS], Play $N/$B, ${H_ARM} h each, baseline run [${BASELINE_RUN:-ours}], room card $NEED_PLAY/$NEED_EVAL MiB, RAM $NEED_RAM MiB, TD reserve $RESERVE_TD_MIB MiB, card guard $TI_CARD_GUARD_MIB MiB"
for arm in $ARMS; do
  out=$R/$arm
  if [ "$arm" = baseline ] && [ -n "$BASELINE_RUN" ]; then
    out=$BASELINE_RUN; say "baseline: the shared run $out (not trained again)"
  elif [ -n "$(run_py ti/list_ckpts.py "$out" 2>/dev/null | tail -1)" ] && grep -q '^rc ' "$out/meta.txt" 2>/dev/null; then
    say "$arm: already trained ($out), evals only"
  else
    wait_room "$NEED_PLAY"
    say "$arm: training starts ($(flags $arm))"
    bash ti/train.sh "$out" play $N $B "$H_ARM" none $(flags $arm) > "$out.train.out" 2>&1
    last=$(run_py ti/list_ckpts.py "$out" 2>/dev/null | tail -1)
    if [ -z "$last" ]; then say "$arm FAILED: no checkpoint ($(grep '^rc ' "$out/meta.txt" | tail -1))"; continue; fi
    say "$arm DONE training: $(grep '^rc ' "$out/meta.txt" | tail -1); last checkpoint $last"
  fi
  run_py ti/list_ckpts.py "$out" --min-gap-h "$EVAL_GAP_H" > "$R/${arm}_ckpts.txt" 2>/dev/null
  wait_room "$NEED_EVAL"
  run_py -u to/eval_touch.py --ckpts "$R/${arm}_ckpts.txt" --touch "$(touch_of $arm)" --num-envs $EVAL_N --seed 42 \
    --env-override "env.assets.robot_urdf=$TI_ROBOT_URDF" --out-jsonl "$R/${arm}_evals.jsonl" > "$R/${arm}_evals.log" 2>&1 < /dev/null
  say "$arm evals: rc $? ($(wc -l < "$R/${arm}_evals.jsonl" 2>/dev/null || echo 0) checkpoints in ${arm}_evals.jsonl)"
done
say "CHAIN_TO_DONE"
touch "$R/CHAIN_TO_DONE"
