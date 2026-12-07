#!/bin/bash
# Lane TO, step 4 (TO2): the pilot, one detached chain on hormoz's Isaac container beside lane TD (the overview's
# placement, 12-07). Play from scratch on the block set, variant A's hand (decision 13), the old base (the code's), with
# lane CE's pilot settings so that lane CE's baseline is shared (its sheet, step 6; its ce/pilot_chain.sh on
# p2p/ce-play, read with git show): TO_N envs / 6 SAPG blocks, one minibatch = the whole batch (16 x envs), seed 42 (their
# yaml), a fixed budget of epochs, checkpoints when E/50 is a square, a 12 h cap. One arm at a time; then each arm's
# checkpoints evaluated with to/eval_touch.py (T4's rule + lift, drops, the thumb at its top, the touch checks), and
# lane CE's baseline run's checkpoints too (--touch none), so all arms are scored by one script.
#   bash to/pilot_chain.sh <runs_root> <epochs> <arm>...      arms: effort, contact, both
#   BASELINE_RUN=<lane CE's base run dir>: evaluated as the baseline (not trained here).
# Decision 7 (hormoz): a job starts when, at its peak, >= 8 GiB of the card and >= 12 GiB of RAM stay free with lane TD
# counted (its chain alive: its peak RESERVE_TD_MIB kept), and a training only when no other Isaac training of ours runs
# (one pilot run at a time beside TD, lanes CE and TO alike); guards kill only our job (card free < 6 GiB,
# MemAvailable < 6 GiB). Source $P2P/env.sh first; P2P_CONTAINER=1 on hormoz.
set -u
ROOT=$1; EPOCHS=$2; shift 2; ARMS="$*"
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/ti/_run_py.sh"
N=${TO_N:-3072}; BLOCK=$((N / 6)); SAVE=${TO_SAVE_FREQ:-50}; MB=$((N * 16))
URDF=${TI_ROBOT_URDF:-assets/urdf/franka_leap/franka_leap_trainA.urdf}
BASELINE_RUN=${BASELINE_RUN:-}
PEAK_TRAIN=${TO_PEAK_TRAIN_MIB:-12000}; PEAK_EVAL=${TO_PEAK_EVAL_MIB:-7000}; PEAK_RAM=${TO_PEAK_RAM_MIB:-14000}
ROOM_CARD=8192; ROOM_RAM=12288; GUARD_CARD=${TO_CARD_GUARD_MIB:-6144}; GUARD_RAM=6144
RESERVE_TD_MIB=${RESERVE_TD_MIB:-21800}; TD_CHAIN_PATTERN=${TD_CHAIN_PATTERN:-scripts/p2p/td/chain_td.sh}
MAX_H=${TO_MAX_H:-12}; EVAL_N=${TO_EVAL_N:-640}; NICE=${TO_NICE:-10}
L=$P2P/logs/lane-to_pilot.log
mkdir -p "$ROOT" "$(dirname "$L")"; rm -f "$ROOT/CHAIN_TO_DONE"
say() { echo "[lane-to] $(date '+%F %T') $*" | tee -a "$L"; }
td_reserve() {  # MiB still to keep for lane TD's job beyond what it holds now (lane TI's chain.sh)
  pgrep -f "$TD_CHAIN_PATTERN" > /dev/null || { echo 0; return; }
  local now=0 pid m
  while IFS=', ' read -r pid m; do
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "p2p-leap/envs/p2p-dexsuite" && now=$((now + m))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  echo $(( RESERVE_TD_MIB > now ? RESERVE_TD_MIB - now : 0 ))
}
wait_room() {  # <our card peak MiB> [training]: room, and for a training no other Isaac training of ours
  local need=$(( $1 + ROOM_CARD )) needr=$(( PEAK_RAM + ROOM_RAM )) n=0 free avail busy
  while :; do
    free=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) - $(td_reserve) ))
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    busy=0; [ "${2:-}" = training ] && pgrep -u "$(id -u)" -f "isaacsimenvs/train.py" > /dev/null && busy=1
    [ "$free" -ge "$need" ] && [ "$avail" -ge "$needr" ] && [ "$busy" = 0 ] && return 0
    [ $((n % 15)) = 0 ] && say "waiting for room: card $free MiB free with TD's reserve (need $need), RAM $avail MiB (need $needr), another Isaac training of ours $busy"
    n=$((n + 1)); sleep 60
  done
}
guard() {  # <pattern of our job>: kills only it when the card or the RAM runs short; samples into stdout
  while sleep 5; do
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    cf=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ') $(ps -eo rss=,args= | grep -F "$1" | grep python | grep -v grep | awk '{s+=$1} END {print int(s/1024)}') $av $cf"
    if [ "$av" -lt "$GUARD_RAM" ] || [ "$cf" -lt "$GUARD_CARD" ]; then
      echo "$(date -Is) guard: MemAvailable $av MiB, card free $cf MiB: killing our job only" >&2; pkill -KILL -f "$1"
    fi
  done
}
flags() { case $1 in
  effort) echo "env.touch_obs.effort=True" ;;
  contact) echo "env.touch_obs.contact=True" ;;
  both) echo "env.touch_obs.effort=True env.touch_obs.contact=True" ;;
  *) return 2 ;;
esac; }
train_arm() {  # <arm>
  local arm=$1 out=$ROOT/$1 fx
  fx=$(flags "$arm") || { say "unknown arm $arm"; return 2; }
  mkdir -p "$out"
  if [ -f "$out/TRAIN_DONE" ]; then say "$arm: trained already, skipping"; return 0; fi
  wait_room "$PEAK_TRAIN" training
  cd "$WT"
  echo "commit $(git rev-parse --short HEAD) host $(hostname) container ${P2P_CONTAINER:-0} arm $arm task Isaacsimenvs-PlayFrankaLeap-Direct-v0 num_envs $N block $BLOCK epochs $EPOCHS seed 42(yaml) hand $URDF extra [$fx] start $(date +%s) $(date -Is)" > "$out/meta.txt"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader >> "$out/meta.txt"
  say "$arm: train start ($N envs / $BLOCK, $EPOCHS epochs = $(( EPOCHS * N * 16 )) env-steps, $fx)"
  ( guard "hydra.run.dir=$out/run" > "$out/gpu.txt" 2>> "$out/meta.txt" ) & local mon=$!
  nice -n "$NICE" timeout --signal=INT --kill-after=180 "${MAX_H}h" bash -c "$(declare -f run_py); WT=$WT P2P=$P2P P2P_CONTAINER=${P2P_CONTAINER:-0} run_py -u isaacsimenvs/train.py \
    --task Isaacsimenvs-PlayFrankaLeap-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
    env.scene.num_envs=$N agent.params.config.expl_coef_block_size=$BLOCK agent.params.config.max_epochs=$EPOCHS \
    agent.params.config.save_frequency=$SAVE agent.params.config.minibatch_size=$MB agent.params.config.central_value_config.minibatch_size=$MB env.assets.object_set=blocks env.assets.robot_urdf=$URDF $fx \
    hydra.run.dir=$out/run" > "$out/train.log" 2>&1
  local rc=$?
  kill $mon 2>/dev/null
  echo "rc $rc end $(date +%s) $(date -Is) card_used_peak_MiB $(awk '{split($2,a,","); print a[1]}' "$out/gpu.txt" | sort -n | tail -1) rss_peak_MiB $(awk '{print $3}' "$out/gpu.txt" | sort -n | tail -1) min_memavailable_MiB $(awk '$4!=""{print $4}' "$out/gpu.txt" | sort -n | head -1)" | tee -a "$out/meta.txt"
  local nep; nep=$(grep -c "fps total" "$out/train.log")
  if [ "$rc" = 0 ] || [ "$rc" = 124 ]; then touch "$out/TRAIN_DONE"; say "$arm: train DONE rc $rc ($nep epochs logged)"; else say "$arm: train FAILED rc $rc ($nep epochs logged; tail: $(tail -2 "$out/train.log" | tr '\n' ' ' | cut -c1-300))"; return 1; fi
}
eval_run() {  # <name> <run dir> <touch>: all its checkpoints, to $ROOT/<name>_evals.jsonl
  local name=$1 run=$2 touch=$3
  cd "$WT"
  run_py ti/list_ckpts.py "$run" > "$ROOT/${name}_ckpts.txt" 2>> "$ROOT/${name}_eval.log"
  [ -s "$ROOT/${name}_ckpts.txt" ] || { say "$name: no checkpoints in $run"; return 1; }
  wait_room "$PEAK_EVAL"
  say "$name: eval start ($(grep -vc '^#' "$ROOT/${name}_ckpts.txt") checkpoints, $EVAL_N envs, seed 42, touch $touch)"
  nice -n "$NICE" bash -c "$(declare -f run_py); WT=$WT P2P=$P2P P2P_CONTAINER=${P2P_CONTAINER:-0} run_py -u to/eval_touch.py \
    --ckpts $ROOT/${name}_ckpts.txt --touch $touch --num-envs $EVAL_N --seed 42 \
    --env-override env.assets.robot_urdf=$URDF --out-jsonl $ROOT/${name}_evals.jsonl" >> "$ROOT/${name}_eval.log" 2>&1 < /dev/null
  local rc=$?
  [ "$rc" = 0 ] && say "$name: eval DONE ($(wc -l < "$ROOT/${name}_evals.jsonl") lines)" || say "$name: eval FAILED rc $rc"
}

say "chain start, commit $(cd "$WT" && git rev-parse --short HEAD), host $(hostname), container ${P2P_CONTAINER:-0}, arms [$ARMS], $N envs / $BLOCK, minibatch $MB, $EPOCHS epochs each, hand $URDF, save_frequency $SAVE, baseline [${BASELINE_RUN:-none}], room: card peak $PEAK_TRAIN + $ROOM_CARD MiB, RAM $PEAK_RAM + $ROOM_RAM MiB, TD reserve $RESERVE_TD_MIB MiB, guards card $GUARD_CARD / RAM $GUARD_RAM MiB"
# The shared baseline first (its checkpoints scored by this lane's eval as soon as lane CE's run is done; an eval
# needs only room, so it may run beside lane CE's next training), then each arm trained and scored in turn, so each
# arm's result is in as soon as it can be.
if [ -n "$BASELINE_RUN" ]; then
  n=0; while [ ! -f "$BASELINE_RUN/TRAIN_DONE" ] && [ $n -lt 576 ]; do n=$((n + 1)); sleep 300; done  # at most 48 h
  if [ -f "$BASELINE_RUN/TRAIN_DONE" ]; then eval_run baseline "$BASELINE_RUN" none; else say "baseline: $BASELINE_RUN not done after 48 h"; fi
fi
for arm in $ARMS; do train_arm "$arm" && eval_run "$arm" "$ROOT/$arm" "$arm"; done
say "CHAIN_TO_DONE"
touch "$ROOT/CHAIN_TO_DONE"
