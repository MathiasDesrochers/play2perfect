#!/bin/bash
# Lane CE, step 6 (CE2): the pilot, one detached chain on hormoz's Isaac container beside lane TD (the overview's
# placement, 12-07). Play from scratch on the block set, variant A's hand (decision 13), the old base (the only one in
# the code), CE_N envs / 6 SAPG blocks, their seed (42), a fixed budget of epochs; one arm at a time; then each arm's
# checkpoints evaluated (ce/eval_play_ce.py: T4's rule + lift, falls and contacts per first episode), and the
# training curves per env-step (ce/tb_summary.py).
#   bash ce/pilot_chain.sh <runs_root> <epochs> <arm>...
#   arms: base = plain Play with the contact sensors measuring only (enabled, scale 0): rewards, observations and
#                physics are plain Play's (the CE/TO shared baseline);
#         ce   = the bonus, scale $CE_SCALE (100), gate $CE_GATE (none).
# Checkpoints: save_frequency=$CE_SAVE_FREQ (50): nn/last_*_ep_<E>_*.pth when E/50 is a square (their rl_games).
# Decision 7 (hormoz): a job starts when, at its peak, >= 8 GiB of the card and >= 12 GiB of RAM stay free with
# lane TD counted (its chain alive: its peak RESERVE_TD_MIB kept, as lane TI's chain.sh); guards kill only our job
# (card free < 6 GiB, MemAvailable < 6 GiB). Source $P2P/env.sh first; P2P_CONTAINER=1 on hormoz.
set -u
ROOT=$1; EPOCHS=$2; shift 2; ARMS="$*"
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/ti/_run_py.sh"
N=${CE_N:-3072}; BLOCK=$((N / 6)); SAVE=${CE_SAVE_FREQ:-50}
MB=$((N * 16))  # one minibatch = the whole batch (horizon 16), as lane TI at 6,144 (their yaml: 98,304)
URDF=${TI_ROBOT_URDF:-assets/urdf/franka_leap/franka_leap_trainA.urdf}
CE_SCALE=${CE_SCALE:-100.0}; CE_GATE=${CE_GATE:-none}
PEAK_TRAIN=${CE_PEAK_TRAIN_MIB:-12000}; PEAK_EVAL=${CE_PEAK_EVAL_MIB:-7000}; PEAK_RAM=${CE_PEAK_RAM_MIB:-14000}
ROOM_CARD=8192; ROOM_RAM=12288; GUARD_CARD=${CE_CARD_GUARD_MIB:-6144}; GUARD_RAM=6144
RESERVE_TD_MIB=${RESERVE_TD_MIB:-21800}; TD_CHAIN_PATTERN=${TD_CHAIN_PATTERN:-scripts/p2p/td/chain_td.sh}
MAX_H=${CE_MAX_H:-12}; EVAL_N=${CE_EVAL_N:-640}; NICE=${CE_NICE:-10}
L=$P2P/logs/lane-ce_pilot.log
mkdir -p "$ROOT" "$(dirname "$L")"; rm -f "$ROOT/CHAIN_CE_DONE"
say() { echo "[lane-ce] $(date '+%F %T') $*" | tee -a "$L"; }
td_reserve() {  # MiB still to keep for lane TD's job beyond what it holds now (lane TI's chain.sh)
  pgrep -f "$TD_CHAIN_PATTERN" > /dev/null || { echo 0; return; }
  local now=0 pid m
  while IFS=', ' read -r pid m; do
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "p2p-leap/envs/p2p-dexsuite" && now=$((now + m))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  echo $(( RESERVE_TD_MIB > now ? RESERVE_TD_MIB - now : 0 ))
}
wait_room() {  # <our card peak MiB>
  local need=$(( $1 + ROOM_CARD )) needr=$(( PEAK_RAM + ROOM_RAM )) n=0 free avail
  while :; do
    free=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) - $(td_reserve) ))
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$free" -ge "$need" ] && [ "$avail" -ge "$needr" ] && return 0
    [ $((n % 15)) = 0 ] && say "waiting for room: card $free MiB free with TD's reserve (need $need), RAM $avail MiB (need $needr)"
    n=$((n + 1)); sleep 60
  done
}
wait_turn() {  # one training of ours at a time on this card (the overview: one Isaac pilot run at a time beside TD);
  # another lane's short check or pilot arm goes first (decision 5: short jobs before long ones)
  local n=0
  while pgrep -f "isaacsimenvs/train.py" > /dev/null; do
    [ $((n % 15)) = 0 ] && say "waiting for our other training on the card to end: $(pgrep -af isaacsimenvs/train.py | grep -o "hydra.run.dir=[^ ]*" | paste -sd " ")"
    n=$((n + 1)); sleep 60
  done
}
guard() {  # <pattern of our job>: kills only it when the card or the RAM runs short; samples into $2
  while sleep 5; do
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    cf=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ') $(ps -eo rss=,args= | grep -F "$1" | grep python | grep -v grep | awk '{s+=$1} END {print int(s/1024)}') $av $cf"
    if [ "$av" -lt "$GUARD_RAM" ] || [ "$cf" -lt "$GUARD_CARD" ]; then
      echo "$(date -Is) guard: MemAvailable $av MiB, card free $cf MiB: killing our job only" >&2; pkill -KILL -f "$1"
    fi
  done
}
train_arm() {  # <arm>
  local arm=$1 out=$ROOT/$1 ce
  case $arm in
    base) ce="env.contact_explorer.enabled=true env.contact_explorer.scale=0.0 env.contact_explorer.gate=$CE_GATE" ;;
    ce)   ce="env.contact_explorer.enabled=true env.contact_explorer.scale=$CE_SCALE env.contact_explorer.gate=$CE_GATE" ;;
    *) say "unknown arm $arm"; return 2 ;;
  esac
  mkdir -p "$out"
  if [ -f "$out/TRAIN_DONE" ]; then say "$arm: trained already, skipping"; return 0; fi
  wait_turn; wait_room "$PEAK_TRAIN"; wait_turn
  cd "$WT"
  echo "commit $(git rev-parse --short HEAD) host $(hostname) container ${P2P_CONTAINER:-0} arm $arm task Isaacsimenvs-PlayFrankaLeap-Direct-v0 num_envs $N block $BLOCK epochs $EPOCHS seed 42(yaml) hand $URDF extra [$ce] start $(date +%s) $(date -Is)" > "$out/meta.txt"
  nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader >> "$out/meta.txt"
  say "$arm: train start ($N envs / $BLOCK, $EPOCHS epochs = $(( EPOCHS * N * 16 )) env-steps, $ce)"
  ( guard "hydra.run.dir=$out/run" > "$out/gpu.txt" 2>> "$out/meta.txt" ) & local mon=$!
  nice -n "$NICE" timeout --signal=INT --kill-after=180 "${MAX_H}h" bash -c "$(declare -f run_py); WT=$WT P2P=$P2P P2P_CONTAINER=${P2P_CONTAINER:-0} run_py -u isaacsimenvs/train.py \
    --task Isaacsimenvs-PlayFrankaLeap-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
    env.scene.num_envs=$N agent.params.config.expl_coef_block_size=$BLOCK agent.params.config.max_epochs=$EPOCHS \
    agent.params.config.save_frequency=$SAVE agent.params.config.minibatch_size=$MB agent.params.config.central_value_config.minibatch_size=$MB env.assets.object_set=blocks env.assets.robot_urdf=$URDF $ce \
    hydra.run.dir=$out/run" > "$out/train.log" 2>&1
  local rc=$?
  kill $mon 2>/dev/null
  echo "rc $rc end $(date +%s) $(date -Is) card_used_peak_MiB $(awk '{split($2,a,","); print a[1]}' "$out/gpu.txt" | sort -n | tail -1) rss_peak_MiB $(awk '{print $3}' "$out/gpu.txt" | sort -n | tail -1) min_memavailable_MiB $(awk '$4!=""{print $4}' "$out/gpu.txt" | sort -n | head -1)" | tee -a "$out/meta.txt"
  local nep; nep=$(grep -c "fps total" "$out/train.log")
  if [ "$rc" = 0 ] || [ "$rc" = 124 ]; then touch "$out/TRAIN_DONE"; say "$arm: train DONE rc $rc ($nep epochs logged)"; else say "$arm: train FAILED rc $rc ($nep epochs logged; tail: $(tail -2 "$out/train.log" | tr '\n' ' ' | cut -c1-300))"; return 1; fi
}
eval_arm() {  # <arm>
  local arm=$1 out=$ROOT/$1
  [ -f "$out/TRAIN_DONE" ] || return 1
  cd "$WT"
  run_py ti/list_ckpts.py "$out" > "$out/ckpts.txt" 2>> "$out/eval.log"
  wait_room "$PEAK_EVAL"
  say "$arm: eval start ($(grep -vc '^#' "$out/ckpts.txt") checkpoints, $EVAL_N envs, seed 42)"
  nice -n "$NICE" bash -c "$(declare -f run_py); WT=$WT P2P=$P2P P2P_CONTAINER=${P2P_CONTAINER:-0} run_py -u ce/eval_play_ce.py \
    --ckpts $out/ckpts.txt --num-envs $EVAL_N --seed 42 --out-jsonl $out/ckpt_evals_ce_seed42.jsonl" >> "$out/eval.log" 2>&1 < /dev/null
  local rc=$?
  [ "$rc" = 0 ] && say "$arm: eval DONE ($(wc -l < "$out/ckpt_evals_ce_seed42.jsonl") lines)" || say "$arm: eval FAILED rc $rc"
}
summary_arm() {  # <arm>
  local out=$ROOT/$1 s
  s=$(ls -d "$out"/run/*/summaries 2>/dev/null | head -1); [ -n "$s" ] || return 1
  run_py ce/tb_summary.py "$s" --json "$out/curves.json" --marks 0.05,0.1,0.2,0.3,0.4,0.5,0.6 \
    --tags episode_cumulative/lift_bonus_rew,episode_cumulative/keypoint_rew,episode_cumulative/bonus_rew,episode_cumulative/fingertip_delta_rew,episode_cumulative/ce_bonus_rew,episode_cumulative/ce_body_contacts,episode_cumulative/ce_body_contacts_lifted,episode_final/ce_distinct_all,episode_final/ce_distinct_lifted,episode_final/ce_lifted,episode_final/ce_cells_visited,episode_final/ce_point_fallback_frac,episode_final/successes,episode_final/done_fall \
    > "$out/curves.txt" 2>> "$out/eval.log"
}

say "chain start, commit $(cd "$WT" && git rev-parse --short HEAD), host $(hostname), container ${P2P_CONTAINER:-0}, arms [$ARMS], $N envs / $BLOCK, minibatch $MB, $EPOCHS epochs each, hand $URDF, scale $CE_SCALE, gate $CE_GATE, save_frequency $SAVE, room: card peak $PEAK_TRAIN + $ROOM_CARD MiB, RAM $PEAK_RAM + $ROOM_RAM MiB, TD reserve $RESERVE_TD_MIB MiB, guards card $GUARD_CARD / RAM $GUARD_RAM MiB"
for arm in $ARMS; do train_arm "$arm"; done
for arm in $ARMS; do eval_arm "$arm"; summary_arm "$arm"; done
say "CHAIN_CE_DONE"
touch "$ROOT/CHAIN_CE_DONE"
