#!/bin/bash
# Lane TI's chain on hawaii (the sheet's steps 3-6): every Franka + LEAP training with its fixed wall-clock budget,
# then its checkpoint evals, its final evals and a recorded rollout (pose log) for the clip. One log, a DONE or
# FAILED line per stage, CHAIN_TI_DONE at the end (file $R/CHAIN_TI_DONE and the log's last line).
# Built like lane R's chain_h5.sh and lane T's lane_t_t5_chain.sh.
#   setsid nohup bash ti/chain.sh > /dev/null 2>&1 &       (from the hawaii worktree; settings below, env overrides)
# Stages, in the sheet's order:
#   scratch10  task 1 at 10 mm from scratch (PreciseAssembly, H_SCRATCH h)             -> TI2
#   play       Play on the block set (H_PLAY h), T4's eval on its checkpoints           -> TI3
#   ft10       Play's last checkpoint fine-tuned on bigpeg.tol10mm (H_FT h)             -> TI4
#   ft4        ft10's last checkpoint fine-tuned on bigpeg.tol4mm                       -> TI4
#   ft2        ft4's last checkpoint fine-tuned on bigpeg.tol2mm                        -> TI4
#   flip       Play's last checkpoint fine-tuned on flipblock.tol4mm                    -> TI5
# A stage whose start checkpoint is missing says FAILED and the chain goes on. Others' jobs on the card: wait, never kill.
# Decision 13 (12-06): TI_ROBOT_URDF names the hand's training ranges (required: franka_leap_trainA.urdf on hawaii,
# franka_leap_trainB.urdf on hormoz); every training and eval of the chain uses it. On hormoz: P2P_CONTAINER=1 (lane R's
# Isaac container), TI_NICE=10, and NEED_* / NEED_RAM set so decision 7's room (8 GB of card, 12 GB of RAM) stays free
# at our peak with lane TD's job counted.
set -u
WT=$(cd "$(dirname "$0")/.." && pwd)
. "$(cd "$WT/../../.." && pwd)/env.sh"   # the machine's p2p-leap/env.sh (hawaii data2, hormoz data)
cd "$WT"; . ti/_run_py.sh
: "${TI_ROBOT_URDF:?set TI_ROBOT_URDF to the URDF of the hand, decision 13}"
export TI_ROBOT_URDF P2P_CONTAINER=${P2P_CONTAINER:-0} TI_NICE=${TI_NICE:-0} TI_CARD_GUARD_MIB=${TI_CARD_GUARD_MIB:-0}
VARIANT=${VARIANT:-$(basename "$TI_ROBOT_URDF" .urdf | sed 's/franka_leap_train//')}
R=${R:-$P2P/runs/lane-ti}; L=${L:-$P2P/logs/lane-ti_chain.log}
NEED_RAM=${NEED_RAM:-0}                         # MiB of host MemAvailable needed to start a job
# hormoz (decision 7, TD counted at its peak): while lane TD's chain runs, keep RESERVE_TD_MIB of the card for its job
# (its peak), whether or not its GPU job is up at that moment, so variant B never takes room TD will need.
RESERVE_TD_MIB=${RESERVE_TD_MIB:-0}; TD_CHAIN_PATTERN=${TD_CHAIN_PATTERN:-scripts/p2p/td/chain_td.sh}
td_reserve() {  # MiB still to keep for lane TD's job beyond what it holds now
  [ "$RESERVE_TD_MIB" -gt 0 ] && pgrep -f "$TD_CHAIN_PATTERN" > /dev/null || { echo 0; return; }
  local now=0 pid m
  while IFS=', ' read -r pid m; do
    tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null | grep -q "p2p-leap/envs/p2p-dexsuite" && now=$((now + m))
  done < <(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits)
  echo $(( RESERVE_TD_MIB > now ? RESERVE_TD_MIB - now : 0 ))
}
PA_N=${PA_N:-6144}; PA_B=${PA_B:-1024}          # every PreciseAssembly run (decision 3; TI1)
PLAY_N=${PLAY_N:-6144}; PLAY_B=${PLAY_B:-1024}  # Play: decision 3's step down (TI1: 12,288 left 1.8 GB of the card)
H_SCRATCH=${H_SCRATCH:-4}; H_PLAY=${H_PLAY:-24}; H_FT=${H_FT:-3}
NEED_PA=${NEED_PA:-17500}; NEED_PLAY=${NEED_PLAY:-22000}; NEED_EVAL=${NEED_EVAL:-8000}  # MiB free on the card to start (TI1 peaks + ~2 GB)
PLAY_EVAL_GAP_H=${PLAY_EVAL_GAP_H:-0.5}         # T4's eval on Play checkpoints at least this far apart (+ the last)
EVAL_N=${EVAL_N:-640}                          # eval envs (decision 8: 640 for >= 500 valid)
STAGES=${STAGES:-"scratch10 play ft10 ft4 ft2 flip"}
TRAIN_EXTRA=${TRAIN_EXTRA:-}                     # extra hydra overrides for every training (smoke tests only)
mkdir -p "$R" "$(dirname "$L")"
rm -f "$R/CHAIN_TI_DONE"
say() { echo "[lane-ti $VARIANT] $(date '+%F %T') $*" | tee -a "$L"; }
wait_card() {  # <MiB free needed on the card>; also NEED_RAM MiB of host MemAvailable
  local need=$1 n=0 free avail
  while :; do
    free=$(( $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) - $(td_reserve) ))
    avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    [ "$free" -ge "$need" ] && [ "$avail" -ge "$NEED_RAM" ] && return 0
    [ $((n % 15)) = 0 ] && say "waiting for room: card $free MiB free (lane TD's reserve counted; need $need), RAM $avail MiB available (need $NEED_RAM) ($(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' '))"
    n=$((n+1)); sleep 60
  done
}
final_ckpt() { run_py ti/list_ckpts.py "$1" 2>/dev/null | tail -1 | cut -d' ' -f1; }
train() {  # <need MiB> <out> <kind> <n> <block> <hours> <from> [overrides]: trains; one retry if no checkpoint came out
  local need=$1 out=$2; shift 2
  bash ti/train.sh "$out" "$@" > "$out.train.out" 2>&1
  if [ -z "$(final_ckpt "$out")" ]; then
    say "$(basename "$out") no checkpoint after the first try ($(grep '^rc ' "$out/meta.txt" | tail -1)); retrying once, the first try kept in $out.try1"
    rm -rf "$out.try1"; mv "$out" "$out.try1"; mv "$out.train.out" "$out.try1.train.out"
    wait_card "$need"
    bash ti/train.sh "$out" "$@" > "$out.train.out" 2>&1
  fi
}
pa_final_evals() {  # <name> <problem> <ckpt>
  local name=$1 prob=$2 ck=$3 out=$R/$1
  run_py -u ti/eval_task_fl.py --problem "$prob" --checkpoint "$ck" --num-envs $EVAL_N --seed 0 \
    --out "$out/final" --poselog "$out/final/poselog" --tag "${name}_seed0" > "$out/final_eval_seed0.log" 2>&1 < /dev/null
  say "$name final eval (lane T's eval_task, seed 0, pose log): rc $? $(grep '^RESULT_JSON' "$out/final_eval_seed0.log" | tail -1 | cut -c1-300)"
  case $name in scratch10|ft10)
    run_py -u ti/eval_task_fl.py --problem "$prob" --checkpoint "$ck" --num-envs $EVAL_N --seed 42 \
      --out "$out/final" --tag "${name}_seed42" > "$out/final_eval_seed42.log" 2>&1 < /dev/null
    say "$name final eval seed 42 (T5's seed): rc $?" ;;
  esac
}
pa_stage() {  # <name> <problem> <hours> <start checkpoint|none>
  local name=$1 prob=$2 hrs=$3 from=$4 out=$R/$1 ck
  if [ "$from" != none ] && [ ! -s "$from" ]; then say "$name FAILED: no start checkpoint ('$from')"; return 1; fi
  wait_card "$NEED_PA"
  say "$name start: $prob, $PA_N envs / SAPG block $PA_B, $hrs h, from $from"
  train "$NEED_PA" "$out" assembly $PA_N $PA_B "$hrs" "$from" env.precise_assembly.problem="$prob" $TRAIN_EXTRA
  ck=$(final_ckpt "$out")
  say "$name trained: $(grep '^rc ' "$out/meta.txt" | tail -1); $(grep -c 'fps total' "$out/train.log") epochs logged; final checkpoint ${ck:-none}"
  [ -z "$ck" ] && { say "$name FAILED: no checkpoint"; return 1; }
  echo "$ck" > "$out/FINAL_CKPT.txt"
  wait_card "$NEED_EVAL"
  run_py ti/list_ckpts.py "$out" > "$out/ckpts.txt"
  bash ti/eval_ckpts.sh "$out" "$prob" $EVAL_N 0 "$out/ckpts.txt" > "$out/eval_ckpts.out" 2>&1
  say "$name checkpoint evals (their offline eval, $EVAL_N envs, seed 0): $(wc -l < "$out/ckpt_evals_seed0.jsonl") of $(wc -l < "$out/ckpts.txt") checkpoints"
  pa_final_evals "$name" "$prob" "$ck"
  say "$name DONE"
}
play_stage() {
  local out=$R/play ck
  wait_card "$NEED_PLAY"
  say "play start: block set, $PLAY_N envs / SAPG block $PLAY_B, $H_PLAY h, from scratch"
  train "$NEED_PLAY" "$out" play $PLAY_N $PLAY_B "$H_PLAY" none $TRAIN_EXTRA
  ck=$(final_ckpt "$out")
  say "play trained: $(grep '^rc ' "$out/meta.txt" | tail -1); $(grep -c 'fps total' "$out/train.log") epochs logged; final checkpoint ${ck:-none}"
  [ -z "$ck" ] && { say "play FAILED: no checkpoint"; return 1; }
  echo "$ck" > "$out/FINAL_CKPT.txt"
  wait_card "$NEED_EVAL"
  run_py ti/list_ckpts.py "$out" > "$out/ckpts.txt"
  run_py ti/list_ckpts.py "$out" --min-gap-h "$PLAY_EVAL_GAP_H" > "$out/ckpts_eval.txt"
  for try in 1 2; do  # resumable: a second pass picks up where a crash left it
    run_py -u ti/eval_play_multi.py --ckpts "$out/ckpts_eval.txt" --set blocks --num-envs $EVAL_N --seed 42 \
      --out-jsonl "$out/play_ckpt_evals_seed42.jsonl" >> "$out/eval_play_multi.log" 2>&1 < /dev/null
    [ "$(wc -l < "$out/play_ckpt_evals_seed42.jsonl" 2>/dev/null || echo 0)" -ge "$(wc -l < "$out/ckpts_eval.txt")" ] && break
  done
  say "play checkpoint evals (T4's eval, $EVAL_N envs, seed 42): $(wc -l < "$out/play_ckpt_evals_seed42.jsonl" 2>/dev/null || echo 0) of $(wc -l < "$out/ckpts_eval.txt") checkpoints ($(wc -l < "$out/ckpts.txt") saved)"
  run_py -u ti/eval_play_fl.py --set blocks --checkpoint "$ck" --num-envs $EVAL_N --seed 42 \
    --out "$out/final" --poselog "$out/final/poselog" > "$out/final_eval.log" 2>&1 < /dev/null
  say "play final eval (lane T's eval_play as T4, seed 42, pose log): rc $? $(grep '^RESULT_JSON' "$out/final_eval.log" | tail -1 | cut -c1-300)"
  say "play DONE"
}
start_of() { cat "$R/$1/FINAL_CKPT.txt" 2>/dev/null; }
say "chain start, commit $(git rev-parse --short HEAD), host $(hostname), hand $TI_ROBOT_URDF, container $P2P_CONTAINER, nice $TI_NICE, stages [$STAGES], PA $PA_N/$PA_B, Play $PLAY_N/$PLAY_B, budgets ${H_SCRATCH}/${H_PLAY}/${H_FT} h, room card $NEED_PLAY/$NEED_PA MiB, RAM $NEED_RAM MiB, TD reserve $RESERVE_TD_MIB MiB, card guard $TI_CARD_GUARD_MIB MiB"
for st in $STAGES; do
  case $st in
    scratch10) pa_stage scratch10 bigpeg.tol10mm "$H_SCRATCH" none ;;
    play)      play_stage ;;
    ft10)      pa_stage ft10 bigpeg.tol10mm "$H_FT" "$(start_of play)" ;;
    ft4)       pa_stage ft4 bigpeg.tol4mm "$H_FT" "$(start_of ft10)" ;;
    ft2)       pa_stage ft2 bigpeg.tol2mm "$H_FT" "$(start_of ft4)" ;;
    flip)      pa_stage flip flipblock.tol4mm "$H_FT" "$(start_of play)" ;;
    *)         say "unknown stage $st" ;;
  esac
done
touch "$R/CHAIN_TI_DONE"
say "CHAIN_TI_DONE"
