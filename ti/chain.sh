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
# Decision 17 (the long runs, ti/chain_long.sh sets these): TI_ROBOT_BASE (the Panda's base, every training and eval),
# RUN_NAME / END_MARKER / TAG (runs, log, end marker, log prefix), GATE (a command run before the first stage that
# blocks until the machine is ours: ti/gate_pilot.sh), PLAY_EXTRA (hydra overrides for the Play training only),
# PLAY_RESUMES (a Play ended early by a crash resumes from its last checkpoint for the rest of its budget, up to
# that many times, into play.part1, ...; their checkpoints join Play's evals).
# Decision 19: COUNT_BENCH=1 runs 10 epochs of Play at 24,576 / 4,096 after the gate; if they leave >= 3 GB of the
# card and >= 12 GB of RAM free, Play runs at 24,576 / 4,096 and the rest at 12,288 / 2,048, else 12,288 / 2,048 and
# 6,144 / 1,024 (SAPG keeps 6 blocks, so the fine-tunes load Play's checkpoint).
set -u
WT=$(cd "$(dirname "$0")/.." && pwd)
P2P_ROOT=$WT; while [ "$P2P_ROOT" != / ] && ! { [ -f "$P2P_ROOT/env.sh" ] && [ -d "$P2P_ROOT/envs" ]; }; do P2P_ROOT=$(dirname "$P2P_ROOT"); done
. "$P2P_ROOT/env.sh"   # the machine's p2p-leap/env.sh (the first folder up with env.sh and envs/: wt/p2p/<b> or wt/lane-ti-L)
cd "$WT"; . ti/_run_py.sh
: "${TI_ROBOT_URDF:?set TI_ROBOT_URDF to the URDF of the hand, decision 13}"
export TI_ROBOT_URDF P2P_CONTAINER=${P2P_CONTAINER:-0} TI_NICE=${TI_NICE:-0} TI_CARD_GUARD_MIB=${TI_CARD_GUARD_MIB:-0}
export TI_ROBOT_BASE=${TI_ROBOT_BASE:-} TI_HAND_CAP=${TI_HAND_CAP:-}
VARIANT=${VARIANT:-$(basename "$TI_ROBOT_URDF" .urdf | sed 's/franka_leap_train//')}
RUN_NAME=${RUN_NAME:-lane-ti}
R=${R:-$P2P/runs/$RUN_NAME}; L=${L:-$P2P/logs/${RUN_NAME}_chain.log}
END_MARKER=${END_MARKER:-CHAIN_TI_DONE}; TAG=${TAG:-lane-ti}; GATE=${GATE:-}
PLAY_EXTRA=${PLAY_EXTRA:-}; PLAY_RESUMES=${PLAY_RESUMES:-0}; PLAY_RESUME_MIN_H=${PLAY_RESUME_MIN_H:-0.5}
PLAY_FROM=${PLAY_FROM:-none}  # decision 22 (Play+): Play resumes from this checkpoint (none: from scratch)
FT_EPOCHS=${FT_EPOCHS:-}  # decision 22: a fine-tune trains this many epochs from its start checkpoint (H_FT a cap); empty: H_FT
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
TRAIN_EXTRA=${TRAIN_EXTRA:-}                     # extra hydra overrides for every training (the reset fix; smokes)
mkdir -p "$R" "$(dirname "$L")"
rm -f "$R/$END_MARKER"
say() { echo "[$TAG $VARIANT] $(date '+%F %T') $*" | tee -a "$L"; }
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
  local mx="" e0=""
  if [ -n "${FT_EPOCHS:-}" ] && [ "$from" != none ]; then  # decision 22: an env-step budget (epochs from the start checkpoint)
    e0=$(run_py -c "import sys, torch; d = torch.load(sys.argv[1], map_location='cpu', weights_only=False); d = d[0] if (isinstance(d, dict) and 0 in d and 'epoch' not in d) else d; print(int(d['epoch']))" "$from" 2>/dev/null | tail -1)
    [ -n "$e0" ] && mx="agent.params.config.max_epochs=$((e0 + FT_EPOCHS))"
  fi
  wait_card "$NEED_PA"
  say "$name start: $prob, $PA_N envs / SAPG block $PA_B, $hrs h${mx:+ or until epoch $((e0 + FT_EPOCHS)) ($FT_EPOCHS epochs from $e0)}, from $from"
  train "$NEED_PA" "$out" assembly $PA_N $PA_B "$hrs" "$from" env.precise_assembly.problem="$prob" $TRAIN_EXTRA $mx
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
  if [ "$PLAY_FROM" != none ] && [ ! -s "$PLAY_FROM" ]; then say "play FAILED: no start checkpoint ($PLAY_FROM)"; return 1; fi
  say "play start: block set, $PLAY_N envs / SAPG block $PLAY_B, $H_PLAY h, from $PLAY_FROM"
  train "$NEED_PLAY" "$out" play $PLAY_N $PLAY_B "$H_PLAY" "$PLAY_FROM" $TRAIN_EXTRA $PLAY_EXTRA
  local part=$out k=1 rc t0 left also=""
  t0=$(sed -n 's/.* start \([0-9]*\) .*/\1/p' "$out/meta.txt" | head -1)
  while [ "$k" -le "$PLAY_RESUMES" ]; do  # a crash: resume from the last checkpoint for the rest of the budget
    rc=$(sed -n 's/^rc \([0-9]*\) .*/\1/p' "$part/meta.txt" | tail -1)
    case $rc in 0|124) break ;; esac  # 124: its budget's SIGINT; 0: max_epochs
    left=$(awk -v h="$H_PLAY" -v t0="$t0" -v now="$(date +%s)" 'BEGIN{printf "%.3f", h - (now - t0) / 3600}')
    ck=$(final_ckpt "$part")
    if [ -z "$ck" ] || awk -v l="$left" -v m="$PLAY_RESUME_MIN_H" 'BEGIN{exit !(l < m)}'; then break; fi
    say "play ended early (rc ${rc:-none}) with $left h of its budget left: resuming from $ck into $out.part$k"
    part=$out.part$k; also="$also --also $part"
    wait_card "$NEED_PLAY"
    bash ti/train.sh "$part" play $PLAY_N $PLAY_B "$left" "$ck" $TRAIN_EXTRA $PLAY_EXTRA > "$part.train.out" 2>&1
    say "play.part$k trained: $(grep '^rc ' "$part/meta.txt" | tail -1)"
    k=$((k + 1))
  done
  ck=$(run_py ti/list_ckpts.py "$out" $also 2>/dev/null | tail -1 | cut -d' ' -f1)
  say "play trained: $(grep '^rc ' "$out/meta.txt" | tail -1); $(epochs_in "$out" $also) epochs logged; final checkpoint ${ck:-none}"
  [ -z "$ck" ] && { say "play FAILED: no checkpoint"; return 1; }
  echo "$ck" > "$out/FINAL_CKPT.txt"
  wait_card "$NEED_EVAL"
  run_py ti/list_ckpts.py "$out" $also > "$out/ckpts.txt"
  run_py ti/list_ckpts.py "$out" $also --min-gap-h "$PLAY_EVAL_GAP_H" > "$out/ckpts_eval.txt"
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
epochs_in() {  # <run dir> [--also <dir>]...: epochs logged in all of them
  local f c n=0
  for f in "$@"; do [ "$f" = --also ] && continue; c=$(grep -c 'fps total' "$f/train.log" 2>/dev/null); n=$((n + ${c:-0})); done
  echo $n
}
say "chain start, commit $(git rev-parse --short HEAD), host $(hostname), hand $TI_ROBOT_URDF, base ${TI_ROBOT_BASE:-cfg default}, hand cap ${TI_HAND_CAP:-spec}, train extra [$TRAIN_EXTRA], runs $R, end $END_MARKER, play eval gap $PLAY_EVAL_GAP_H h, play resumes $PLAY_RESUMES, play extra [$PLAY_EXTRA], container $P2P_CONTAINER, nice $TI_NICE, stages [$STAGES], PA $PA_N/$PA_B, Play $PLAY_N/$PLAY_B, budgets ${H_SCRATCH}/${H_PLAY}/${H_FT} h, room card $NEED_PLAY/$NEED_PA MiB, RAM $NEED_RAM MiB, TD reserve $RESERVE_TD_MIB MiB, card guard $TI_CARD_GUARD_MIB MiB"
if [ -n "$GATE" ]; then
  say "waiting at the gate: $GATE"
  bash -c "$GATE" 2>&1 | while IFS= read -r line; do say "gate: $line"; done
  say "gate passed"
fi
if [ -n "${GO_ENV:-}" ]; then  # decision 18: the overview's settings, read once the gate has opened
  [ -s "$GO_ENV" ] || { say "FAILED: no settings file $GO_ENV"; exit 1; }
  . "$GO_ENV"; export TI_HAND_CAP=${TI_HAND_CAP:-}
  [ -n "${TI_FALL_PENALTY:-}" ] && PLAY_EXTRA="$PLAY_EXTRA env.reward.fall_penalty=$(awk -v x="$TI_FALL_PENALTY" 'BEGIN{printf "%.1f", x}')"  # a float: the cfg field is one
  say "settings from $GO_ENV: hand cap ${TI_HAND_CAP:-spec}, fall penalty ${TI_FALL_PENALTY:-0}; play extra [$PLAY_EXTRA], train extra [$TRAIN_EXTRA]"
fi
if [ "${COUNT_BENCH:-0}" = 1 ]; then  # decision 19: 10 epochs of Play at 24,576 / 4,096 pick the counts
  b=$R/count_bench_24576; rm -rf "$b"
  wait_card "$NEED_PLAY"
  say "count bench: Play 24576 / 4096, 10 epochs ($b)"
  bash ti/bench_train.sh "$b" play 24576 10 agent.params.config.expl_coef_block_size=4096 \
    env.assets.robot_urdf=$TI_ROBOT_URDF ${TI_ROBOT_BASE:+env.robot_base=$TI_ROBOT_BASE} > "$b.out" 2>&1 < /dev/null
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  before=$(sed -n 2p "$b/meta.txt" | awk -F', ' '{print int($2)}')
  read -r brc beps bpeak brss bmin < <(python3 -c "import json; d=json.load(open('$b/result.json')); print(d['rc'], d['epochs_logged'], d['card_peak_MiB'] or 0, d['rss_peak_MiB'] or 0, d['min_memavailable_MiB'] or 0)" 2>/dev/null || echo "1 0 0 0 0")
  if [ "$brc" = 0 ] && [ "$beps" -ge 10 ] && [ $((total - bpeak)) -ge 3072 ] && [ "$bmin" -ge 12288 ]; then
    PLAY_N=24576; PLAY_B=4096; PA_N=12288; PA_B=2048
    NEED_PLAY=$((bpeak - ${before:-0} + 1024)); NEED_PA=$NEED_PLAY; NEED_RAM=$((brss + 12288))
  else
    PLAY_N=12288; PLAY_B=2048; PA_N=6144; PA_B=1024
    NEED_PLAY=${NEED_PLAY_FALLBACK:-24000}; NEED_PA=${NEED_PA_FALLBACK:-18000}; NEED_RAM=${NEED_RAM_FALLBACK:-32000}
  fi
  say "count bench: rc $brc, $beps epochs, card peak $bpeak of $total MiB (free at peak $((total - bpeak))), RSS $brss MiB, lowest MemAvailable $bmin MiB -> Play $PLAY_N / $PLAY_B, fine-tunes and scratch $PA_N / $PA_B; room to start: card $NEED_PLAY / $NEED_PA MiB, RAM $NEED_RAM MiB"
fi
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
touch "$R/$END_MARKER"
say "$END_MARKER"
