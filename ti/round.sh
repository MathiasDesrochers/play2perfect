#!/bin/bash
# Lane TI, decision 18: the test round's arms on this machine, one after the other (P2P TI sheet, "The test round").
# Each arm is Play from scratch with hand B on the table-mounted base (with the reset fix), 6,144 envs / SAPG blocks of
# 1,024, seed 42, 2 B env-steps (max_epochs) or H_ARM h, then T4's eval of its checkpoints (>= 1 h apart + the last;
# 640 envs, seed 42: first-goal success, goals per episode, each first episode's ending: fall = off the table) and the
# final eval's pose log for the peek clip. ti/chain.sh runs each arm (STAGES=play); one log for the machine.
#   ARMS="ctl fall" RESET_FIX="[1,s,1,s,1,1,1]" [GATE="bash ti/gate_pilot.sh ..."] setsid nohup bash ti/round.sh > /dev/null 2>&1 &
#   ctl   the long runs' settings
#   str   the hand's torque cap 0.46 N m on every joint (env.hand_effort_limit)
#   fall  a penalty of 300 when the block leaves the table (env.reward.fall_penalty, Play's fall termination)
# Decision 19 (the lab's power cut): ARM_DEADLINE (epoch s): each arm's budget is cut so that it, its evals and its
# clip (ARM_RESERVE_H, default 1 h) end by then; an arm with under 0.5 h is skipped. After each arm, its peek clip
# (ti/render_clip.sh, Blender) from the final eval's pose log: $P2P/runs/lane-ti-R/<arm>/ti_round_<arm>.mp4.
# Runs $P2P/runs/lane-ti-R/<arm>/play/, log $P2P/logs/lane-ti-R_chain.log, $P2P/runs/lane-ti-R/ROUND_DONE at the end.
set -u
WT=$(cd "$(dirname "$0")/.." && pwd); cd "$WT"
P2P_ROOT=$WT; while [ "$P2P_ROOT" != / ] && ! { [ -f "$P2P_ROOT/env.sh" ] && [ -d "$P2P_ROOT/envs" ]; }; do P2P_ROOT=$(dirname "$P2P_ROOT"); done
. "$P2P_ROOT/env.sh" > /dev/null 2>&1
: "${ARMS:?ARMS: ctl, str, fall}"; : "${RESET_FIX:?RESET_FIX: the per-joint scale of the arm reset noise, decision 18 R2}"
RR=$P2P/runs/lane-ti-R; L=${L:-$P2P/logs/lane-ti-R_chain.log}; mkdir -p "$RR"; rm -f "$RR/ROUND_DONE"
EPOCHS=${EPOCHS:-20346}   # 2 B env-steps at 6,144 envs x horizon 16 (98,304 a epoch)
say() { echo "[lane-ti-R] $(date '+%F %T') $*" | tee -a "$L"; }
say "round start, commit $(git rev-parse --short HEAD), host $(hostname), arms [$ARMS], reset fix $RESET_FIX, $EPOCHS epochs or ${H_ARM:-6} h each"
[ -n "${ARM_DEADLINE:-}" ] && say "deadline $(date -d @"$ARM_DEADLINE" '+%F %T') for every arm with its evals and clip (${ARM_RESERVE_H:-1.0} h reserved for them)"
if [ -n "${GATE:-}" ]; then
  say "waiting at the gate: $GATE"
  bash -c "$GATE" 2>&1 | while IFS= read -r line; do say "gate: $line"; done
  say "gate passed"
fi
for arm in $ARMS; do
  cap=""; pe=""
  case $arm in
    ctl) ;;
    str) cap=0.46 ;;
    fall) pe="env.reward.fall_penalty=300.0" ;;
    *) say "unknown arm $arm"; continue ;;
  esac
  h=${H_ARM:-6}
  if [ -n "${ARM_DEADLINE:-}" ]; then  # decision 19: the arm, its evals and its clip end by ARM_DEADLINE (epoch s)
    h=$(awk -v d="$ARM_DEADLINE" -v now="$(date +%s)" -v r="${ARM_RESERVE_H:-1.0}" -v m="$h" \
      'BEGIN{x = (d - now) / 3600 - r; if (x > m) x = m; printf "%.2f", x}')
    if awk -v x="$h" 'BEGIN{exit !(x < 0.5)}'; then say "arm $arm skipped: $h h left before the deadline $(date -d @"$ARM_DEADLINE" '+%F %T') once its evals and clip are reserved"; continue; fi
  fi
  say "arm $arm start: budget $h h (2 B env-steps or that, whichever first)"
  env TI_ROBOT_URDF=assets/urdf/franka_leap/franka_leap_trainB.urdf TI_ROBOT_BASE=table TI_HAND_CAP="$cap" \
    RUN_NAME=lane-ti-R R="$RR/$arm" L="$L" TAG=lane-ti-R VARIANT="$arm" END_MARKER=ARM_DONE GATE= GO_ENV= \
    STAGES=play H_PLAY="$h" PLAY_EVAL_GAP_H="${ARM_EVAL_GAP_H:-1}" PLAY_RESUMES=1 PLAY_RESUME_MIN_H=0.25 PLAY_EXTRA="$pe" \
    TRAIN_EXTRA="env.reset.reset_dof_pos_random_interval_arm_joint_scale=$RESET_FIX agent.params.config.max_epochs=$EPOCHS ${ARM_TRAIN_EXTRA:-}" \
    bash ti/chain.sh
  say "arm $arm ended: $(tail -1 "$L" | cut -c1-120)"
  if [ -s "$RR/$arm/play/final/poselog/plan.json" ]; then  # the peek clip from the final eval's pose log (env 0)
    say "arm $arm clip: $(bash ti/render_clip.sh "$RR/$arm/play/final/poselog" "$RR/$arm/ti_round_${arm}.mp4" assets/urdf/franka_leap/franka_leap_trainB.urdf 2>&1 | tail -1)"
  else
    say "arm $arm clip: no pose log"
  fi
done
touch "$RR/ROUND_DONE"
say "ROUND_DONE"
