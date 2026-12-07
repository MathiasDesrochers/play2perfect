#!/bin/bash
# Lane TI's long runs for his trip (decision 17, P2P TI sheet "The long runs"): ti/chain.sh with the long settings.
#   LONG_HAND=B GATE="bash ti/gate_pilot.sh ..." setsid nohup bash ti/chain_long.sh > /dev/null 2>&1 &
# From its own worktree (wt/lane-ti-L, detached at the tested commit), never the pilots'.
#   hand       LONG_HAND=A|B -> assets/urdf/franka_leap/franka_leap_train<hand>.urdf (decision 13's ranges)
#   base       TI_ROBOT_BASE=table (P2P robot spec sections 5-6; "old" = the pilots')
#   counts     6,144 envs / SAPG blocks of 1,024 for Play and every PreciseAssembly run (decision 3), seed 42 (their yaml)
#   stages     play 120 h -> ft10 6 h -> ft4 6 h (from ft10) -> ft2 6 h (from ft4) -> flip 6 h (from play) -> scratch10 6 h
#   evals      as the pilots' (640 envs, seed 0, their offline rule; the seated depth and pose logs from lane T's eval);
#              Play: T4's eval (seed 42) on checkpoints at least PLAY_EVAL_GAP_H=4 h apart, plus the last
#   gate       GATE: a command that blocks until the machine is ours (ti/gate_pilot.sh), run before the first stage
#   crashes    PLAY_RESUMES=2: a Play that ends early (not its budget's SIGINT, not max_epochs) resumes from its last
#              checkpoint for what's left of its 120 h, up to twice (play.part1, play.part2)
#   lane CE    PLAY_EXTRA: hydra overrides for the Play training only (e.g. lane CE's bonus, if the overview merges it)
#   decision 18 RESET_FIX ("[1,s,1,s,1,1,1]") in every training; GATE="bash ti/gate_files.sh <this machine's
#              runs/lane-ti-R/ROUND_DONE> <runs/lane-ti-L/GO.env>"; GO_ENV=<that GO.env>, the overview's settings, read
#              once the gate opens (TI_HAND_CAP=0.46 or unset; TI_FALL_PENALTY=300 or unset)
#   out        runs $P2P/runs/lane-ti-L/, log $P2P/logs/lane-ti-L_chain.log, CHAIN_TI_L_DONE at its end
# Every setting can be overridden from the environment (the toy run on hormoz: minutes-long budgets, 1,536 envs).
set -u
WT=$(cd "$(dirname "$0")/.." && pwd)
: "${LONG_HAND:?set LONG_HAND to A or B}"
export TI_ROBOT_URDF=${TI_ROBOT_URDF:-assets/urdf/franka_leap/franka_leap_train$LONG_HAND.urdf}
export TI_ROBOT_BASE=${TI_ROBOT_BASE:-table}
export RUN_NAME=${RUN_NAME:-lane-ti-L} END_MARKER=${END_MARKER:-CHAIN_TI_L_DONE} TAG=${TAG:-lane-ti-L}
export VARIANT=${VARIANT:-$LONG_HAND}
export H_PLAY=${H_PLAY:-120} H_FT=${H_FT:-6} H_SCRATCH=${H_SCRATCH:-6}
export STAGES=${STAGES:-"play ft10 ft4 ft2 flip scratch10"}
export PLAY_EVAL_GAP_H=${PLAY_EVAL_GAP_H:-4} PLAY_RESUMES=${PLAY_RESUMES:-2}
export PA_N=${PA_N:-6144} PA_B=${PA_B:-1024} PLAY_N=${PLAY_N:-6144} PLAY_B=${PLAY_B:-1024} EVAL_N=${EVAL_N:-640}
export GATE=${GATE:-} PLAY_EXTRA=${PLAY_EXTRA:-} GO_ENV=${GO_ENV:-}
# decision 18: the reset fix (the arm reset noise's per-joint scale, R2) in every training
export TRAIN_EXTRA="${TRAIN_EXTRA:-}${RESET_FIX:+ env.reset.reset_dof_pos_random_interval_arm_joint_scale=$RESET_FIX}"
cd "$WT"
exec bash ti/chain.sh
