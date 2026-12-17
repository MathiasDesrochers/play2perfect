#!/bin/bash
# Lane TI: one Franka + LEAP training (their train.py, their SAPG config) for a fixed wall-clock budget, no early stop.
# Built on lane R's repro/stage2.sh (p2p/repro): same stop (SIGINT at the budget), same checkpoint rule, same monitor.
#   bash ti/train.sh <out_dir> <play|assembly> <num_envs> <sapg_block> <hours> <checkpoint.pth|none> [hydra overrides...]
# play = Isaacsimenvs-PlayFrankaLeap-Direct-v0 on the block set (env.assets.object_set=blocks, lane T);
# assembly = Isaacsimenvs-PreciseAssemblyFrankaLeap-Direct-v0 (pass env.precise_assembly.problem=... in the overrides).
# A checkpoint is loaded as their README's Stage 2 does (--checkpoint, load mode "resume": the epoch counter carries on).
# Checkpoints: save_frequency=5, so nn/last_*_ep_<E>_*.pth when E/5 is a square (E = 5, 20, 45, 80, ...), all kept,
# and <name>/last/model.pth every 200 epochs. The budget counts from launch (scene build included).
# Every 10 s in <out>/gpu.txt: time, card MiB, util %, RSS MiB of the run's python, host MemAvailable MiB.
# Host-RAM guard (lane R's mem_watchdog rule, here inline): MemAvailable < 6 GB kills this training only.
# $TI_ROBOT_URDF (decision 13) picks the hand's URDF (env.assets.robot_urdf); $P2P_CONTAINER=1 runs in hormoz's
# Isaac container (lane R's); $TI_NICE nices the training (hormoz, beside lane TD); $TI_CARD_GUARD_MIB > 0 kills this
# training (only it) when the card's free memory drops under that many MiB (hormoz, the overview's 12-06 card guard).
# $TI_ROBOT_BASE (decision 17): the Panda's base, env.robot_base (table | old; unset = the task config's, table).
set -u
OUT=$1; KIND=$2; N=$3; BLOCK=$4; H=$5; CKPT=$6; shift 6; EXTRA="$*"
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/ti/_run_py.sh"
case $KIND in
  play) TASK=Isaacsimenvs-PlayFrankaLeap-Direct-v0; KX="env.assets.object_set=blocks" ;;
  assembly) TASK=Isaacsimenvs-PreciseAssemblyFrankaLeap-Direct-v0; KX="" ;;
  *) echo "kind play|assembly"; exit 2 ;;
esac
CK=""; [ "$CKPT" != none ] && CK="--checkpoint $CKPT"
[ -n "${TI_ROBOT_URDF:-}" ] && KX="$KX env.assets.robot_urdf=$TI_ROBOT_URDF"
[ -n "${TI_ROBOT_BASE:-}" ] && KX="$KX env.robot_base=$TI_ROBOT_BASE"
[ -n "${TI_HAND_CAP:-}" ] && KX="$KX env.hand_effort_limit=$(awk -v x="$TI_HAND_CAP" 'BEGIN{printf "%.4f", x}')"  # a float
[ -n "${TI_HAND_STIFFNESS:-}" ] && KX="$KX env.hand_stiffness=$(awk -v x="$TI_HAND_STIFFNESS" 'BEGIN{printf "%.4f", x}')"  # decision 20
[ "${TI_BOX_SYM:-0}" = 1 ] && KX="$KX env.box_symmetry=true"  # decision 20
mkdir -p "$OUT"
cd "$WT"; echo "commit $(git rev-parse --short HEAD) host $(hostname) container ${P2P_CONTAINER:-0} nice ${TI_NICE:-0} card_guard ${TI_CARD_GUARD_MIB:-0} task $TASK num_envs $N block $BLOCK hours $H checkpoint $CKPT extra [$KX $EXTRA] start $(date +%s) $(date -Is)" | tee "$OUT/meta.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader >> "$OUT/meta.txt"
( while sleep 10; do
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ') $(ps -eo rss=,args= | grep -F "$OUT/run" | grep python | grep -v grep | awk '{s+=$1} END {print int(s/1024)}') $av"
    if [ "$av" -lt 6144 ]; then echo "$(date -Is) MemAvailable ${av} MiB < 6 GB: killing this training" >> "$OUT/meta.txt"; pkill -KILL -f "hydra.run.dir=$OUT/run"; fi
    cf=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    if [ "${TI_CARD_GUARD_MIB:-0}" -gt 0 ] && [ "$cf" -lt "${TI_CARD_GUARD_MIB:-0}" ]; then echo "$(date -Is) card free ${cf} MiB < ${TI_CARD_GUARD_MIB}: killing this training" >> "$OUT/meta.txt"; pkill -KILL -f "hydra.run.dir=$OUT/run"; fi
  done > "$OUT/gpu.txt" ) & MON=$!
nice -n "${TI_NICE:-0}" timeout --signal=INT --kill-after=180 "${H}h" bash -c "$(declare -f run_py); WT=$WT P2P=$P2P P2P_CONTAINER=${P2P_CONTAINER:-0} run_py -u isaacsimenvs/train.py \
  --task $TASK --agent rl_games_sapg_cfg_entry_point --headless $CK \
  env.scene.num_envs=$N agent.params.config.expl_coef_block_size=$BLOCK agent.params.config.save_frequency=5 \
  $KX $EXTRA hydra.run.dir=$OUT/run" > "$OUT/train.log" 2>&1
rc=$?
kill $MON 2>/dev/null
echo "rc $rc end $(date +%s) $(date -Is) card_peak_MiB $(awk '{split($2,a,","); print a[1]}' "$OUT/gpu.txt" | sort -n | tail -1) rss_peak_MiB $(awk '{print $3}' "$OUT/gpu.txt" | sort -n | tail -1) min_memavailable_MiB $(awk '$4!=""{print $4}' "$OUT/gpu.txt" | sort -n | head -1)" | tee -a "$OUT/meta.txt"
echo TRAIN_DONE
