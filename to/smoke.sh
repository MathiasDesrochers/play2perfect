#!/bin/bash
# Lane TO, TO1: a short Play training of Franka + LEAP with the touch inputs (or none), beside another training: speed,
# card and host memory, finite losses. Lane TI's ti/bench_train.sh (itself lane R's), with a card guard added: when the
# card's free memory drops under $TO_CARD_FLOOR_MIB (default 3072, decision 5's 3 GB) this run (only it) is killed, so
# the training beside it always keeps its room.
#   bash to/smoke.sh <out_dir> <none|effort|contact|both> <num_envs> <epochs> [hydra overrides]
# SAPG blocks of num_envs/4 and minibatch = num_envs x 16 (one minibatch per mini-epoch, as Play's 6,144 x 16 = 98,304).
# Source $P2P/env.sh first.
set -u
OUT=$1; TOUCH=$2; N=$3; EP=$4; shift 4
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/ti/_run_py.sh"
case $TOUCH in
  none) TX=() ;;
  effort) TX=(env.touch_obs.effort=True) ;;
  contact) TX=(env.touch_obs.contact=True) ;;
  both) TX=(env.touch_obs.effort=True env.touch_obs.contact=True) ;;
  *) echo "touch none|effort|contact|both"; exit 2 ;;
esac
FLOOR=${TO_CARD_FLOOR_MIB:-3072}
mkdir -p "$OUT"
cd "$WT"; echo "commit $(git rev-parse --short HEAD) host $(hostname) touch $TOUCH num_envs $N epochs $EP floor_MiB $FLOOR extra [$*] start $(date -Is)" > "$OUT/meta.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader >> "$OUT/meta.txt"
# each second: time, card used MiB, RSS MiB of this run's python, host MemAvailable MiB, card free MiB
( while sleep 1; do
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    read -r used free < <(nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits | head -1 | tr -d ',')
    echo "$(date +%s) $used $(ps -eo rss=,args= | grep -F "$OUT/run" | grep python | grep -v grep | awk '{s+=$1} END {print int(s/1024)}') $av $free"
    if [ "$av" -lt 6144 ]; then echo "$(date -Is) MemAvailable ${av} MiB < 6 GB: killed this run" >> "$OUT/meta.txt"; pkill -KILL -f "hydra.run.dir=$OUT/run"; fi
    if [ "$free" -lt "$FLOOR" ]; then echo "$(date -Is) card free ${free} MiB < ${FLOOR}: killed this run" >> "$OUT/meta.txt"; pkill -KILL -f "hydra.run.dir=$OUT/run"; fi
  done > "$OUT/gpu.txt" ) & MON=$!
t0=$(date +%s)
run_py -u isaacsimenvs/train.py --task Isaacsimenvs-PlayFrankaLeap-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless \
  env.scene.num_envs=$N env.assets.object_set=blocks agent.params.config.max_epochs=$EP \
  agent.params.config.save_frequency=100000 agent.params.config.expl_coef_block_size=$((N / 4)) \
  agent.params.config.minibatch_size=$((N * 16)) agent.params.config.central_value_config.minibatch_size=$((N * 16)) \
  "${TX[@]}" "$@" hydra.run.dir="$OUT/run" > "$OUT/train.log" 2>&1
rc=$?
kill $MON 2>/dev/null
t1=$(date +%s)
peak=$(awk '{print $2}' "$OUT/gpu.txt" | sort -n | tail -1)
minfree=$(awk '$5!=""{print $5}' "$OUT/gpu.txt" | sort -n | head -1)
base=$(head -1 "$OUT/gpu.txt" | awk '{print $2}')
rss=$(awk '{print $3}' "$OUT/gpu.txt" | sort -n | tail -1); minavail=$(awk '$4!=""{print $4}' "$OUT/gpu.txt" | sort -n | head -1)
fps=$(grep "fps total" "$OUT/train.log" | awk -F: '{gsub(/[ ,]/,"",$2); print $2}' | tail -n +6 | sort -n | awk '{a[NR]=$1} END {if (NR) print a[int((NR+1)/2)]; else print "null"}')
nep=$(grep -c "fps total" "$OUT/train.log")
nan=$(grep -c -i "nan\b\|inf\b" "$OUT/train.log")
oom=$(grep -c -i "out of memory\|CUDA error\|PxgCudaDeviceMemoryAllocator fail\|Failed to allocate" "$OUT/train.log")
echo "{\"touch\": \"$TOUCH\", \"num_envs\": $N, \"rc\": $rc, \"wall_s\": $((t1-t0)), \"epochs_logged\": $nep, \"median_fps_total_after_5\": ${fps:-null}, \"card_used_before_MiB\": ${base:-null}, \"card_peak_MiB\": ${peak:-null}, \"card_min_free_MiB\": ${minfree:-null}, \"rss_peak_MiB\": ${rss:-null}, \"min_memavailable_MiB\": ${minavail:-null}, \"nan_inf_lines\": $nan, \"oom_lines\": $oom}" | tee "$OUT/result.json"
