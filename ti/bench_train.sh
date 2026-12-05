#!/bin/bash
# Lane TI step 1 (TI1): speed and peak memory of one Franka + LEAP training config for a few epochs.
# Lane R's repro/bench_train.sh (p2p/repro), copied with the Franka + LEAP tasks: play = PlayFrankaLeap on the block
# set, assembly = PreciseAssemblyFrankaLeap on bigpeg.tol10mm, from scratch (speed and memory only).
#   bash ti/bench_train.sh <out_dir> <play|assembly> <num_envs> <epochs> [hydra overrides, e.g. agent.params.config.expl_coef_block_size=1024]
# Their train.py and SAPG config unchanged except num_envs, max_epochs and save_frequency. The card's memory is
# sampled every second (nvidia-smi, whole card). Source $P2P/env.sh first.
set -u
OUT=$1; KIND=$2; N=$3; EP=$4
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/ti/_run_py.sh"
mkdir -p "$OUT"
case $KIND in
  play) TASK=Isaacsimenvs-PlayFrankaLeap-Direct-v0; EXTRA=(env.assets.object_set=blocks) ;;
  assembly) TASK=Isaacsimenvs-PreciseAssemblyFrankaLeap-Direct-v0; EXTRA=(env.precise_assembly.problem=bigpeg.tol10mm) ;;
esac
cd "$WT"; echo "commit $(git rev-parse --short HEAD) host $(hostname) kind $KIND num_envs $N epochs $EP extra [${*:5}]" > "$OUT/meta.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader >> "$OUT/meta.txt"
# each second: time, card MiB, RSS MiB of this run's python (matched by its hydra dir), host MemAvailable MiB
# Host-RAM guard (lane R's mem_watchdog rule, inline; added after TI1's first Play launch took hawaii to 1.5 GB free):
# MemAvailable < 6 GB kills this run only.
( while sleep 1; do
    av=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $(ps -eo rss=,args= | grep -F "$OUT/run" | grep python | grep -v grep | awk '{s+=$1} END {print int(s/1024)}') $av"
    if [ "$av" -lt 6144 ]; then echo "$(date -Is) MemAvailable ${av} MiB < 6 GB: killed this run" >> "$OUT/meta.txt"; pkill -KILL -f "hydra.run.dir=$OUT/run"; fi
  done > "$OUT/gpu.txt" ) & MON=$!
t0=$(date +%s)
run_py -u isaacsimenvs/train.py --task $TASK --agent rl_games_sapg_cfg_entry_point --headless \
  env.scene.num_envs=$N agent.params.config.max_epochs=$EP agent.params.config.save_frequency=100000 \
  "${EXTRA[@]}" "${@:5}" hydra.run.dir="$OUT/run" > "$OUT/train.log" 2>&1
rc=$?
kill $MON 2>/dev/null
t1=$(date +%s)
peak=$(awk '{print $2}' "$OUT/gpu.txt" | sort -n | tail -1)
rss=$(awk '{print $3}' "$OUT/gpu.txt" | sort -n | tail -1); minavail=$(awk '$4!=""{print $4}' "$OUT/gpu.txt" | sort -n | head -1)
fps=$(grep "fps total" "$OUT/train.log" | awk -F: '{gsub(/[ ,]/,"",$2); print $2}' | tail -n +6 | sort -n | awk '{a[NR]=$1} END {if (NR) print a[int((NR+1)/2)]; else print "null"}')
nep=$(grep -c "fps total" "$OUT/train.log")
oom=$(grep -c -i "out of memory\|CUDA error\|PxgCudaDeviceMemoryAllocator fail\|Failed to allocate" "$OUT/train.log")
echo "{\"kind\": \"$KIND\", \"num_envs\": $N, \"rc\": $rc, \"wall_s\": $((t1-t0)), \"epochs_logged\": $nep, \"median_fps_total_after_5\": ${fps:-null}, \"card_peak_MiB\": ${peak:-null}, \"rss_peak_MiB\": ${rss:-null}, \"min_memavailable_MiB\": ${minavail:-null}, \"oom_lines\": $oom}" | tee "$OUT/result.json"
