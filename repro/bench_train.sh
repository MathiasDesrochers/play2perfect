#!/bin/bash
# Lane R step 5: training speed and peak GPU memory of their env + SAPG learner at one env count.
#   bash repro/bench_train.sh <out_dir> <play|assembly> <num_envs> <epochs> [hydra overrides, e.g. agent.params.config.expl_coef_block_size=3072]
# Their train.py and SAPG config unchanged except num_envs, max_epochs and save_frequency; assembly = tight_insertion
# from scratch (speed only). The card's memory is sampled every second (nvidia-smi, whole card).
# On hormoz set P2P_CONTAINER=1. Source $P2P/env.sh first.
set -u
OUT=$1; KIND=$2; N=$3; EP=$4
WT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
case $KIND in
  play) TASK=Isaacsimenvs-Play-Direct-v0; EXTRA=() ;;
  assembly) TASK=Isaacsimenvs-PreciseAssembly-Direct-v0; EXTRA=(env.precise_assembly.problem=tight_insertion) ;;
esac
run_py() {
  if [ "${P2P_CONTAINER:-0}" = 1 ]; then
    P2P_PWD="$WT" "$P2P/bin/p2p_container" env PYTHONPATH="$WT" PYTHONNOUSERSITE=1 "$P2P/envs/isaacsim/bin/python" "$@"
  else
    mkdir -p "$P2P/share/isaac-home"
    (cd "$WT" && env -u PYTHONPATH PYTHONNOUSERSITE=1 HOME="$P2P/share/isaac-home" PYTHONPATH="$WT" "$P2P/envs/isaacsim/bin/python" "$@")
  fi
}
cd "$WT"; echo "commit $(git rev-parse --short HEAD) host $(hostname) kind $KIND num_envs $N epochs $EP" > "$OUT/meta.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader >> "$OUT/meta.txt"
# each second: time, card MiB, RSS MiB of this run's python (matched by its hydra dir), host MemAvailable MiB
( while sleep 1; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) $(ps -eo rss=,args= | grep -F "$OUT/run" | grep python | grep -v grep | awk '{s+=$1} END {print int(s/1024)}') $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; done > "$OUT/gpu.txt" ) & MON=$!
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
