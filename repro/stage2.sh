#!/bin/bash
# Lane R steps 6 and 7: their Stage 2 training on tight_insertion (SAPG, sparse task reward), for a wall-clock budget.
#   bash repro/stage2.sh <out_dir> <num_envs> <hours> <play|scratch> [hydra overrides...]
# Their play checkpoint has 6 SAPG blocks (trained at 24,576 envs, block 4,096): at 12,288 envs pass
#   agent.params.config.expl_coef_block_size=2048 so the model has 6 blocks and the weights load.
# play = from their released play checkpoint (their README's Stage 2 command, SAPG config); scratch = no checkpoint.
# Checkpoints: rl_games saves last_*_ep_<E>_*.pth when E/save_frequency is a square (save_frequency 5: E = 5, 20, 45, 80, ...).
# The run is stopped with SIGINT at the budget. Every 10 s: card MiB,util; RSS MiB of the run's python; host MemAvailable MiB. P2P_CONTAINER=1 on hormoz.
set -u
OUT=$1; N=$2; H=$3; FROM=$4; shift 4; EXTRA="$*"
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/repro/_run_py.sh"
mkdir -p "$OUT"
CK=(); [ "$FROM" = play ] && CK=(--checkpoint "$P2P/checkpoints/pretrained_policy/model.pth")
cd "$WT"; echo "commit $(git rev-parse --short HEAD) host $(hostname) num_envs $N hours $H from $FROM extra [$EXTRA] start $(date +%s) $(date -Is)" | tee "$OUT/meta.txt"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader >> "$OUT/meta.txt"
( while sleep 10; do echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d " ") $(ps -eo rss=,args= | grep -F "$OUT/run" | grep python | grep -v grep | awk '{s+=$1} END {print int(s/1024)}') $(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)"; done > "$OUT/gpu.txt" ) & MON=$!
timeout --signal=INT --kill-after=120 "${H}h" bash -c "$(declare -f run_py); WT=$WT P2P=$P2P P2P_CONTAINER=${P2P_CONTAINER:-0} run_py -u isaacsimenvs/train.py \
  --task Isaacsimenvs-PreciseAssembly-Direct-v0 --agent rl_games_sapg_cfg_entry_point --headless ${CK[*]} \
  env.scene.num_envs=$N env.precise_assembly.problem=tight_insertion agent.params.config.save_frequency=5 \
  $EXTRA hydra.run.dir=$OUT/run" > "$OUT/train.log" 2>&1
echo "rc $? end $(date +%s) $(date -Is)" | tee -a "$OUT/meta.txt"
kill $MON 2>/dev/null
echo STAGE2_DONE
