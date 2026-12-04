#!/bin/bash
# Lane R: their offline batch eval (repro/eval_batch.py) over several problems, one Isaac process at a time.
#   bash repro/run_eval.sh <out_dir> <num_envs> <seed> <problem>...
# On hormoz set P2P_CONTAINER=1 to run inside lane R's apptainer container. Source $P2P/env.sh first.
set -u
OUT=$1; N=$2; SEED=$3; shift 3
WT=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$OUT"
cd "$WT"; echo "commit $(git rev-parse --short HEAD) host $(hostname) num_envs $N seed $SEED" | tee "$OUT/meta.txt"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee -a "$OUT/meta.txt"
run_py() {
  if [ "${P2P_CONTAINER:-0}" = 1 ]; then
    P2P_PWD="$WT" "$P2P/bin/p2p_container" env PYTHONPATH="$WT" PYTHONNOUSERSITE=1 "$P2P/envs/isaacsim/bin/python" "$@"
  else
    mkdir -p "$P2P/share/isaac-home"
    env -u PYTHONPATH PYTHONNOUSERSITE=1 HOME="$P2P/share/isaac-home" PYTHONPATH="$WT" "$P2P/envs/isaacsim/bin/python" "$@"
  fi
}
for prob in "$@"; do
  t0=$(date +%s)
  ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > "$OUT/$prob.gpu.txt" ) & MON=$!
  run_py -u repro/eval_batch.py --worker --problem "$prob" \
    --checkpoint-path "$P2P/checkpoints/pretrained_assembly/$prob/model.pth" \
    --num-envs "$N" --seed "$SEED" > "$OUT/$prob.log" 2>&1
  kill $MON 2>/dev/null
  t1=$(date +%s)
  line=$(grep '^RESULT_JSON ' "$OUT/$prob.log" | tail -1 | sed 's/^RESULT_JSON //')
  peak=$(sort -n "$OUT/$prob.gpu.txt" | tail -1)
  echo "{\"problem\": \"$prob\", \"wall_s\": $((t1-t0)), \"card_peak_MiB\": ${peak:-null}, \"seed\": $SEED, \"result\": ${line:-null}}" | tee -a "$OUT/results.jsonl"
done
echo EVAL_DONE
