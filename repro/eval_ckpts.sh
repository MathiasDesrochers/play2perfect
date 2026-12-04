#!/bin/bash
# Lane R steps 6 and 7: score every saved checkpoint of a stage2.sh run with their batch eval (eval_batch.py).
#   bash repro/eval_ckpts.sh <stage2_out_dir> <num_envs> <seed> [problem]
# One line per checkpoint in <out>/ckpt_evals.jsonl: epoch, hours since the run started (file mtime), their RESULT_JSON.
set -u
OUT=$1; N=$2; SEED=$3; PROB=${4:-tight_insertion}
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/repro/_run_py.sh"
START=$(awk '{for(i=1;i<=NF;i++) if($i=="start") print $(i+1)}' "$OUT/meta.txt" | head -1)
for ck in $(find "$OUT/run" -name 'last_*_ep_*.pth' | awk -F'_ep_' '{split($2,a,"_"); print a[1], $0}' | sort -n | cut -d' ' -f2); do
  ep=$(basename "$ck" | sed 's/.*_ep_\([0-9]*\).*/\1/')
  grep -q "\"epoch\": $ep," "$OUT/ckpt_evals.jsonl" 2>/dev/null && continue
  hrs=$(python3 -c "print(round(($(stat -c %Y "$ck")-$START)/3600,3))")
  run_py -u repro/eval_batch.py --worker --problem "$PROB" --checkpoint-path "$ck" --num-envs "$N" --seed "$SEED" > "$OUT/eval_ep$ep.log" 2>&1
  line=$(grep '^RESULT_JSON ' "$OUT/eval_ep$ep.log" | tail -1 | sed 's/^RESULT_JSON //')
  echo "{\"epoch\": $ep, \"hours\": $hrs, \"seed\": $SEED, \"result\": ${line:-null}}" | tee -a "$OUT/ckpt_evals.jsonl"
done
echo CKPT_EVALS_DONE
