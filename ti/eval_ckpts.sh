#!/bin/bash
# Lane TI: score checkpoints of a Franka + LEAP PreciseAssembly run with their offline eval (ti/eval_batch.py, lane R's
# copy), for the success curve and the time to solve. Lane R's repro/eval_ckpts.sh, with the Franka + LEAP task and a
# checkpoint list from ti/list_ckpts.py (the run's final checkpoint included).
#   bash ti/eval_ckpts.sh <run_out_dir> <problem> <num_envs> <seed> [ckpts.txt]
# One line per checkpoint in <out>/ckpt_evals_seed<seed>.jsonl: epoch, hours since launch, env-steps of this run, wall s,
# the card's peak MiB, their RESULT_JSON (success_rate over the valid first episodes, n_valid, ...). Resumable.
# $TI_ROBOT_URDF (decision 13): the hand's URDF the run trained with, passed to the eval's env (unset: the task's, A).
# $TI_ROBOT_BASE (decision 17): the Panda's base the run trained with (unset: the task's, table).
set -u
OUT=$1; PROB=$2; N=$3; SEED=$4; LIST=${5:-}
WT=$(cd "$(dirname "$0")/.." && pwd); . "$WT/ti/_run_py.sh"
TASK=Isaacsimenvs-PreciseAssemblyFrankaLeap-Direct-v0
J="$OUT/ckpt_evals_seed$SEED${EVAL_TAG:-}.jsonl"; D="$OUT/ckpt_evals"; mkdir -p "$D"  # EVAL_TAG: e.g. _id0 (TI_SAPG_ID=0)
if [ -z "$LIST" ]; then LIST="$OUT/ckpts.txt"; run_py ti/list_ckpts.py "$OUT" > "$LIST"; fi
while read -r ck ep hrs steps; do
  [ -z "$ck" ] && continue
  grep -qF "\"checkpoint\": \"$ck\"" "$J" 2>/dev/null && continue
  tag=$(basename "$ck" .pth)_ep$ep
  t0=$(date +%s)
  ( while sleep 2; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits; done > "$D/$tag.gpu.txt" ) & MON=$!
  run_py -u ti/eval_batch.py --worker --task "$TASK" --problem "$PROB" --checkpoint-path "$ck" --num-envs "$N" --seed "$SEED" \
    ${TI_ROBOT_URDF:+--env-override env.assets.robot_urdf=$TI_ROBOT_URDF} \
    ${TI_ROBOT_BASE:+--env-override env.robot_base=$TI_ROBOT_BASE} \
    ${TI_HAND_CAP:+--env-override env.hand_effort_limit=$TI_HAND_CAP} \
    ${TI_HAND_STIFFNESS:+--env-override env.hand_stiffness=$TI_HAND_STIFFNESS} \
    $([ "${TI_BOX_SYM:-0}" = 1 ] && echo --env-override env.box_symmetry=True) > "$D/$tag.seed$SEED${EVAL_TAG:-}.log" 2>&1 < /dev/null
  kill $MON 2>/dev/null
  line=$(grep '^RESULT_JSON ' "$D/$tag.seed$SEED${EVAL_TAG:-}.log" | tail -1 | sed 's/^RESULT_JSON //')
  peak=$(sort -n "$D/$tag.gpu.txt" | tail -1)
  echo "{\"checkpoint\": \"$ck\", \"epoch\": $ep, \"hours\": $hrs, \"env_steps\": $steps, \"seed\": $SEED, \"wall_s\": $(( $(date +%s)-t0 )), \"card_peak_MiB\": ${peak:-null}, \"result\": ${line:-null}}" | tee -a "$J"
done < "$LIST"
echo CKPT_EVALS_DONE
