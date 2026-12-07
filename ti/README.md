# ti/: lane TI's scripts (Play2Perfect-LEAP)

Lane TI trains Franka + LEAP in their Isaac code with their recipe (P2P TI sheet): task 1 from scratch at 10 mm,
Play on the block set, then Play fine-tuned on task 1 (10 → 4 → 2 mm) and task 2. Everything runs on hawaii from the
worktree `$P2P/wt/p2p/train-isaac` after `. $P2P/env.sh`.

Copied from lane R's `repro/` (branch `p2p/repro`), unchanged: `_run_py.sh`, `eval_batch.py` (their offline eval with
the env's seed). Built on lane R's `stage2.sh`, `eval_ckpts.sh`, `bench_train.sh` and `mem_watchdog.sh` (the RAM
guard is inline here), and on lane T's evals in `p2p_tools/tasks/` (run unchanged through the `_fl` wrappers).

- `bench_train.sh <out> <play|assembly> <num_envs> <epochs> [overrides]`: TI1, a few epochs of one config: median
  env-steps/s after epoch 5, the card's peak, host RSS and the lowest MemAvailable; kills itself under 6 GB free.
- `train.sh <out> <play|assembly> <num_envs> <block> <hours> <ckpt|none> [overrides]`: one training for a fixed
  wall-clock budget (SIGINT at the budget), their SAPG config, checkpoints every 5·k² epochs, the same RAM guard.
- `list_ckpts.py <out> [--min-gap-h H]`: the run's checkpoints in time order with epoch, hours since launch and
  env-steps; the last line is the final checkpoint.
- `eval_ckpts.sh <out> <problem> <num_envs> <seed> [list]`: their offline eval on each checkpoint (Franka + LEAP
  PreciseAssembly), one JSON line each in `<out>/ckpt_evals_seed<seed>.jsonl`.
- `eval_task_fl.py`, `eval_play_fl.py`: lane T's `eval_task.py` (success, seated depth, pose log) and `eval_play.py`
  (T4's first-goal success and goals per episode) on the Franka + LEAP tasks.
- `eval_play_multi.py`: T4's eval on many Play checkpoints with the scene built once.
- `chain.sh`: the sheet's steps 3-6 as one detached chain, one log (`$P2P/logs/lane-ti_chain.log`), a DONE or FAILED
  line per stage, `CHAIN_TI_DONE` at the end.

## The hand's training ranges (decision 13)
- `TI_ROBOT_URDF` names the URDF every training and eval of a chain uses: `assets/urdf/franka_leap/franka_leap_trainA.urdf`
  (variant A, side joints ±15°, the task configs' default) or `…_trainB.urdf` (variant B, ±2°, as their Sharpa);
  `franka_leap.urdf` keeps the maker's ranges (reference). `chain.sh` requires it; `train.sh` passes it as
  `env.assets.robot_urdf`, `eval_ckpts.sh` as `--env-override`, the `_fl` evals through `_fl.py`.
- On hormoz (variant B): `P2P_CONTAINER=1` (lane R's Isaac container), `TI_NICE=10`, and `NEED_PLAY` / `NEED_PA` /
  `NEED_RAM` so that decision 7's room (8 GB of the card, 12 GB of RAM) stays free at our peak with lane TD counted.
