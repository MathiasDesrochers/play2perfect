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

## The long runs (decision 17, 12-07)
- **The base:** the Franka + LEAP task configs have `robot_base: table | old` (`robots.FRANKA_LEAP_BASES`): `table`
  (the default from 12-07: (0, 0.55, 0.53) m, yaw −90°, default arm pose [1.4779, 1.1025, −1.4798, −2.4115, 1.3064,
  1.9718, −1.3369], P2P robot spec §5-§6) or `old` (the pilots': (0, 0.4, 0.2) m, world-aligned, [−0.9077, …]).
  `TI_ROBOT_BASE` carries it to every training (`env.robot_base`) and eval of a chain, as `TI_ROBOT_URDF` the hand.
  **The pilots' checkpoints were trained on the old base:** evaluate or record them with `TI_ROBOT_BASE=old`.
  Lane I's close-lift scripts (`plan_close_lift.py`, `isaac_close_lift.py`) stay on the old base they were planned on.
- `chain_long.sh`: `chain.sh` with the long settings (hand `LONG_HAND=A|B`, table base, play 120 h → ft10, ft4, ft2,
  flip 6 h each → scratch10 6 h, 6,144 / 1,024, Play's evals ≥ 4 h apart, `PLAY_RESUMES=2`), runs `runs/lane-ti-L/`,
  log `logs/lane-ti-L_chain.log`, `CHAIN_TI_L_DONE` at its end. `GATE` is run before the first stage;
  `PLAY_EXTRA` adds hydra overrides to the Play training only (lane CE's bonus, if the overview merges it).
- `gate_pilot.sh <pilot_log> <pilot_tag> <go_regex> <pilot_worktree> <stop 0|1> [<pilot_runs>]`: blocks until the
  pilot chain (the `bash ti/chain.sh` whose cwd is that worktree) logs its go line (or is gone 3 checks in a row);
  `stop=1` then stops that pilot's session (its next stage dropped, a begun stage folder moved to `*_DROPPED_dec17`).
  hawaii: A's pilot, go on ` flip (DONE|FAILED)`, stop 1 (its scratch10 rerun dropped); hermes: B's pilot, go on
  ` CHAIN_TI_DONE`, stop 0.
- `list_ckpts.py --also <dir>`: a resumed Play's parts (`play.part1`, …) join its checkpoint list.
- `scripts/franka_leap/isaac_robot_check.py --robot-base table|old` also reads the base back and lists the robot's
  shapes inside the table's box grown by a margin at reset (PhysX overlap queries; TL0's "no robot–table contact").
