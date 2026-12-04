# repro/: lane R's scripts (Play2Perfect-LEAP)

Lane R reproduces Play2Perfect's sim results with their released KUKA + Sharpa checkpoints on our
own install. Upstream code is untouched; everything of ours lives in this folder.

Run on hawaii (or inside hormoz's container) after `. $P2P/env.sh`, with this worktree first on the path:
`p2p_isaac $P2P/wt/p2p/repro repro/<script> ...`

- `check_isaac.py`: the venv runs this worktree's code headless (AppLauncher first), one env reset and a few steps.
- `eval_batch.py`: their `evaluation/eval_offline.py` worker for one problem, with the env's seed set.
- `run_eval.sh <out> <num_envs> <seed> <problem>...`: `eval_batch.py` over several problems, one process each, a line per problem in `<out>/results.jsonl` (wall time, the card's peak memory, their RESULT_JSON). `P2P_CONTAINER=1` runs it in hormoz's container.
- `bench_train.sh <out> <play|assembly> <num_envs> <epochs>`: their `train.py` with SAPG at one env count for a few epochs; median `fps total` (rl_games' env-steps/s) after epoch 5 and the card's peak memory, in `<out>/result.json`.
- `record_videos.sh <out> [record|render|both]`: one rollout per task recorded with their `render_assembly_sequence.py --record-only` (beam steps 1 and 2 chained), rendered with their `blender_render_rollout.py` (Blender 4.5, Cycles on the GPU).
- `stage2.sh <out> <num_envs> <hours> <play|scratch>`: their Stage 2 training on tight_insertion (SAPG) from their play checkpoint or from scratch, stopped at the budget.
- `eval_ckpts.sh <stage2_out> <num_envs> <seed>`: every saved checkpoint of that run through `eval_batch.py`, with its hours since the start, for the time to solve.
- `mem_watchdog.sh <session> <log> [min_GB]`: kills one session of ours if host MemAvailable drops under 6 GB (hormoz's RAM rule).
- `record_beam_success.sh <out>`: tries step 2 start poses from a fixed list until both beam steps succeed (a "picked" success clip).
