# repro/: lane R's scripts (Play2Perfect-LEAP)

Lane R reproduces Play2Perfect's sim results with their released KUKA + Sharpa checkpoints on our
own install. Upstream code is untouched; everything of ours lives in this folder.

Run on hawaii (or inside hormoz's container) after `. $P2P/env.sh`, with this worktree first on the path:
`p2p_isaac $P2P/wt/p2p/repro repro/<script> ...`

- `check_isaac.py`: the venv runs this worktree's code headless (AppLauncher first), one env reset and a few steps.
- `eval_batch.py`: their `evaluation/eval_offline.py` worker for one problem, with the env's seed set.
