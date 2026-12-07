# ce/: lane CE's scripts (Play2Perfect-LEAP)

Lane CE adds ContactExplorer's contact-novelty bonus to their Play as an optional reward term (P2P CE sheet). The term
itself is `isaacsimenvs/tasks/play/utils/contact_explorer.py`, switched by `PlayEnvCfg.contact_explorer`
(**off by default**: no sensor, Play unchanged); its Kit-free check is `tests/test_contact_explorer.py`.

Hydra overrides of a Play training (`isaacsimenvs/train.py`, or lane TI's `ti/train.sh` / `ti/bench_train.sh`):

- `env.contact_explorer.enabled=true`: one contact sensor per body (the 4 fingertips + the palm), filtered to the
  block; logs `episode_final/ce_distinct_all`, `ce_distinct_lifted`, `ce_lifted`, `ce_cells_visited`,
  `ce_point_fallback_frac` and `episode_cumulative/ce_bonus_rew`, `ce_body_contacts`, `ce_body_contacts_lifted`;
- `env.contact_explorer.scale=<s>`: the bonus's weight (100 by default; 0 = measure only);
- `env.contact_explorer.gate=lifted|none`: count and pay only while Play's lifted latch is on, or always;
- `grid`, `include_palm`, `near_goal_m`, `rot_threshold_deg`, `force_threshold`, `max_contact_points`: see
  `ContactExplorerCfg` in `play_env_cfg.py`.

Scripts (source `$P2P/env.sh` first; on hormoz `P2P_CONTAINER=1`, lane R's Isaac container):

- `pilot_chain.sh <runs_root> <epochs> <arm>...`: step 6, the pilot: Play from scratch, one arm at a time (`base` =
  sensors measuring only, the CE/TO shared baseline; `ce` = the bonus), decision 7's room gate with lane TD's reserve,
  guards that kill only our job, then each arm's checkpoints through `eval_play_ce.py` and its curves through
  `tb_summary.py`. One log, `$P2P/logs/lane-ce_pilot.log`; `CHAIN_CE_DONE` at its end.
- `eval_play_ce.py`: lane T's T4 eval (`ti/eval_play_multi.py`'s rule, the scene built once) plus, per first
  episode, lifted or not, falls, and the distinct body-region contacts (all, while lifted).
- `tb_summary.py <summaries> --tags ... --marks ...`: a training's curves per env-step.
