# to/: lane TO's scripts (Play2Perfect-LEAP)

Lane TO adds touch to Play's observation on Franka + LEAP (P2P TO sheet): `env.touch_obs.effort` (the hand motors'
effort, as the real LEAP reads current) and `env.touch_obs.contact` (fingertip and palm contact force, as a coarse
skin). Both off by default (`isaacsimenvs/tasks/play/utils/touch_obs.py`, `TouchObsCfg`). Runs use lane TI's helpers
in `ti/` (`_run_py.sh`, `train.sh`, `list_ckpts.py`, `_fl.py`) unchanged.

- `smoke.sh <out> <none|effort|contact|both> <num_envs> <epochs> [overrides]`: TO1, a short Play training beside
  another one: median env-steps/s after epoch 5, the card's peak and lowest free memory, host RSS; lane TI's
  `bench_train.sh` with a card guard (kills only this run when the card's free memory drops under
  `$TO_CARD_FLOOR_MIB`, default 3,072).
- `eval_touch.py`: lane T's T4 Play eval (as `ti/eval_play_multi.py`, the scene built once) with `--touch` and lane
  TO's measures: lift rate, drops, goals, the thumb's `th_cmc` at its top, hand joints at a limit, and the touch
  sensors' own checks (held vs far, effort with and without contact, the actor's readings). `--policy-obs plain`:
  the env has the touch inputs but the policy sees only the plain fields (TO1's probe with a checkpoint trained
  without touch).
