"""Lane TI (decision 21, P2P code review section 4): lane T's T4 Play eval (p2p_tools/tasks/eval_play.py, its own args
and rule, unchanged) with every env on one SAPG policy id.

rl_games' player gives env i the id linspace(50, 0, N)[i]; the network matches the 6 block ids [50, 40, 30, 20, 10, 0]
exactly and falls back to the first, so every env but the last runs id 50 (the follower with the largest entropy bonus);
the training curves show id 0 (the leader, no entropy bonus). TI_SAPG_ID=<id> sets every env to that id after the
player is built (player.intr_reward_coef_embd, mixed_expl_learn_param); unset = the player's default.

    TI_SAPG_ID=0 p2p_isaac <wt> ti/eval_play_sapgid.py <eval_play.py's args>
"""
import os
import sys

import _fl  # noqa: F401,E402  (ti/: the Franka + LEAP tasks, the hand's URDF, base and cap from TI_ROBOT_*)
from _fl import _isaac  # noqa: E402

SAPG_ID = os.environ.get("TI_SAPG_ID", "")
if SAPG_ID != "":
    _make_player = _isaac.make_player

    def _make_player_one_id(*args, **kwargs):
        import torch

        player, wrapped = _make_player(*args, **kwargs)
        e = player.intr_reward_coef_embd
        assert e is not None and e.dim() == 2 and e.shape[1] == 1, f"expected one id per env, got {None if e is None else tuple(e.shape)}"
        ids = player.model.a2c_network.param_ids if hasattr(player.model.a2c_network, "param_ids") else None
        player.intr_reward_coef_embd = torch.full_like(e, float(SAPG_ID))
        print(f"TI_SAPG_ID {float(SAPG_ID)} for all {e.shape[0]} envs (player default: linspace(50, 0, N)); "
              f"network ids {None if ids is None else ids.reshape(-1).tolist()}", flush=True)
        return player, wrapped

    _isaac.make_player = _make_player_one_id
else:
    print("TI_SAPG_ID unset: the player's default ids (env i: linspace(50, 0, N)[i])", flush=True)

import eval_play  # noqa: E402

sys.exit(eval_play.main())
