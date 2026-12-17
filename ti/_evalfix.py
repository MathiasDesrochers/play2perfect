"""Lane TI (decision 22): two fixes for every eval of ours (lane T's evals through ti/_fl.py, their offline eval through
ti/eval_batch.py). apply(seed) patches rl_games once; call it after Kit has booted, before the player is built.

1. **The eval's seed reaches the starts.** rl_games' Runner.load() reseeds torch, numpy and random with the agent yaml's
   seed (42) after the env is built and before the first reset, so every eval drew the same starts whatever its --seed
   (decision 22: seeds 0 and 42 gave identical scores). apply(seed) makes the Runner use the eval's seed instead. With
   seed 42 the draws are exactly the old ones, so every earlier score stays reproducible.
2. **TI_SAPG_ID=<id>** puts every env on one SAPG policy id (the player's default: env i gets linspace(50, 0, N)[i], and
   every env but the last falls back to id 50; id 0 is the leader the training curves show). Unset: the default.
"""
import os

_SEED = None
_DONE = False


def apply(seed=None):
    global _SEED, _DONE
    if seed is not None:
        _SEED = int(seed)
    if _DONE:
        return
    _DONE = True
    from rl_games import torch_runner
    from rl_games.common import player as rl_player

    orig_load_config = torch_runner.Runner.load_config

    def load_config(self, params):
        if _SEED is not None:
            if params.get("seed") != _SEED:
                print(f"TI_EVAL_SEED {_SEED} (the agent yaml's {params.get('seed')})", flush=True)
            params["seed"] = _SEED
        return orig_load_config(self, params)

    torch_runner.Runner.load_config = load_config

    orig_init = rl_player.BasePlayer.__init__

    def init(self, params):
        orig_init(self, params)
        sid = os.environ.get("TI_SAPG_ID", "")
        e = getattr(self, "intr_reward_coef_embd", None)
        if sid != "" and e is not None:
            import torch

            assert e.dim() == 2 and e.shape[1] == 1, f"expected one SAPG id per env, got {tuple(e.shape)}"
            self.intr_reward_coef_embd = torch.full_like(e, float(sid))
            print(f"TI_SAPG_ID {float(sid)} for all {e.shape[0]} envs (player default: linspace(50, 0, N))", flush=True)

    rl_player.BasePlayer.__init__ = init
