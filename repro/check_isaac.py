"""Lane R, step 1 check: the Isaac venv runs this worktree's code headless.

Boots Kit headless (AppLauncher first: isaacsimenvs imports isaaclab.envs, which only
resolves after AppLauncher), prints torch's CUDA flag and where isaacsimenvs comes from
(it must be the worktree, through PYTHONPATH), builds one PreciseAssembly env, resets it
and steps it a few times with zero actions.

    p2p_isaac $P2P/wt/p2p/repro repro/check_isaac.py [--num-envs 16] [--problem tight_insertion]
"""
import argparse
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from isaaclab.app import AppLauncher

p = argparse.ArgumentParser()
p.add_argument("--task", default="Isaacsimenvs-PreciseAssembly-Direct-v0")
p.add_argument("--problem", default="tight_insertion")
p.add_argument("--num-envs", type=int, default=16)
p.add_argument("--steps", type=int, default=10)
AppLauncher.add_app_launcher_args(p)
args = p.parse_args()
args.headless = True
args.enable_cameras = False
t0 = time.time()
app = AppLauncher(args).app
print(f"CHECK kit_boot_s {time.time() - t0:.1f}", flush=True)

import torch
import isaacsimenvs

print("CHECK", torch.cuda.is_available(), isaacsimenvs.__file__, flush=True)

from evaluation.eval_isaacsim import _apply_env_overrides, _instantiate_env, _load_env_cfg

t1 = time.time()
cfg = _load_env_cfg(args.task)
_apply_env_overrides(cfg, problem=args.problem, goal_mode="preInsertAndFinal", random_goal_fraction=0.0,
                     insertion_success_tolerance=None, retract_success_tolerance=0.005,
                     num_envs=args.num_envs, sim_device="cuda:0", sdf=False, keep_dr=False, extra_overrides={})
env = _instantiate_env(args.task, cfg)
obs, _ = env.reset()
print(f"CHECK env_build_s {time.time() - t1:.1f} num_envs {env.num_envs} action_dim {env.action_space.shape}", flush=True)
print("CHECK obs", {k: tuple(v.shape) for k, v in obs.items()}, flush=True)
act = torch.zeros((env.num_envs, env.action_space.shape[-1]), device=env.device)
for _ in range(args.steps):
    obs, rew, term, trunc, _ = env.step(act)
print(f"CHECK stepped {args.steps} ok, reward finite {bool(torch.isfinite(rew).all())}", flush=True)
print(f"CHECK torch_peak_GB {torch.cuda.max_memory_allocated() / 1e9:.2f}", flush=True)
sys.stdout.flush()
os._exit(0)
