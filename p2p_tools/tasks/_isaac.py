"""Shared Isaac helpers for lane T's checks (boot, env, player, offscreen clip).

Built on their eval's building blocks (evaluation/eval_isaacsim.py), so env
configs, eval overrides and the player are theirs.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PLAY_TASK = "Isaacsimenvs-Play-Direct-v0"
PA_TASK = "Isaacsimenvs-PreciseAssembly-Direct-v0"
SAPG = "rl_games_sapg_cfg_entry_point"
RESULT_PREFIX = "RESULT_JSON "


def boot(cameras: bool):
    """Start Kit headless (call before any isaaclab import). Returns the app."""
    os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    import argparse

    from isaaclab.app import AppLauncher

    p = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(p)
    a, _ = p.parse_known_args([])
    a.headless = True
    a.enable_cameras = bool(cameras)
    return AppLauncher(a).app


def load_cfg(task: str, num_envs: int, overrides: dict, eval_dr_off: bool = True, seed: int = 42):
    import isaacsimenvs  # noqa: F401  (gym.register side effects)
    from evaluation.eval_isaacsim import EVAL_DR_OFF_OVERRIDES, _load_env_cfg, _set_attr_path

    cfg = _load_env_cfg(task)
    cfg.scene.num_envs = int(num_envs)
    cfg.seed = int(seed)
    merged = dict(EVAL_DR_OFF_OVERRIDES) if eval_dr_off else {}
    merged.update(overrides)
    for k, v in merged.items():
        _set_attr_path(cfg, k, v)
    return cfg


def set_camera(cfg, eye, lookat, env_index: int = 0, resolution=(1280, 720)):
    cfg.viewer.origin_type = "env"
    cfg.viewer.env_index = int(env_index)
    cfg.viewer.eye = tuple(eye)
    cfg.viewer.lookat = tuple(lookat)
    cfg.viewer.resolution = tuple(resolution)


def make_env(task: str, cfg, render: bool):
    import importlib

    import gymnasium as gym

    spec = gym.spec(task)
    mod, cls = spec.entry_point.split(":")
    env_cls = getattr(importlib.import_module(mod), cls)
    return env_cls(cfg=cfg, render_mode="rgb_array" if render else None)


def make_player(task: str, env, checkpoint: str, num_envs: int, agent: str = SAPG, rl_device: str = "cuda:0"):
    from evaluation.eval_isaacsim import _configure_agent
    from isaacsimenvs.utils.rlgames_utils import register_rlgames_env
    from rl_games.torch_runner import Runner, _load_checkpoint_weights

    agent_cfg = _configure_agent(
        task, agent, rl_device=rl_device, num_envs=num_envs,
        deterministic=True, games=10**9, extra_overrides={},
    )
    clip_obs = float(agent_cfg["params"]["env"].get("clip_observations", math.inf))
    clip_actions = float(agent_cfg["params"]["env"].get("clip_actions", math.inf))
    wrapped = register_rlgames_env(env, rl_device=rl_device, clip_obs=clip_obs, clip_actions=clip_actions)
    runner = Runner()
    runner.load(agent_cfg)
    runner.reset()
    player = runner.create_player()
    player.set_weights(_load_checkpoint_weights(player, str(checkpoint)))
    player.has_batch_dimension = True
    player.reset()
    return player, wrapped


class Clip:
    """Frames from env.render() (the viewer camera) to an .mp4."""

    def __init__(self, path: Path, fps: int = 30):
        self.path = Path(path)
        self.fps = fps
        self.frames = []

    def add(self, env):
        f = env.render()
        if f is not None:
            self.frames.append(f[..., :3].copy())

    def save(self) -> str:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            import imageio.v2 as imageio

            w = imageio.get_writer(str(self.path), fps=self.fps, codec="libx264", quality=7,
                                   macro_block_size=8)
            for f in self.frames:
                w.append_data(f)
            w.close()
            return str(self.path)
        except Exception as e:  # fall back to PNG frames + ffmpeg if imageio is missing
            import subprocess

            from PIL import Image

            d = self.path.with_suffix("")
            d.mkdir(parents=True, exist_ok=True)
            for i, f in enumerate(self.frames):
                Image.fromarray(f).save(d / f"{i:05d}.png")
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(self.fps), "-i",
                            str(d / "%05d.png"), "-pix_fmt", "yuv420p", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                            str(self.path)], check=True)
            print(f"[clip] imageio failed ({e}); wrote with ffmpeg", flush=True)
            return str(self.path)


def still(env, path: Path):
    from PIL import Image

    f = env.render()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(f[..., :3]).save(path)
    return str(path)


def emit(result: dict):
    print(RESULT_PREFIX + json.dumps(result), flush=True)


def vertical_half_extent(size_xyz, quat_wxyz):
    """Half of a box's vertical extent at an orientation (world z)."""
    import torch
    from isaaclab.utils.math import matrix_from_quat

    R = matrix_from_quat(quat_wxyz)  # (N,3,3)
    return 0.5 * (R[:, 2, :].abs() * size_xyz).sum(-1)
