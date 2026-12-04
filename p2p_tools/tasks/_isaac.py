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


def urdf_box_visuals(urdf_path):
    """Box visuals of a one-link URDF as Blender-script entries {"tf": 4x4, "box": size}."""
    import xml.etree.ElementTree as ET

    import numpy as np

    out = []
    for vis in ET.parse(str(urdf_path)).getroot().findall("link/visual"):
        box = vis.find("geometry/box")
        if box is None:
            continue
        o = vis.find("origin")
        t = np.eye(4)
        if o is not None:
            t[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
        out.append({"tf": t.tolist(), "box": [float(v) for v in box.get("size").split()]})
    return out


class PoseLog:
    """Per-step env-local poses of one env (robot bodies, object), written in the
    format evaluation/blender_render_rollout.py replays (plan.json + rollout_0.npz).
    Isaac's own camera crashes Kit at boot on hawaii (no display), so clips are
    rendered from these logs in Blender."""

    def __init__(self, env, env_id: int = 0):
        self.env, self.i = env, int(env_id)
        self.rec = {"body_pos": [], "body_quat": [], "object_pos": [], "object_quat": []}

    def add(self):
        e, i = self.env, self.i
        o = e.scene.env_origins[i]
        if not self.rec["body_pos"] and hasattr(e, "hole_pos"):
            # the fixture as it is now: a reset later in the log would move it
            self.hole0 = e.hole_pos[i].tolist()
        self.rec["body_pos"].append((e.robot.data.body_pos_w[i] - o).cpu().numpy().copy())
        self.rec["body_quat"].append(e.robot.data.body_quat_w[i].cpu().numpy().copy())
        self.rec["object_pos"].append((e.object.data.root_pos_w[i] - o).cpu().numpy().copy())
        self.rec["object_quat"].append(e.object.data.root_quat_w[i].cpu().numpy().copy())

    def __len__(self):
        return len(self.rec["body_pos"])

    def save(self, out_dir, object_urdf, fixture_urdf=None, fixture_pos=None,
             camera_eye=(0.45, -0.55, 0.35), camera_lookat=(0.0, 0.0, 0.05), hold_end_s=1.0, note=""):
        import numpy as np

        e, i = self.env, self.i
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out / "rollout_0.npz", body_names=np.array(e.robot.body_names),
                            **{k: np.stack(v) for k, v in self.rec.items()})
        table_top = float(e._table_z_per_env[i] + e._table_half_height)
        txy = [float(v) for v in e.cfg.reset.table_reset_xy]
        if fixture_pos is not None and getattr(self, "hole0", None) is not None:
            fixture_pos = self.hole0
        hole = list(fixture_pos) if fixture_pos is not None else [txy[0], txy[1], table_top]
        robot_urdf = Path(e.cfg.assets.robot_urdf)
        if not robot_urdf.is_absolute():
            robot_urdf = REPO / robot_urdf
        plan = {
            "note": note,
            "table_xy": txy, "table_top": table_top, "table_size": [0.475, 0.4],
            "hole_pos": hole,
            "base_meshes": urdf_box_visuals(fixture_urdf) if fixture_urdf else [],
            "stages": [{"visuals": urdf_box_visuals(object_urdf)}],
            "camera": {"eye": list(camera_eye), "lookat": list(camera_lookat), "orbit_deg": 20.0},
            "fps": 60, "hold_end_s": hold_end_s,
            "robot_urdf": str(robot_urdf.resolve()),
        }
        (out / "plan.json").write_text(json.dumps(plan, indent=1))
        return str(out)


def still(*_a, **_k):
    raise RuntimeError("no Isaac camera on hawaii: render a PoseLog in Blender instead")


def emit(result: dict):
    print(RESULT_PREFIX + json.dumps(result), flush=True)


def vertical_half_extent(size_xyz, quat_wxyz):
    """Half of a box's vertical extent at an orientation (world z)."""
    import torch
    from isaaclab.utils.math import matrix_from_quat

    R = matrix_from_quat(quat_wxyz)  # (N,3,3)
    return 0.5 * (R[:, 2, :].abs() * size_xyz).sum(-1)


def box_corners_local(urdf_path):
    """(K, 3) corners of every collision box of a one-link URDF, in the link frame."""
    import itertools
    import xml.etree.ElementTree as ET

    pts = []
    for col in ET.parse(str(urdf_path)).getroot().iter("collision"):
        box = col.find("geometry/box")
        if box is None:
            continue
        o = col.find("origin")
        c = [float(v) for v in o.get("xyz", "0 0 0").split()] if o is not None else [0.0] * 3
        sz = [float(v) for v in box.get("size").split()]
        for sgn in itertools.product((-0.5, 0.5), repeat=3):
            pts.append([c[k] + sgn[k] * sz[k] for k in range(3)])
    return pts


def lowest_point_z(pos, quat_wxyz, corners_local):
    """Lowest world z of the object's collision boxes: (n,). corners_local (n,K,3) or (K,3)."""
    import torch
    from isaaclab.utils.math import quat_apply

    c = torch.as_tensor(corners_local, dtype=pos.dtype, device=pos.device)
    if c.dim() == 2:
        c = c.unsqueeze(0).expand(pos.shape[0], -1, -1)
    K = c.shape[1]
    q = quat_wxyz.unsqueeze(1).expand(-1, K, -1).reshape(-1, 4)
    w = quat_apply(q, c.reshape(-1, 3)).reshape(-1, K, 3) + pos.unsqueeze(1)
    return w[..., 2].min(dim=1).values
