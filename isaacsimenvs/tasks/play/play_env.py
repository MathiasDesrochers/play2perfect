"""Thin DirectRLEnv wrapper for Play.

The env owns Isaac Lab hook wiring and state buffers. Task math lives in the
utility modules called from each hook.
"""

from __future__ import annotations

import torch

from isaaclab.envs import DirectRLEnv

from .play_env_cfg import PlayEnvCfg
from .robots import get_robot_spec
from .utils.action_utils import apply_action_pipeline, apply_wrench_dr
from .utils.contact_explorer import allocate_contact_explorer, reset_contact_explorer
from .utils.logging_utils import log_step_metrics
from .utils.obs_utils import (
    build_observations,
    build_student_observations,
    compute_intermediate_values,
    compute_obs_dim,
)
from .utils.reset_utils import allocate_state_buffers, reset_env_state
from .utils.reward_utils import compute_rewards
from .utils.scene_utils import apply_physx_material_properties, setup_scene
from .utils.termination_utils import compute_terminations, update_tolerance_curriculum


__all__ = ["PlayEnv", "PlayEnvCfg"]


class PlayEnv(DirectRLEnv):
    cfg: PlayEnvCfg

    def __init__(
        self, cfg: PlayEnvCfg, render_mode: str | None = None, **kwargs
    ) -> None:
        self.robot_spec = get_robot_spec(cfg.robot)
        # Override action/obs/state space from the robot and the configured field lists before
        # DirectRLEnv / rl_games observes the configclass.
        n = self.robot_spec.num_joints
        cfg.action_space = n
        f = self.robot_spec.num_fingertips
        cfg.observation_space = compute_obs_dim(cfg.obs.obs_list, n, f)
        cfg.state_space = compute_obs_dim(cfg.obs.state_list, n, f)

        super().__init__(cfg, render_mode, **kwargs)  # runs _setup_scene
        apply_physx_material_properties(self)
        allocate_state_buffers(self)
        # P2P-LEAP lane CE: the contact-novelty bonus, off by default.
        self._ce_enabled = bool(self.cfg.contact_explorer.enabled)
        if self._ce_enabled:
            allocate_contact_explorer(self)

    def _setup_scene(self) -> None:
        setup_scene(self)

    def _reset_idx(self, env_ids) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        env_ids_t = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        reset_env_state(self, env_ids_t)
        if getattr(self, "_ce_enabled", False):
            reset_contact_explorer(self, env_ids_t)

    def _pre_physics_step(self, actions: torch.Tensor) -> None:
        apply_action_pipeline(self, actions)
        apply_wrench_dr(self)

    def _apply_action(self) -> None:
        # Called decimation times per policy step; idempotent.
        self.robot.set_joint_position_target(self._cur_targets)

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        update_tolerance_curriculum(self)
        compute_intermediate_values(self)
        return compute_terminations(self)

    def _get_rewards(self) -> torch.Tensor:
        reward = compute_rewards(self)
        log_step_metrics(self)
        return reward

    def _get_observations(self) -> dict[str, torch.Tensor]:
        return build_observations(self)

    def get_student_obs(self) -> dict[str, torch.Tensor]:
        """Return opt-in student observations for distillation code."""
        return build_student_observations(self)
