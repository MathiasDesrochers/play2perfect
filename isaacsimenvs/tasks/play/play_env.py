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
        # robot_base (the Franka + LEAP's cfgs, decision 17): which base; other robots: their one base.
        self.robot_spec = get_robot_spec(cfg.robot, getattr(cfg, "robot_base", None))
        if (getattr(cfg, "hand_effort_limit", None) or -1.0) > 0:  # decision 18 (P2P-LEAP): the hand's cap
            import dataclasses

            cap = float(cfg.hand_effort_limit)
            self.robot_spec = dataclasses.replace(
                self.robot_spec, hand_effort_limit={j: cap for j in self.robot_spec.hand_joint_names})
        if (getattr(cfg, "hand_stiffness", None) or -1.0) > 0:  # decision 20 (P2P-LEAP): the hand's stiffness
            import dataclasses

            kp = float(cfg.hand_stiffness)
            self.robot_spec = dataclasses.replace(
                self.robot_spec, hand_stiffness={j: kp for j in self.robot_spec.hand_joint_names})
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

    def _setup_scene(self) -> None:
        setup_scene(self)

    def _reset_idx(self, env_ids) -> None:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        super()._reset_idx(env_ids)
        reset_env_state(
            self,
            torch.as_tensor(env_ids, device=self.device, dtype=torch.long),
        )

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
