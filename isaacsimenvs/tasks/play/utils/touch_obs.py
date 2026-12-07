"""Touch in Play's observation (Play2Perfect-LEAP, lane TO): the hand motors' effort and fingertip contact.

Two optional inputs, both **off by default** (``PlayEnvCfg.touch_obs``: the obs lists unchanged, no sensor made):

* ``hand_effort`` (one per hand joint, the policy's joint order): each hand joint's drive torque from the state after
  the step, tau = clip(kp (q* - q) - kd qdot, +-tau_max), the PD law PhysX's implicit drive applies and what a
  Dynamixel's current loop commands and reads back as present current; divided by tau_max (so in [-1, 1]). The actor
  reads it as the real LEAP would (assumed): x a gain per joint drawn each episode in U(gain_lo, gain_hi), + Gaussian
  noise each step, clipped; no extra delay (the real LEAP reads position, velocity and current in one sync read), so
  it shares the actor observation's own random delay. The critic gets the clean value.
* ``touch_force`` (the fingertips, then the palm): the normal force between each body and the block, |F| in N, from
  one Isaac Lab contact sensor per body filtered to the block (lane CE's sensor code, ``p2p/ce-play`` 45b4ff0,
  ``contact_explorer.py``, copied here under the sensor names ``to_<body>``). The actor reads it as a coarse skin:
  + Gaussian noise, 0 under ``threshold_n``, saturating at ``saturation_n``, ``levels`` levels above 0
  (level = ceil(F / saturation x levels), value = level / levels). The critic gets F / saturation in [0, 1].

Both read 0 at an episode's first step (the contact data then is from before the reset).

The pure-torch part (top of the file) has no Isaac import: ``tests/test_touch_obs.py`` checks it Kit-free.
Every per-step op is sync-free (no host read of a GPU value).
"""

from __future__ import annotations

import torch


# ----------------------------------------------------------------------------
# Pure torch (Kit-free)
# ----------------------------------------------------------------------------


def drive_effort(
    q_target: torch.Tensor,  # (N, J)
    q: torch.Tensor,         # (N, J)
    qd: torch.Tensor,        # (N, J)
    kp: torch.Tensor,        # (J,)
    kd: torch.Tensor,        # (J,)
    tau_max: torch.Tensor,   # (J,)
) -> torch.Tensor:
    """A position drive's torque, clipped at its effort limit: clip(kp (q* - q) - kd qdot, +-tau_max), (N, J)."""
    tau = kp * (q_target - q) - kd * qd
    return torch.maximum(torch.minimum(tau, tau_max), -tau_max)


def effort_reading(
    effort_norm: torch.Tensor,  # (N, J) in [-1, 1]
    gain: torch.Tensor,         # (N, J)
    noise_std: float,
    clip: float,
) -> torch.Tensor:
    """What the actor sees: gain x effort + N(0, noise_std), clipped to +-clip."""
    x = effort_norm * gain
    if noise_std > 0:
        x = x + torch.randn_like(x) * noise_std
    return x.clamp(-clip, clip)


def skin_reading(
    force: torch.Tensor,  # (N, B) |F| in N
    noise_std: float,
    threshold: float,
    saturation: float,
    levels: int,
) -> torch.Tensor:
    """A coarse skin: F + N(0, noise_std); 0 under threshold; else ceil(F / saturation x levels) / levels, at most 1."""
    f = force
    if noise_std > 0:
        f = f + torch.randn_like(f) * noise_std
    lvl = torch.ceil(f.clamp(0.0, saturation) / saturation * levels).clamp(1, levels)
    lvl = torch.where(f < threshold, torch.zeros_like(lvl), lvl)
    return lvl / levels


def force_clean(force: torch.Tensor, saturation: float) -> torch.Tensor:
    """The critic's: F / saturation in [0, 1]."""
    return (force / saturation).clamp(0.0, 1.0)


def hand_canonical_indices(joint_names_canonical, hand_joint_names) -> list[int]:
    """Positions of the hand's joints in the policy's (canonical) order."""
    hand = set(hand_joint_names)
    return [i for i, n in enumerate(joint_names_canonical) if n in hand]


def num_touch_bodies(num_fingertips: int) -> int:
    """The fingertips and the palm."""
    return int(num_fingertips) + 1


# ----------------------------------------------------------------------------
# Isaac side (imports Isaac Lab / pxr lazily)
# ----------------------------------------------------------------------------


def touch_body_names(env) -> tuple[str, ...]:
    spec = env.robot_spec
    return tuple(spec.fingertip_link_names) + (spec.palm_body_name,)


def mark_contact_report_bodies(usd_path: str, body_names) -> list[str]:
    """Apply PhysxContactReportAPI (threshold 0) to the named rigid bodies of the robot's baked USD (a per-launch
    temp copy), before it is spawned, so only those bodies report contacts. Lane CE's function, copied unchanged."""
    from pxr import PhysxSchema, Usd, UsdPhysics

    stage = Usd.Stage.Open(usd_path)
    wanted = set(body_names)
    found = []
    for prim in stage.Traverse():
        if prim.GetName() in wanted and prim.HasAPI(UsdPhysics.RigidBodyAPI):
            api = PhysxSchema.PhysxContactReportAPI.Apply(prim)
            api.CreateThresholdAttr().Set(0.0)
            found.append(prim.GetPath().pathString)
    names_found = sorted(p.rsplit("/", 1)[-1] for p in found)
    if names_found != sorted(wanted):
        raise RuntimeError(f"touch_obs: rigid bodies {sorted(wanted)} expected in {usd_path}, found {found}")
    stage.GetRootLayer().Save()
    return found


def _relative_rigid_body_path(root_path: str, name: str | None = None) -> str:
    """Path, relative to root_path (in env_0), of the rigid body named name (or the only one under it). Lane CE's."""
    from isaaclab.sim.utils import get_current_stage
    from pxr import Usd, UsdPhysics

    stage = get_current_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f"touch_obs: no prim at {root_path}")
    hits = []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (name is None or prim.GetName() == name):
            hits.append(prim.GetPath().pathString)
    if len(hits) != 1:
        raise RuntimeError(f"touch_obs: expected one rigid body {name or ''} under {root_path}, got {hits}")
    return hits[0][len(root_path):]


def add_touch_sensors(env) -> None:
    """One ContactSensor per touch body, filtered to the block (lane CE's add_contact_sensors, own names)."""
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    obj_rel = _relative_rigid_body_path("/World/envs/env_0/Object")
    obj_expr = "/World/envs/env_.*/Object" + obj_rel
    env._to_sensors = []
    paths = []
    for name in touch_body_names(env):
        rel = _relative_rigid_body_path("/World/envs/env_0/Robot", name)
        cfg = ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot" + rel,
            filter_prim_paths_expr=[obj_expr],
            track_contact_points=False,
            update_period=0.0,
            history_length=0,
        )
        sensor = ContactSensor(cfg)
        env.scene.sensors[f"to_{name}"] = sensor
        env._to_sensors.append(sensor)
        paths.append(cfg.prim_path)
    print(f"[touch_obs] contact sensors on {paths}, filtered to {obj_expr}", flush=True)


def allocate_touch_obs(env) -> None:
    """Buffers and per-joint constants; after allocate_state_buffers (needs env._perm_lab_to_canon)."""
    cfg = env.cfg.touch_obs
    N, dev = env.num_envs, env.device
    spec = env.robot_spec
    env._to_effort_on = bool(cfg.effort)
    env._to_contact_on = bool(cfg.contact)
    if env._to_effort_on:
        if spec.hand_effort_limit is None:
            raise ValueError(f"touch_obs.effort needs {spec.name}'s hand_effort_limit (the clip and the scale)")
        canon = spec.joint_names_canonical
        idx = hand_canonical_indices(canon, spec.hand_joint_names)
        names = [canon[i] for i in idx]
        env._to_hand_lab_ids = env._perm_lab_to_canon[torch.tensor(idx, device=dev, dtype=torch.long)]
        f32 = dict(device=dev, dtype=torch.float32)
        env._to_kp = torch.tensor([spec.hand_stiffness[n] for n in names], **f32)
        env._to_kd = torch.tensor([spec.hand_damping[n] for n in names], **f32)
        env._to_tau_max = torch.tensor([spec.hand_effort_limit[n] for n in names], **f32)
        env._to_effort_gain = torch.ones((N, len(idx)), **f32)
        print(f"[touch_obs] effort on: {len(idx)} hand joints {names}, kp {env._to_kp[0].item()}, "
              f"kd {env._to_kd[0].item()}, tau_max {env._to_tau_max[0].item()} N m", flush=True)
    if env._to_contact_on:
        print(f"[touch_obs] contact on: bodies {touch_body_names(env)}, threshold {cfg.contact_threshold_n} N, "
              f"saturation {cfg.contact_saturation_n} N, {cfg.contact_levels} levels, noise {cfg.contact_noise_n} N",
              flush=True)


def reset_touch_obs(env, env_ids: torch.Tensor) -> None:
    if getattr(env, "_to_effort_on", False):
        cfg = env.cfg.touch_obs
        g = env._to_effort_gain
        g[env_ids] = torch.empty((len(env_ids), g.shape[1]), device=g.device).uniform_(
            float(cfg.effort_gain_lo), float(cfg.effort_gain_hi)
        )


@torch.no_grad()
def touch_observations(env) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """(clean fields for the critic, noisy fields for the actor)."""
    cfg = env.cfg.touch_obs
    # 0 at an episode's first step: Play zeroes episode_length_buf at each goal too, so their rule (obs_utils'
    # _episode_start): the counter at 0 and no goal reached yet.
    start = (env.episode_length_buf == 0) & (env._successes == 0)
    fresh = (~start).float().unsqueeze(-1)
    clean: dict[str, torch.Tensor] = {}
    noisy: dict[str, torch.Tensor] = {}
    if getattr(env, "_to_effort_on", False):
        ids = env._to_hand_lab_ids
        d = env.robot.data
        tau = drive_effort(
            d.joint_pos_target[:, ids], d.joint_pos[:, ids], d.joint_vel[:, ids],
            env._to_kp, env._to_kd, env._to_tau_max,
        )
        e = tau / env._to_tau_max * fresh
        env._to_last_effort = e
        clean["hand_effort"] = e
        noisy["hand_effort"] = effort_reading(
            e, env._to_effort_gain, float(cfg.effort_noise_std), float(cfg.effort_clip)
        ) * fresh
    if getattr(env, "_to_contact_on", False):
        f = torch.stack([s.data.force_matrix_w[:, 0, 0, :].norm(dim=-1) for s in env._to_sensors], dim=1)
        f = f * fresh
        env._to_last_force = f
        sat = float(cfg.contact_saturation_n)
        clean["touch_force"] = force_clean(f, sat)
        noisy["touch_force"] = skin_reading(
            f, float(cfg.contact_noise_n), float(cfg.contact_threshold_n), sat, int(cfg.contact_levels)
        ) * fresh
    return clean, noisy


__all__ = [
    "drive_effort",
    "effort_reading",
    "skin_reading",
    "force_clean",
    "hand_canonical_indices",
    "num_touch_bodies",
    "touch_body_names",
    "mark_contact_report_bodies",
    "add_touch_sensors",
    "allocate_touch_obs",
    "reset_touch_obs",
    "touch_observations",
]
