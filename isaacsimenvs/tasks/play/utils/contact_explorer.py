"""ContactExplorer's contact-novelty bonus for Play (Play2Perfect-LEAP, lane CE).

An optional reward term, off by default (``PlayEnvCfg.contact_explorer.enabled = False``: no sensor is made and
nothing in Play changes). It follows ContactExplorer (arXiv 2603.10971; code github.com/ruoyiqiao/ContactExplorer
@0cc4988, ``src/tasks/curiosity_reward_manager.py``, ``state_feature_bank.py``), adapted to Play's blocks:

* a cell = (situation, body, region): 6 situations (on the table / lifted / near the goal, x the rotation still
  needed <= or > ``rot_threshold_deg``), 5 bodies (the 4 fingertips + the palm), 6 faces x ``grid`` x ``grid``
  regions in the block's own frame, scaled by its half-sizes;
* a contact = the body-block force from a contact sensor filtered to the block > ``force_threshold`` N, located at
  the pair's mean contact point (the body's pad or palm centre when PhysX gives no point);
* one counter for all envs (theirs is shared too), read in visits per env (total / num_envs);
* novelty q = 1 / sqrt(1 + n), counted before it is read (theirs);
* bonus = scale x mean over bodies of [q - the body's best q this episode]+ (their "global" running max), so at
  most ``scale`` per episode;
* the gate: only while Play's ``lifted`` latch is on (``gate="lifted"``) or always (``gate="none"``); counting and
  the running max follow the gate, as theirs.

The pure-torch part (top of the file) has no Isaac import: ``tests/test_contact_explorer.py`` checks it Kit-free.
Every per-step op is sync-free (no host read of a GPU value).
"""

from __future__ import annotations

import math

import torch

NUM_FACES = 6
NUM_PHASES = 3  # 0 on the table (not lifted), 1 lifted, 2 lifted and near the goal
NUM_ROT_BUCKETS = 2  # rotation to the goal <= threshold, > threshold
NUM_SITUATIONS = NUM_PHASES * NUM_ROT_BUCKETS

# For each face axis, the two other axes in increasing order (the grid's row and column).
_OTHER_AXES = ((1, 2), (0, 2), (0, 1))


# ----------------------------------------------------------------------------
# Pure torch (Kit-free)
# ----------------------------------------------------------------------------


def num_regions(grid: int) -> int:
    return NUM_FACES * grid * grid


def quat_apply_inverse_wxyz(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by the inverse of the unit quaternion q (w, x, y, z); q (..., 4), v (..., 3)."""
    w = q[..., :1]
    xyz = -q[..., 1:]  # the conjugate
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def to_block_frame(
    points_w: torch.Tensor,       # (N, L, 3) world
    obj_pos_w: torch.Tensor,      # (N, 3)
    obj_quat_wxyz: torch.Tensor,  # (N, 4)
    center_local: torch.Tensor,   # (N, 3) the box centre in the block's body frame
) -> torch.Tensor:
    """Points in the block's own frame, relative to its box centre: (N, L, 3)."""
    rel = points_w - obj_pos_w.unsqueeze(1)
    q = obj_quat_wxyz.unsqueeze(1).expand(-1, rel.shape[1], -1)
    return quat_apply_inverse_wxyz(q, rel) - center_local.unsqueeze(1)


def face_grid_region(p_local: torch.Tensor, half: torch.Tensor, grid: int) -> torch.Tensor:
    """Region index in [0, 6 * grid * grid) of points p_local (..., 3) on a box of half-sizes half (..., 3).

    The face is the axis whose coordinate is largest relative to the half-size, with its sign
    (faces 0..5 = -x, +x, -y, +y, -z, +z); the grid cell comes from the two other coordinates, each scaled to
    [-1, 1] and clamped, row = the lower axis. A point off the surface maps to the face it is beyond, so a
    point a few mm out or in still lands on the right face.
    """
    u = p_local / half
    axis = u.abs().argmax(dim=-1)                                     # (...)
    positive = torch.gather(u, -1, axis.unsqueeze(-1)).squeeze(-1) >= 0
    face = axis * 2 + positive.long()
    other = torch.tensor(_OTHER_AXES, device=p_local.device, dtype=torch.long)[axis]  # (..., 2)
    c = torch.gather(u, -1, other).clamp(-1.0, 1.0)
    cell = torch.floor((c + 1.0) * 0.5 * grid).long().clamp(0, grid - 1)
    return face * grid * grid + cell[..., 0] * grid + cell[..., 1]


def quat_angle_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Angle (rad, in [0, pi]) of the rotation between unit quaternions q1 and q2, (..., 4)."""
    d = (q1 * q2).sum(dim=-1).abs().clamp(max=1.0)
    return 2.0 * torch.acos(d)


def situation_index(
    lifted: torch.Tensor,      # (N,) bool
    near_goal: torch.Tensor,   # (N,) bool
    rot_err: torch.Tensor,     # (N,) rad
    rot_threshold: float,      # rad
) -> torch.Tensor:
    """(N,) long in [0, 6): phase (0 on the table, 1 lifted, 2 lifted and near the goal) x 2 + (rot_err > threshold)."""
    phase = lifted.long() + (lifted & near_goal).long()
    return phase * NUM_ROT_BUCKETS + (rot_err > rot_threshold).long()


class ContactCounter:
    """counts[S, L, K] shared by all envs (exact int64), read in visits per env."""

    def __init__(self, num_situations: int, num_bodies: int, num_regions_: int, num_envs: int, device) -> None:
        self.S, self.L, self.K = int(num_situations), int(num_bodies), int(num_regions_)
        self.num_envs = int(num_envs)
        self.counts = torch.zeros((self.S, self.L, self.K), dtype=torch.long, device=device)

    @torch.no_grad()
    def add(self, situation: torch.Tensor, valid: torch.Tensor, region: torch.Tensor) -> None:
        """Add one visit per valid (env, body): situation (N,), valid (N, L) bool, region (N, L)."""
        li = torch.arange(region.shape[1], device=region.device).unsqueeze(0)
        lin = (situation.unsqueeze(1) * self.L + li) * self.K + region
        self.counts.view(-1).index_add_(0, lin.reshape(-1), valid.reshape(-1).long())

    @torch.no_grad()
    def visits_per_env(self, situation: torch.Tensor, region: torch.Tensor) -> torch.Tensor:
        """(N, L) float: the counts of each (env, body)'s cell divided by num_envs."""
        li = torch.arange(region.shape[1], device=region.device).unsqueeze(0).expand_as(region)
        c = self.counts[situation.unsqueeze(1).expand_as(region), li, region]
        return (c.double() / self.num_envs).float()

    def cells_visited(self) -> torch.Tensor:
        return (self.counts > 0).sum()


def novelty(visits_per_env: torch.Tensor) -> torch.Tensor:
    """q = 1 / sqrt(1 + n)."""
    return torch.rsqrt(1.0 + visits_per_env)


def running_max_bonus(
    q: torch.Tensor,        # (N, L) novelty of each body's cell
    contact: torch.Tensor,  # (N, L) bool
    gate: torch.Tensor,     # (N,) bool
    run_max: torch.Tensor,  # (N, L) best q this episode
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Their 'global' running max: bonus = scale * mean_L [q - run_max]+ where gated; run_max updated where gated."""
    qc = torch.where(contact, q, torch.zeros_like(q))
    delta = (qc - run_max).clamp(min=0.0)
    bonus = torch.where(gate, delta.mean(dim=1), torch.zeros_like(delta[:, 0])) * scale
    new_max = torch.where(gate.unsqueeze(1), torch.maximum(run_max, qc), run_max)
    return bonus, new_max


def mark_seen(seen: torch.Tensor, hit: torch.Tensor, region: torch.Tensor) -> None:
    """seen (N, L, K) |= one-hot of region (N, L) where hit (N, L); in place."""
    N, L, K = seen.shape
    idx = torch.arange(L, device=region.device).unsqueeze(0) * K + region
    mark = torch.zeros((N, L * K), dtype=torch.bool, device=seen.device)
    mark.scatter_(1, idx, hit)  # each (env, body) writes inside its own block of K: no clash
    seen |= mark.view(N, L, K)


# ----------------------------------------------------------------------------
# Isaac side (imports Isaac Lab / pxr lazily)
# ----------------------------------------------------------------------------


def ce_body_names(env) -> tuple[str, ...]:
    spec = env.robot_spec
    names = tuple(spec.fingertip_link_names)
    if env.cfg.contact_explorer.include_palm:
        names = names + (spec.palm_body_name,)
    return names


def mark_contact_report_bodies(usd_path: str, body_names) -> list[str]:
    """Apply PhysxContactReportAPI (threshold 0) to the named rigid bodies of the robot's baked USD, before it is
    spawned, so only those bodies report contacts (Isaac Lab's activate_contact_sensors would mark every body)."""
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
        raise RuntimeError(f"contact_explorer: rigid bodies {sorted(wanted)} expected in {usd_path}, found {found}")
    stage.GetRootLayer().Save()
    return found


def _relative_rigid_body_path(root_path: str, name: str | None = None) -> str:
    """Path, relative to root_path (in env_0), of the rigid body named name (or the only one under it)."""
    from isaaclab.sim.utils import get_current_stage
    from pxr import Usd, UsdPhysics

    stage = get_current_stage()
    root = stage.GetPrimAtPath(root_path)
    if not root.IsValid():
        raise RuntimeError(f"contact_explorer: no prim at {root_path}")
    hits = []
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and (name is None or prim.GetName() == name):
            hits.append(prim.GetPath().pathString)
    if len(hits) != 1:
        raise RuntimeError(f"contact_explorer: expected one rigid body {name or ''} under {root_path}, got {hits}")
    return hits[0][len(root_path):]  # "" or "/<child>..."


def add_contact_sensors(env) -> None:
    """One ContactSensor per CE body, filtered to the block (Isaac Lab's filtered contacts need one body per sensor)."""
    from isaaclab.sensors import ContactSensor, ContactSensorCfg

    ce = env.cfg.contact_explorer
    obj_rel = _relative_rigid_body_path("/World/envs/env_0/Object")
    obj_expr = "/World/envs/env_.*/Object" + obj_rel
    env._ce_sensors = []
    env._ce_body_paths = []
    for name in ce_body_names(env):
        rel = _relative_rigid_body_path("/World/envs/env_0/Robot", name)
        cfg = ContactSensorCfg(
            prim_path="/World/envs/env_.*/Robot" + rel,
            filter_prim_paths_expr=[obj_expr],
            track_contact_points=True,
            max_contact_data_count_per_prim=int(ce.max_contact_points),
            update_period=0.0,
            history_length=0,
        )
        sensor = ContactSensor(cfg)
        env.scene.sensors[f"ce_{name}"] = sensor
        env._ce_sensors.append(sensor)
        env._ce_body_paths.append(cfg.prim_path)
    env._ce_object_expr = obj_expr
    print(f"[contact_explorer] sensors on {env._ce_body_paths}, filtered to {obj_expr}", flush=True)


def allocate_contact_explorer(env) -> None:
    ce = env.cfg.contact_explorer
    N, dev = env.num_envs, env.device
    names = ce_body_names(env)
    L, K = len(names), num_regions(int(ce.grid))
    env._ce_num_bodies, env._ce_num_regions = L, K
    env._ce_counter = ContactCounter(NUM_SITUATIONS, L, K, N, dev)
    env._ce_run_max = torch.zeros((N, L), device=dev)
    env._ce_seen_all = torch.zeros((N, L, K), dtype=torch.bool, device=dev)
    env._ce_seen_lifted = torch.zeros((N, L, K), dtype=torch.bool, device=dev)
    corners = env._object_collision_corners  # (N, 16, 3) in the block's body frame
    lo, hi = corners.min(dim=1).values, corners.max(dim=1).values
    env._ce_box_center = (0.5 * (lo + hi)).float().to(dev)
    env._ce_box_half = (0.5 * (hi - lo)).clamp(min=1e-4).float().to(dev)
    # Reference points for a contact PhysX gives no point for: the tip pads and the palm centre.
    spec = env.robot_spec
    pads = dict(zip(spec.fingertip_link_names, spec.fingertip_offsets))
    env._ce_body_ids = env.robot.find_bodies(list(names), preserve_order=True)[0]
    env._ce_ref_offsets = torch.tensor(
        [pads[n] if n in pads else spec.palm_center_offset for n in names], device=dev, dtype=torch.float32
    )
    env._ce_fallback_points = torch.zeros((), dtype=torch.long, device=dev)
    env._ce_contact_points = torch.zeros((), dtype=torch.long, device=dev)
    env._ce_final = {}
    print(f"[contact_explorer] on: bodies {names}, {NUM_SITUATIONS} x {L} x {K} = {NUM_SITUATIONS * L * K} cells, "
          f"scale {ce.scale}, gate {ce.gate}", flush=True)


def reset_contact_explorer(env, env_ids: torch.Tensor) -> None:
    env._ce_run_max[env_ids] = 0.0
    env._ce_seen_all[env_ids] = False
    env._ce_seen_lifted[env_ids] = False


@torch.no_grad()
def compute_contact_bonus(env) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """(bonus (N,), per-step reward terms); also sets env._ce_final (per-episode values for the logger)."""
    from .obs_utils import _apply_local_offset

    ce = env.cfg.contact_explorer
    N, L = env.num_envs, env._ce_num_bodies

    # Contacts: filtered force and mean contact point per body (N, L).
    forces = torch.stack([s.data.force_matrix_w[:, 0, 0, :] for s in env._ce_sensors], dim=1)   # (N, L, 3)
    points = torch.stack([s.data.contact_pos_w[:, 0, 0, :] for s in env._ce_sensors], dim=1)    # (N, L, 3)
    contact = forces.norm(dim=-1) > float(ce.force_threshold)

    body_state = env.robot.data.body_state_w[:, env._ce_body_ids, :]
    ref_w = _apply_local_offset(body_state[..., 0:3], body_state[..., 3:7], env._ce_ref_offsets, (N, L))
    no_point = ~torch.isfinite(points).all(dim=-1)
    points = torch.where(no_point.unsqueeze(-1), ref_w, points)
    env._ce_contact_points += contact.sum()
    env._ce_fallback_points += (contact & no_point).sum()

    obj_quat = env.object.data.root_quat_w
    p_local = to_block_frame(points, env.object.data.root_pos_w, obj_quat, env._ce_box_center)
    region = face_grid_region(p_local, env._ce_box_half.unsqueeze(1), int(ce.grid))            # (N, L)

    rot_err = quat_angle_wxyz(obj_quat, env.goal_viz.data.root_quat_w)
    lifted = env._lifted_object.bool()
    near_goal = lifted & (env._keypoints_max_dist <= float(ce.near_goal_m))
    situation = situation_index(lifted, near_goal, rot_err, math.radians(float(ce.rot_threshold_deg)))

    if ce.gate == "lifted":
        gate = lifted
    elif ce.gate == "none":
        gate = torch.ones_like(lifted)
    else:
        raise ValueError(f"contact_explorer.gate {ce.gate!r}: 'lifted' or 'none'")
    valid = contact & gate.unsqueeze(1)

    env._ce_counter.add(situation, valid, region)                     # counted before read (theirs)
    q = novelty(env._ce_counter.visits_per_env(situation, region))
    bonus, env._ce_run_max = running_max_bonus(q, contact, gate, env._ce_run_max, float(ce.scale))

    mark_seen(env._ce_seen_all, contact, region)
    lifted_contact = contact & lifted.unsqueeze(1)
    mark_seen(env._ce_seen_lifted, lifted_contact, region)

    cells = env._ce_counter.cells_visited().float()
    fb = env._ce_fallback_points.float() / env._ce_contact_points.clamp(min=1).float()
    env._ce_final = {
        "ce_distinct_all": env._ce_seen_all.sum(dim=(1, 2)).float(),
        "ce_distinct_lifted": env._ce_seen_lifted.sum(dim=(1, 2)).float(),
        "ce_lifted": lifted.float(),
        "ce_cells_visited": cells.expand(N).clone(),
        "ce_point_fallback_frac": fb.expand(N).clone(),
    }
    terms = {
        "ce_bonus_rew": bonus,
        "ce_body_contacts": contact.sum(dim=1).float(),
        "ce_body_contacts_lifted": lifted_contact.sum(dim=1).float(),
    }
    return bonus, terms


__all__ = [
    "NUM_SITUATIONS",
    "num_regions",
    "quat_apply_inverse_wxyz",
    "to_block_frame",
    "face_grid_region",
    "quat_angle_wxyz",
    "situation_index",
    "ContactCounter",
    "novelty",
    "running_max_bonus",
    "mark_seen",
    "mark_contact_report_bodies",
    "add_contact_sensors",
    "allocate_contact_explorer",
    "reset_contact_explorer",
    "compute_contact_bonus",
]
