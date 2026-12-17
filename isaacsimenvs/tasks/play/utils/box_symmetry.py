"""Play2Perfect-LEAP, decision 20 (the code review, section 1.2): a plain box has 4 poses that look the same (itself and
its half-turns about its own three axes), but the goal's keypoints, compared index by index, accept only one. With the
task cfg's ``box_symmetry`` on, envs whose object is a plain box (one link, exactly one collision shape, a box: the block
set and the big peg, not the stepped flip block) take, for the keypoint distance (reward, success) and for the
``keypoints_rel_goal`` input, the nearest of the goal's 4 equal poses. Torch only (Kit-free tests:
tests/test_box_symmetry.py).
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache

import torch

#: wxyz: identity, then the half-turns about the box's own x, y and z (right-multiplied onto the goal's rotation).
BOX_HALF_TURNS = ((1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.0), (0.0, 0.0, 0.0, 1.0))


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Hamilton product of wxyz quaternions (..., 4)."""
    w1, x1, y1, z1 = a.unbind(-1)
    w2, x2, y2, z2 = b.unbind(-1)
    return torch.stack((w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2), dim=-1)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vectors v (..., 3) by unit wxyz quaternions q (..., 4) (Isaac Lab's quat_apply)."""
    w, u = q[..., :1], q[..., 1:]
    t = 2.0 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def keypoints(pos: torch.Tensor, rot: torch.Tensor, kp_offsets: torch.Tensor) -> torch.Tensor:
    """(N, K, 3) keypoints of poses (N, 3), (N, 4) wxyz with object-frame offsets (N, K, 3) (obs_utils._keypoints_world)."""
    k = kp_offsets.shape[1]
    return pos.unsqueeze(1) + quat_apply(rot.unsqueeze(1).expand(-1, k, -1), kp_offsets)


def nearest_goal_rot(obj_pos, obj_rot, goal_pos, goal_rot, kp_offsets, mask):
    """The goal's rotation, replaced where ``mask`` is true by the one of its 4 equal poses whose keypoints are nearest
    the object's (the max over keypoints, as the env's distance). mask None: the goal's rotation unchanged."""
    if mask is None:
        return goal_rot
    obj_kp = keypoints(obj_pos, obj_rot, kp_offsets)
    dists, rots = [], []
    for q in BOX_HALF_TURNS:
        r = quat_mul(goal_rot, torch.tensor(q, device=goal_rot.device, dtype=goal_rot.dtype).expand_as(goal_rot))
        dists.append(torch.norm(obj_kp - keypoints(goal_pos, r, kp_offsets), dim=-1).max(dim=-1).values)
        rots.append(r)
    k = torch.stack(dists, dim=1).argmin(dim=1)
    near = torch.stack(rots, dim=1)[torch.arange(goal_rot.shape[0], device=goal_rot.device), k]
    return torch.where(mask.unsqueeze(-1), near, goal_rot)


@lru_cache(maxsize=None)
def is_plain_box(urdf_path: str) -> bool:
    """One link whose collision is exactly one box (the procedural blocks, the big peg); not the stepped flip block."""
    links = ET.parse(str(urdf_path)).getroot().findall("link")
    if len(links) != 1:
        return False
    cols = links[0].findall("collision")
    return len(cols) == 1 and cols[0].find("geometry/box") is not None
