"""Kit-free checks of decision 20's box symmetry (isaacsimenvs/tasks/play/utils/box_symmetry.py; torch only).

    python tests/test_box_symmetry.py      (or pytest)
"""
import importlib.util
import math
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("box_symmetry", ROOT / "isaacsimenvs/tasks/play/utils/box_symmetry.py")
bs = importlib.util.module_from_spec(_spec)
sys.modules["box_symmetry"] = bs
_spec.loader.exec_module(bs)

CORNERS = torch.tensor([(1, 1, 1), (1, 1, -1), (-1, -1, 1), (-1, -1, -1)], dtype=torch.float64)  # obs_utils.KEYPOINT_CORNERS
FIXED = torch.tensor((0.141, 0.03025, 0.0271), dtype=torch.float64)  # RewardCfg.fixed_size
KP = (CORNERS * 0.5 * 1.5 * FIXED).unsqueeze(0)  # the reward's fixed-size keypoints (keypoint_scale 1.5)


def rand_quat(n, g):
    q = torch.randn(n, 4, generator=g, dtype=torch.float64)
    return q / q.norm(dim=-1, keepdim=True)


def kp_dist(op, orot, gp, grot, kp):
    return torch.norm(bs.keypoints(op, orot, kp) - bs.keypoints(gp, grot, kp), dim=-1).max(dim=-1).values


def angle_deg(a, b):  # the rotation angle between two unit quaternions
    dot = (a * b).sum(-1).abs().clamp(max=1.0)
    return torch.rad2deg(2 * torch.acos(dot))


def test_half_turns_score_zero_with_the_option_and_their_old_distance_without():
    g = torch.Generator().manual_seed(0)
    n = 2000
    kp = KP.expand(n, -1, -1)
    goal_rot, goal_pos = rand_quat(n, g), torch.randn(n, 3, generator=g, dtype=torch.float64) * 0.1
    on, off = torch.ones(n, dtype=torch.bool), None
    for q in bs.BOX_HALF_TURNS:
        obj_rot = bs.quat_mul(goal_rot, torch.tensor(q, dtype=torch.float64).expand(n, 4))
        old = kp_dist(goal_pos, obj_rot, goal_pos, goal_rot, kp)
        near = bs.nearest_goal_rot(goal_pos, obj_rot, goal_pos, goal_rot, kp, on)
        assert kp_dist(goal_pos, obj_rot, goal_pos, near, kp).max() < 1e-9
        unchanged = bs.nearest_goal_rot(goal_pos, obj_rot, goal_pos, goal_rot, kp, off)
        assert torch.equal(unchanged, goal_rot)
        assert torch.allclose(kp_dist(goal_pos, obj_rot, goal_pos, unchanged, kp), old)
        if q != bs.BOX_HALF_TURNS[0]:
            assert old.min() > 0.02  # a half-turn is far by the index-wise keypoints (at least the box's short sides)
    # mask: only the masked envs change
    obj_rot = bs.quat_mul(goal_rot, torch.tensor(bs.BOX_HALF_TURNS[3], dtype=torch.float64).expand(n, 4))
    m = torch.arange(n) % 2 == 0
    near = bs.nearest_goal_rot(goal_pos, obj_rot, goal_pos, goal_rot, kp, m)
    assert torch.equal(near[~m], goal_rot[~m])
    assert kp_dist(goal_pos[m], obj_rot[m], goal_pos[m], near[m], kp[m]).max() < 1e-9


def test_random_orientations_give_the_reviews_75_degrees():
    """The review's symmetry_stats.py: the turn to a random goal is 126.5 deg on average with the one pose, 75.1 with the
    nearest of the 4 by angle. The env picks the nearest by its own keypoint distance instead (the reward and success
    then use the smallest of the 4 goals' distances): the same pose at a goal, but by the long axis's weight the turn to
    the picked pose averages about 91 deg. Checked: the review's two figures, and that the env's pick is always the
    smallest keypoint distance of the 4 and never farther than the one pose."""
    g = torch.Generator().manual_seed(1)
    n = 200_000
    kp = KP.expand(n, -1, -1)
    obj_rot = torch.tensor((1.0, 0.0, 0.0, 0.0), dtype=torch.float64).expand(n, 4)
    goal_rot, pos = rand_quat(n, g), torch.zeros(n, 3, dtype=torch.float64)
    plain = angle_deg(obj_rot, goal_rot).mean().item()
    near = bs.nearest_goal_rot(pos, obj_rot, pos, goal_rot, kp, torch.ones(n, dtype=torch.bool))
    nearest_kp = angle_deg(obj_rot, near).mean().item()
    nearest_angle = torch.stack([angle_deg(obj_rot, bs.quat_mul(goal_rot, torch.tensor(q, dtype=torch.float64).expand(n, 4)))
                                 for q in bs.BOX_HALF_TURNS], 1).min(1).values.mean().item()
    print(f"mean turn: one pose {plain:.1f} deg, nearest of 4 by angle {nearest_angle:.1f}, by keypoint distance {nearest_kp:.1f}")
    assert abs(plain - 126.5) < 0.5 and abs(nearest_angle - 75.1) < 0.5
    d4 = torch.stack([kp_dist(pos, obj_rot, pos, bs.quat_mul(goal_rot, torch.tensor(q, dtype=torch.float64).expand(n, 4)), kp)
                      for q in bs.BOX_HALF_TURNS], 1)
    d_near = kp_dist(pos, obj_rot, pos, near, kp)
    assert torch.allclose(d_near, d4.min(1).values)
    assert bool((d_near <= kp_dist(pos, obj_rot, pos, goal_rot, kp) + 1e-12).all())
    assert nearest_angle < nearest_kp < plain


def test_plain_boxes():
    root = ROOT / "assets/urdf"
    assert bs.is_plain_box(str(root / "peg_in_hole_big/bigpeg/bigpeg.urdf"))
    assert not bs.is_plain_box(str(root / "flip_block/block/flip_block.urdf"))
    with tempfile.TemporaryDirectory() as d:
        one = Path(d) / "one.urdf"
        one.write_text('<robot name="b"><link name="b"><collision><geometry><box size="0.1 0.05 0.04"/></geometry>'
                       '</collision></link></robot>')
        two = Path(d) / "two.urdf"
        two.write_text('<robot name="h"><link name="h"><collision><geometry><box size="0.1 0.02 0.02"/></geometry>'
                       '</collision><collision><geometry><box size="0.03 0.05 0.04"/></geometry></collision></link></robot>')
        assert bs.is_plain_box(str(one)) and not bs.is_plain_box(str(two))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
