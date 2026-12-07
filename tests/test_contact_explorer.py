"""Kit-free checks of lane CE's contact-novelty bonus (isaacsimenvs/tasks/play/utils/contact_explorer.py):
the region mapping on a block, the block frame under rotation (wxyz), the situations, the shared counter, the
novelty, the running-max bonus and the gate.

Needs torch only (no Isaac): the module's Isaac imports are inside its Isaac-side functions.

    python -m pytest tests/test_contact_explorer.py      (or: python tests/test_contact_explorer.py)
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "contact_explorer", ROOT / "isaacsimenvs/tasks/play/utils/contact_explorer.py"
)
ce = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ce)

G = 3
HALF = torch.tensor([0.08, 0.025, 0.02])  # a 160 x 50 x 40 mm block


def _region(face: int, row: int, col: int) -> int:
    return face * G * G + row * G + col


def test_face_centres_and_cells():
    # the centre of each face -> its middle cell; faces 0..5 = -x, +x, -y, +y, -z, +z
    for axis in range(3):
        for sign, face in ((-1.0, 2 * axis), (1.0, 2 * axis + 1)):
            p = torch.zeros(3)
            p[axis] = sign * HALF[axis]
            assert int(ce.face_grid_region(p, HALF, G)) == _region(face, 1, 1)
    # +z face (5): rows from x, columns from y
    p = torch.tensor([-0.07, 0.02, 0.02])  # x near -end, y near +side
    assert int(ce.face_grid_region(p, HALF, G)) == _region(5, 0, 2)
    p = torch.tensor([0.079, -0.024, 0.02])
    assert int(ce.face_grid_region(p, HALF, G)) == _region(5, 2, 0)
    # -x end face (0): rows from y, columns from z
    p = torch.tensor([-0.08, -0.02, 0.015])
    assert int(ce.face_grid_region(p, HALF, G)) == _region(0, 0, 2)


def test_off_surface_points_keep_their_face():
    # 3 mm outside and 3 mm inside the +y face, near its middle: still +y (face 3), middle cell
    for y in (0.028, 0.022):
        assert int(ce.face_grid_region(torch.tensor([0.0, y, 0.0]), HALF, G)) == _region(3, 1, 1)
    # beyond the face's edge (x past the end, on the top): the top face wins only while z/h is the largest
    assert int(ce.face_grid_region(torch.tensor([0.07, 0.0, 0.021]), HALF, G)) == _region(5, 2, 1)


def test_regions_cover_the_range():
    torch.manual_seed(0)
    p = (torch.rand(20000, 3) * 2 - 1) * HALF * 1.1
    r = ce.face_grid_region(p, HALF.expand(20000, 3), G)
    assert int(r.min()) >= 0 and int(r.max()) < ce.num_regions(G)
    assert len(torch.unique(r)) == ce.num_regions(G)


def test_block_frame_rotation_wxyz():
    # the block turned 90 deg about world z: its +x face points along world +y
    c, s = math.cos(math.pi / 4), math.sin(math.pi / 4)
    quat = torch.tensor([[c, 0.0, 0.0, s]])  # (w, x, y, z)
    pos = torch.tensor([[0.1, 0.5, 0.6]])
    centre = torch.tensor([[0.0, 0.0, 0.0]])
    p_world = pos.unsqueeze(1) + torch.tensor([[[0.0, 0.08, 0.0]]])  # world +y, 8 cm out = the block's +x end
    p_loc = ce.to_block_frame(p_world, pos, quat, centre)
    assert torch.allclose(p_loc, torch.tensor([[[0.08, 0.0, 0.0]]]), atol=1e-6)
    assert int(ce.face_grid_region(p_loc, HALF.expand(1, 1, 3), G)) == _region(1, 1, 1)
    # a box centre offset in the body frame is removed
    p_loc2 = ce.to_block_frame(p_world, pos, quat, torch.tensor([[0.01, 0.0, 0.0]]))
    assert torch.allclose(p_loc2, torch.tensor([[[0.07, 0.0, 0.0]]]), atol=1e-6)


def test_quat_angle():
    q0 = torch.tensor([1.0, 0.0, 0.0, 0.0])
    a = math.radians(60)
    q1 = torch.tensor([math.cos(a / 2), math.sin(a / 2), 0.0, 0.0])
    assert abs(float(ce.quat_angle_wxyz(q0, q1)) - a) < 1e-5
    assert abs(float(ce.quat_angle_wxyz(q1, -q1))) < 1e-3  # q and -q: the same rotation


def test_situations():
    lifted = torch.tensor([False, False, True, True, True, False])
    near = torch.tensor([False, True, False, False, True, True])
    rot = torch.tensor([0.1, 1.0, 0.1, 1.0, 1.0, 0.1])
    s = ce.situation_index(lifted, near, rot, math.radians(45))
    # on the table (near ignored), lifted, near the goal; x2 + (rot > 45 deg)
    assert s.tolist() == [0, 1, 2, 3, 5, 0]
    assert ce.NUM_SITUATIONS == 6


def test_counter_shared_and_per_env():
    n_env, L, K = 4, 5, ce.num_regions(G)
    counter = ce.ContactCounter(ce.NUM_SITUATIONS, L, K, n_env, "cpu")
    sit = torch.tensor([1, 1, 3, 1])
    region = torch.zeros((n_env, L), dtype=torch.long)
    region[:, 0] = 7
    valid = torch.zeros((n_env, L), dtype=torch.bool)
    valid[0, 0] = valid[1, 0] = True        # two envs, same cell (situation 1, body 0, region 7)
    valid[2, 0] = True                      # situation 3: another cell
    counter.add(sit, valid, region)
    assert int(counter.counts[1, 0, 7]) == 2 and int(counter.counts[3, 0, 7]) == 1
    assert int(counter.counts.sum()) == 3   # env 3 not valid: not counted
    v = counter.visits_per_env(sit, region)
    assert abs(float(v[3, 0]) - 0.5) < 1e-6   # env 3 reads the shared count: 2 visits / 4 envs
    assert int(counter.cells_visited()) == 2


def test_novelty_and_running_max_bonus():
    q = ce.novelty(torch.tensor([[0.0, 3.0]]))
    assert torch.allclose(q, torch.tensor([[1.0, 0.5]]))
    contact = torch.tensor([[True, True], [True, False]])
    gate = torch.tensor([True, False])
    qq = torch.tensor([[1.0, 0.5], [1.0, 1.0]])
    run_max = torch.zeros((2, 2))
    bonus, run_max = ce.running_max_bonus(qq, contact, gate, run_max, scale=100.0)
    assert torch.allclose(bonus, torch.tensor([75.0, 0.0]))         # mean(1.0, 0.5) * 100; env 1 gated off
    assert torch.allclose(run_max, torch.tensor([[1.0, 0.5], [0.0, 0.0]]))
    # the same contacts again: nothing new this episode, no bonus
    bonus, run_max = ce.running_max_bonus(qq, contact, gate, run_max, scale=100.0)
    assert torch.allclose(bonus, torch.zeros(2))
    # body 1 finds a newer cell (q 0.9 > 0.5): only the improvement pays
    bonus, run_max = ce.running_max_bonus(torch.tensor([[0.2, 0.9], [1.0, 1.0]]), contact, gate, run_max, 100.0)
    assert torch.allclose(bonus, torch.tensor([20.0, 0.0]))         # (0 + 0.4) / 2 * 100
    # whatever the path, one episode pays at most scale x mean of the best q: here 100 * (1.0 + 0.9) / 2 = 95 in all


def test_mark_seen():
    seen = torch.zeros((2, 3, 4), dtype=torch.bool)
    region = torch.tensor([[1, 1, 3], [0, 2, 2]])
    hit = torch.tensor([[True, False, True], [False, False, True]])
    ce.mark_seen(seen, hit, region)
    ce.mark_seen(seen, hit, region)  # idempotent
    assert seen.sum().item() == 3
    assert seen[0, 0, 1] and seen[0, 2, 3] and seen[1, 2, 2] and not seen[0, 1, 1]


if __name__ == "__main__":
    n = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            n += 1
            print(f"ok {name}")
    print(f"{n} passed")
