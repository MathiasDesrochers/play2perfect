"""Kit-free checks of lane TO's touch inputs (isaacsimenvs/tasks/play/utils/touch_obs.py and the sizes in obs_utils):
the drive effort and its clip, the actor's effort reading, the skin's levels, the hand's joints in the policy's order,
the observation sizes with each flag (Franka + LEAP), and that the KUKA + Sharpa's sizes and the default lists stay as
upstream's.

Needs torch and pytest (no Isaac): touch_obs's Isaac imports are inside its Isaac-side functions; obs_utils is loaded
as tests/test_franka_leap_spec.py loads it (its Isaac Lab imports stubbed); play_env_cfg is read as text.

    python -m pytest tests/test_touch_obs.py
"""

from __future__ import annotations

import ast
import importlib.util
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
PLAY = ROOT / "isaacsimenvs/tasks/play"
sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_franka_leap_spec as base  # noqa: E402  (loads robots and obs_utils Kit-free)

robots, obs_utils = base.robots, base.obs_utils
FL, KS = robots.FRANKA_LEAP, robots.KUKA_SHARPA

_spec = importlib.util.spec_from_file_location("touch_obs", PLAY / "utils/touch_obs.py")
to = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(to)


# --- effort --------------------------------------------------------------------------------------

def test_drive_effort_pd_and_clip():
    kp, kd, tm = torch.tensor([3.0, 3.0]), torch.tensor([0.1, 0.1]), torch.tensor([0.23, 0.23])
    q_t = torch.tensor([[0.05, 1.0]])
    q = torch.tensor([[0.0, 0.0]])
    qd = torch.tensor([[0.5, 0.0]])
    tau = to.drive_effort(q_t, q, qd, kp, kd, tm)
    assert math.isclose(tau[0, 0].item(), 3.0 * 0.05 - 0.1 * 0.5, abs_tol=1e-6)  # 0.10, inside the cap
    assert math.isclose(tau[0, 1].item(), 0.23, abs_tol=1e-6)  # 3.0 rad error: clipped at the cap
    tau_neg = to.drive_effort(-q_t, q, -qd, kp, kd, tm)
    assert math.isclose(tau_neg[0, 1].item(), -0.23, abs_tol=1e-6)
    # The cap binds at 0.077 rad of error (spec section 4: 0.23 / 3.0).
    at = to.drive_effort(torch.tensor([[0.23 / 3.0]]), torch.zeros(1, 1), torch.zeros(1, 1),
                         kp[:1], kd[:1], tm[:1])
    assert math.isclose(at.item(), 0.23, abs_tol=1e-6)


def test_effort_reading_gain_noise_clip():
    e = torch.full((4096, 16), 0.5)
    g = torch.full((4096, 16), 1.1)
    clean = to.effort_reading(e, g, 0.0, 1.5)
    assert torch.allclose(clean, torch.full_like(e, 0.55))
    torch.manual_seed(0)
    noisy = to.effort_reading(e, torch.ones_like(e), 0.03, 1.5)
    assert abs(noisy.mean().item() - 0.5) < 2e-3 and abs(noisy.std().item() - 0.03) < 2e-3
    assert to.effort_reading(torch.full((1, 1), 5.0), torch.ones(1, 1), 0.0, 1.5).item() == 1.5


# --- contact -------------------------------------------------------------------------------------

def test_skin_levels():
    f = torch.tensor([[0.0, 0.05, 0.11, 0.42, 0.44, 1.5, 2.99, 3.0, 10.0]])
    r = to.skin_reading(f, 0.0, 0.1, 3.0, 7)
    lv = (r * 7).round().long()[0].tolist()
    # under 0.1 N: 0; any touch: at least level 1; ceil(F / 3 x 7); saturates at 7.
    assert lv == [0, 0, 1, 1, 2, 4, 7, 7, 7]
    assert r.min().item() >= 0.0 and r.max().item() <= 1.0
    # Every value is one of the 8 levels.
    torch.manual_seed(0)
    r2 = to.skin_reading(torch.rand(1000, 5) * 4.0, 0.05, 0.1, 3.0, 7)
    assert torch.allclose(r2 * 7, (r2 * 7).round(), atol=1e-5)


def test_force_clean():
    assert to.force_clean(torch.tensor([[-1.0, 1.5, 6.0]]), 3.0).tolist() == [[0.0, 0.5, 1.0]]


# --- the hand's joints, the bodies, the sizes ------------------------------------------------------

def test_hand_joints_in_policy_order():
    idx = to.hand_canonical_indices(FL.joint_names_canonical, FL.hand_joint_names)
    assert idx == list(range(7, 23))  # arm first, then the 16 LEAP joints
    assert [FL.joint_names_canonical[i] for i in idx] == list(FL.joint_names_canonical[7:])
    assert set(FL.joint_names_canonical[7:]) == set(FL.hand_joint_names)
    assert FL.hand_effort_limit is not None and set(FL.hand_effort_limit.values()) == {0.23}
    assert set(FL.hand_stiffness.values()) == {3.0} and set(FL.hand_damping.values()) == {0.1}
    assert to.num_touch_bodies(FL.num_fingertips) == 5


def test_franka_leap_sizes_with_touch():
    n, f, h = FL.num_joints, FL.num_fingertips, len(FL.hand_joint_names)
    assert h == 16
    obs, state = base.PLAY_OBS, base.PLAY_STATE
    d = lambda lst: obs_utils.compute_obs_dim(lst, n, f, h)  # noqa: E731
    assert (d(obs), d(state)) == (119, 140)  # unchanged with the flags off
    assert (d(obs + ["hand_effort"]), d(state + ["hand_effort"])) == (135, 156)
    assert (d(obs + ["touch_force"]), d(state + ["touch_force"])) == (124, 145)
    both = ["hand_effort", "touch_force"]
    assert (d(obs + both), d(state + both)) == (140, 161)
    # Without the hand count given: all but the arm's 7.
    assert obs_utils.compute_obs_dim(obs + both, n, f) == 140


def test_kuka_unchanged():
    assert obs_utils.OBS_FIELD_SIZES == base.UPSTREAM_SIZES
    assert list(obs_utils.OBS_FIELD_SIZES) == list(base.UPSTREAM_SIZES)
    assert obs_utils.obs_field_sizes(KS.num_joints, KS.num_fingertips) == base.UPSTREAM_SIZES
    assert obs_utils.compute_obs_dim(base.PLAY_OBS) == 140 and obs_utils.compute_obs_dim(base.PLAY_STATE) == 162
    assert obs_utils.compute_obs_dim(base.PLAY_OBS, KS.num_joints, KS.num_fingertips,
                                     len(KS.hand_joint_names)) == 140


def _class_defaults(path: Path, cls: str) -> dict:
    tree = ast.parse(path.read_text())
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls)
    out = {}
    for st in node.body:
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
            try:
                out[st.target.id] = ast.literal_eval(st.value)
            except ValueError:
                out[st.target.id] = ast.unparse(st.value)
    return out


def test_defaults_off_and_lists_unchanged():
    cfg_py = PLAY / "play_env_cfg.py"
    t = _class_defaults(cfg_py, "TouchObsCfg")
    assert t["effort"] is False and t["contact"] is False
    assert (t["contact_threshold_n"], t["contact_saturation_n"], t["contact_levels"]) == (0.1, 3.0, 7)
    assert (t["effort_noise_std"], t["effort_gain_lo"], t["effort_gain_hi"]) == (0.03, 0.9, 1.1)
    o = _class_defaults(cfg_py, "ObsCfg")
    assert list(o["obs_list"]) == base.PLAY_OBS and list(o["state_list"]) == base.PLAY_STATE
    assert "touch_obs" in _class_defaults(cfg_py, "PlayEnvCfg")


if __name__ == "__main__":
    import pytest

    raise SystemExit(pytest.main([__file__, "-q"]))
