"""Lane TI: point lane T's helper (p2p_tools/tasks/_isaac.py) at the Franka + LEAP tasks, and at the hand's URDF named
by $TI_ROBOT_URDF (decision 13: the training ranges A or B; unset = the task config's, A), and at the Panda's base
named by $TI_ROBOT_BASE (decision 17: table or old; unset = the task config's, table). Imported by the ti/ evals.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2p_tools" / "tasks"))
import _isaac  # noqa: E402

_isaac.PLAY_TASK = "Isaacsimenvs-PlayFrankaLeap-Direct-v0"
_isaac.PA_TASK = "Isaacsimenvs-PreciseAssemblyFrankaLeap-Direct-v0"
ROBOT_URDF = os.environ.get("TI_ROBOT_URDF", "")
ROBOT_BASE = os.environ.get("TI_ROBOT_BASE", "")  # decision 17: table | old (unset: the task config's, table)
HAND_CAP = os.environ.get("TI_HAND_CAP", "")  # decision 18: the hand's torque cap (unset: the spec's 0.23)
HAND_STIFFNESS = os.environ.get("TI_HAND_STIFFNESS", "")  # decision 20 (unset: the spec's 3.0)
BOX_SYM = os.environ.get("TI_BOX_SYM", "0") == "1"  # decision 20: a plain box's goal, any of its 4 equal poses
_extra = {**({"env.assets.robot_urdf": ROBOT_URDF} if ROBOT_URDF else {}),
          **({"env.robot_base": ROBOT_BASE} if ROBOT_BASE else {}),
          **({"env.hand_effort_limit": float(HAND_CAP)} if HAND_CAP else {}),
          **({"env.hand_stiffness": float(HAND_STIFFNESS)} if HAND_STIFFNESS else {}),
          **({"env.box_symmetry": True} if BOX_SYM else {})}
_load_cfg = _isaac.load_cfg


def _load_cfg_with_urdf(task, num_envs, overrides, *args, **kwargs):
    import _evalfix  # decision 22: the eval's seed reaches the starts; TI_SAPG_ID

    _evalfix.apply(kwargs.get("seed", args[1] if len(args) > 1 else 42))
    return _load_cfg(task, num_envs, {**overrides, **_extra}, *args, **kwargs)


_isaac.load_cfg = _load_cfg_with_urdf
print(f"TI_ROBOT_URDF {ROBOT_URDF or '(the task config default)'} TI_ROBOT_BASE {ROBOT_BASE or '(the task config default)'} TI_HAND_CAP {HAND_CAP or '(the spec)'} TI_HAND_STIFFNESS {HAND_STIFFNESS or '(the spec)'} TI_BOX_SYM {int(BOX_SYM)}", flush=True)
