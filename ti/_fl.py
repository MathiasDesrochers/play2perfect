"""Lane TI: point lane T's helper (p2p_tools/tasks/_isaac.py) at the Franka + LEAP tasks, and at the hand's URDF named
by $TI_ROBOT_URDF (decision 13: the training ranges A or B; unset = the task config's, A). Imported by the ti/ evals.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2p_tools" / "tasks"))
import _isaac  # noqa: E402

_isaac.PLAY_TASK = "Isaacsimenvs-PlayFrankaLeap-Direct-v0"
_isaac.PA_TASK = "Isaacsimenvs-PreciseAssemblyFrankaLeap-Direct-v0"
ROBOT_URDF = os.environ.get("TI_ROBOT_URDF", "")
if ROBOT_URDF:
    _load_cfg = _isaac.load_cfg

    def _load_cfg_with_urdf(task, num_envs, overrides, *args, **kwargs):
        return _load_cfg(task, num_envs, {**overrides, "env.assets.robot_urdf": ROBOT_URDF}, *args, **kwargs)

    _isaac.load_cfg = _load_cfg_with_urdf
print(f"TI_ROBOT_URDF {ROBOT_URDF or '(the task config default)'}", flush=True)
