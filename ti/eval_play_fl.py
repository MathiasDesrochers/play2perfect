"""Lane TI: lane T's p2p_tools/tasks/eval_play.py run on the Franka + LEAP task (its own args, unchanged).

    p2p_isaac <wt> ti/eval_play_fl.py <eval_play.py's args>

Lane T's helper (_isaac) names their KUKA + Sharpa tasks; this sets the Franka + LEAP ones, then runs lane T's
script, so its rule and outputs stay exactly theirs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "p2p_tools" / "tasks"))
import _isaac  # noqa: E402

_isaac.PLAY_TASK = "Isaacsimenvs-PlayFrankaLeap-Direct-v0"
_isaac.PA_TASK = "Isaacsimenvs-PreciseAssemblyFrankaLeap-Direct-v0"
import eval_play  # noqa: E402

sys.exit(eval_play.main())
