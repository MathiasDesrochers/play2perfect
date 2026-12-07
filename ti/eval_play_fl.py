"""Lane TI: lane T's p2p_tools/tasks/eval_play.py run on the Franka + LEAP task (its own args, unchanged).

    p2p_isaac <wt> ti/eval_play_fl.py <eval_play.py's args>

Lane T's helper (_isaac) names their KUKA + Sharpa tasks; ti/_fl.py sets the Franka + LEAP ones (and the hand's URDF
from $TI_ROBOT_URDF, decision 13), then this runs lane T's script, so its rule and outputs stay exactly theirs.
"""
import sys

import _fl  # noqa: F401,E402  (ti/: the Franka + LEAP tasks and URDF for lane T's helper)
import eval_play  # noqa: E402

sys.exit(eval_play.main())
