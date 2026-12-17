#!/bin/bash
# Lane TI: a clip from a recorded rollout (an eval's --poselog folder) with their Blender script, the overview's peek
# method: Blender can't read the Panda's .dae visuals, so a copy of the hand's URDF points them at the collision STLs.
#   bash ti/render_clip.sh <poselog dir> <out.mp4> <robot urdf, relative to the worktree>
# Blender: $BLENDER, else $P2P/bin/blender-4.5.17-linux-x64/blender. Niced 10, 8 threads, RENDER_W x RENDER_H (960 x 720), 32 samples.
# CUDA_VISIBLE_DEVICES= keeps Cycles on the CPU (it takes a GPU by itself otherwise).
set -u
PL=$1; OUT=$2; U=$3
WT=$(cd "$(dirname "$0")/.." && pwd)
B=${BLENDER:-$P2P/bin/blender-4.5.17-linux-x64/blender}
[ -x "$B" ] || { echo "no Blender at $B"; exit 1; }
[ -s "$PL/plan.json" ] || { echo "no pose log at $PL"; exit 1; }
R=$PL/render.urdf
python3 - "$WT/$U" "$R" "$PL/plan.json" <<'PY'
import json, os, re, sys
src, dst, plan = sys.argv[1:4]
U = os.path.dirname(src)
u = open(src).read()
def fix(m):
    f = re.sub(r"meshes/panda/visual/(link\d)\.dae", r"meshes/panda/collision/\1.stl", m.group(1))
    return 'filename="%s"' % (f if f.startswith("/") else U + "/" + f)
open(dst, "w").write(re.sub(r'filename="([^"]*)"', fix, u))
p = json.load(open(plan)); p["robot_urdf"] = dst; json.dump(p, open(plan, "w"), indent=1)
PY
env -u PYTHONPATH HOME="$P2P/share/isaac-home" nice -n 10 "$B" -b -t 8 --python-exit-code 1 \
  -P "$WT/evaluation/blender_render_rollout.py" -- --rollout "$PL" --out "$OUT" --width ${RENDER_W:-960} --height ${RENDER_H:-720} --samples 32 --lens 32 \
  > "$OUT.render.log" 2>&1 < /dev/null
rc=$?
echo "clip $OUT: rc $rc, $(du -h "$OUT" 2>/dev/null | cut -f1)"
exit $rc
