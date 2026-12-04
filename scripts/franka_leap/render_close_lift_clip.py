"""Lane I: the close-and-lift clip, rendered from Isaac's recorded paths (Isaac's own camera crashes Kit at
boot on hawaii).

A kinematic replay, no physics: the Panda (DexSuite's panda_nohand.xml) with the LEAP (right_hand.xml, the
index tip's 18 mm offset fixed) on DexSuite's `leap` mount, Play's table and task 1's peg, posed at every
recorded control step from p2p/data/scripted_close_lift.npz (Isaac's joint positions and the peg's pose).
The MJCF and our URDF share the kinematics within 0.11 mm (check_kinematics.py), so the picture is Isaac's
motion. MuJoCo renders offscreen (MUJOCO_GL=osmesa on a machine without a GPU).

    MUJOCO_GL=osmesa python scripts/franka_leap/render_close_lift_clip.py --dexsuite <Dexsuite/dexsuite> \
        --data p2p/data/scripted_close_lift.npz --start 0 --out <clip.mp4>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def build(ds: Path, base, block_size):
    import mujoco

    arm = mujoco.MjSpec.from_file(str(ds / "models/manipulators/franka/assets/panda_nohand.xml"))
    hand = mujoco.MjSpec.from_file(str(ds / "models/grippers/leap/assets/right_hand.xml"))
    palm = hand.body("palm")
    for j in list(palm.joints):
        hand.delete(j)
    hand.geom("if_tip").pos = [0.0, 0.0, 0.0]  # the MJCF's 18 mm bug (spec section 1)
    arm.body("link0").pos = list(base)
    att = arm.body("attachment")
    att.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.04, 0.005, 0], rgba=[0.3, 0.3, 0.3, 1])
    frame = att.add_frame(pos=[-0.04, -0.06, 0.017], quat=[0.7071068, 0, 0, -0.7071068])
    frame.attach_body(palm, "hand_", "")
    w = arm.worldbody
    w.add_light(pos=[0.5, -0.5, 2.0], dir=[-0.3, 0.3, -1], diffuse=[0.8, 0.8, 0.8])
    w.add_light(pos=[-0.8, 0.4, 1.8], dir=[0.4, -0.2, -1], diffuse=[0.4, 0.4, 0.4])
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[3, 3, 0.1], rgba=[0.75, 0.77, 0.8, 1])
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2375, 0.2, 0.15], pos=[0, 0, 0.38], rgba=[0.82, 0.56, 0.35, 1])
    blk = w.add_body(name="peg")
    blk.add_freejoint()
    blk.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=list(np.asarray(block_size) / 2), rgba=[0.15, 0.45, 0.85, 1])
    arm.visual.headlight.ambient = [0.45, 0.45, 0.45]
    arm.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    arm.visual.global_.offwidth = 1920
    arm.visual.global_.offheight = 1080
    m = arm.compile()
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dexsuite", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--summary", default=None, help="scripted_close_lift_isaac.json, for the caption's numbers")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    args = ap.parse_args()

    import imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    d = np.load(args.data)
    m = build(Path(args.dexsuite), d["robot_base"], d["block_size"])
    data = mujoco.MjData(m)
    names = [str(n) for n in d["joint_names"]]
    adr = []
    for n in names:
        mj = f"joint{n[-1]}" if n.startswith("panda_joint") else f"hand_{n}"
        adr.append(m.joint(mj).qposadr[0])
    padr = m.joint(m.body("peg").jntadr[0]).qposadr[0]
    q = d["measured_joint_pos"][:, args.start]
    blk = d["measured_block_pose"][:, args.start]
    dt = float(d["control_dt"])
    ph = d["phase_times"]
    labels = ["above the peg", "down", "close, drives at the 0.23 N·m cap", "lift 20 cm in 2 s", "hold 2 s"]
    summ = json.loads(Path(args.summary).read_text()) if args.summary else None

    half = args.width // 2
    r = mujoco.Renderer(m, args.height, half)
    cam = mujoco.MjvCamera()  # wide view
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.0, 0.0, 0.66]
    cam.distance = 1.05
    cam.azimuth = 130.0
    cam.elevation = -18.0
    close = mujoco.MjvCamera()  # close-up on the peg, from along its long axis: thumb on one face, fingers on the other
    close.type = mujoco.mjtCamera.mjCAMERA_FREE
    close.distance = 0.42
    close.azimuth = 162.0
    close.elevation = -12.0
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 26)
        small = ImageFont.truetype("DejaVuSans.ttf", 20)
    except OSError:
        font = small = ImageFont.load_default()
    frames = []
    for k in range(0, len(q), 2):  # 30 fps
        data.qpos[:] = 0
        for a, v in zip(adr, q[k]):
            data.qpos[a] = v
        data.qpos[padr:padr + 7] = blk[k]
        mujoco.mj_kinematics(m, data)
        cam.lookat[2] = 0.66 + 0.5 * (blk[k][2] - blk[0][2])
        r.update_scene(data, cam)
        left = r.render().copy()
        close.lookat[:] = blk[k][:3] + np.array([0, 0, 0.02])
        r.update_scene(data, close)
        img = Image.fromarray(np.concatenate([left, r.render()], axis=1))
        dr = ImageDraw.Draw(img)
        t = k * dt
        phase = labels[int(np.searchsorted(ph, t, side="right"))] if t < ph[-1] else labels[-1]
        dr.text((24, 20), f"Franka + LEAP, scripted close and lift at the cap   t = {t:4.2f} s   {phase}", fill=(255, 255, 255), font=font)
        dr.text((24, 56), f"Isaac Sim 5.1 (PhysX) motion, start {args.start} of 16; replayed in MuJoCo for the picture (no physics here)", fill=(230, 230, 230), font=small)
        if summ:
            dr.text((24, args.height - 44),
                    f"all 16 starts: held {summ['held_15cm']}/16, peg moved in the hand {summ['end_vs_close_mm']['median']:.1f} mm median "
                    f"(max {summ['end_vs_close_mm']['max']:.1f}), {summ['end_vs_close_deg']['median']:.1f} deg median; peg 160 x 50 x 40 mm, 128 g",
                    fill=(255, 255, 255), font=small)
        frames.append(np.asarray(img))
    imageio.mimwrite(args.out, frames, fps=30, quality=8, macro_block_size=8)
    print("wrote", args.out, len(frames), "frames")


if __name__ == "__main__":
    main()
