# p2p/data: the scripted close-and-lift (Play2Perfect-LEAP, lane I → lane D's cross-sim check)

Two files, both NumPy `.npz` (`np.load(path)`), SI units, quaternions **wxyz**, positions in the **world
frame with the env origin removed** (Play's frame: table top at z = 0.53 m, table centre at (0, 0); the
robot's base at `robot_base` = (0, 0.45, 0.5), base orientation identity).

## `scripted_close_lift_plan.npz` (the motion; made by `scripts/franka_leap/plan_close_lift.py`, Kit-free)
| key | shape | what |
|---|---|---|
| `joint_names` | (23,) | the canonical order: `panda_joint1`…`7`, then `if_mcp if_rot if_pip if_dip`, `mf_*`, `rf_*`, `th_cmc th_axl th_mcp th_ipl` (the MJCF's names; the robot spec's mapping) |
| `t` | (T,) | time of each control step (s), at `control_dt` = 1/60 s |
| `joint_targets` | (T, 23) | the position-drive targets, held for one control step each (physics at 1/120 s, 2 substeps) |
| `phase_times` | (5,) | end of: settle above the block, descent, close, lift (20 cm in 2 s, minimum jerk), hold (2 s) |
| `block_size`, `block_mass` | (3,), () | 0.160 × 0.050 × 0.040 m (long, wide, tall), 0.128 kg: task 1's peg |
| `block_start_poses` | (16, 7) | x y z qw qx qy qz of each start; start 0 is the nominal one, the others within 5 mm and 5° of it |
| `robot_base` | (3,) | the robot's root |
| `hand_preshape`, `hand_contact`, `hand_target` | (16,) | the hand's three shapes, hand joints in `joint_names` order |
| `block_centre_in_palm_lower` | (3,) | where the block's centre sits in the LEAP palm frame at the grasp |

The arm's targets come from IK on the URDF (palm orientation fixed at the default pose's); the hand closes
to targets past contact, so each closing joint's drive saturates at the 0.23 N·m cap. Drives, friction and
masses: the robot spec. Block friction 0.5, fingertips 1.5, other robot links 0.5, table 0.5 (average combine).

## `scripted_close_lift.npz` (the plan above plus what Isaac measured; `scripts/franka_leap/isaac_close_lift.py`)
Every key of the plan, and:
| key | shape | what |
|---|---|---|
| `measured_block_pose` | (T, 16, 7) | the block's pose at the end of each control step, per start |
| `measured_palm_body_pose` | (T, 16, 7) | `panda_link7`'s pose (the palm body after Isaac merges the LEAP's palm into it) |
| `measured_joint_pos` | (T, 16, 23) | joint positions, `joint_names` order |
| `measured_pad_pos` | (T, 16, 4, 3) | the 4 pad centres (`fingertip_links` order: index, middle, ring, thumb) |
| `slip_mm` | (T', 16) | the block's displacement in the palm body's frame since the lift's start (mm) |
| `sim` | () | which simulator made the measurement |
