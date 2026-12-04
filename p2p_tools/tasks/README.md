# P2P-LEAP lane T: the bigger-block tasks

What lane T adds (P2P tasks spec), all robot-independent (any `RobotSpec`):

| what | where | how to pick it |
|---|---|---|
| block play set: 1,000 cuboids 60-160 × 30-70 × 30-70 mm, 300-500 kg/m³, seed 42 | `isaacsimenvs/tasks/play/utils/object_size_distributions.py` (`BLOCK_SIZE_DISTRIBUTIONS`), `generate_objects.py` (`generate_object_set_urdfs`) | `env.assets.object_set=blocks` (default `default` = their set, unchanged) |
| task 1: big peg 160 × 50 × 40 mm, 128 g; holes at 10, 4, 2 mm per side | `assets/urdf/peg_in_hole_big/`, `evaluation/problems/p2p_tasks/` | `env.precise_assembly.problem=bigpeg.tol10mm` (`tol4mm`, `tol2mm`) |
| task 2: stepped block 120 × 60 × 50 mm, 115 g, starts step up; pocket at 4 mm per side | `assets/urdf/flip_block/`, `evaluation/problems/p2p_tasks/` | `env.precise_assembly.problem=flipblock.tol4mm` |

- Every dimension lives in `evaluation/problems/p2p_tasks/geometry.py`; the URDFs are written from it by `python evaluation/problems/p2p_tasks/make_assets.py` (committed).
- The problems carry everything the PreciseAssembly env needs (object, fixture, insert poses, and for task 2 its start pose through the new optional `Problem.start_*` fields), so no task YAML changes: the problem name is the only override, on any robot's PreciseAssembly task.
- They're registered after the release filter in `evaluation/problems/__init__.py`; the six released problems are untouched (`registry_diff.py`).

## Checks
Kit-free (any Python with numpy, trimesh, scipy; matplotlib for the histogram):
- `check_blocks.py --out D`: T1, the 1,000 blocks read back from their URDFs.
- `check_fixtures.py --out D`: T2 and task 2's fit and keypoint test, read from the URDFs and the registry.
- `registry_diff.py --base <their checkout> --ours . --out D`: T7.

In Isaac (hawaii):
- `isaac_load_check.py`: T3, masses read back and rest heights after a drop.
- `isaac_flip_scoring.py`: T6, the success test on scripted placements.
