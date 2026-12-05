"""Register the P2P-LEAP task objects (big peg, flip block) in NAME_TO_OBJECT.

``scale`` is the grasp-box scale handed to the policy, as theirs: the metric
bounding box divided by object_base_size (0.04), e.g. their L-peg
(0.25, 0.03, 0.02) x 25 = (6.25, 0.75, 0.5).
"""

from evaluation.objects import NAME_TO_OBJECT, Object, rescale_by_factor

from . import geometry as g
from .make_assets import asset_paths

_P = asset_paths()

P2P_NAME_TO_OBJECT = {
    "bigpeg": Object(
        urdf_path=_P["bigpeg"],
        scale=rescale_by_factor(g.BIGPEG_SIZE, factor=25),
        need_vhacd=False,
    ),
    "flip_block": Object(
        urdf_path=_P["flip_block"],
        scale=rescale_by_factor(g.FLIP_BBOX, factor=25),
        need_vhacd=False,
    ),
}

NAME_TO_OBJECT.update(P2P_NAME_TO_OBJECT)
