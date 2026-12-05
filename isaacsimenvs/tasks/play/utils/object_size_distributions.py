"""Per-handle-head-type procedural-asset size distributions for Play.

Each ``ObjectSizeDistribution`` defines min/max
handle and head scales (cuboid xyz or cylinder height+diameter) plus density
ranges. Methods sample N instances via np.random.uniform.

Twelve pre-built distributions cover six handle-head types (hammer,
screwdriver, marker, spatula, eraser, brush) with cuboid and cylinder
variants where applicable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Union

import numpy as np

Scale2 = tuple[float, float]
Scale3 = tuple[float, float, float]
Scale = Union[Scale2, Scale3]


@dataclass
class ObjectSizeDistribution:
    type: Literal["hammer", "screwdriver", "marker", "spatula", "eraser", "brush", "block"]
    handle_min_lengths: Scale
    handle_max_lengths: Scale
    head_min_lengths: Optional[Scale]
    head_max_lengths: Optional[Scale]
    handle_min_density: float
    handle_max_density: float
    head_min_density: Optional[float]
    head_max_density: Optional[float]
    # P2P-LEAP (tasks spec section 1, 12-05): when True the handle "density" range is the print's infill
    # fraction, and the generator turns each draw into the printed density of its size (printed_density).
    print_infill: bool = False

    def __post_init__(self) -> None:
        assert len(self.handle_min_lengths) == len(self.handle_max_lengths)
        assert (self.head_min_lengths is None) == (self.head_max_lengths is None)
        assert self.handle_min_density <= self.handle_max_density
        assert (self.head_min_density is None) == (self.head_max_density is None)
        if self.head_min_lengths is not None:
            assert len(self.head_min_lengths) == len(self.head_max_lengths)
            assert self.head_min_density is not None
            assert self.head_max_density is not None
            assert self.head_min_density <= self.head_max_density

    @property
    def shape(self) -> Literal["cuboid", "cylinder"]:
        return "cuboid" if len(self.handle_min_lengths) == 3 else "cylinder"

    def sample_handle_scales(self, num_objects: int) -> np.ndarray:
        return np.random.uniform(
            self.handle_min_lengths,
            self.handle_max_lengths,
            size=(num_objects, len(self.handle_min_lengths)),
        )

    def sample_head_scales(self, num_objects: int) -> Optional[np.ndarray]:
        if self.head_min_lengths is None or self.head_max_lengths is None:
            return None
        return np.random.uniform(
            self.head_min_lengths,
            self.head_max_lengths,
            size=(num_objects, len(self.head_min_lengths)),
        )

    def sample_handle_densities(self, num_objects: int) -> np.ndarray:
        return np.random.uniform(
            self.handle_min_density, self.handle_max_density, size=num_objects
        )

    def sample_head_densities(self, num_objects: int) -> Optional[np.ndarray]:
        if self.head_min_density is None or self.head_max_density is None:
            return None
        return np.random.uniform(
            self.head_min_density, self.head_max_density, size=num_objects
        )


# 3D-printed objects are ~300-600 kg/m^3; hammer heads / mallets are ~800-2000 kg/m^3.
LOW_DENSITY_MIN, LOW_DENSITY_MAX = 300.0, 600.0
HIGH_DENSITY_MIN, HIGH_DENSITY_MAX = 800.0, 2000.0


OBJECT_SIZE_DISTRIBUTIONS: list[ObjectSizeDistribution] = [
    # Hammer — cuboid handle.
    ObjectSizeDistribution(
        type="hammer",
        handle_min_lengths=(0.15, 0.02, 0.015),
        handle_max_lengths=(0.30, 0.04, 0.03),
        head_min_lengths=(0.02, 0.05, 0.02),
        head_max_lengths=(0.06, 0.12, 0.06),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=HIGH_DENSITY_MIN,
        head_max_density=HIGH_DENSITY_MAX,
    ),
    # Hammer — cylinder handle.
    ObjectSizeDistribution(
        type="hammer",
        handle_min_lengths=(0.15, 0.015),
        handle_max_lengths=(0.30, 0.03),
        head_min_lengths=(0.02, 0.05, 0.02),
        head_max_lengths=(0.06, 0.12, 0.06),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=HIGH_DENSITY_MIN,
        head_max_density=HIGH_DENSITY_MAX,
    ),
    # Screwdriver — cuboid
    ObjectSizeDistribution(
        type="screwdriver",
        handle_min_lengths=(0.07, 0.025, 0.025),
        handle_max_lengths=(0.12, 0.04, 0.04),
        head_min_lengths=(0.07, 0.01, 0.01),
        head_max_lengths=(0.15, 0.015, 0.015),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=HIGH_DENSITY_MIN,
        head_max_density=HIGH_DENSITY_MAX,
    ),
    # Screwdriver — cylinder
    ObjectSizeDistribution(
        type="screwdriver",
        handle_min_lengths=(0.07, 0.025),
        handle_max_lengths=(0.12, 0.04),
        head_min_lengths=(0.07, 0.01, 0.01),
        head_max_lengths=(0.15, 0.015, 0.015),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=HIGH_DENSITY_MIN,
        head_max_density=HIGH_DENSITY_MAX,
    ),
    # Marker — cylinder only
    ObjectSizeDistribution(
        type="marker",
        handle_min_lengths=(0.075, 0.015),
        handle_max_lengths=(0.15, 0.03),
        head_min_lengths=(0.01, 0.005, 0.005),
        head_max_lengths=(0.03, 0.01, 0.01),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=LOW_DENSITY_MIN,
        head_max_density=LOW_DENSITY_MAX,
    ),
    # Spatula — cuboid
    ObjectSizeDistribution(
        type="spatula",
        handle_min_lengths=(0.1, 0.0125, 0.006),
        handle_max_lengths=(0.2, 0.025, 0.025),
        head_min_lengths=(0.05, 0.03, 0.01),
        head_max_lengths=(0.15, 0.07, 0.03),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=LOW_DENSITY_MIN,
        head_max_density=LOW_DENSITY_MAX,
    ),
    # Spatula — cylinder
    ObjectSizeDistribution(
        type="spatula",
        handle_min_lengths=(0.1, 0.0125),
        handle_max_lengths=(0.2, 0.025),
        head_min_lengths=(0.05, 0.03, 0.01),
        head_max_lengths=(0.15, 0.07, 0.03),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=LOW_DENSITY_MIN,
        head_max_density=LOW_DENSITY_MAX,
    ),
    # Eraser — cuboid, no head
    ObjectSizeDistribution(
        type="eraser",
        handle_min_lengths=(0.07, 0.02, 0.02),
        handle_max_lengths=(0.15, 0.07, 0.07),
        head_min_lengths=None,
        head_max_lengths=None,
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=None,
        head_max_density=None,
    ),
    # Brush — cuboid + head v1
    ObjectSizeDistribution(
        type="brush",
        handle_min_lengths=(0.05, 0.01, 0.01),
        handle_max_lengths=(0.2, 0.04, 0.03),
        head_min_lengths=(0.05, 0.03, 0.03),
        head_max_lengths=(0.12, 0.05, 0.08),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=LOW_DENSITY_MIN,
        head_max_density=LOW_DENSITY_MAX,
    ),
    # Brush — cylinder + head v1
    ObjectSizeDistribution(
        type="brush",
        handle_min_lengths=(0.05, 0.01),
        handle_max_lengths=(0.2, 0.03),
        head_min_lengths=(0.05, 0.03, 0.03),
        head_max_lengths=(0.12, 0.05, 0.08),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=LOW_DENSITY_MIN,
        head_max_density=LOW_DENSITY_MAX,
    ),
    # Brush — cuboid + head v2
    ObjectSizeDistribution(
        type="brush",
        handle_min_lengths=(0.05, 0.01, 0.01),
        handle_max_lengths=(0.2, 0.04, 0.03),
        head_min_lengths=(0.05, 0.05, 0.02),
        head_max_lengths=(0.12, 0.12, 0.04),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=LOW_DENSITY_MIN,
        head_max_density=LOW_DENSITY_MAX,
    ),
    # Brush — cylinder + head v2
    ObjectSizeDistribution(
        type="brush",
        handle_min_lengths=(0.05, 0.01),
        handle_max_lengths=(0.2, 0.03),
        head_min_lengths=(0.05, 0.05, 0.02),
        head_max_lengths=(0.12, 0.12, 0.04),
        handle_min_density=LOW_DENSITY_MIN,
        handle_max_density=LOW_DENSITY_MAX,
        head_min_density=LOW_DENSITY_MIN,
        head_max_density=LOW_DENSITY_MAX,
    ),
]


# ----------------------------------------------------------------------------
# P2P-LEAP: the block play set (P2P tasks spec section 2). Plain cuboids, no
# head, sized for a hand about 30 % larger than a human's (the LEAP) and kept
# light: 60-160 x 30-70 x 30-70 mm at 300-500 kg/m^3, so 16-392 g. Chosen with
# ``assets.object_set: blocks``; the set above stays the default, unchanged.
# ----------------------------------------------------------------------------
# Each block weighs what its print would (tasks spec section 1, 12-05; was 300-500 kg/m^3): PLA, a 0.8 mm
# shell on every face, sparse infill f drawn uniform 10-15 % per block. Effective density
# 1240 x (s + f (1 - s)), s = 0.0008 x area / volume; a solid box's inertia at that density.
PLA_DENSITY = 1240.0            # kg/m^3, datasheet
PRINT_SHELL = 0.0008            # m, on every face
BLOCK_INFILL_MIN, BLOCK_INFILL_MAX = 0.10, 0.15


def printed_density(size_xyz, infill: float) -> float:
    """Effective density (kg/m^3) of a printed cuboid: PLA shell of PRINT_SHELL on every face, infill inside."""
    lx, ly, lz = (float(v) for v in size_xyz)
    shell = min(1.0, PRINT_SHELL * 2.0 * (lx * ly + ly * lz + lx * lz) / (lx * ly * lz))
    return PLA_DENSITY * (shell + infill * (1.0 - shell))


BLOCK_SIZE_DISTRIBUTIONS: list[ObjectSizeDistribution] = [
    ObjectSizeDistribution(
        type="block",
        handle_min_lengths=(0.06, 0.03, 0.03),
        handle_max_lengths=(0.16, 0.07, 0.07),
        head_min_lengths=None,
        head_max_lengths=None,
        handle_min_density=BLOCK_INFILL_MIN,
        handle_max_density=BLOCK_INFILL_MAX,
        head_min_density=None,
        head_max_density=None,
        print_infill=True,
    ),
]

# Object-set name -> (distributions, handle-head types to draw from).
# "default" is their set (types come from ``assets.handle_head_types``).
OBJECT_SETS: dict[str, list[ObjectSizeDistribution]] = {
    "default": OBJECT_SIZE_DISTRIBUTIONS,
    "blocks": BLOCK_SIZE_DISTRIBUTIONS,
}


__all__ = [
    "ObjectSizeDistribution",
    "OBJECT_SIZE_DISTRIBUTIONS",
    "BLOCK_SIZE_DISTRIBUTIONS",
    "printed_density",
    "OBJECT_SETS",
]
