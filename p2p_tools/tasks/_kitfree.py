"""Import pieces of a play2perfect checkout without booting Isaac (Kit-free).

``isaacsimenvs.tasks.play``'s package __init__ imports Isaac Lab, so the Play
utils are loaded as a synthetic package straight from their folder.
"""

from __future__ import annotations

import importlib
import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path


def load_play_utils(repo_root: Path, alias: str):
    """Return the Play utils' generate_objects module from ``repo_root``."""
    utils_dir = Path(repo_root) / "isaacsimenvs" / "tasks" / "play" / "utils"
    pkg = types.ModuleType(alias)
    pkg.__path__ = [str(utils_dir)]
    sys.modules[alias] = pkg
    return importlib.import_module(f"{alias}.generate_objects")


def urdf_boxes(path: Path):
    """[(name, size(3), center(3))] of every collision box, and the mass."""
    root = ET.parse(str(path)).getroot()
    boxes = []
    for link in root.findall("link"):
        for col in link.findall("collision"):
            geom = col.find("geometry")
            box = geom.find("box") if geom is not None else None
            if box is None:
                raise ValueError(f"{path}: non-box collision geometry")
            origin = col.find("origin")
            xyz = [float(v) for v in origin.get("xyz", "0 0 0").split()] if origin is not None else [0.0] * 3
            rpy = [float(v) for v in origin.get("rpy", "0 0 0").split()] if origin is not None else [0.0] * 3
            if any(abs(a) > 1e-12 for a in rpy):
                raise ValueError(f"{path}: rotated collision box")
            size = [float(v) for v in box.get("size").split()]
            boxes.append((col.get("name", ""), size, xyz))
    mass_el = root.find("link/inertial/mass")
    mass = float(mass_el.get("value")) if mass_el is not None else None
    inertia_el = root.find("link/inertial/inertia")
    inertia = {k: float(v) for k, v in inertia_el.attrib.items()} if inertia_el is not None else None
    return boxes, mass, inertia
