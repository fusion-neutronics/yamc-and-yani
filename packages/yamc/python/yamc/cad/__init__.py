"""CAD meshing: ``MeshGeometry.from_step`` and ``MeshGeometry.from_cadquery``.

STEP files are read, imprinted and meshed by springrep, a CAD kernel in Rust built into
yamc, so every install has CAD. cadquery is needed only to build an assembly in Python.
"""

from __future__ import annotations

# Rust CDT functions, kept for meshing faces directly.
from yamc._core import (
    cad_mesh_labels,
    cad_mesh_to_arrow,
    mesh_face,
    mesh_faces,
    mesh_to_arrow,
    mesh_faces_scene_resolved,
    mesh_volume_rs,
    solid_overlaps,
)

from ._springrep import MeshFidelityError, OverlappingSolidsError

__all__ = [
    "cad_mesh_labels", "cad_mesh_to_arrow",
    "mesh_face", "mesh_faces", "mesh_to_arrow",
    "mesh_faces_scene_resolved", "mesh_volume_rs", "solid_overlaps",
    "MeshFidelityError", "OverlappingSolidsError",
]
