"""CAD meshing: ``MeshGeometry.from_step`` and ``MeshGeometry.from_cadquery``.

STEP files are read, imprinted and meshed by springrep, a CAD kernel in Rust built into
yamc, so every install has CAD. cadquery is needed only to build an assembly in Python.
"""

from __future__ import annotations

from ._springrep import MeshFidelityError, OverlappingSolidsError

__all__ = ["MeshFidelityError", "OverlappingSolidsError"]
