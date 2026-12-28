"""``MeshGeometry.add_tets``: fill volumes of a mesh geometry with tetrahedra.

Needs no CAD: it works on the mesh's own surface triangles, so it serves a
surface mesh made by ``MeshGeometry.from_cadquery`` (which calls it for
``tet_volumes``) as well as one loaded with ``from_arrow``.
"""

from __future__ import annotations

import warnings
from typing import Any


def _default_tet_edge_length(vertices):
    """Default target tet edge length: ~1/10 of the bounding-box diagonal."""
    extents = [max(v[i] for v in vertices) - min(v[i] for v in vertices) for i in range(3)]
    diag = sum(e * e for e in extents) ** 0.5
    return max(diag / 10.0, 1e-9)


def _threads(threads):
    """*threads*, checked: ``None`` leaves the work on rayon's global pool."""
    if threads is None or (type(threads) is int and threads > 0):
        return threads
    raise ValueError(f"threads must be None (all) or a positive integer, got {threads!r}")


def add_tets(
    self,
    volumes: list[str] | None = None,
    target_edge_length: float | dict[str, float] | None = None,
    *,
    threads: int | None = None,
) -> Any:
    """A copy of this geometry with *volumes* filled with tetrahedra.

    The geometry itself is left as it is, so a :class:`Model` holding it is
    unaffected. Each volume's tets are made conformal with the surface and
    with the tets of the volumes it shares surfaces with, including those
    already tet-meshed; ``mesh_report["conform"]`` says what that repaired.

    Args:
        volumes: Volume names (``volume_names``) to tet-mesh; ``None`` for
            every named volume without tets.
        target_edge_length: Target tet edge length (cm), one for every
            volume or a dict by volume name. ``None``, or a volume the dict
            leaves out, takes a tenth of the volume's bounding-box diagonal.
        threads: A number of threads; all of them by default.

    Returns:
        MeshGeometry: The new geometry, with the same materials, implicit
        complement, graveyard and contact tolerance.

    Raises:
        ValueError: A name in *volumes* that is not a volume, or one that
            already has tets.
        RuntimeError: A volume whose tets cannot be made conformal with its
            surface, naming it and what the mesher could not recover; leave
            it out of *volumes* to keep it surface-only.
    """
    from yamc._core import _tet_mesh_solids

    threads = _threads(threads)
    names = self.volume_names
    vertices, triangles, tets, tet_ids, surface_ids = self._file_mesh()
    n_file_tris = len(triangles)
    has_tets = {v - 1 for v in tet_ids if v > 0}

    if volumes is None:
        volumes = [n for i, n in enumerate(names) if n is not None and i not in has_tets]
    wanted = []
    for name in volumes:
        if name not in names:
            raise ValueError(
                f"no volume named {name!r}; the volumes are "
                + ", ".join(repr(n) for n in names if n is not None)
            )
        v = names.index(name)
        if v in has_tets:
            raise ValueError(f"volume {name!r} already has tets")
        wanted.append(v)
    wanted = sorted(set(wanted))

    tris_of = {
        v: [t for t in self.volume_triangle_indices(v) if t < n_file_tris]
        for v in set(wanted) | has_tets
    }
    to_mesh = []
    for v in wanted:
        tel = target_edge_length
        if isinstance(tel, dict):
            tel = tel.get(names[v])
        if tel is None:
            tel = _default_tet_edge_length([vertices[i] for t in tris_of[v] for i in triangles[t]])
        to_mesh.append((names[v], tris_of[v], float(tel)))
    tets_of = {v: [] for v in sorted(has_tets)}
    for t, vid in zip(tets, tet_ids):
        if vid > 0:
            tets_of[vid - 1].append(t)

    vertices, triangles, parent, solid_tets, conform, unmatched = _tet_mesh_solids(
        vertices,
        triangles,
        list(surface_ids),
        to_mesh,
        [(tris_of[v], own) for v, own in tets_of.items()],
        threads,
    )
    if unmatched:
        warnings.warn(
            f"the tets do not match {unmatched} of the surface triangles, so those of volumes "
            "that touch do not meet there. Another target_edge_length or a finer surface "
            "mesh may let them",
            stacklevel=2,
        )
    by_volume = sorted(zip(wanted + list(tets_of), solid_tets))
    all_tets = [t for _, own in by_volume for t in own]
    tet_volumes = [v for v, own in by_volume for _ in own]
    geometry = self._with_tets(vertices, triangles, parent, all_tets, tet_volumes)
    report = dict(self.mesh_report or {})
    report["conform"] = conform | {"reverted": bool(conform["reverted"])}
    return geometry._with_report(report)


def unstructured_mesh_to_vtkhdf(self, path, *, length_unit="cm") -> None:
    """Write the cells, with each one's ``region_id`` (0-based index into
    ``regions``), to a VTKHDF UnstructuredGrid file for ParaView.
    ``length_unit`` is the unit of the written coordinates, ``"cm"``
    (default), ``"m"``, ``"mm"`` or ``"km"``."""
    import os

    import numpy as np

    from yamc._vtkhdf_writer import tet_to_vtkhdf
    from yamc.vtkhdf import _length_scale

    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    index = {r: i for i, r in enumerate(self.regions)}
    tet_to_vtkhdf(
        path,
        np.asarray(self.vertices, dtype="float64") * _length_scale(length_unit),
        self.cells,
        cell_data={"region_id": [index[r] for r in self.cell_regions]},
        length_unit=length_unit,
    )
