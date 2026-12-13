"""VTKHDF v2.1 UnstructuredGrid writer for ParaView visualization.

Every buffer here is built once as an ordinary sequence and handed straight to
the file writer in the Rust core (``yamc._core._Hdf5File``), which turns it
into an array of the given dtype: the mesh arrives from the Rust core as
`list[list[...]]` (see `SurfaceMesh.vertices`), so converting it here first
would only copy it a second time.

The `dtype=` arguments are load-bearing, not decoration. They pin what lands on
disk, and VTKHDF readers care: without them an int buffer's width would follow
the platform. Do not remove them.
"""

import numpy as np

from yamc._core import _Hdf5File

VTK_TRIANGLE = 5
VTK_TETRA = 10


def _flatten(rows):
    """Flatten a sequence of index tuples into one connectivity list."""
    return [i for row in rows for i in row]


def _write_vtkhdf_header(root, n_points, n_cells, n_connectivity_ids):
    """Write the VTKHDF header attributes and metadata datasets."""
    # VTKHDF wants Version as int64 and Type as a fixed-length ASCII string.
    root.set_attr("Version", np.array([2, 1], dtype="int64"))
    root.set_fixed_ascii_attr("Type", "UnstructuredGrid")
    root.create_dataset("NumberOfPoints", [n_points], dtype="int64")
    root.create_dataset("NumberOfCells", [n_cells], dtype="int64")
    root.create_dataset("NumberOfConnectivityIds", [n_connectivity_ids], dtype="int64")


def _write_unstructured_grid(
    filename, vertices, connectivity, offsets, types, cell_data, length_units
):
    """Write one UnstructuredGrid file from its points and cell arrays."""
    with _Hdf5File(filename) as f:
        root = f.create_group("VTKHDF")
        root.set_fixed_ascii_attr("length_units", length_units)
        _write_vtkhdf_header(root, len(vertices), len(types), len(connectivity))
        root.create_dataset("Points", vertices, dtype="float64")
        root.create_dataset("Connectivity", connectivity, dtype="int64")
        root.create_dataset("Offsets", offsets, dtype="int64")
        root.create_dataset("Types", types, dtype="uint8")

        if cell_data:
            cd = root.create_group("CellData")
            for name, data in cell_data.items():
                cd.create_dataset(name, data)


def surface_to_vtkhdf(filename, vertices, triangles, cell_data=None, length_units="cm"):
    """Write surface triangle mesh to VTKHDF UnstructuredGrid.

    Args:
        filename: Output file path.
        vertices: Sequence of [x, y, z] triples, shape (N, 3).
        triangles: Sequence of [i, j, k] triples, shape (M, 3).
        cell_data: Optional dict of name -> sequence (one value per triangle).
        length_units: The unit ``vertices`` are in, recorded on the file.
    """
    n_tris = len(triangles)

    connectivity = _flatten(triangles)
    offsets = list(range(0, n_tris * 3 + 1, 3))
    types = [VTK_TRIANGLE] * n_tris

    _write_unstructured_grid(
        filename, vertices, connectivity, offsets, types, cell_data, length_units
    )


def tet_to_vtkhdf(filename, vertices, tets, cell_data=None, length_units="cm"):
    """Write tetrahedral mesh to VTKHDF UnstructuredGrid.

    Args:
        filename: Output file path.
        vertices: Sequence of [x, y, z] triples, shape (N, 3).
        tets: Sequence of [i, j, k, l] quadruples, shape (M, 4).
        cell_data: Optional dict of name -> sequence (one value per tet).
        length_units: The unit ``vertices`` are in, recorded on the file.
    """
    n_tets = len(tets)

    connectivity = _flatten(tets)
    offsets = list(range(0, n_tets * 4 + 1, 4))
    types = [VTK_TETRA] * n_tets

    _write_unstructured_grid(
        filename, vertices, connectivity, offsets, types, cell_data, length_units
    )


def mixed_to_vtkhdf(filename, vertices, triangles, tets, cell_data=None, length_units="cm"):
    """Write mixed triangle + tetrahedron mesh to VTKHDF UnstructuredGrid.

    Args:
        filename: Output file path.
        vertices: Sequence of [x, y, z] triples, shape (N, 3).
        triangles: Sequence of [i, j, k] triples, shape (M_tri, 3).
        tets: Sequence of [i, j, k, l] quadruples, shape (M_tet, 4).
        cell_data: Optional dict of name -> sequence (one value per cell,
            triangles first then tets).
        length_units: The unit ``vertices`` are in, recorded on the file.
    """
    n_tris = len(triangles)
    n_tets = len(tets)

    # Build connectivity, offsets, types for mixed mesh. Tet vertices are
    # already in `vertices` (the mesh is conformal), so this is a plain append.
    connectivity = _flatten(triangles) + _flatten(tets)

    offsets = [0]
    for _ in range(n_tris):
        offsets.append(offsets[-1] + 3)
    for _ in range(n_tets):
        offsets.append(offsets[-1] + 4)

    types = [VTK_TRIANGLE] * n_tris + [VTK_TETRA] * n_tets

    _write_unstructured_grid(
        filename, vertices, connectivity, offsets, types, cell_data, length_units
    )
