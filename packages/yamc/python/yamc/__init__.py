"""yamc -- Yet Another Monte Carlo code."""

import os as _os
import sys as _sys

# Single source of truth for the version: the installed package metadata
# (populated by maturin from pyproject's ``[project].version``). Read it at
# import time so there is no second hardcoded version string to keep in sync.
# Falls back gracefully when the package isn't installed (e.g. imported
# straight from a source checkout).
from importlib.metadata import (
    PackageNotFoundError as _PackageNotFoundError,
    version as _pkg_version,
)

try:
    __version__ = _pkg_version("yamc")
except _PackageNotFoundError:  # pragma: no cover - only without an installed dist
    __version__ = "0.0.0+unknown"

# Mesa's AMD Vulkan driver (RADV) compiles the neutron GPU kernels wrongly at
# its default shader width. The driver reads this once, when the GPU is first
# used, so it is set here; a value the user has set is left alone. Other
# drivers ignore it.
_os.environ.setdefault("RADV_PERFTEST", "cswave32")

from yamc._core import *  # noqa: E402,F401,F403

# The git commit the extension was built from, and whether a tracked file
# differed from it. None when it was not built from a git checkout of this repository.
from yamc._core import __commit__, __commit_dirty__  # noqa: F401

# Re-export submodules. sources (distribution zoo), parallel (MPI/GPU
# helpers), materials (curated material collections) and shapes (the lumps
# self-shielding takes) are PyO3 submodules of _core, like data.
from yamc._core import _settings, data, materials, parallel, shapes, sources  # noqa: F401

# Explicit imports for names used below (silences ruff F405). ``X as X``
# marks intentional re-exports (PEP 484) for type checkers; griffe doesn't
# honor that convention yet, so the API docs additionally mark these public
# via docs/shared/griffe_ext.py:PublicApi.
from yamc._core import (  # noqa: F811
    Body as Body,
    Cell as Cell,
    DataUncertainty as DataUncertainty,
    Geometry as Geometry,
    Halfspace as Halfspace,
    Model as Model,
    NeutronSource as NeutronSource,
    PhotonSource as PhotonSource,
    SurfaceSource as SurfaceSource,
    Processing as Processing,
    Region as Region,
    Tally as Tally,
    Tracks as Tracks,
    WeightWindowBounds as WeightWindowBounds,
    available_nuclear_data_libraries as available_nuclear_data_libraries,  # noqa: F401
    lookup_photon_cross_section_data as lookup_photon_cross_section_data,  # noqa: F401
    lookup_neutron_cross_section_data as lookup_neutron_cross_section_data,  # noqa: F401  (public helper)
    set_neutron_cross_section_data_entry as set_neutron_cross_section_data_entry,  # noqa: F401  (public helper)
)

# The dotted paths (`from yamc.sources import Discrete`) are registered by the
# extension itself, next to the `yamc._core.<name>` registration it has always
# done, so a new submodule cannot arrive with only one of the two names.


# yamc.nuclear_data, yamc.verbose and the other settings are attributes of the
# package, backed by functions of the extension.
_sys.modules[__name__].__class__ = _settings.SettingsModule


# ---------------------------------------------------------------------------
# to_vtkhdf methods (the writers are imported on first use)
# ---------------------------------------------------------------------------

def _geometry_to_vtkhdf(self, path, **kwargs):
    """Write geometry to a VTK-HDF ImageData file with material and cell IDs.

    Args:
        path (str): Output file path (recommended: ``.vtkhdf``).
        **kwargs: Keyword arguments forwarded to
            ``yamc.vtkhdf.geometry_to_vtkhdf`` (``resolution``, ``datasets``,
            ``length_unit``).
    """
    from yamc.vtkhdf import geometry_to_vtkhdf
    geometry_to_vtkhdf(path, self, **kwargs)


def _cell_to_vtkhdf(self, path, **kwargs):
    """Write cell to a VTK-HDF ImageData file with material and cell IDs.

    Args:
        path (str): Output file path (recommended: ``.vtkhdf``).
        **kwargs: Keyword arguments forwarded to
            ``yamc.vtkhdf.cell_to_vtkhdf`` (``resolution``, ``datasets``,
            ``length_unit``).
    """
    from yamc.vtkhdf import cell_to_vtkhdf
    cell_to_vtkhdf(path, self, **kwargs)


def _region_to_vtkhdf(self, path, *, resolution=10000, length_unit="cm"):
    """Write region to a VTK-HDF ImageData file.

    Args:
        path (str): Output file path (recommended: ``.vtkhdf``).
        resolution (int): Approximate total number of voxels (default 10 000).
        length_unit (str): Unit of the written coordinates, ``"cm"``
            (default), ``"m"``, ``"mm"`` or ``"km"``.
    """
    from yamc.vtkhdf import region_to_vtkhdf
    region_to_vtkhdf(path, self, resolution=resolution, length_unit=length_unit)


def _model_to_vtkhdf(self, path, **kwargs):
    """Write model geometry and/or sampled source points to one VTK-HDF file.

    By default writes both as a two-block PartitionedDataSetCollection
    (``geometry`` voxel grid + ``source`` point cloud, ParaView 5.12+).
    Pass ``include=("geometry",)`` or ``include=("source",)`` to write a
    plain single-dataset file instead.

    Args:
        path (str): Output file path (recommended: ``.vtkhdf``).
        **kwargs: Keyword arguments forwarded to
            ``yamc.vtkhdf.model_to_vtkhdf`` (``include``, ``resolution``,
            ``datasets``, ``samples``, ``length_unit``).
    """
    from yamc.vtkhdf import model_to_vtkhdf
    model_to_vtkhdf(path, self, **kwargs)


def _source_to_vtkhdf(self, path, **kwargs):
    """Write sampled source points to a VTK-HDF file for ParaView visualization.

    Args:
        path (str): Output file path (recommended extension: ``.vtkhdf``)
        **kwargs: Keyword arguments forwarded to
            ``yamc.vtkhdf.source_to_vtkhdf`` (``samples``, ``length_unit``).
    """
    from yamc.vtkhdf import source_to_vtkhdf
    source_to_vtkhdf(path, self, **kwargs)


def _tally_to_vtkhdf(self, path, **kwargs):
    """Write mesh tally results to a VTK-HDF file for ParaView visualization.

    Args:
        path (str): Output file path (recommended extension: ``.vtkhdf``)
        **kwargs: Keyword arguments forwarded to
            ``yamc.vtkhdf.mesh_tally_to_vtkhdf`` (``scores``, ``datasets``,
            ``sum_energy``, ``sum_nuclides``, ``volume_normalization``,
            ``scaling_factor``, ``length_unit``). Values are per source
            particle; for physical units such as W/m3, export the result
            instead: ``results.with_source_strength(s)[tally].to("W/m3").to_vtkhdf(...)``.
    """
    from yamc.vtkhdf import mesh_tally_to_vtkhdf
    mesh_tally_to_vtkhdf(path, self, **kwargs)


def _tracks_to_vtkhdf(self, path, *, length_unit="cm"):
    """Write particle tracks to a VTK-HDF PolyData file, one polyline per track.

    Opens in ParaView alongside ``model.to_vtkhdf(...)`` output. Per-point
    data: energy, weight, event type, cell ID; per-line data: particle type,
    particle ID, parent ID, generation, history.

    Args:
        path (str): Output file path (recommended: ``.vtkhdf``).
        length_unit (str): Unit of the written coordinates, ``"cm"``
            (default), ``"m"``, ``"mm"`` or ``"km"``. Use the model's unit to overlay.
    """
    from yamc.vtkhdf import tracks_to_vtkhdf
    tracks_to_vtkhdf(path, self, length_unit=length_unit)


def _weight_windows_to_vtkhdf(self, path, *, results=None, length_unit="cm"):
    """Write the lower and upper bounds to a VTK-HDF ImageData file for
    ParaView, one pair of arrays per energy group, NaN where a voxel has no
    window. With ``results`` from a run with ``weight_window_maps=True``, also
    write what these windows did in that run, voxel by voxel.

    Args:
        path (str): Output file path (recommended: ``.vtkhdf``).
        results (TransportResults): A run whose ``weight_window_maps`` to
            write beside the bounds; ``None`` (default) writes the bounds only.
        length_unit (str): Unit of the written coordinates, ``"cm"``
            (default), ``"m"``, ``"mm"`` or ``"km"``.
    """
    from yamc.vtkhdf import weight_windows_to_vtkhdf
    weight_windows_to_vtkhdf(path, self, results=results, length_unit=length_unit)


def _mesh_geometry_to_vtkhdf(self, path, *, length_unit="cm"):
    """Write the mesh's triangles and tets to a VTKHDF UnstructuredGrid file,
    for ParaView.

    Each cell carries ``volume_id``: the 1-based volume it belongs to (the
    solid id the mesher gave it), or -1 for a triangle in no volume. A
    surface two volumes share is written once, with the first of them. Its
    ``material_id`` is the 0-based index into ``volume_names``, or -1.

    Args:
        path (str | os.PathLike): Output file path (e.g. ``"model.vtkhdf"``).
        length_unit (str): Unit of the written coordinates, ``"cm"``
            (default), ``"m"``, ``"mm"`` or ``"km"``.
    """
    import os

    import numpy as np

    from yamc._vtkhdf_writer import mixed_to_vtkhdf, surface_to_vtkhdf
    from yamc.vtkhdf import _length_scale

    vertices = np.asarray(self.vertices, dtype="float64") * _length_scale(length_unit)

    path = os.fspath(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    triangles = self.triangles
    tri_volume = [-1] * len(triangles)
    for v in range(self.num_volumes):
        for t in self.volume_triangle_indices(v):
            if tri_volume[t] < 0:
                tri_volume[t] = v
    tets = self.tetrahedra
    tet_volume = [-1 if v is None else v for v in self.tet_volume_ids]
    material_id = tri_volume + tet_volume
    volume_id = [v + 1 if v >= 0 else -1 for v in material_id]
    cell_data = {"volume_id": volume_id, "material_id": material_id}
    if tets:
        mixed_to_vtkhdf(
            path, vertices, triangles, tets, cell_data=cell_data, length_unit=length_unit
        )
    else:
        surface_to_vtkhdf(
            path, vertices, triangles, cell_data=cell_data, length_unit=length_unit
        )


Geometry.to_vtkhdf = _geometry_to_vtkhdf
Cell.to_vtkhdf = _cell_to_vtkhdf
Region.to_vtkhdf = _region_to_vtkhdf
Halfspace.to_vtkhdf = _region_to_vtkhdf
Model.to_vtkhdf = _model_to_vtkhdf
NeutronSource.to_vtkhdf = _source_to_vtkhdf
PhotonSource.to_vtkhdf = _source_to_vtkhdf
Tally.to_vtkhdf = _tally_to_vtkhdf
WeightWindowBounds.to_vtkhdf = _weight_windows_to_vtkhdf
# The Pyodide wheel is built without the mesh feature, so has no MeshGeometry.
if "MeshGeometry" in globals():
    from yamc._tets import add_tets as _add_tets  # noqa: E402

    globals()["MeshGeometry"].to_vtkhdf = _mesh_geometry_to_vtkhdf
    globals()["MeshGeometry"].add_tets = _add_tets

    from yamc._tets import unstructured_mesh_to_vtkhdf as _um_to_vtkhdf  # noqa: E402

    globals()["UnstructuredMesh"].to_vtkhdf = _um_to_vtkhdf
Tracks.to_vtkhdf = _tracks_to_vtkhdf

# Browser-runnable HTML export -- defined in pure Python so it can build
# the wasm bundle + optional cross-section embedding from the templates
# that ship inside the wheel.
from yamc._export import to_html as _model_to_html  # noqa: E402

Model.to_html = _model_to_html


def _tallyresult_to_vtkhdf(self, path, **kwargs):
    """Write this mesh tally result to a VTK-HDF file for ParaView.

    Values are written in this result's units, so convert first for physical
    ones: ``results.with_source_strength(1e20)[tally].to("W/m3")``. Each mean
    and standard deviation dataset carries ``attrs["units"]``.

    Args:
        path (str): Output file path (recommended: ``.vtkhdf``).
        **kwargs: Keyword arguments forwarded to
            ``yamc.vtkhdf.tally_result_to_vtkhdf`` (``scores``, ``datasets``,
            ``sum_energy``, ``sum_nuclides``, ``length_unit``).
    """
    from yamc.vtkhdf import tally_result_to_vtkhdf
    tally_result_to_vtkhdf(path, self, **kwargs)


from yamc._core import TallyResult as _TallyResult  # noqa: E402
from yamc._xarray import to_dataset as _to_dataset, to_xarray as _to_xarray  # noqa: E402

_TallyResult.to_xarray = _to_xarray
_TallyResult.to_dataset = _to_dataset
_TallyResult.to_vtkhdf = _tallyresult_to_vtkhdf


# The types in each class's signature, which Jupyter shows on `?` and shift-tab.
from yamc._signatures import add_types as _add_types  # noqa: E402

_add_types()


# Every name above but the private ones, so it follows what `_core` exports.
__all__ = sorted(name for name in dir() if not name.startswith("_"))
