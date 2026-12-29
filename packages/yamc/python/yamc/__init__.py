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


# The Pyodide wheel is built without the mesh feature, so has no MeshGeometry.
if "MeshGeometry" in globals():
    from yamc._tets import add_tets as _add_tets  # noqa: E402

    globals()["MeshGeometry"].add_tets = _add_tets

# Browser-runnable HTML export -- defined in pure Python so it can build
# the wasm bundle + optional cross-section embedding from the templates
# that ship inside the wheel.
from yamc._export import to_html as _model_to_html  # noqa: E402

Model.to_html = _model_to_html


from yamc._core import TallyResult as _TallyResult  # noqa: E402
from yamc._xarray import to_dataset as _to_dataset, to_xarray as _to_xarray  # noqa: E402

_TallyResult.to_xarray = _to_xarray
_TallyResult.to_dataset = _to_dataset


# The types in each class's signature, which Jupyter shows on `?` and shift-tab.
from yamc._signatures import add_types as _add_types  # noqa: E402

_add_types()


# Every name above but the private ones, so it follows what `_core` exports.
__all__ = sorted(name for name in dir() if not name.startswith("_"))
