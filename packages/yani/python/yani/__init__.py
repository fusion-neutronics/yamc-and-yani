"""yani -- transmutation and activation without transport.

A material, an irradiation schedule and a neutron spectrum in; inventories,
activities and decay heat out. No geometry, no transport, no Monte Carlo.

``yamc`` is a superset of this package: it ships the same classes plus the
transport stack. The two are alternatives, not companions. Installing both puts
two extension modules in one process, so ``yamc.Material`` and ``yani.Material``
are distinct types and the nuclear-data configuration exists twice.
"""

import sys as _sys
from importlib.metadata import (
    PackageNotFoundError as _PackageNotFoundError,
    version as _pkg_version,
)

try:
    __version__ = _pkg_version("yani")
except _PackageNotFoundError:  # pragma: no cover - only without an installed dist
    __version__ = "0.0.0+unknown"

from yani._core import *  # noqa: F401,F403

# The git commit the extension was built from, and whether a tracked file
# differed from it. None when it was not built from a git checkout of this repository.
from yani._core import __commit__, __commit_dirty__  # noqa: F401

# PyO3 submodules of _core, same shape as yamc's.
from yani._core import _settings, data, materials, shapes, sources  # noqa: F401

# ``X as X`` marks intentional re-exports (PEP 484) for type checkers.
from yani._core import (  # noqa: F811
    Cooldown as Cooldown,
    DataUncertainty as DataUncertainty,
    Estimate as Estimate,
    LineEstimate as LineEstimate,
    Material as Material,
    NeutronSource as NeutronSource,
    PhotonContinuum as PhotonContinuum,
    Processing as Processing,
    Pulse as Pulse,
    PulseSchedule as PulseSchedule,
    TransmutationResults as TransmutationResults,
    transmute as transmute,
    available_nuclear_data_libraries as available_nuclear_data_libraries,  # noqa: F401
    lookup_photon_cross_section_data as lookup_photon_cross_section_data,  # noqa: F401
    lookup_neutron_cross_section_data as lookup_neutron_cross_section_data,  # noqa: F401
    set_neutron_cross_section_data_entry as set_neutron_cross_section_data_entry,  # noqa: F401
)

# Dotted imports (`from yani.sources import Histogram`) are registered by the
# extension itself, next to the `yani._core.<name>` registration it has always
# done, so a new submodule cannot arrive with only one of the two names.

# yani.nuclear_data, yani.verbose and the other settings are attributes of the
# package, backed by functions of the extension.
_sys.modules[__name__].__class__ = _settings.SettingsModule

# Every name above but the private ones, so it follows what `_core` exports.
__all__ = sorted(name for name in dir() if not name.startswith("_"))
