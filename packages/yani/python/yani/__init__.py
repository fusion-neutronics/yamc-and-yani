"""yani -- transmutation and activation without transport.

A material, an irradiation schedule and a neutron spectrum in; inventories,
activities and decay heat out. No geometry, no transport, no Monte Carlo.

``yamc`` is a superset of this package: it ships the same classes plus the
transport stack. The two are alternatives, not companions. Installing both puts
two extension modules in one process, so ``yamc.Material`` and ``yani.Material``
are distinct types and the nuclear-data configuration exists twice.
"""

import sys as _sys
import types as _types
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
from yani._core import data, materials, shapes, sources  # noqa: F401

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
    get_neutron_cross_section_data as _get_neutron_cross_section_data,
    get_photon_cross_section_data as _get_photon_cross_section_data,
    available_nuclear_data_libraries as available_nuclear_data_libraries,  # noqa: F401
    lookup_photon_cross_section_data as lookup_photon_cross_section_data,  # noqa: F401
    get_transmutation_branch_ratios as _get_transmutation_branch_ratios,
    get_transmutation_decay_data as _get_transmutation_decay_data,
    get_verbose as _get_verbose,
    get_transmutation_fission_yields as _get_transmutation_fission_yields,
    get_transmutation_reactions as _get_transmutation_reactions,
    lookup_neutron_cross_section_data as lookup_neutron_cross_section_data,  # noqa: F401
    set_neutron_cross_section_data as _set_neutron_cross_section_data,
    set_photon_cross_section_data as _set_photon_cross_section_data,
    set_neutron_cross_section_data_entry as set_neutron_cross_section_data_entry,  # noqa: F401
    set_transmutation_branch_ratios as _set_transmutation_branch_ratios,
    set_transmutation_decay_data as _set_transmutation_decay_data,
    set_verbose as _set_verbose,
    set_transmutation_fission_yields as _set_transmutation_fission_yields,
    set_transmutation_reactions as _set_transmutation_reactions,
)

# Dotted imports (`from yani.sources import Histogram`) are registered by the
# extension itself, next to the `yani._core.<name>` registration it has always
# done, so a new submodule cannot arrive with only one of the two names.


_DATA_SETTINGS = (
    "neutron_cross_section_data",
    "photon_cross_section_data",
    "transmutation_decay_data",
    "transmutation_reactions",
    "transmutation_fission_yields",
    "transmutation_branch_ratios",
)
_SETTINGS = ("nuclear_data", *_DATA_SETTINGS, "verbose")


class _YaniModule(_types.ModuleType):
    """Module subclass exposing the nuclear-data sources as properties, so
    ``yani.neutron_cross_section_data = "endf-b8.1"`` reads like a setting rather than
    a function call. Same six settings, and the same global state, as yamc.
    """

    def __setattr__(self, name, value):
        if name == "cross_section_data":
            raise AttributeError(
                "cross_section_data was removed; set neutron_cross_section_data "
                "and photon_cross_section_data independently"
            )
        # A misspelt setting would otherwise be stored and never read.
        if not (
            name.startswith("_") or hasattr(self, name) or isinstance(value, _types.ModuleType)
        ):
            raise AttributeError(f"{__name__} has no setting {name!r}; it has {_SETTINGS}")
        super().__setattr__(name, value)

    @property
    def nuclear_data(self):
        """One library for every setting: the string all of them hold, or
        None when they differ. Setting it sets the neutron and photon cross
        sections, the decay data, reactions, fission yields and branch ratios;
        set any of those afterwards to take it from another library."""
        first, *others = (getattr(self, name) for name in _DATA_SETTINGS)
        return first if all(first == other for other in others) else None

    @nuclear_data.setter
    def nuclear_data(self, value):
        for name in _DATA_SETTINGS:
            setattr(self, name, value)

    @property
    def neutron_cross_section_data(self):
        return _get_neutron_cross_section_data()

    @neutron_cross_section_data.setter
    def neutron_cross_section_data(self, value):
        _set_neutron_cross_section_data(value)

    @property
    def photon_cross_section_data(self):
        return _get_photon_cross_section_data()

    @photon_cross_section_data.setter
    def photon_cross_section_data(self, value):
        _set_photon_cross_section_data(value)

    @property
    def transmutation_decay_data(self):
        return _get_transmutation_decay_data()

    @transmutation_decay_data.setter
    def transmutation_decay_data(self, value):
        _set_transmutation_decay_data(value)

    @property
    def verbose(self):
        return _get_verbose()

    @verbose.setter
    def verbose(self, value):
        _set_verbose(value)

    @property
    def transmutation_reactions(self):
        return _get_transmutation_reactions()

    @transmutation_reactions.setter
    def transmutation_reactions(self, value):
        _set_transmutation_reactions(value)

    @property
    def transmutation_fission_yields(self):
        return _get_transmutation_fission_yields()

    @transmutation_fission_yields.setter
    def transmutation_fission_yields(self, value):
        _set_transmutation_fission_yields(value)

    @property
    def transmutation_branch_ratios(self):
        return _get_transmutation_branch_ratios()

    @transmutation_branch_ratios.setter
    def transmutation_branch_ratios(self, value):
        _set_transmutation_branch_ratios(value)


_sys.modules[__name__].__class__ = _YaniModule

# The properties above are how these are read and set.
for _name in (*_DATA_SETTINGS, "verbose"):
    globals().pop(f"get_{_name}", None)
    globals().pop(f"set_{_name}", None)
del _name


# `Enriched` and `enriched()` are a pyclass and pyfunction in the bindings
# crate, arriving through the `_core` star-import above. They were a dataclass
# here and a second, unrelated dataclass in yamc, so the two wheels disagreed on
# the type and the generated stub had to name one wheel and import it into the
# other.


# Without this, `sys` and `types` above are public attributes of the package and
# `from yani import *` drags them in. yamc has had the same guard since it grew
# its own module-property shim. The transport-only classes are not a concern
# here: `register_classes` does not add them to this wheel.
#
# `dir()` inside a comprehension has its own scope in Python 3, hence the temp.
_public_names = dir()
__all__ = sorted(
    name
    for name in _public_names
    if not name.startswith("_") and name not in {"sys", "types"}
)
del _public_names
