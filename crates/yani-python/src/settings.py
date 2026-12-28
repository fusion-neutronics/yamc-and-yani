"""The settings of the package, read and set as its attributes, such as
``yani.nuclear_data = "endf-b8.1"``. Run in the module that holds their
``get_`` and ``set_`` functions, so the yamc and yani wheels share it.
"""

import types

DATA_SETTINGS = (
    "neutron_cross_section_data",
    "photon_cross_section_data",
    "transmutation_decay_data",
    "transmutation_reactions",
    "transmutation_fission_yields",
    "transmutation_branch_ratios",
)
SETTINGS = ("nuclear_data", *DATA_SETTINGS, "verbose")


def _setting(name):
    get, set_ = globals()[f"get_{name}"], globals()[f"set_{name}"]
    return property(lambda module: get(), lambda module, value: set_(value))


class SettingsModule(types.ModuleType):
    """What a package's module becomes."""

    def __setattr__(self, name, value):
        # A misspelt setting would otherwise be stored and never read.
        if not (
            name.startswith("_") or hasattr(self, name) or isinstance(value, types.ModuleType)
        ):
            raise AttributeError(f"{self.__name__} has no setting {name!r}; it has {SETTINGS}")
        super().__setattr__(name, value)

    @property
    def nuclear_data(self):
        """One library for every setting: the string all of them hold, or
        None when they differ. Setting it sets the neutron and photon cross
        sections, the decay data, reactions, fission yields and branch ratios;
        set any of those afterwards to take it from another library."""
        first, *others = (getattr(self, name) for name in DATA_SETTINGS)
        return first if all(first == other for other in others) else None

    @nuclear_data.setter
    def nuclear_data(self, value):
        for name in DATA_SETTINGS:
            setattr(self, name, value)


for _name in SETTINGS[1:]:
    setattr(SettingsModule, _name, _setting(_name))
