"""yani has no default transmutation library, as it has no default
cross-section library: a calculation that reads an unset transmutation source
refuses before any work, naming each one. Needs no nuclear data.
"""

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")

_SOURCES = (
    "transmutation_decay_data",
    "transmutation_reactions",
    "transmutation_fission_yields",
)


@pytest.fixture(autouse=True)
def _nothing_configured():
    yani.neutron_cross_section_data = None
    for setting in _SOURCES:
        setattr(yani, setting, None)


def _steel():
    return yani.Material({"Fe56": 0.7, "Cr52": 0.2, "Ni58": 0.1}, density=7.9, volume=1.0)


def _fuel():
    return yani.Material({"U235": 0.05, "U238": 0.95}, density=10.4, volume=1.0)


def _schedule():
    spectrum = yani.NeutronSource(energy=yani.sources.Histogram([1e-5, 1e5, 2e7], [1.0, 1.0]))
    return yani.PulseSchedule([yani.Pulse(rate=1e14, duration=(1, "d"), source=spectrum)])


def test_an_irradiation_names_every_unset_source():
    with pytest.raises(ValueError) as error:
        _fuel().transmute(_schedule())
    message = str(error.value)
    assert message.startswith("no transmutation data is configured"), message
    for setting in _SOURCES:
        assert f"{setting} is not set" in message, message
    # Each part names the libraries that publish it, and no package prefix,
    # so the message reads the same from yamc.
    assert (
        "Libraries that publish fission yields: endf-b8.1, jeff-4.0, jendl-5.0, ukfy-4.2."
        in message
    )
    assert "yani." not in message and "yamc." not in message, message


def test_an_irradiation_without_actinides_needs_no_fission_yields():
    with pytest.raises(ValueError) as error:
        _steel().transmute(_schedule())
    message = str(error.value)
    assert "transmutation_decay_data is not set" in message, message
    assert "transmutation_reactions is not set" in message, message
    assert "transmutation_fission_yields" not in message, message


def test_a_decay_quantity_names_the_decay_data_alone():
    with pytest.raises(ValueError) as error:
        _steel().activity()
    message = str(error.value)
    assert "transmutation_decay_data is not set" in message, message
    assert "transmutation_reactions" not in message, message


@pytest.mark.parametrize("setting", ("transmutation_reactions", "transmutation_fission_yields"))
def test_off_and_unset_read_back_apart(setting):
    assert getattr(yani, setting) is None
    setattr(yani, setting, False)
    assert getattr(yani, setting) is False
