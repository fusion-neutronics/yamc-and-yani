"""Displacement damage from ``transmute(..., displacement_damage=True)``.

Damage energy per atom and NRT dpa, per element and for the material, with the
displacement threshold energies reported beside them. The arithmetic and the
fold are checked in Rust (``crates/yani-transmute/tests/displacement_damage.rs``);
these check the Python surface: what is returned, when, and what is refused.
"""

import pytest
import yamc

NUC_DATA = "tests"
DAY = 86400.0

ENERGY_GROUPS = [1e-5, 0.625, 1e5, 2e7]
FLUX = [1e12, 5e12, 1e14]


@pytest.fixture(autouse=True)
def _set_cross_sections():
    yamc.neutron_cross_section_data = NUC_DATA
    yield
    yamc.neutron_cross_section_data = None


def _iron(material_id=1, composition=None):
    return yamc.Material(
        composition=composition or {"Fe56": 1.0},
        density=7.87,
        volume=1.0,
        temperature=294,
        id=material_id,
    )


def _schedule():
    spectrum = yamc.NeutronSource(energy=yamc.sources.Histogram(ENERGY_GROUPS, FLUX))
    return yamc.PulseSchedule([
        yamc.Pulse(rate=sum(FLUX), duration=DAY, source=spectrum),
        yamc.Cooldown(duration=DAY),
    ])


def test_nothing_is_reported_unless_asked_for():
    results = _iron().transmute(_schedule())
    assert results.get_dpa(1) is None
    assert results.get_damage_energy(1) is None
    assert results.get_displacement_damage_info(1) is None


def test_dpa_and_damage_energy_per_state():
    plain = _iron().transmute(_schedule())
    results = _iron().transmute(_schedule(), displacement_damage=True)

    dpa = results.get_dpa(1)
    energy = results.get_damage_energy(1)
    assert len(dpa) == len(results.times) == 3
    assert dpa[0] == 0.0 and energy[0] == 0.0
    assert dpa[1] > 0.0 and energy[1] > 0.0
    # The cooldown adds nothing.
    assert dpa[2] == dpa[1] and energy[2] == energy[1]
    # NRT at the ASTM E521 value for iron.
    assert dpa[1] == pytest.approx(0.8 * results.get_damage_energy(1, element="Fe")[1] / 80.0, rel=1e-6)
    assert results.get_dpa(1, element="Fe")[1] == pytest.approx(dpa[1], rel=1e-6)

    info = results.get_displacement_damage_info(1)
    assert info["model"] == "NRT"
    assert info["efficiency"] == 0.8
    assert info["displacement_energies"]["Fe"] == {"energy": 40.0, "source": "ASTM E521"}

    # Asking for damage leaves the inventories as they were.
    for step in range(3):
        assert results.get_material_nuclides(1, step) == plain.get_material_nuclides(1, step)


def test_an_unknown_element_in_the_breakdown_is_refused():
    results = _iron().transmute(_schedule(), displacement_damage=True)
    with pytest.raises(ValueError, match="no dpa for element"):
        results.get_dpa(1, element="W")


def test_an_override_is_used_and_reported_as_the_users():
    default = _iron().transmute(_schedule(), displacement_damage=True)
    user = _iron().transmute(
        _schedule(), displacement_damage=True, displacement_energies={"Fe": 50.0}
    )
    assert user.get_displacement_damage_info(1)["displacement_energies"]["Fe"] == {
        "energy": 50.0,
        "source": "user",
    }
    # Iron's own dpa scales exactly with its threshold. The material total does
    # not: it is the atom-fraction-weighted sum over elements, and the products
    # (chromium from (n,a), for one) keep their own default thresholds, so the
    # total moves by slightly less than iron's share.
    assert user.get_dpa(1, element="Fe")[1] == pytest.approx(
        default.get_dpa(1, element="Fe")[1] * 40.0 / 50.0, rel=1e-12
    )
    assert user.get_dpa(1, element="Cr")[1] == pytest.approx(
        default.get_dpa(1, element="Cr")[1], rel=1e-12
    )
    assert user.get_dpa(1)[1] == pytest.approx(default.get_dpa(1)[1] * 40.0 / 50.0, rel=1e-6)


def test_an_element_without_a_displacement_energy_blocks_only_the_total():
    composition = {"Fe56": 0.9, "Li7": 0.1}
    results = _iron(composition=composition).transmute(_schedule(), displacement_damage=True)
    assert results.get_dpa(1, element="Fe")[1] > 0.0
    with pytest.raises(ValueError, match="Li.*displacement_energies"):
        results.get_dpa(1)
    given = _iron(composition=composition).transmute(
        _schedule(), displacement_damage=True, displacement_energies={"Li": 25.0}
    )
    assert given.get_dpa(1)[1] > 0.0


@pytest.mark.parametrize(
    "energies, message",
    [
        ({"Iron": 40.0}, "not an element symbol"),
        ({"Fe": 0.0}, "positive"),
        ({"Fe": float("nan")}, "positive"),
    ],
)
def test_bad_overrides_are_refused(energies, message):
    with pytest.raises(ValueError, match=message):
        _iron().transmute(_schedule(), displacement_damage=True, displacement_energies=energies)


def test_overrides_turn_the_damage_on():
    implied = _iron().transmute(_schedule(), displacement_energies={"Fe": 40.0})
    asked = _iron().transmute(
        _schedule(), displacement_damage=True, displacement_energies={"Fe": 40.0}
    )
    assert implied.get_dpa(1) == asked.get_dpa(1)


def test_several_materials_in_one_call():
    alone = _iron(1).transmute(_schedule(), displacement_damage=True)
    together = yamc.transmute(
        [_iron(1), _iron(2)], _schedule(), displacement_damage=True
    )
    assert together.get_dpa(1) == alone.get_dpa(1)
    assert together.get_dpa(2) == alone.get_dpa(1)


def test_dpa_carries_the_spread_of_the_flux():
    spectrum = yamc.NeutronSource(energy=yamc.sources.Histogram(ENERGY_GROUPS, FLUX))
    schedule = yamc.PulseSchedule([
        yamc.Pulse(
            rate=sum(FLUX),
            duration=DAY,
            source=spectrum,
            flux_standard_deviation=[0.1 * f for f in FLUX],
        ),
        yamc.Cooldown(duration=DAY),
    ])
    uncertainty = yamc.DataUncertainty(seed=1, samples=16, sources=["flux_spectrum"])
    results = _iron().transmute(
        schedule, displacement_damage=True, data_uncertainty=uncertainty
    )
    dpa = results.get_dpa_uncertainty(1, 1)
    assert dpa.nominal == results.get_dpa(1)[1]
    assert dpa.standard_deviation > 0.0
    # Per element, dpa is damage energy times a constant, so the two spread
    # alike.
    energy = results.get_damage_energy_uncertainty(1, 1, element="Fe")
    fe = results.get_dpa_uncertainty(1, 1, element="Fe")
    assert energy.standard_deviation / energy.nominal == pytest.approx(fe.standard_deviation / fe.nominal, rel=1e-9)
    # The cooldown adds nothing, so the spread carries over.
    assert results.get_dpa_uncertainty(1, 2).standard_deviation == dpa.standard_deviation
    assert results.get_data_uncertainty_info(1)["damage_energy"] == {}
    with pytest.raises(ValueError, match="no dpa for element"):
        results.get_dpa_uncertainty(1, 1, element="W")

    # Without data_uncertainty there is no spread to report.
    plain = _iron().transmute(_schedule(), displacement_damage=True)
    assert plain.get_dpa_uncertainty(1, 1) is None
