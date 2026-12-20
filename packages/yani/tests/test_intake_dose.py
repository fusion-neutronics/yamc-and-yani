"""Ingestion and inhalation dose: each nuclide's activity times ICRP's
coefficient, and a warning that names ICRP for the activity it gives none for.

Iron with Co60 and Cs137, decayed on ENDF/B-VIII.1 data, which the tests
download as the other decay tests do. ICRP gives no coefficient for 7-second
N16, so the doses leave it out and warn.
"""

import math
import warnings

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")

# ICRP Publication 119, Tables F.1 and G.1, the largest form of each: f1 0.3
# for Co60 and f1 1 for Cs137 swallowed, lung absorption type S for both breathed.
INGESTION = {"Co60": 3.4e-9, "Cs137": 1.3e-8}
INHALATION = {"Co60": 3.1e-8, "Cs137": 3.9e-8}


@pytest.fixture(autouse=True)
def _decay_data():
    yani.transmutation_decay_data = "endf-b8.1"
    verbose = yani.verbose
    yield
    yani.verbose = verbose


def _steel(n16=0.0, volume=2.0):
    return yani.Material.from_atom_densities(
        {"Fe56": 8.4e-2, "Co60": 1e-9, "Cs137": 1e-9, "N16": n16}, volume=volume
    )


def _quietly(call):
    """``call()``, failing on any warning it gives."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call()


@pytest.mark.parametrize(
    ("method", "coefficients"),
    [("ingestion_dose", INGESTION), ("inhalation_dose", INHALATION)],
)
def test_each_nuclide_is_its_activity_times_icrps_largest_coefficient(method, coefficients):
    steel = _steel()
    activity = steel.activity(by_nuclide=True)
    dose = _quietly(lambda: getattr(steel, method)(by_nuclide=True))
    assert set(dose) == set(coefficients)
    for nuclide, coefficient in coefficients.items():
        assert dose[nuclide] == pytest.approx(activity[nuclide] * coefficient, rel=1e-14)
    assert getattr(steel, method)() == pytest.approx(sum(dose.values()), rel=1e-14)


@pytest.mark.parametrize(
    ("dose_units", "activity_units", "factor"),
    [("Sv", "Bq", 1.0), ("mSv/cm3", "Bq/cm3", 1e3), ("uSv/g", "Bq/g", 1e6)],
)
def test_the_units_scale_as_activity_does(dose_units, activity_units, factor):
    steel = _steel()
    activity = steel.activity(by_nuclide=True, units=activity_units)
    expected = factor * sum(activity[n] * c for n, c in INGESTION.items())
    assert steel.ingestion_dose(units=dose_units) == pytest.approx(expected, rel=1e-13)


def test_only_a_total_needs_a_volume():
    steel = _steel(volume=None)
    with pytest.raises(ValueError, match="requires material.volume"):
        steel.inhalation_dose()
    assert steel.inhalation_dose(units="Sv/kg") > 0.0


def test_what_icrp_gives_no_coefficient_is_left_out_and_blamed_on_icrp():
    steel = _steel(n16=1e-15)
    activity = steel.activity(by_nuclide=True)
    share = activity["N16"] / sum(activity.values())
    with pytest.warns(UserWarning) as caught:
        dose = steel.inhalation_dose(by_nuclide=True)
    assert set(dose) == set(INHALATION)
    (message,) = [str(w.message) for w in caught]
    assert message.startswith(
        "ICRP gives no inhalation dose coefficient for 1 radionuclide in the inventory "
        f"(N16), so the inhalation dose leaves out its activity, at most {share:.1%} of "
        "the total."
    )
    assert "Publication 72" in message


def test_a_gap_under_a_tenth_of_a_percent_warns_only_when_asked():
    steel = _steel(n16=1e-21)
    _quietly(steel.ingestion_dose)
    yani.verbose = ["data_gaps"]
    with pytest.warns(UserWarning, match=r"no ingestion dose coefficient .* \(N16\)"):
        steel.ingestion_dose()


def test_a_route_after_a_sievert_unit_picks_the_dose_anywhere_a_unit_picks_a_quantity():
    """Co60 alone: its dose halves in one half-life, which ``time_below`` finds."""
    co60 = yani.Material.from_atom_densities({"Fe56": 8.4e-2, "Co60": 1e-9}, volume=2.0)
    dose = co60.ingestion_dose(units="Sv/kg")
    series = _quietly(lambda: yani.largest_contributors([co60], units="Sv/kg ingested"))
    assert series["Co60"] == [pytest.approx(dose, rel=1e-14)]
    half_life = math.log(2) * 1e-9 * 1e24 * 2.0 / co60.activity()
    seconds = _quietly(lambda: co60.time_below(dose / 2, "Sv/kg ingested"))
    assert seconds == pytest.approx(half_life, rel=1e-6)
    with pytest.raises(ValueError, match="an intake dose"):
        co60.time_below(dose, "Sv/kg swallowed")


def test_a_warning_comes_from_the_functions_that_take_any_quantitys_unit():
    steel = _steel(n16=1e-15)
    with pytest.warns(UserWarning, match=r"no ingestion dose coefficient .* \(N16\)"):
        yani.largest_contributors([steel], units="Sv/cm3 ingested")
    with pytest.warns(UserWarning, match=r"no inhalation dose coefficient .* \(N16\)"):
        steel.time_below(1e-3, "Sv/cm3 inhaled")
