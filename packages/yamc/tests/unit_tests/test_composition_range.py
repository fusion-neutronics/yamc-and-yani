"""A composition fraction given as a ``Range``, and what it does to a transmutation."""

import copy
import functools
import math
import pickle

import pytest
import yamc

DAY = 86400.0
GROUPS = [1e-5, 0.625, 1e5, 2e7]
FLUX = [1e12, 5e12, 1e14]
W = yamc.Range(0.02, 0.03)
INDIUM = yamc.Range(0.0, 0.01)
COMPOSITION_ONLY = yamc.DataUncertainty(seed=3, samples=256, sources=["composition"])


def _steel(iron=0.88, tungsten=W, indium=INDIUM, **kwargs):
    return yamc.Material(
        composition={"Al27": 0.09, "Fe56": iron, "W184": tungsten, "In115": indium},
        fraction_type="mass",
        density=7.8,
        volume=1.0,
        temperature=294,
        **kwargs,
    )


def _schedule():
    source = yamc.NeutronSource(energy=yamc.sources.Histogram(GROUPS, FLUX))
    return yamc.PulseSchedule([
        yamc.Pulse(rate=sum(FLUX), duration=DAY, source=source),
        yamc.Cooldown(duration=DAY),
    ])


@pytest.fixture(autouse=True)
def _set_cross_sections():
    yamc.neutron_cross_section_data = "tests"


@functools.cache
def _solved():
    steel = _steel()
    return steel, steel.transmute(_schedule(), data_uncertainty=COMPOSITION_ONLY)


@pytest.fixture
def ranged():
    return _solved()


def test_the_material_is_built_at_the_middle_of_its_ranges(ranged):
    steel, results = ranged
    middle = _steel(tungsten=0.025, indium=0.005)
    want = middle.get_atoms_per_barn_cm()
    assert steel.get_atoms_per_barn_cm() == pytest.approx(want, rel=1e-12)
    nominal = middle.transmute(_schedule())
    isomer = results.get_nuclide_density(steel.id, "In115_m1", 1)
    assert isomer > 0
    assert isomer == pytest.approx(nominal.get_nuclide_density(middle.id, "In115_m1", 1), rel=1e-9)


@pytest.mark.parametrize("quantity", ["activity", "decay_heat", "contact_dose"])
def test_the_effect_of_a_range_is_two_runs_at_its_ends(ranged, quantity):
    steel, results = ranged
    effect = results.get_composition_effect(steel.id, -1, quantity)
    assert set(effect) == {"In115", "W184"}

    def by_hand(iron, tungsten, indium):
        m = _steel(iron, tungsten, indium)
        return getattr(m.transmute(_schedule()).get_material(m.id, -1), quantity)()

    # Iron, the balance, makes room for whatever the ranged component gains.
    assert effect["In115"] == pytest.approx(
        (by_hand(0.885, 0.025, 0.0), by_hand(0.875, 0.025, 0.01)), rel=1e-7)
    assert effect["W184"] == pytest.approx(
        (by_hand(0.885, 0.02, 0.005), by_hand(0.875, 0.03, 0.005)), rel=1e-7)


def test_the_spread_is_that_of_a_uniform_fraction(ranged):
    steel, results = ranged
    full = _steel(iron=0.875, tungsten=0.025, indium=0.01).get_atoms_per_barn_cm()["In115"]
    # The solve is linear in the starting inventory, so In115_m1 carries the
    # spread of the In115 it is excited from. 256 samples place a sigma to about 3%.
    assert results.get_nuclide_uncertainty(steel.id, "In115", 0) == pytest.approx(
        full / math.sqrt(12), rel=0.1)
    ratios = [
        results.get_nuclide_uncertainty(steel.id, name, step)
        / results.get_nuclide_density(steel.id, name, step)
        for name, step in [("In115", 0), ("In115_m1", 1)]
    ]
    assert ratios[1] == pytest.approx(ratios[0], rel=1e-6)
    # Aluminium has no range and is not the balance.
    assert results.get_nuclide_uncertainty(steel.id, "Al27", 0) == pytest.approx(0, abs=1e-16)
    # And the total is the two ranges' own spreads, drawn independently.
    ends = results.get_composition_effect(steel.id, 1, "activity").values()
    total = results.get_activity_uncertainty(steel.id, 1).standard_deviation
    want = math.hypot(*(high - low for low, high in ends)) / math.sqrt(12)
    assert total == pytest.approx(want, rel=0.1)


def test_gas_is_per_atom_of_the_composition_a_replica_started_from(ranged):
    steel, results = ranged
    start = results.get_gas_production_uncertainty(steel.id, 0)
    assert all(gas.standard_deviation == 0.0 for gas in start.values())
    helium = results.get_gas_production_uncertainty(steel.id, 1)["He"]
    # Iron makes helium at about the mean rate, so the ranges barely move it.
    assert 0 < helium.standard_deviation < 0.02 * helium.mean


def test_the_report_says_what_was_drawn(ranged):
    steel, results = ranged
    info = results.get_data_uncertainty_info(steel.id)
    assert info["sources"] == ["composition"]
    assert info["composition_ranges"] == {"In115": (0.0, 0.01), "W184": (0.02, 0.03)}
    assert info["composition_balance"] == "Fe56"
    assert "material composition" not in info["not_perturbed"]
    assert "material composition not given as a range" in info["not_perturbed"]


def test_a_saved_result_keeps_its_ranges(ranged):
    steel, results = ranged
    back = pickle.loads(pickle.dumps(results))
    for quantity in ("activity", "contact_dose"):
        assert back.get_composition_effect(
            steel.id, 1, quantity) == results.get_composition_effect(steel.id, 1, quantity)
    assert back.get_nuclide_uncertainty(
        steel.id, "In115", 0) == results.get_nuclide_uncertainty(steel.id, "In115", 0)


def test_a_range_joins_the_default_sources():
    steel = _steel()
    request = yamc.DataUncertainty(samples=64)
    results = steel.transmute(_schedule(), data_uncertainty=request)
    assert "composition" in results.get_data_uncertainty_info(steel.id)["sources"]
    # Without a range there is nothing for the source to do.
    plain = _steel(tungsten=0.025, indium=0.005)
    results = plain.transmute(_schedule(), data_uncertainty=request)
    info = results.get_data_uncertainty_info(plain.id)
    assert "composition" not in info["sources"]
    assert "material composition" in info["not_perturbed"]
    assert results.get_nuclide_uncertainty(plain.id, "In115", 0) == 0.0
    assert results.get_composition_effect(plain.id, 1, "activity") is None


def test_a_batch_draws_each_materials_own_ranges():
    steels = [_steel(name="a"), _steel(tungsten=0.025, name="b")]
    results = yamc.transmute(steels, [_schedule()] * 2, data_uncertainty=COMPOSITION_ONLY)
    effects = [results.get_composition_effect(m.id, 1, "activity") for m in steels]
    assert [set(e) for e in effects] == [{"In115", "W184"}, {"In115"}]


def test_an_unknown_quantity_is_named(ranged):
    steel, results = ranged
    with pytest.raises(ValueError, match="contact_dose"):
        results.get_composition_effect(steel.id, 1, "dose")


def test_a_self_shielded_solve_refuses_a_range():
    foil = _steel()
    shape = {"self_shielding_chord": 0.1}
    with pytest.raises(ValueError, match="'W184' as a Range, and a self-shielded solve"):
        foil.transmute(_schedule(), data_uncertainty=yamc.DataUncertainty(samples=4), **shape)
    held = yamc.DataUncertainty(samples=4, sources=["half_life"])
    foil.transmute(_schedule(), data_uncertainty=held, **shape)


def _ball_run(**kwargs):
    steel = _steel(transmutable=True)
    sphere = yamc.Sphere(radius=5, boundary="vacuum")
    ball = yamc.Cell(region=sphere.below, material=steel)
    source = yamc.NeutronSource(energy=yamc.sources.Discrete([14e6], [1.0]))
    model = yamc.Model(geometry=yamc.Geometry([ball]), source=source)
    schedule = yamc.PulseSchedule([yamc.Pulse(rate=1e10, duration=DAY)])
    return steel, model.simulate_transmutation(schedule, total_particles=100, **kwargs)


def test_a_coupled_run_draws_a_range():
    steel, results = _ball_run(
        data_uncertainty=yamc.DataUncertainty(samples=4, sources=["statistical", "composition"]))
    info = results.get_data_uncertainty_info(steel.id)
    assert info["sources"] == ["statistical", "composition"]
    assert set(info["composition_ranges"]) == {"In115", "W184"}
    assert results.get_nuclide_uncertainty(steel.id, "In115", 0) > 0
    low, high = results.get_composition_effect(steel.id, 1, "activity")["In115"]
    assert low < results.get_material(steel.id, 1).activity() < high


def test_an_independent_run_refuses_a_range():
    uncertainty = yamc.DataUncertainty(samples=4)
    with pytest.raises(RuntimeError, match="'W184' as a Range.*use method=\"coupled\""):
        _ball_run(data_uncertainty=uncertainty, method="independent")


@pytest.mark.parametrize("low, high", [(-0.1, 0.1), (0.2, 0.2), (0.2, 0.1),
                                       (0.0, math.inf), (math.nan, 1.0)])
def test_bad_limits_are_refused(low, high):
    with pytest.raises(ValueError, match="0 <= low < high"):
        yamc.Range(low, high)


def test_a_composition_needs_a_balance():
    with pytest.raises(ValueError, match="every component is given as a Range"):
        yamc.Material(composition={"Fe56": yamc.Range(0.4, 0.6)}, density=1.0)
    with pytest.raises(ValueError, match="'Fe56'"):
        yamc.Material(composition={"Fe56": 0.1, "W184": yamc.Range(0.2, 0.8)}, density=1.0)


def test_a_range_is_shown_kept_by_copies_and_refused_by_a_mixture():
    steel = _steel()
    assert "Range: In115 0 to 0.01, balanced by Fe56" in str(steel)
    assert repr(INDIUM) == "Range(0.0, 0.01)"
    assert (INDIUM.low, INDIUM.high) == (0.0, 0.01)
    for other in (copy.deepcopy(steel), pickle.loads(pickle.dumps(steel))):
        assert str(other) == str(steel)
    with pytest.raises(ValueError, match="'W184' is given as a Range"):
        yamc.Material.mix_materials([steel, steel], [0.5, 0.5], "volume")


def test_elements_and_formulas_take_a_range():
    natural = yamc.Material(
        composition={"Fe": 0.99, "B4C": yamc.Range(0.0, 0.02)}, fraction_type="mass", density=7.8)
    assert "Range: B4C 0 to 0.02, balanced by Fe" in str(natural)
