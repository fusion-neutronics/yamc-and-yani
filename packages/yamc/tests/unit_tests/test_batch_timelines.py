"""``transmute`` over materials on different timelines: each is solved on its
own schedule into one result, exactly as alone, and the getters that answer
for every material at once refuse rather than pick one timeline."""

import os

import pytest

import yamc

CHAIN = os.path.join("crates", "yamc", "tests", "transmutation-endf-b8.1-sfr.arrow")
HOUR = 3600.0


@pytest.fixture(autouse=True)
def _data():
    yamc.neutron_cross_section_data = "tests"
    yamc.transmutation_decay_data = CHAIN
    yamc.transmutation_reactions = CHAIN
    yamc.transmutation_fission_yields = CHAIN


def _iron(material_id):
    return yamc.Material({"Fe56": 1.0}, density=7.87, volume=1.0, temperature=294, id=material_id)


def _schedule(pulses):
    source = yamc.NeutronSource(energy=yamc.sources.Histogram([1e-5, 1e5, 2e7], [1e13, 1e14]))
    return yamc.PulseSchedule(
        [yamc.Pulse(rate=1e14, duration=HOUR, source=source), yamc.Cooldown(HOUR)] * pulses
    )


def test_each_material_comes_out_as_alone_on_its_own_times():
    results = yamc.transmute([_iron(1), _iron(2)], [_schedule(3), _schedule(1)])
    assert results.get_material_times(1) == pytest.approx([HOUR * k for k in range(7)])
    assert results.get_material_times(2) == pytest.approx([0.0, HOUR, 2 * HOUR])
    for material_id, pulses in [(1, 3), (2, 1)]:
        alone = _iron(material_id).transmute(_schedule(pulses))
        assert results.get_material_nuclides(material_id, 2 * pulses) == alone.get_material_nuclides(
            material_id, 2 * pulses
        )
    with pytest.raises(KeyError):
        results.get_material_times(99)
    for getter in ("times", "timesteps", "num_steps"):
        with pytest.raises(ValueError, match="get_material_times"):
            getattr(results, getter)


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
def test_step_queries_use_the_selected_materials_schedule(order):
    results = yamc.transmute(
        [_iron(i) for i in order],
        [yamc.PulseSchedule([yamc.Cooldown(HOUR)] * i) for i in order],
    )
    assert results.get_reaction_rates(2, 2) == {}
    assert results.get_production_routes(2, "Fe56", 2) is not None
    with pytest.raises(IndexError, match="states 0 \\(initial\\) to 1"):
        results.get_reaction_rates(1, 2)
    with pytest.raises(IndexError, match="initial composition"):
        results.get_reaction_rates(2, 0)


def test_one_timeline_reads_as_before():
    results = yamc.transmute([_iron(1), _iron(2)], _schedule(2))
    assert results.times == results.get_material_times(1) == results.get_material_times(2)
    assert results.num_steps == 4
