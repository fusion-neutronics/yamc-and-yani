"""What the schedule helpers and the physics settings do."""

import pytest

import yamc

LI6, LI7 = 6.0151, 7.0160


def test_average_molar_mass_is_the_atom_weighted_mean():
    lithium = yamc.Material(composition={"Li6": 0.25, "Li7": 0.75}, density=0.5)
    assert lithium.average_molar_mass() == pytest.approx(0.25 * LI6 + 0.75 * LI7, rel=1e-4)


def test_cooldowns_end_at_the_times_given():
    steps = yamc.cooldown_to([(1, "min"), (1, "h"), (1, "d")])
    assert yamc.PulseSchedule(steps[:2]).duration == pytest.approx(3600)
    assert yamc.PulseSchedule(steps).duration == pytest.approx(86400)
    with pytest.raises(ValueError):
        yamc.cooldown_to([(1, "h"), (1, "min")])


def test_a_pulse_train_starts_and_ends_on_a_burn():
    burn = yamc.Pulse(rate=2.0, duration=10.0, source=yamc.NeutronSource(energy=14.06e6))
    train = yamc.pulse_train(burn, dwell=(1, "min"), count=3)
    assert [type(s).__name__ for s in train] == ["Pulse", "Cooldown", "Pulse", "Cooldown", "Pulse"]
    schedule = yamc.PulseSchedule(train)
    assert schedule.duration == pytest.approx(3 * 10 + 2 * 60)


@pytest.mark.parametrize("threshold, upscatters", [(0.0, False), (400.0, True)])
def test_only_a_moving_target_speeds_a_neutron_up(monkeypatch, threshold, upscatters):
    """Below the free-gas threshold the target moves; at 0 it is at rest and only takes energy."""
    monkeypatch.setattr(yamc, "neutron_cross_section_data", {"Fe56": "tests/Fe56.arrow"})
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    sphere = yamc.Sphere(radius=5.0, boundary="vacuum")
    cell = yamc.Cell(region=sphere.below, material=iron)
    model = yamc.Model(
        geometry=yamc.Geometry(cell),
        source=yamc.NeutronSource(energy=0.0253),
        tallies=yamc.Tally(scores="flux", cells=cell, energy_bins=[0.0254, 1.0], name="faster"),
        free_gas_threshold=threshold,
        verbose=[],
    )
    assert model.free_gas_threshold == threshold
    faster = model.simulate_transport(total_particles=200, seed=1)["faster"].mean[0]
    assert (faster > 0) == upscatters
