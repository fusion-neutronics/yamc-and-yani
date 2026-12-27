"""Generated weight windows make runs cheaper, for each kind of simulation.

The other weight-window tests check that windows leave the answer alone. Windows
can pass every one of those and be useless, or worse: windows that
split each history 10,000 ways still leave the answer right. These tests generate windows for a small shield and measure the gain over
an analog run, the ratio of ``1 / (relative_error**2 * collisions)``.

Work is counted in collisions, not seconds, and every seed is fixed, so a slow
or busy machine changes nothing. A change to the random stream does move a gain:
over eight generation seeds each case spread as its comment says, and its bound
sits well below the lowest. A failure means the windows really got worse.
"""
import math

import pytest
import yamc

DATA = "tests"
CHAIN = f"{DATA}/transmutation-endf-b8.1-sfr.arrow"


def _iron():
    m = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    m.read_nuclear_data({"Fe56": f"{DATA}/Fe56.arrow"}, photon_data={"Fe": f"{DATA}/Fe.arrow"})
    return m


def _box(x0, x1, half):
    def plane(axis, offset):
        return yamc.Plane(axis=axis, offset=offset)

    return (
        plane("x", x0).above & plane("x", x1).below
        & plane("y", -half).above & plane("y", half).below
        & plane("z", -half).above & plane("z", half).below
    )


def _slab(thickness, half, source, scored, coupled=False, energy_bins=None):
    """An iron slab with a point source 5 cm in front of it and a 10 cm cube
    detector 5 cm behind; returns a function from windows to the model."""
    world = yamc.Sphere(radius=2.5 * (half + thickness), boundary="vacuum")
    slab, detector = _box(0, thickness, half), _box(thickness + 5, thickness + 15, 5)
    cells = [
        yamc.Cell(name="slab", region=slab, material=_iron()),
        yamc.Cell(name="detector", region=detector),
        yamc.Cell(name="void", region=world.below & ~slab & ~detector),
    ]
    tally = yamc.Tally(scores=["flux"], cells=cells[1], particle=scored, name="detector",
                       energy_bins=energy_bins)

    def model(windows):
        return yamc.Model(
            geometry=yamc.Geometry(cells), source=source, tallies=[tally],
            variance_reduction=windows, transport_secondary_photons=coupled, verbose=[],
        )

    return model


def _neutrons():
    return yamc.NeutronSource(position=(-5, 0, 0), energy=yamc.sources.Discrete([14.06e6], [1.0]))


def _photons():
    return yamc.PhotonSource(position=(-5, 0, 0), energy=yamc.sources.Discrete([2.0e6], [1.0]))


def _idle_windows(particles):
    """Windows no weight ever leaves: an analog run that counts its collisions."""
    mesh = yamc.RegularRectangularMesh(lower_left=[-1e3] * 3, upper_right=[1e3] * 3, shape=[1, 1, 1])
    return [
        yamc.WeightWindowBounds(mesh=mesh, lower_bounds=[1e-30], upper_bounds=[1e30], particle=p)
        for p in particles
    ]


def _run(model, windows, histories, seed):
    """The detector's mean and relative error, and the collisions a history made."""
    result = model(windows).simulate_transport(
        total_particles=histories, seed=seed, weight_window_maps=True
    )
    stats, flux = result.weight_window_stats, result["detector"]
    assert flux.mean[0] > 0, "nothing scored"
    return flux.mean[0], flux.relative_error[0], stats["checks"] / stats["histories"]


def measure(case, seed):
    """``(gain, standard errors between the two means)`` of windows generated
    with ``seed``."""
    model, particles, generation, histories, analog_histories = CASES[case]()
    windows = model([]).generate_weight_windows(total_particles=generation, seed=seed)
    windows = windows if isinstance(windows, list) else [windows]
    analog = _run(model, _idle_windows(particles), analog_histories, seed=99)
    windowed = _run(model, windows, histories, seed=7)

    def merit(run, n):
        return 1.0 / (run[1] ** 2 * n * run[2])

    apart = abs(windowed[0] - analog[0]) / math.hypot(windowed[0] * windowed[1], analog[0] * analog[1])
    return merit(windowed, histories) / merit(analog, analog_histories), apart


CASES = {
    # Fast flux: slower neutrons stream through iron's 24 keV window and need
    # little help.
    "neutron": lambda: (
        _slab(40, 30, _neutrons(), "neutron", energy_bins=[1.0e6, 2.0e7]), ["neutron"], 20_000, 40_000, 1_000_000,
    ),
    "photon": lambda: (_slab(20, 20, _photons(), "photon"), ["photon"], 20_000, 40_000, 1_000_000),
    "coupled": lambda: (
        _slab(40, 40, _neutrons(), "photon", coupled=True), ["neutron", "photon"], 20_000, 40_000, 1_000_000,
    ),
}


def _dose_model(windows=None):
    """An iron ball that 14 MeV neutrons activate from its centre."""
    ball, world = yamc.Sphere(radius=25.0), yamc.Sphere(radius=100.0, boundary="vacuum")
    cells = [
        yamc.Cell(name="ball", region=ball.below, material=_iron()),
        yamc.Cell(name="hall", region=ball.above & world.below),
    ]
    source = yamc.NeutronSource(position=(0, 0, 0), energy=yamc.sources.Discrete([14.06e6], [1.0]))
    model = yamc.Model(geometry=yamc.Geometry(cells), source=source, tallies=None, verbose=[])
    if windows is not None:
        model.variance_reduction = windows
    return model


def measure_dose(seed):
    """``(gain per history, standard errors between the two means)`` for the
    decay photons' flux outside the ball an hour after irradiation."""
    yamc.transmutation_decay_data = CHAIN
    yamc.transmutation_reactions = CHAIN
    yamc.transmutation_fission_yields = CHAIN
    schedule = yamc.PulseSchedule(
        [yamc.Pulse(rate=1e12, duration=(1, "h")), yamc.Cooldown(duration=(1, "h"))]
    )
    mesh = yamc.RegularRectangularMesh(lower_left=[-5, -5, 30], upper_right=[5, 5, 40], shape=[1, 1, 1])
    tallies = [yamc.Tally(scores=["flux"], name="dose", particle="photon", mesh=mesh)]
    windows = _dose_model().generate_weight_windows(
        schedule=schedule, tallies=tallies, total_particles=4_000, seed=seed
    )

    def run(model, histories, seed):
        dose = yamc.simulate_decay_photons(
            model, schedule, tallies=tallies, total_particles=histories, seed=seed
        )["dose"]
        return dose.mean[-1][0], dose.standard_deviation[-1][0], dose.weight_window_stats

    analog, windowed = run(_dose_model(), 200_000, 11), run(_dose_model(windows), 20_000, 12)

    def merit(run, n):
        return (run[0] / run[1]) ** 2 / n

    apart = abs(windowed[0] - analog[0]) / math.hypot(windowed[1], analog[1])
    stats = windowed[2]
    return (
        merit(windowed, 20_000) / merit(analog, 200_000), apart, stats["particles"] / stats["histories"],
    )


# The lowest gain accepted, and the gains measured over generation seeds 1 to 8.
@pytest.mark.parametrize("case, least", [
    ("neutron", 2.0),  # 5.3 to 16
    ("photon", 4.0),  # 12 to 40
    ("coupled", 1.5),  # 4.0 to 85, over seeds 1 to 7
])
def test_generated_windows_beat_an_analog_run(case, least):
    gain, apart = measure(case, seed=1)
    assert apart < 5.0, f"{case}: windowed and analog means are {apart:.1f} standard errors apart"
    assert gain > least, f"{case}: the windows' gain over analog fell to {gain:.2f}"


def test_shutdown_dose_windows_beat_an_analog_run():
    # An analog shutdown dose run counts no particles, so its gain is per
    # history, with a limit of its own on what a history costs. Over
    # generation seeds 1 to 3 the gain was 49 to 89, at 82 to 87 particles.
    gain, apart, particles = measure_dose(seed=1)
    assert apart < 5.0, f"windowed and analog doses are {apart:.1f} standard errors apart"
    assert gain > 15.0, f"the windows' gain per history over analog fell to {gain:.1f}"
    assert particles < 200.0, f"a history now makes {particles:.0f} particles"


def measure_r2s(seed):
    """As :func:`measure_dose`, by R2S behind a 30 cm iron slab activated on a
    mesh, 14 MeV neutrons in front."""
    yamc.transmutation_decay_data = CHAIN
    yamc.transmutation_reactions = CHAIN
    yamc.transmutation_fission_yields = CHAIN
    schedule = yamc.PulseSchedule(
        [yamc.Pulse(rate=1e12, duration=(1, "h")), yamc.Cooldown(duration=(1, "h"))]
    )
    slab = _slab(30, 30, _neutrons(), "neutron")
    activated = yamc.RegularRectangularMesh(lower_left=[0, -30, -30], upper_right=[30, 30, 30], shape=[6, 3, 3])
    behind = yamc.RegularRectangularMesh(lower_left=[35, -5, -5], upper_right=[45, 5, 5], shape=[1, 1, 1])
    tallies = [yamc.Tally(scores=["flux"], name="dose", particle="photon", mesh=behind)]

    def model(windows=None):
        m = yamc.Model(geometry=slab([]).geometry, source=_neutrons(), tallies=None, verbose=[])
        if windows is not None:
            m.variance_reduction = windows
        return m

    windows = model().generate_weight_windows(
        schedule=schedule, tallies=tallies, total_particles=12_000, seed=seed
    )

    def run(model, histories, seed):
        dose = yamc.simulate_decay_photons(
            model, schedule, tallies=tallies, total_particles=histories, seed=seed, method="r2s", mesh=activated
        )["dose"]
        return dose.mean[-1][0], dose.standard_deviation[-1][0], dose.weight_window_stats

    analog, windowed = run(model(), 200_000, 11), run(model(windows), 40_000, 12)

    def merit(run, n):
        return (run[0] / run[1]) ** 2 / n

    apart = abs(windowed[0] - analog[0]) / math.hypot(windowed[1], analog[1])
    stats = windowed[2]
    return (
        merit(windowed, 40_000) / merit(analog, 200_000), apart, stats["particles"] / stats["histories"],
    )


def test_r2s_windows_beat_an_analog_run():
    # Per history, with a limit on what one costs, as for N1S above. Over
    # generation seeds 1 to 8 the gain was 15 to 27 but for one of 2.5, whose
    # run a few heavy histories carried, at 1.8 to 3.7 particles.
    gain, apart, particles = measure_r2s(seed=1)
    assert apart < 5.0, f"windowed and analog doses are {apart:.1f} standard errors apart"
    assert gain > 4.0, f"the windows' gain per history over analog fell to {gain:.1f}"
    assert particles < 12.0, f"a history now makes {particles:.1f} particles"
