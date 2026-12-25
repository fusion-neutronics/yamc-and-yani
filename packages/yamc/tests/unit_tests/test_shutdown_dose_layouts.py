"""simulate_decay_photons: shutdown dose of one model whose bodies move between steps.

An iron ball (the body "rod", in a void hall) is irradiated by 14 MeV neutrons
at the origin. The dose is a photon flux in a box just above it. Later steps
take the ball out, move it 200 cm up, or put it back.
"""
import numpy as np
import pytest
import yamc

CHAIN = "tests/transmutation-endf-b8.1-sfr.arrow"
PARTICLES = 3000


@pytest.fixture(autouse=True)
def _chain():
    yamc.transmutation_decay_data = CHAIN
    yamc.transmutation_reactions = CHAIN
    yamc.transmutation_fission_yields = CHAIN


def _iron():
    mat = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    mat.read_nuclear_data({"Fe56": "tests/Fe56.arrow"}, photon_data={"Fe": "tests/Fe.arrow"})
    return mat


def _source(energy=14.06e6):
    return yamc.NeutronSource(position=(0, 0, 0), energy=yamc.sources.Discrete([energy], [1.0]))


def _rod():
    """The movable body: an iron ball of radius 5 at the origin."""
    ball = yamc.Cell(name="rod", region=yamc.Sphere(radius=5.0).below, material=_iron())
    return yamc.Body(name="rod", cells=[ball])


def _model(rod=None, source=None):
    """A void hall holding the body "rod"."""
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    hall = yamc.Cell(name="space", region=world.below, bodies=[rod or _rod()])
    return yamc.Model(geometry=yamc.Geometry([hall]), source=source or _source(), verbose=[])


# A box just above the ball's starting position, and one as far above where
# it moves to.
MESH = yamc.RegularRectangularMesh(lower_left=[-10, -10, 6], upper_right=[10, 10, 26],
                                   shape=[1, 1, 1])
THERE = yamc.RegularRectangularMesh(lower_left=[-10, -10, 206], upper_right=[10, 10, 226],
                                    shape=[1, 1, 1])


def _tally(name="dose", mesh=MESH):
    return yamc.Tally(scores=["flux"], name=name, mesh=mesh, particle="photon")


def _total(dose):
    return np.array(dose.mean).sum(axis=1)


def _dose(steps, model=None, **kwargs):
    kwargs = {"total_particles": PARTICLES, "seed": 3, **kwargs}
    return yamc.simulate_decay_photons(
        model or _model(), yamc.PulseSchedule(steps), tallies=[_tally()], **kwargs
    )["dose"]


def _n1s(steps, model):
    """The same problem the established way: one coupled N1S run, time-corrected."""
    tally = yamc.Tally(scores=["flux"], name="dose", mesh=MESH, particle="photon",
                       parent_nuclides=model.radionuclides())
    n1s = yamc.Model(geometry=model.geometry, tallies=[tally], source=_source(),
                     transport_secondary_photons=True, use_decay_photons=True, verbose=[])
    result = n1s.simulate_transport(total_particles=PARTICLES, seed=3)[tally]
    return yamc.PulseSchedule(steps).time_correct_tally(result)


# --- one machine throughout: the coupled N1S estimate ---------------------------

def test_an_unchanged_machine_matches_time_correct_tally():
    model = _model()
    steps = [
        yamc.Pulse(source=_source(), rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h")),
        yamc.Cooldown(duration=(1, "d")),
    ]
    dose = _dose(steps, model)
    ref = _n1s(steps, model)

    one_run, single = _total(dose), np.array(ref.mean).sum(axis=1)
    sigma = np.hypot(np.array(dose.standard_deviation).sum(axis=1), np.array(ref.standard_deviation).sum(axis=1))
    assert np.all(one_run > 0)
    assert np.all(np.abs(one_run - single) < 5 * sigma), (one_run, single, sigma)
    assert dose.times == [3600.0, 7200.0, 7200.0 + 86400.0]
    # Decays through the cooling, and the breakdown sums to the total.
    assert one_run[0] > one_run[1] > one_run[2]
    by_nuc = sum(np.array(v).sum(axis=1) for v in dose.by_nuclide.values())
    np.testing.assert_allclose(by_nuc, one_run, rtol=1e-9)
    # keyed by emitter, as R2S keys it, not by decay path
    assert dose.by_nuclide and not any(">" in k for k in dose.by_nuclide)
    # Without a source of its own, a pulse irradiates with the model's.
    model_source = _dose([yamc.Pulse(rate=1e12, duration=(1, "h"))] + steps[1:], model)
    np.testing.assert_allclose(model_source.mean, dose.mean, rtol=1e-12)


def test_an_unchanged_machine_has_the_single_model_n1s_error():
    # The estimator is the coupled N1S one, so its standard error is too (the
    # neutron transport's noise included).
    model = _model()
    steps = [yamc.Pulse(source=_source(), rate=1e12, duration=(1, "h")),
             yamc.Cooldown(duration=(1, "h"))]
    one_run = np.array(_dose(steps, model).standard_deviation)[:, 0]
    single = np.array(_n1s(steps, model).standard_deviation)[:, 0]
    assert np.all(one_run > 0)
    assert np.all((one_run / single > 0.75) & (one_run / single < 1.33)), (one_run, single)


def test_reported_error_matches_the_seed_to_seed_spread():
    """The standard error is that of the whole calculation: across independent
    seeds the results scatter by what each run reports. Two irradiations with
    two sources, a move, and few histories, so the neutron transport's noise
    dominates and would be missed if left out."""
    model = _model()
    sched = yamc.PulseSchedule([
        yamc.Pulse(source=_source(2.45e6), rate=1e12, duration=(1, "h")),
        yamc.Pulse(source=_source(), rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h"), layout={"rod": (0, 0, 200)}),
    ])
    tally = _tally("there", THERE)
    means, stds = [], []
    for seed in range(1, 41):
        d = yamc.simulate_decay_photons(model, sched, tallies=[tally], total_particles=200,
                                        seed=seed)["there"]
        means.append(np.array(d.mean)[:, 0])
        stds.append(np.array(d.standard_deviation)[:, 0])
    spread = np.array(means).std(axis=0, ddof=1)
    reported = np.array(stds).mean(axis=0)
    # Step 2, the moved ball: 40 seeds pin the spread to about 12%, more with
    # the heavy tail of a few activated histories.
    assert reported[2] > 0
    assert 0.6 < spread[2] / reported[2] < 1.6, (spread, reported)


def test_same_seed_same_answer_whatever_the_threads():
    steps = [yamc.Pulse(rate=1e12, duration=(1, "h")),
             yamc.Cooldown(duration=(1, "h"), layout={"rod": (0, 0, 200)})]
    one, two = (_dose(steps, total_particles=500, seed=4, threads=t) for t in (1, 2))
    assert np.allclose(one.mean, two.mean, rtol=1e-12, atol=0)
    assert np.allclose(one.standard_deviation, two.standard_deviation, rtol=1e-9, atol=0)


# --- taking out, putting back and moving a body --------------------------------

def test_a_body_taken_out_stops_emitting_and_keeps_decaying_while_away():
    pulse = [yamc.Pulse(rate=1e12, duration=(1, "h"))]
    away = _total(_dose(pulse + [
        yamc.Cooldown(duration=(1, "h"), layout={"rod": None}),
        yamc.Cooldown(duration=(1, "h"), layout={}),
    ]))
    stayed = _total(_dose(pulse + [
        yamc.Cooldown(duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h")),
    ]))
    # Out of the machine it emits nothing there...
    assert away[1] == 0.0
    # ...and back in, it has decayed as if it had never left: the same
    # photons on the same random-number streams, in the same configuration.
    assert away[2] == pytest.approx(stayed[2], rel=1e-12)


def test_a_moved_body_carries_its_activation():
    model = _model()
    tallies = [_tally(), _tally("there", THERE)]

    def run(cooldown):
        sched = yamc.PulseSchedule([yamc.Pulse(rate=1e12, duration=(1, "h")), cooldown])
        dose = yamc.simulate_decay_photons(model, sched, tallies=tallies,
                                           total_particles=PARTICLES, seed=3)
        return _total(dose["dose"])[1], _total(dose["there"])[1]

    here_moved, there_moved = run(
        yamc.Cooldown(duration=(1, "h"), layout={"rod": (0, 0, 200)}))
    here_stayed, there_stayed = run(yamc.Cooldown(duration=(1, "h")))
    # The same box relative to the ball, so the activation that moved shows
    # up there as it did here when the ball stayed put.
    assert there_moved > 0.0 and here_stayed > 0.0
    assert there_moved == pytest.approx(here_stayed, rel=0.25)
    # And it is gone from where the ball was.
    assert here_moved < 0.05 * here_stayed
    assert there_stayed < 0.05 * there_moved


def test_layouts_take_a_body_a_name_or_a_matrix():
    rod = _rod()
    model = _model(rod=rod)
    matrix = np.eye(4)
    matrix[2, 3] = 200.0
    by_body = yamc.Cooldown(duration=(1, "h"), layout={rod: (0, 0, 200)})
    by_matrix = yamc.Cooldown(duration=(1, "h"), layout={"rod": matrix.tolist()})
    assert by_body.layout == by_matrix.layout
    assert by_body.layout["rod"][2][3] == 200.0
    assert yamc.Cooldown(duration=1.0, layout={"rod": None}).layout == {"rod": None}
    assert yamc.Cooldown(duration=1.0).layout is None
    assert yamc.Pulse(rate=1.0, duration=1.0, layout={}).layout == {}
    pulse = yamc.Pulse(rate=1e12, duration=(1, "h"))
    moved = _dose([pulse, by_body], model)
    as_matrix = _dose([pulse, by_matrix], model)
    np.testing.assert_allclose(moved.mean, as_matrix.mean, rtol=1e-12)


def test_a_body_put_in_activates_only_from_when_it_is_in():
    dose = _total(_dose([
        yamc.Pulse(rate=1e12, duration=(1, "h"), layout={"rod": None}),
        yamc.Cooldown(duration=(1, "h")),
        yamc.Pulse(rate=1e12, duration=(1, "h"), layout={}),
        yamc.Cooldown(duration=(1, "h")),
    ]))
    assert dose[0] == 0.0 and dose[1] == 0.0
    assert dose[2] > 0.0 and dose[3] > 0.0


def test_a_layout_holds_until_the_next_one():
    steps = [
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h"), layout={"rod": (0, 0, 200)}),
        yamc.Cooldown(duration=(1, "h")),
    ]
    tallies = [_tally(), _tally("there", THERE)]
    dose = yamc.simulate_decay_photons(_model(), yamc.PulseSchedule(steps), tallies=tallies,
                                       total_particles=PARTICLES, seed=3)
    here, there = _total(dose["dose"]), _total(dose["there"])
    assert there[1] > 0.0 and there[2] > 0.0
    assert here[2] < 0.05 * here[0]


# --- errors -----------------------------------------------------------------

def test_a_layout_naming_no_body_raises():
    with pytest.raises(ValueError, match="no body of that name"):
        _dose([yamc.Pulse(rate=1e12, duration=(1, "h")),
               yamc.Cooldown(duration=(1, "h"), layout={"lid": (0, 0, 1)})])


def test_a_move_out_of_the_host_raises():
    with pytest.raises(ValueError, match="protrudes past its host"):
        _dose([yamc.Pulse(rate=1e12, duration=(1, "h")),
               yamc.Cooldown(duration=(1, "h"), layout={"rod": (0, 0, 398)})])


def test_a_non_rigid_move_raises():
    scale = np.diag([2.0, 1.0, 1.0, 1.0]).tolist()
    with pytest.raises(ValueError, match="orthonormal"):
        _dose([yamc.Pulse(rate=1e12, duration=(1, "h")),
               yamc.Cooldown(duration=(1, "h"), layout={"rod": scale})])


def test_layout_shape_errors():
    with pytest.raises(ValueError, match="translation"):
        yamc.Cooldown(duration=1.0, layout={"rod": (0, 1)})
    with pytest.raises(TypeError, match="dict"):
        yamc.Cooldown(duration=1.0, layout=[("rod", (0, 0, 1))])
    with pytest.raises(ValueError, match="named bodies"):
        yamc.Cooldown(duration=1.0, layout={3: (0, 0, 1)})


def test_a_schedule_with_layouts_points_at_simulate_decay_photons():
    moving = yamc.PulseSchedule([yamc.Pulse(rate=1.0, duration=1.0),
                                 yamc.Cooldown(duration=1.0, layout={"rod": None})])
    with pytest.raises(ValueError, match="simulate_decay_photons"):
        moving.time_correct_tally(None)


def test_tally_and_source_arguments_are_checked():
    model = _model()
    sched = yamc.PulseSchedule([yamc.Pulse(rate=1.0, duration=1.0)])
    unnamed = yamc.Tally(scores=["flux"], particle="photon")
    with pytest.raises(ValueError, match="name"):
        yamc.simulate_decay_photons(model, sched, tallies=[unnamed], total_particles=10)
    binned = yamc.Tally(scores=["flux"], name="b", particle="photon", parent_nuclides=["Mn56"])
    with pytest.raises(ValueError, match="parent_nuclides"):
        yamc.simulate_decay_photons(model, sched, tallies=[binned], total_particles=10)
    for not_photons in (yamc.Tally(scores=["flux"], name="n", particle="neutron"),
                        yamc.Tally(scores=["flux"], name="all"),
                        yamc.Tally(scores=["flux"], name="np",
                                   dose_coefficients=("neutron_photon", "AP"))):
        for method in ("n1s", "r2s"):
            with pytest.raises(ValueError, match="photons only"):
                yamc.simulate_decay_photons(model, sched, tallies=[not_photons],
                                            total_particles=10, method=method)
    with pytest.raises(ValueError, match="at least 1"):
        yamc.simulate_decay_photons(model, sched, tallies=[_tally()], total_particles=0)
    photons = yamc.PhotonSource(position=(0, 0, 0), energy=yamc.sources.Discrete([1e6], [1.0]))
    with pytest.raises(ValueError, match="neutron sources"):
        yamc.simulate_decay_photons(_model(source=photons), sched, tallies=[_tally()],
                                    total_particles=10)


# --- units -------------------------------------------------------------------

def test_a_mesh_dose_converts_per_volume():
    """The dose is per bin, in the tally's unit per second; a per-volume unit
    divides by the mesh element, here 20 x 20 x 20 cm."""
    flux = _tally()
    dose_rate = yamc.Tally(scores=["flux"], name="dose_rate", mesh=MESH, particle="photon",
                           dose_coefficients=("photon", "AP"))
    results = yamc.simulate_decay_photons(
        _model(),
        yamc.PulseSchedule([
            yamc.Pulse(rate=1e12, duration=(1, "h")),
            yamc.Cooldown(duration=(1, "h")),
        ]),
        tallies=[flux, dose_rate], total_particles=PARTICLES, seed=3,
    )
    volume = 20.0 ** 3

    flux_dose = results["dose"]
    assert flux_dose.units == ["cm/s"]
    np.testing.assert_allclose(
        flux_dose.to("1/(cm2 s)").mean, np.array(flux_dose.mean) / volume, rtol=1e-12
    )

    sv = results["dose_rate"]
    assert sv.units == ["pSv·cm²·cm/s"]
    usv_h = sv.to("uSv/h")
    assert usv_h.units == ["uSv/h"]
    np.testing.assert_allclose(
        usv_h.mean, np.array(sv.mean) * 1e-12 * 3600 * 1e6 / volume, rtol=1e-12
    )
    assert np.array(usv_h.mean)[0].sum() > 0.0


# --- stop conditions ------------------------------------------------------------

@pytest.mark.parametrize("method", ["n1s", "r2s"])
def test_max_runtime_alone_stops_the_whole_calculation(method):
    schedule = yamc.PulseSchedule([
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h")),
    ])
    dose = yamc.simulate_decay_photons(_model(), schedule, tallies=[_tally()], max_runtime=2.0,
                                       method=method)["dose"]
    assert _total(dose)[1] > 0


def test_a_stop_condition_is_needed():
    schedule = yamc.PulseSchedule([yamc.Pulse(rate=1.0, duration=1.0)])
    with pytest.raises(ValueError, match="total_particles, max_runtime or both"):
        yamc.simulate_decay_photons(_model(), schedule, tallies=[_tally()])


def test_r2s_of_iron_needs_no_fission_yields():
    yamc.transmutation_fission_yields = None
    schedule = yamc.PulseSchedule([
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h")),
    ])
    dose = yamc.simulate_decay_photons(_model(), schedule, tallies=[_tally()],
                                       total_particles=500, method="r2s")["dose"]
    assert _total(dose)[1] > 0


@pytest.mark.parametrize("method", ["n1s", "r2s"])
def test_a_cell_dose_converts_per_volume(method):
    """A cell tally's dose divides by the cell's volume, as from transport,
    with every energy bin of the cell sharing it."""
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    box = None
    for axis, a, b in zip("xyz", (-10.0, -10.0, 6.0), (10.0, 10.0, 26.0)):
        slab = yamc.Plane(axis=axis, offset=a).above & yamc.Plane(axis=axis, offset=b).below
        box = slab if box is None else box & slab
    detector = yamc.Cell(name="detector", region=box, volume=20.0 ** 3)
    hall = yamc.Cell(name="space", region=world.below & ~box, bodies=[_rod()])
    model = yamc.Model(geometry=yamc.Geometry([hall, detector]), source=_source(), verbose=[])
    tally = yamc.Tally(scores=["flux"], name="dose", cells=[detector], particle="photon",
                       energy_bins=[0.0, 1e6, 2e7])
    dose = yamc.simulate_decay_photons(
        model,
        yamc.PulseSchedule([yamc.Pulse(rate=1e12, duration=(1, "h")),
                            yamc.Cooldown(duration=(1, "h"))]),
        tallies=[tally], total_particles=PARTICLES, seed=3, method=method,
    )["dose"]
    np.testing.assert_allclose(
        dose.to("1/(cm2 s)").mean, np.array(dose.mean) / 20.0 ** 3, rtol=1e-12
    )
    assert np.array(dose.mean)[1].sum() > 0.0
