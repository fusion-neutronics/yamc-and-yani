"""Model.generate_weight_windows(schedule=...) and simulate_decay_photons under its windows, N1S and R2S.

An iron ball (the body "rod") in a void hall is irradiated by 14 MeV neutrons
at the origin and scored in a box just above it; one step moves it 200 cm up.
"""
import numpy as np
import pytest
import yamc

CHAIN = "tests/transmutation-endf-b8.1-sfr.arrow"


@pytest.fixture(autouse=True)
def _chain():
    yamc.transmutation_decay_data = CHAIN
    yamc.transmutation_reactions = CHAIN
    yamc.transmutation_fission_yields = CHAIN


def _model(tallies=None):
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"}, photon_data={"Fe": "tests/Fe.arrow"})
    ball = yamc.Cell(name="rod", region=yamc.Sphere(radius=5.0).below, material=iron)
    world = yamc.Sphere(radius=400.0, boundary="vacuum")
    hall = yamc.Cell(name="space", region=world.below,
                     bodies=[yamc.Body(name="rod", cells=[ball])])
    source = yamc.NeutronSource(position=(0, 0, 0), energy=yamc.sources.Discrete([14.06e6], [1.0]))
    return yamc.Model(geometry=yamc.Geometry([hall]), source=source, tallies=tallies, verbose=[])


def _schedule(moved=(0, 0, 200)):
    return yamc.PulseSchedule([
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h")),
        yamc.Cooldown(duration=(1, "d")),
        yamc.Cooldown(duration=(1, "h"), layout={"rod": moved}),
    ])


def _tally():
    mesh = yamc.RegularRectangularMesh(lower_left=[-10, -10, 6], upper_right=[10, 10, 26],
                                       shape=[1, 1, 1])
    return yamc.Tally(scores=["flux"], name="dose", mesh=mesh, particle="photon")


def _windowed(windows):
    model = _model()
    model.variance_reduction = windows
    return model


@pytest.fixture(scope="module")
def windows():
    yamc.transmutation_decay_data = CHAIN
    yamc.transmutation_reactions = CHAIN
    yamc.transmutation_fission_yields = CHAIN
    return _model().generate_weight_windows(
        schedule=_schedule(), tallies=[_tally()], total_particles=4000, seed=5, threads=2)


def test_a_window_per_particle_and_layout(windows):
    # Irradiated in the first layout only: a neutron window there, none in
    # the moved one; a photon window in each layout observed.
    assert windows.window("neutron", 0) is not None
    assert windows.window("neutron", 3) is None
    here, there = windows.window("photon", 0), windows.window("photon", 3)
    assert here is not None and there is not None
    assert here.particle == "photon"
    assert len(windows.step_weights) == 4
    assert all(u > 0 for u in windows.step_weights)
    g = windows.generation
    assert g["pilot"]["histories"] > 0 and g["importance"]["histories"] > 0
    assert g["importance"]["photon_copies"] > 1
    with pytest.raises(ValueError, match="step 4"):
        windows.window("photon", 4)
    with pytest.raises(ValueError, match="particle"):
        windows.window("proton", 0)


def test_generation_reports_how_much_of_the_dose_paths_it_resolved(windows):
    g = windows.generation
    fields = g["fields"]
    # A neutron window in the irradiated layout, a photon window per layout
    # observed, each with its shares in the same order.
    assert {(f["particle"], f["layout"]) for f in fields} == {
        ("neutron", 0), ("photon", 0), ("photon", 1)}
    shares = g["importance"]["resolved_score_share"]
    assert len(shares) == len(fields) == len(g["importance"]["known_share"])
    assert all(0.0 <= s <= 1.0 for s in shares)
    # diagnose() warns of exactly the windows under half.
    findings = windows.diagnose()
    assert all(f["code"] == "importance_paths_unresolved" for f in findings)
    assert all(f["severity"] == "warning" for f in findings)
    flagged = {(f["particle"], f["values"]["layout"]) for f in findings}
    expected = {(f["particle"], float(f["layout"])) for f, s in zip(fields, shares) if s < 0.5}
    assert flagged == expected


def test_generation_reports_what_its_passes_transported(windows):
    # Each pass says what a history cost it: the decay photons and their
    # copies, transported without windows, are most of it.
    g = windows.generation
    for name in ("pilot", "importance", "importance_rest"):
        p = g[name]
        assert p["particles"] >= p["histories"] > 0
        assert p["particles_per_history"] == pytest.approx(p["particles"] / p["histories"])
        assert p["max_particles_per_history"] >= p["particles_per_history"]
        assert p["split_copies"] >= 0 and p["histories_at_split_budget"] >= 0
    # Every decay photon goes as several copies in the importance pass.
    assert g["importance"]["particles_per_history"] > g["pilot"]["particles_per_history"]
    # Its rest runs under windows from its first quarter, which roulette
    # most decay photons as they are born.
    rest = g["importance_rest"]
    assert rest["under_interim_windows"]
    assert rest["particles_per_history"] < g["importance"]["particles_per_history"]


def test_windows_save_and_load(windows, tmp_path):
    path = tmp_path / "sdr.arrow"
    windows.to_arrow(path)
    back = yamc.DecayPhotonWeightWindows.from_arrow(path)
    assert back.step_weights == windows.step_weights
    assert back.generation == windows.generation
    np.testing.assert_array_equal(back.window("photon", 3).lower_bounds,
                                  windows.window("photon", 3).lower_bounds)
    assert back.window("photon", 0).direction_lobes == windows.window("photon", 0).direction_lobes
    assert yamc.DecayPhotonWeightWindows.from_arrow(windows.to_arrow()).step_weights == \
        windows.step_weights


def test_photon_windows_carry_direction_lobes(windows):
    # Decay photons are emitted evenly over directions, so a photon window
    # bin whose importance depends on direction gets a lobe that a run sends
    # their copies into; the neutron windows get none.
    fields = windows.generation["fields"]
    assert all(f["lobes"] == 0 for f in fields if f["particle"] == "neutron")
    assert windows.window("neutron", 0).direction_lobes is None
    here = next(f for f in fields if f["particle"] == "photon" and f["layout"] == 0)
    assert here["lobes"] > 0
    lobes = [lobe for lobe in windows.window("photon", 0).direction_lobes if lobe is not None]
    assert len(lobes) == here["lobes"]
    for mean, concentration, scale, share in lobes:
        assert np.linalg.norm(mean) == pytest.approx(1.0)
        assert concentration > 0 and scale > 0 and 0 < share < 1


@pytest.fixture(scope="module")
def runs(windows):
    """The dose analog and under the windows, 50,000 histories each."""
    model, schedule, tally = _model(), _schedule(), _tally()
    analog = yamc.simulate_decay_photons(model, schedule, tallies=[tally],
                                         total_particles=50_000, seed=11, threads=2)["dose"]
    windowed = yamc.simulate_decay_photons(_windowed(windows), schedule, tallies=[tally],
                                           total_particles=50_000, seed=12, threads=2)["dose"]
    return analog, windowed


def test_the_windowed_dose_matches_the_analog(runs):
    analog, windowed = runs
    a, w = np.array(analog.mean)[:, 0], np.array(windowed.mean)[:, 0]
    sigma = np.hypot(np.array(analog.standard_deviation)[:, 0], np.array(windowed.standard_deviation)[:, 0])
    assert np.all(w > 0)
    assert np.all(np.abs(w - a) < 5 * sigma), (a, w, sigma)


def test_a_run_says_which_steps_a_few_histories_carry(runs):
    for dose in runs:
        vov = np.array(dose.variance_of_variance)
        assert vov.shape == np.array(dose.mean).shape
        assert np.all(vov >= 0)
        findings = dose.diagnose()
        steps = {int(f["values"]["step"]) for f in findings if f["code"] == "step_undersampled"}
        # Exactly the steps with a scored bin above 0.10.
        mean = np.array(dose.mean)
        assert steps == {s for s in range(len(mean)) if np.any((mean[s] != 0) & (vov[s] > 0.1))}
        for f in findings:
            assert f["severity"] in ("warning", "info")
            assert f["message"] and f["suggest"]
            if f["code"].startswith("step_"):
                assert f["tally"] == "dose"
    # What the windows did, as a single-model run reports it.
    analog, windowed = runs
    assert analog.weight_window_stats is None
    stats = windowed.weight_window_stats
    assert stats["histories"] == 50_000
    assert stats["particles"] >= stats["histories"]
    assert stats["split_events"] + stats["roulette_kills"] + stats["roulette_survivals"] > 0
    # Converting units keeps them.
    assert analog.to("1/(cm2 s)").diagnose() == analog.diagnose()
    np.testing.assert_array_equal(analog.to("1/(cm2 s)").variance_of_variance, analog.variance_of_variance)


def test_windows_serve_only_their_schedule(windows):
    other = yamc.PulseSchedule([
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h"), layout={"rod": (0, 0, 200)}),
    ])
    with pytest.raises(ValueError, match="made for a schedule"):
        yamc.simulate_decay_photons(_windowed(windows), other, tallies=[_tally()],
                                    total_particles=10)


@pytest.mark.parametrize("moved, why", [((0, 0, -150), "is moved by"), (None, "is taken out")])
def test_windows_serve_only_their_layouts(windows, moved, why):
    # The same steps in layouts numbered alike, but the rod put elsewhere.
    with pytest.raises(ValueError, match=f"other layouts: at step 3, body 'rod' {why}"):
        yamc.simulate_decay_photons(_windowed(windows), _schedule(moved=moved),
                                    tallies=[_tally()], total_particles=10)


def test_the_model_carries_the_windows(windows):
    model = _windowed(windows)
    (carried,) = model.variance_reduction
    assert isinstance(carried, yamc.DecayPhotonWeightWindows)
    assert carried.step_weights == windows.step_weights
    # Saved with the model (one without bodies, which JSON can load).
    plain = yamc.Model(geometry=yamc.Geometry([yamc.Cell(
        region=yamc.Sphere(radius=10.0, boundary="vacuum").below)]), variance_reduction=windows)
    (back,) = yamc.Model.from_json(plain.to_json()).variance_reduction
    assert isinstance(back, yamc.DecayPhotonWeightWindows)
    assert back.step_weights == windows.step_weights
    np.testing.assert_array_equal(back.window("photon", 3).lower_bounds,
                                  windows.window("photon", 3).lower_bounds)
    model.variance_reduction = [yamc.SurvivalBiasing(), windows]
    assert len(model.variance_reduction) == 2
    # They hold every particle's windows, so one set alone.
    with pytest.raises(ValueError, match="keep one"):
        model.variance_reduction = [windows, windows.window("neutron", 0)]
    with pytest.raises(ValueError, match="at most one DecayPhotonWeightWindows"):
        model.variance_reduction = [windows, windows]


def test_only_the_shutdown_dose_runs_under_them(windows):
    model = _model(tallies=[_tally()])
    model.variance_reduction = windows
    with pytest.raises(ValueError, match="only yamc.simulate_decay_photons runs under them"):
        model.simulate_transport(total_particles=10)


@pytest.fixture(scope="module")
def r2s_runs(windows):
    """R2S analog and under the windows, 20,000 neutron histories and as many
    photons a step each."""
    schedule, tally = _schedule(), _tally()
    analog = yamc.simulate_decay_photons(_model(), schedule, tallies=[tally], method="r2s",
                                         total_particles=20_000, seed=21, threads=2)["dose"]
    windowed = yamc.simulate_decay_photons(_windowed(windows), schedule, tallies=[tally],
                                           method="r2s", total_particles=20_000, seed=22,
                                           threads=2)["dose"]
    return analog, windowed


def test_r2s_under_the_windows_matches_the_analog(r2s_runs):
    analog, windowed = r2s_runs
    a, w = np.array(analog.mean)[:, 0], np.array(windowed.mean)[:, 0]
    sigma = np.hypot(np.array(analog.standard_deviation)[:, 0],
                     np.array(windowed.standard_deviation)[:, 0])
    assert np.all(w > 0)
    assert np.all(np.abs(w - a) < 5 * sigma), (a, w, sigma)
    # What the photon transports' windows did, over the steps they ran in.
    # The generation resolved no photon window where the rod sits in step
    # 3's layout, 200 cm up, so that step ran analog, and the run says so.
    assert analog.weight_window_stats is None
    stats = windowed.weight_window_stats
    assert stats["histories"] == 3 * 20_000
    assert stats["split_events"] + stats["roulette_kills"] + stats["roulette_survivals"] > 0
    (finding,) = [f for f in windowed.diagnose() if f["code"] == "r2s_step_without_windows"]
    assert "step 3 ran without weight windows" in finding["message"]
    assert not [f for f in analog.diagnose() if f["code"] == "r2s_step_without_windows"]


def test_r2s_takes_windows_for_its_schedule_only(windows):
    other = yamc.PulseSchedule([
        yamc.Pulse(rate=1e12, duration=(1, "h")),
        yamc.Cooldown(duration=(1, "h"), layout={"rod": (0, 0, 200)}),
    ])
    with pytest.raises(ValueError, match="made for a schedule"):
        yamc.simulate_decay_photons(_windowed(windows), other, tallies=[_tally()],
                                    total_particles=10, method="r2s")


def test_generation_does_not_use_the_models_windows(windows):
    # As without a schedule: windows already on the model are replaced, not
    # built on.
    again = _windowed(windows).generate_weight_windows(
        schedule=_schedule(), tallies=[_tally()], total_particles=400, seed=5, threads=2)
    assert isinstance(again, yamc.DecayPhotonWeightWindows)
    assert len(again.step_weights) == 4


def test_generation_for_a_schedule_needs_its_tallies_and_a_budget():
    model, schedule, tally = _model(), _schedule(), _tally()
    with pytest.raises(ValueError, match="total_particles, max_runtime or both"):
        model.generate_weight_windows(schedule=schedule, tallies=[tally])
    with pytest.raises(ValueError, match="give tallies"):
        model.generate_weight_windows(schedule=schedule, total_particles=100)
    with pytest.raises(ValueError, match="without one, the windows are aimed at the model's"):
        model.generate_weight_windows(tallies=[tally], total_particles=100)
    with pytest.raises(ValueError, match="leave generator unset"):
        model.generate_weight_windows(yamc.WeightWindowGeneratorDeGVR(), schedule=schedule,
                                      tallies=[tally], total_particles=100)
