"""A shield split at a surface gives the answer of the whole shield.

One run stops the particles that reach a plane inside the slab and saves them,
a second starts from them; the two runs' tallies are added and compared with
one run of the whole problem, for neutrons and photons, with and without weight
windows.
"""
import math
import pickle
import statistics

import pytest
import yamc

DATA = "tests"
NAMES = [f"{c} {p}" for c in ("front", "back", "detector") for p in ("neutron", "photon")]


def _iron():
    m = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    m.read_nuclear_data({"Fe56": f"{DATA}/Fe56.arrow"}, photon_data={"Fe": f"{DATA}/Fe.arrow"})
    return m


def _slab(front, back, half=30.0):
    """Two iron plates that meet at ``x = front``, a point source of 14 MeV
    neutrons before them and a detector cell behind.

    Returns ``(model, split)``: the model for a source and windows, and the
    plane where the plates meet.
    """
    x0, split, x1 = (yamc.Plane(axis="x", offset=x) for x in (0.0, front, front + back))
    x2, x3 = (yamc.Plane(axis="x", offset=front + back + d) for d in (5.0, 15.0))
    sides = [yamc.Plane(axis=a, offset=o) for a in "yz" for o in (-half, half)]
    column = sides[0].above & sides[1].below & sides[2].above & sides[3].below
    world = yamc.Sphere(radius=3 * (half + front + back), boundary="vacuum")
    iron = _iron()
    plates = [x0.above & split.below & column, split.above & x1.below & column]
    detector = x2.above & x3.below & column
    cells = [
        yamc.Cell(name="front", region=plates[0], material=iron),
        yamc.Cell(name="back", region=plates[1], material=iron),
        yamc.Cell(name="detector", region=detector),
        yamc.Cell(name="void", region=world.below & ~plates[0] & ~plates[1] & ~detector),
    ]
    tallies = [
        yamc.Tally(scores=["flux"], cells=cell, particle=particle, name=f"{cell.name} {particle}")
        for cell in cells[:3]
        for particle in ("neutron", "photon")
    ]
    geometry = yamc.Geometry(cells)

    def model(source=None, windows=None):
        return yamc.Model(
            geometry=geometry,
            source=source or yamc.NeutronSource(position=(-5, 0, 0), energy=14.06e6),
            tallies=tallies,
            transport_secondary_photons=True,
            variance_reduction=windows,
            verbose=[],
        )

    return model, split


def _apart(whole, *parts):
    """Standard errors between ``whole`` and the sum of ``parts``, by tally."""
    out = {}
    for name in NAMES:
        r = whole[name]
        halves = [p[name] for p in parts]
        error = math.hypot(r.standard_deviation[0], *(h.standard_deviation[0] for h in halves))
        out[name] = (sum(h.mean[0] for h in halves) - r.mean[0]) / error
    return out


def test_split_shield_matches_the_whole_one_without_windows():
    model, split = _slab(5, 5)
    whole = model().simulate_transport(total_particles=60_000, seed=1)
    first = model().simulate_transport(total_particles=60_000, seed=2, record_surfaces=split)
    second = model(first.surface_source).simulate_transport(seed=2)
    assert second.runs[0]["n_histories"] == 60_000
    # Neutrons come back through the plane, and the second run scores them.
    assert second["front neutron"].mean[0] > 0.05 * whole["front neutron"].mean[0]
    # Nothing passes the plane in the first.
    assert first["back neutron"].mean[0] == 0
    for name, apart in _apart(whole, first, second).items():
        assert abs(apart) < 4, f"{name}: {apart:.1f} standard errors"


def test_split_shield_matches_the_whole_one_with_windows():
    model, split = _slab(15, 15)
    windows = model().generate_weight_windows(total_particles=20_000, seed=5)
    whole = model(windows=windows).simulate_transport(total_particles=30_000, seed=1)
    # The windows of the whole problem serve both halves: recorded weights
    # carry over, and a replayed particle's share counts as the whole.
    first = model(windows=windows).simulate_transport(
        total_particles=30_000, seed=2, record_surfaces=[split]
    )
    weights = first.surface_source.to_dict()["weight"]
    assert max(weights) / min(weights) > 3
    second = model(first.surface_source.with_replays(2), windows).simulate_transport(seed=3)
    for name, apart in _apart(whole, first, second).items():
        assert abs(apart) < 4, f"{name}: {apart:.1f} standard errors"
    assert whole["detector neutron"].relative_error[0] < 0.05
    assert second["detector neutron"].relative_error[0] < 0.05


def _merit(result, name):
    """``1 / (relative_error**2 * collisions)`` of a run that counted them."""
    return 1 / (result[name].relative_error[0] ** 2 * result.weight_window_stats["checks"])


def test_windows_can_be_generated_from_a_surface_source():
    """One generation's windows vary with its seed and with the thread count,
    and now and then are poor, so the gain is the mean over three. In 14 trials
    on 4 and 10 threads that mean was 2.0 to 4.2."""
    model, split = _slab(5, 35)
    source = (
        model().simulate_transport(200_000, seed=2, record_surfaces=split).surface_source
    )
    everywhere = yamc.RegularRectangularMesh(
        lower_left=[-1e3] * 3, upper_right=[1e3] * 3, shape=[1, 1, 1]
    )
    # Windows no weight ever leaves: an analog run that counts its collisions.
    idle = [
        yamc.WeightWindowBounds(mesh=everywhere, lower_bounds=[1e-30], upper_bounds=[1e30], particle=p)
        for p in ("neutron", "photon")
    ]
    plain = model(source, idle).simulate_transport(seed=3, weight_window_maps=True)
    windowed = [
        model(source, model(source).generate_weight_windows(total_particles=20_000, seed=s))
        .simulate_transport(seed=4, weight_window_maps=True)
        for s in (1, 2, 3)
    ]
    name = "detector photon"
    for result in windowed:
        assert abs(_apart(plain, result)[name]) < 4
    gain = sum(_merit(result, name) for result in windowed) / 3 / _merit(plain, name)
    assert gain > 1.2


def test_errors_hold_the_first_runs_noise():
    """Replaying each particle many times does not talk the error down below
    how much the answer moves from one recording to the next."""
    model, split = _slab(5, 1)
    name = "detector neutron"
    means, errors = [], []
    for seed in range(1, 41):
        source = (
            model()
            .simulate_transport(total_particles=300, seed=seed, record_surfaces=split)
            .surface_source
        )
        result = model(source.with_replays(20)).simulate_transport(seed=seed)
        means.append(result[name].mean[0])
        errors.append(result[name].standard_deviation[0])
    spread = statistics.stdev(means)
    reported = math.sqrt(statistics.fmean(e * e for e in errors))
    # A spread over 40 recordings is known to about 11%.
    assert 0.6 < reported / spread < 1.6


def test_a_surface_source_survives_its_file(tmp_path):
    model, split = _slab(5, 5)
    first = model().simulate_transport(total_particles=500, seed=2, record_surfaces=split)
    source = first.surface_source.with_replays(3)
    path = tmp_path / "surface.arrow"
    source.to_arrow(path)
    for copy in (yamc.SurfaceSource.from_arrow(path), pickle.loads(pickle.dumps(source))):
        assert copy.to_dict() == source.to_dict()
        assert (copy.replays, copy.source_particles) == (3, 500)
        a, b = (model(s).simulate_transport(seed=4, threads=1) for s in (source, copy))
        assert a["back neutron"].mean == b["back neutron"].mean
        assert a.runs[0]["fingerprint"] == b.runs[0]["fingerprint"]
    assert set(source.to_dict()["particle"]) == {"neutron", "photon"}
    assert len(source) >= source.contributing_histories > 0


def test_moving_the_source_turns_position_and_direction():
    model, split = _slab(5, 5)
    source = model().simulate_transport(100, seed=2, record_surfaces=split).surface_source
    moved = source.moved(rotation=[[0, -1, 0], [1, 0, 0], [0, 0, 1]], translation=(0, 0, 7))
    a, b = source.to_dict(), moved.to_dict()
    assert b["y"] == pytest.approx(a["x"]) and b["v"] == pytest.approx(a["u"])
    assert b["z"] == pytest.approx([z + 7 for z in a["z"]])
    with pytest.raises(ValueError, match="rotation"):
        source.moved(rotation=[[2, 0, 0], [0, 1, 0], [0, 0, 1]])


def test_what_would_be_wrong_is_refused():
    model, split = _slab(5, 5)
    first = model().simulate_transport(total_particles=200, seed=2, record_surfaces=split)
    second = model(first.surface_source)
    with pytest.raises(ValueError, match="replays"):
        second.simulate_transport(total_particles=201)
    a, b = (second.simulate_transport(seed=s) for s in (1, 2))
    with pytest.raises(ValueError, match="surface source"):
        yamc.combine_results(a, b)
    with pytest.raises(TypeError, match="record_surfaces must be a Surface"):
        model().simulate_transport(total_particles=10, record_surfaces=3)
    assert model().simulate_transport(total_particles=10).surface_source is None
