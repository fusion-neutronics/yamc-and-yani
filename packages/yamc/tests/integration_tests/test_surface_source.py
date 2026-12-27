"""A surface source: a run that records the particles entering a region, and a
run started from them, against the same problem run in one piece."""

import pickle

import numpy as np
import pyarrow as pa
import pytest

import yamc
from yamc.vtkhdf import source_to_vtkhdf

N = 40_000


def _model(source=None, *, windows=None, photons=True, outer="vacuum", **kwargs):
    """An iron ball of radius 16 around a 14 MeV point source, tallied beyond
    r = 11."""
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"}, photon_data={"Fe": "tests/Fe.arrow"})
    core, edge = yamc.Sphere(radius=11.0), yamc.Sphere(radius=16.0, boundary=outer)
    shell = yamc.Cell(id=2, region=core.above & edge.below, material=iron)
    geometry = yamc.Geometry([yamc.Cell(id=1, region=core.below, material=iron), shell])
    tallies = [
        yamc.Tally(name=kind, scores="flux", particle=kind, cells=shell)
        for kind in (("neutron", "photon") if photons else ("neutron",))
    ]
    return yamc.Model(
        geometry,
        tallies,
        source=yamc.NeutronSource(energy=14.06e6) if source is None else source,
        transport_secondary_photons=photons,
        variance_reduction=windows,
        verbose=[],
        **kwargs,
    )


def _windows():
    """Neutron and photon windows that fall outwards, so particles split."""
    n = 16
    mesh = yamc.RegularRectangularMesh(
        lower_left=(-16, -16, -16), upper_right=(16, 16, 16), shape=(n, n, n)
    )
    at = (np.arange(n) + 0.5) * 2 - 16
    r = np.sqrt(sum(a**2 for a in np.meshgrid(at, at, at, indexing="ij"))).ravel()
    lower = 0.5 * np.exp(-0.12 * r)
    return [
        yamc.WeightWindowBounds(mesh=mesh, lower_bounds=(f * lower).tolist(), particle=p)
        for p, f in (("neutron", 1.0), ("photon", 0.3))
    ]


def _table(source):
    return pa.ipc.open_file(source.to_arrow()).read_all()


def _agree(a, b):
    """Two independent results within 4 combined standard errors."""
    for one, other in zip(a, b):
        gap = one.mean[0] - other.mean[0]
        error = np.hypot(one.standard_deviation[0], other.standard_deviation[0])
        assert one.mean[0] > 0 and error < 0.1 * one.mean[0]
        assert abs(gap) < 4 * error, (one.name, one.mean[0], other.mean[0], error)


@pytest.fixture(scope="module")
def recorded():
    # Mid-material: the surface bounds no cell of the geometry.
    return _model().simulate_transport(N, seed=5, capture_surface_source=yamc.Sphere(radius=8.0).above)



@pytest.mark.parametrize("windows", [False, True])
def test_split_at_a_surface_agrees_with_one_piece(windows):
    ww = _windows() if windows else None
    whole = _model(windows=ww).simulate_transport(N, seed=1)
    first = _model(windows=ww).simulate_transport(
        N, seed=2, capture_surface_source=yamc.Sphere(radius=8.0).above
    )
    # Nothing in front of the surface is needed past it: a void there.
    second = _model(first.surface_source, windows=ww).simulate_transport(seed=2)
    names = ("neutron", "photon")
    assert second["neutron"].n_histories == N
    _agree([whole[n] for n in names], [second[n] for n in names])


def test_recording_does_not_change_the_run():
    # On one thread, as several add their shares up in no fixed order.
    region = yamc.Sphere(radius=8.0).above
    plain = _model().simulate_transport(2000, threads=1)
    recording = _model().simulate_transport(2000, threads=1, capture_surface_source=region)
    for name in ("neutron", "photon"):
        assert plain[name].mean == recording[name].mean
    with pytest.raises(ValueError, match="capture_surface_source"):
        plain.surface_source


def test_records_are_on_the_surface_heading_out_and_ordered(recorded):
    table = _table(recorded.surface_source)
    x, u = (np.column_stack([table[c] for c in cs]) for cs in ("xyz", "uvw"))
    assert np.abs(np.linalg.norm(x, axis=1) - 8.0).max() < 1e-6
    assert ((x * u).sum(axis=1) > 0).all()
    assert np.allclose(np.linalg.norm(u, axis=1), 1)
    history = table["history"].to_numpy()
    assert (np.diff(history.astype(int)) >= 0).all() and history.max() < N
    assert set(table["particle"].to_pylist()) == {"neutron", "photon"}
    assert len(recorded.surface_source) == len(table)
    assert recorded.surface_source.n_histories == N


def test_records_do_not_depend_on_threads():
    region = yamc.Sphere(radius=8.0).above
    runs = [
        _model().simulate_transport(500, threads=t, capture_surface_source=region).surface_source
        for t in (1, 4)
    ]
    assert runs[0].to_arrow() == runs[1].to_arrow()


def test_currents_match_a_surface_tally():
    """The recorded weight is the gross current a surface tally scores."""
    r = yamc.Sphere(radius=8.0)
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"})
    edge = yamc.Sphere(radius=16.0, boundary="vacuum")
    geometry = yamc.Geometry(
        [yamc.Cell(r.below, material=iron), yamc.Cell(r.above & edge.below, material=iron)]
    )
    source = yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6)
    results = yamc.Model(geometry, source=source, verbose=[]).simulate_transport(
        2000, capture_surface_source=r.above, capture_tracks="all"
    )
    outward = 0
    for track in results.tracks.tracks:
        for e in track.events:
            p = np.array(e.position)
            if e.event_type == "surface_crossing" and np.linalg.norm(p) < 9:
                outward += p @ np.array(e.direction) > 0
    assert len(results.surface_source) == outward


def test_saved_pickled_and_in_a_model_file(recorded, tmp_path):
    source = recorded.surface_source
    source.to_arrow(tmp_path / "wall.arrow")
    loaded = yamc.SurfaceSource.from_arrow(tmp_path / "wall.arrow")
    model = _model(source)
    saved = yamc.Model.from_json(model.to_json())
    want = model.simulate_transport(2000, threads=1)["neutron"].mean[0]
    for other in (loaded, pickle.loads(pickle.dumps(source)), *saved.source):
        assert other.to_arrow() == source.to_arrow()
        assert _model(other).simulate_transport(2000, threads=1)["neutron"].mean[0] == want
    with pytest.raises(ValueError, match="surface_source"):
        pickle.dumps(recorded)


def test_more_particles_than_recorded_replay_the_histories(recorded):
    few = _model().simulate_transport(2000, seed=9, capture_surface_source=yamc.Sphere(radius=8.0).above)
    once, often = (_model(few.surface_source).simulate_transport(n) for n in (None, 20_000))
    assert once["neutron"].n_histories == often["neutron"].n_histories == 2000
    for name in ("neutron", "photon"):
        # The noise past the surface shrinks, the first run's stays.
        ratio = often[name].standard_deviation[0] / once[name].standard_deviation[0]
        assert 0.3 < ratio < 0.95
        gap = abs(often[name].mean[0] - once[name].mean[0])
        assert gap < 4 * once[name].standard_deviation[0]


def test_a_particle_that_leaves_the_region_ends(recorded):
    source = recorded.surface_source
    model = _model(source)
    inner = yamc.Tally(name="inner", scores="flux", cells=model.geometry.cells[0])
    model = yamc.Model(model.geometry, [inner], source=source, verbose=[])
    results = model.simulate_transport(200, capture_tracks="all")
    ends = [t.events[-1] for t in results.tracks.tracks if t.events[-1].event_type == "leak"]
    radii = {round(float(np.linalg.norm(e.position)), 3) for e in ends}
    assert radii == {8.0, 16.0}
    assert results["inner"].mean[0] > 0  # from 8 to 11 cm only


def test_chained_surfaces_agree_with_one_piece(recorded):
    ten = yamc.Sphere(radius=10.0).above
    second = _model(recorded.surface_source).simulate_transport(capture_surface_source=ten)
    third = _model(second.surface_source).simulate_transport()
    whole = _model().simulate_transport(N, seed=77)
    _agree([whole[n] for n in ("neutron", "photon")], [third[n] for n in ("neutron", "photon")])


def test_a_vacuum_surface_and_a_source_in_the_region_are_recorded():
    outside = yamc.Sphere(radius=16.0).above
    leaked = _model().simulate_transport(300, capture_surface_source=outside, capture_tracks="all")
    leaks = sum(t.events[-1].event_type == "leak" for t in leaked.tracks.tracks)
    assert len(leaked.surface_source) == leaks > 0
    inside = _model(photons=False).simulate_transport(
        300, capture_surface_source=yamc.Sphere(radius=1.0).below
    )
    table = _table(inside.surface_source)
    born = np.column_stack([table[c] for c in "xyz"])
    assert (np.linalg.norm(born, axis=1) == 0).sum() == 300


def test_a_wrap_through_a_periodic_side_is_an_entry():
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"})
    west = yamc.Plane("x", -5.0, boundary="periodic")
    east = yamc.Plane("x", 5.0, boundary="periodic")
    ball = yamc.Sphere(radius=12.0, boundary="vacuum")
    geometry = yamc.Geometry([yamc.Cell(west.above & east.below & ball.below, material=iron)])
    beam = yamc.sources.Monodirectional((-1, 0, 0))
    source = yamc.NeutronSource(position=(0, 0, 0), direction=beam, energy=14.06e6)
    results = yamc.Model(geometry, source=source, verbose=[]).simulate_transport(
        500, capture_surface_source=yamc.Plane("x", 3.0).above
    )
    x = _table(results.surface_source)["x"].to_numpy()
    assert (np.abs(x - 5.0) < 1e-6).sum() > 50
    assert (np.abs(x - 3.0) < 1e-6).sum() > 0


def test_independent_first_runs_combine_and_shared_ones_do_not():
    region = yamc.Sphere(radius=8.0).above
    a, b = (
        _model().simulate_transport(500, seed=s, capture_surface_source=region).surface_source
        for s in (1, 2)
    )
    ra, rb = _model(a).simulate_transport(), _model(b).simulate_transport()
    assert yamc.combine_results(ra, rb)["neutron"].n_histories == 1000
    with pytest.raises(ValueError, match="share histories"):
        yamc.combine_results(ra, _model(a).simulate_transport(seed=2))


def test_windows_are_generated_for_a_surface_source(recorded):
    model = _model(recorded.surface_source, photons=False)
    mesh = yamc.RegularRectangularMesh(
        lower_left=(-16, -16, -16), upper_right=(16, 16, 16), shape=(8, 8, 8)
    )
    generator = yamc.WeightWindowGeneratorDeGVR(mesh=mesh)
    windows = model.generate_weight_windows(generator, total_particles=2000)
    windowed = _model(recorded.surface_source, photons=False, windows=windows)
    results = windowed.simulate_transport(5000)
    _agree([recorded["neutron"]], [results["neutron"]])


def test_exported_points_are_on_the_surface(recorded, tmp_path):
    h5py = pytest.importorskip("h5py")
    source_to_vtkhdf(str(tmp_path / "wall.vtkhdf"), recorded.surface_source, samples=50)
    with h5py.File(tmp_path / "wall.vtkhdf") as f:
        points = f["VTKHDF/Points"][()]
    assert points.shape == (50, 3)
    assert np.allclose(np.linalg.norm(points, axis=1), 8.0)


def test_refusals(recorded):
    source, region = recorded.surface_source, yamc.Sphere(radius=8.0).above
    neutrons = yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6)
    with pytest.raises(ValueError, match="only source"):
        _model([source, neutrons])
    with pytest.raises(TypeError, match="surface.above"):
        _model().simulate_transport(10, capture_surface_source=yamc.Sphere(radius=8.0))
    for model, kwargs in (
        (_model(source, tracking_mode="woodcock"), {}),
        (_model(tracking_mode="hybrid"), {"capture_surface_source": region}),
    ):
        with pytest.raises(ValueError, match="tracking_mode"):
            model.simulate_transport(10, **kwargs)
    with pytest.raises(ValueError, match="data_uncertainty"):
        _model(source).simulate_transport(10, data_uncertainty=yamc.DataUncertainty(samples=4))
    for model, kwargs in ((_model(source), {}), (_model(), {"capture_surface_source": region})):
        with pytest.raises(ValueError, match="CPU only"):
            model.simulate_transport(10, compute="gpu", **kwargs)
    nothing = _model().simulate_transport(10, capture_surface_source=yamc.Sphere(radius=30).above)
    assert len(nothing.surface_source) == 0
    with pytest.raises(ValueError, match="holds no particles"):
        _model(nothing.surface_source).simulate_transport(10)


def test_a_first_run_that_stops_at_the_surface_allows_any_shield_beyond():
    """Recorded at a vacuum boundary, particles were followed no further, so
    the second run follows them everywhere, back through the surface too."""

    def iron(density):
        m = yamc.Material(composition={"Fe56": 1.0}, density=density, temperature=294)
        m.read_nuclear_data({"Fe56": "tests/Fe56.arrow"}, photon_data={"Fe": "tests/Fe.arrow"})
        return m

    source = yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6)
    wall = yamc.Sphere(radius=8.0, boundary="vacuum")
    core = yamc.Model(
        yamc.Geometry([yamc.Cell(wall.below, material=iron(7.874))]),
        source=source, transport_secondary_photons=True, verbose=[],
    )
    recorded = core.simulate_transport(N, seed=3, capture_surface_source=wall.above).surface_source
    for density in (2.0, 7.874):
        wall, edge = yamc.Sphere(radius=8.0), yamc.Sphere(radius=16.0, boundary="vacuum")
        shield = yamc.Cell(wall.above & edge.below, material=iron(density))
        geometry = yamc.Geometry([yamc.Cell(wall.below, material=iron(7.874)), shield])
        tallies = [
            yamc.Tally(name=p, scores="flux", particle=p, cells=shield) for p in ("neutron", "photon")
        ]
        kwargs = {"transport_secondary_photons": True, "verbose": []}
        whole = yamc.Model(geometry, tallies, source=source, **kwargs).simulate_transport(N, seed=1)
        split = yamc.Model(geometry, tallies, source=recorded, **kwargs).simulate_transport()
        _agree(*([r["neutron"], r["photon"]] for r in (whole, split)))
