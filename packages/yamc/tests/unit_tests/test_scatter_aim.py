"""Scatter aiming: photon scatters and neutron elastic scatters steered
toward the tally cells they can reach uncollided, the weight corrected so
every result is unbiased."""

import math
from pathlib import Path

import pytest

import yamc

_ROOT = Path(__file__).resolve().parents[4]
FE_PHOTON = _ROOT / "tests" / "Fe.arrow"
FE56 = _ROOT / "tests" / "Fe56.arrow"
requires_photon_data = pytest.mark.skipif(
    not (FE_PHOTON.exists() and FE56.exists()), reason="Fe/Fe56 fixtures missing"
)


def _iron():
    mat = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    mat.read_nuclear_data({"Fe56": str(FE56)}, photon_data={"Fe": str(FE_PHOTON)})
    return mat


def _box(x0, x1, y0, y1, z0, z1, boundary=None):
    planes = [
        yamc.Plane(axis=a, offset=o, boundary=boundary)
        for a, o in (("x", x0), ("x", x1), ("y", y0), ("y", y1), ("z", z0), ("z", z1))
    ]
    return (
        planes[0].above & planes[1].below & planes[2].above
        & planes[3].below & planes[4].above & planes[5].below
    )


def _duct_model(particle="photon", offset=8.0):
    """An iron block with a void duct `offset` cm off the source's axis,
    and an iron detector above the duct, tallied for `particle`: photons
    reach it by scattering in the duct wall into the duct, the path scatter
    aiming steers them along."""
    iron = _iron()
    block_box = _box(-15, 15, -15, 15, 0, 30)
    duct_cyl = yamc.Cylinder(axis="z", x0=offset, y0=0.0, radius=2.0)
    z0 = yamc.Plane(axis="z", offset=0.0)
    z30 = yamc.Plane(axis="z", offset=30.0)
    duct_region = duct_cyl.below & z0.above & z30.below
    detector_region = _box(offset - 4, offset + 4, -4, 4, 32, 38)
    world = _box(-16, 16, -16, 16, -8, 42, boundary="vacuum")
    block = yamc.Cell(name="block", region=block_box & ~duct_region, material=iron)
    duct = yamc.Cell(name="duct", region=duct_region)
    detector = yamc.Cell(name="detector", region=detector_region, material=iron)
    void = yamc.Cell(name="void", region=world & ~block_box & ~detector_region)
    geometry = yamc.Geometry([block, duct, detector, void])
    source = yamc.PhotonSource(
        position=(0.0, 0.0, -5.0), energy=yamc.sources.Discrete([2.0e6], [1.0])
    )
    tallies = [
        yamc.Tally(scores=["flux", "heating"], cells=detector, particle=particle, name="detector"),
    ]
    mesh = yamc.RegularRectangularMesh(
        lower_left=[-16, -16, -8], upper_right=[16, 16, 42], shape=[8, 8, 10]
    )
    return geometry, source, tallies, mesh, iron


def _run(geometry, source, tallies, windows, aim, n, seed=11, threads=None):
    windows.scatter_aim = aim
    model = yamc.Model(
        geometry=geometry,
        source=source,
        tallies=tallies,
        transport_secondary_photons=True,
        variance_reduction=[windows],
    )
    return model.simulate_transport(total_particles=n, seed=seed, threads=threads)


def _aim_acted(off, on):
    """Whether the aimed run's means differ from the unaimed run's by more
    than the rounding a run on several threads leaves in them."""
    return list(on.mean) != pytest.approx(list(off.mean), rel=1e-9, abs=0)


def _assert_aim_acted(off, on):
    assert _aim_acted(off, on), "the aim never acted: the aimed run differs only by rounding"


@requires_photon_data
def test_aimed_scatters_leave_the_detector_results_unchanged():
    """With and without aiming, on the same windows, the detector's photon
    flux and heating agree within their errors; the aimed run differs from
    the other, so the aim acted."""
    geometry, source, tallies, mesh, _ = _duct_model()
    windows = yamc.Model(
        geometry=geometry, source=source, tallies=tallies, transport_secondary_photons=True
    ).generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="photon", energy_bins=None),
        total_particles=200_000,
        seed=1,
    )
    n = 1_200_000
    off = _run(geometry, source, tallies, windows, False, n)["detector"]
    on = _run(geometry, source, tallies, windows, True, n)["detector"]
    _assert_aim_acted(off, on)
    for i, score in enumerate(["flux", "heating"]):
        m0, e0 = off.mean[i], off.relative_error[i]
        m1, e1 = on.mean[i], on.relative_error[i]
        assert m0 > 0 and m1 > 0
        assert e0 < 0.05 and e1 < 0.05, (score, e0, e1)
        sigma = math.hypot(m0 * e0, m1 * e1)
        assert abs(m1 - m0) <= 4.0 * sigma, (
            f"{score}: aimed {m1:.4e} +- {e1:.3f}, unaimed {m0:.4e} +- {e0:.3f}"
        )


@requires_photon_data
def test_a_detector_the_source_sees_is_not_aimed_at():
    """Down a duct on the source's axis the detector's score is mostly the
    source's own photons arriving uncollided, so its scatters are not
    aimed: with and without aiming the run is the same, to rounding."""
    geometry, source, tallies, mesh, _ = _duct_model(offset=0.0)
    windows = yamc.Model(
        geometry=geometry, source=source, tallies=tallies, transport_secondary_photons=True
    ).generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="photon", energy_bins=None),
        total_particles=50_000,
        seed=1,
    )
    off = _run(geometry, source, tallies, windows, False, 20_000)["detector"]
    on = _run(geometry, source, tallies, windows, True, 20_000)["detector"]
    assert off.mean[0] > 0
    assert list(on.mean) == pytest.approx(list(off.mean), rel=1e-12)


@requires_photon_data
def test_aimed_prompt_photons_leave_the_detector_results_unchanged():
    """Prompt photons from neutron collisions are aimed at birth as well as
    at their scatters: with and without aiming, on the same photon windows,
    the detector's photon flux and heating agree within their errors, and
    the aimed run differs, so the aim acted. For about half the seeds no bin
    of the windows aims prompt photons, so the test takes the first seed
    whose windows do."""
    geometry, _, tallies, mesh, _ = _duct_model(offset=6.0)
    source = yamc.NeutronSource(
        position=(0.0, 0.0, -5.0), energy=yamc.sources.Discrete([14.1e6], [1.0])
    )
    for seed in range(1, 13):
        windows = yamc.Model(
            geometry=geometry, source=source, tallies=tallies, transport_secondary_photons=True
        ).generate_weight_windows(
            yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="photon", energy_bins=None),
            total_particles=50_000,
            seed=seed,
            threads=1,
        )
        off, on = (
            _run(geometry, source, tallies, windows, aim, 100_000)["detector"]
            for aim in (False, True)
        )
        if _aim_acted(off, on):
            break
    n = 1_200_000
    off = _run(geometry, source, tallies, windows, False, n)["detector"]
    on = _run(geometry, source, tallies, windows, True, n)["detector"]
    _assert_aim_acted(off, on)
    for i, score in enumerate(["flux", "heating"]):
        m0, e0 = off.mean[i], off.relative_error[i]
        m1, e1 = on.mean[i], on.relative_error[i]
        assert m0 > 0 and m1 > 0
        assert e0 < 0.07 and e1 < 0.07, (score, e0, e1)
        sigma = math.hypot(m0 * e0, m1 * e1)
        assert abs(m1 - m0) <= 4.0 * sigma, (
            f"{score}: aimed {m1:.4e} +- {e1:.3f}, unaimed {m0:.4e} +- {e0:.3f}"
        )


@requires_photon_data
def test_aimed_neutron_scatters_leave_the_detector_results_unchanged():
    """Neutron windows aim elastic scatters (off iron at 14 MeV, at rest, so
    with a draw toward the detector as well): with and without aiming, on
    the same neutron windows, the detector's neutron flux and heating agree
    within their errors, and the aimed run differs, so the aim acted."""
    geometry, _, tallies, mesh, _ = _duct_model("neutron")
    source = yamc.NeutronSource(
        position=(0.0, 0.0, -5.0), energy=yamc.sources.Discrete([14.1e6], [1.0])
    )
    windows = yamc.Model(geometry=geometry, source=source, tallies=tallies).generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="neutron", energy_bins=None),
        total_particles=50_000,
        seed=1,
    )
    n = 200_000
    off = _run(geometry, source, tallies, windows, False, n)["detector"]
    on = _run(geometry, source, tallies, windows, True, n)["detector"]
    _assert_aim_acted(off, on)
    for i, score in enumerate(["flux", "heating"]):
        m0, e0 = off.mean[i], off.relative_error[i]
        m1, e1 = on.mean[i], on.relative_error[i]
        assert m0 > 0 and m1 > 0
        assert e0 < 0.05 and e1 < 0.05, (score, e0, e1)
        sigma = math.hypot(m0 * e0, m1 * e1)
        assert abs(m1 - m0) <= 4.0 * sigma, (
            f"{score}: aimed {m1:.4e} +- {e1:.3f}, unaimed {m0:.4e} +- {e0:.3f}"
        )


@requires_photon_data
def test_a_model_run_again_repeats_its_result():
    """A model's second run reuses what its first worked out for the aim
    (which voxels see the detector) and repeats it bit for bit, as does a
    fresh model, which works it out again. One thread, so the order the
    scores are summed in is the same."""
    geometry, source, tallies, mesh, _ = _duct_model()
    windows = yamc.Model(
        geometry=geometry, source=source, tallies=tallies, transport_secondary_photons=True
    ).generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="photon", energy_bins=None),
        total_particles=50_000,
        seed=1,
    )
    model = yamc.Model(
        geometry=geometry,
        source=source,
        tallies=tallies,
        transport_secondary_photons=True,
        variance_reduction=[windows],
    )
    first = model.simulate_transport(total_particles=20_000, seed=5, threads=1)["detector"]
    again = model.simulate_transport(total_particles=20_000, seed=5, threads=1)["detector"]
    assert list(first.mean) == list(again.mean)
    fresh = _run(geometry, source, tallies, windows, True, 20_000, seed=5, threads=1)["detector"]
    assert list(first.mean) == list(fresh.mean)


@requires_photon_data
def test_a_material_changed_between_runs_is_aimed_through_afresh():
    """After the block's density changes, a model's next run works its aim
    out again, so it repeats a fresh model at that density bit for bit."""
    geometry, source, tallies, mesh, iron = _duct_model()
    windows = yamc.Model(
        geometry=geometry, source=source, tallies=tallies, transport_secondary_photons=True
    ).generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="photon", energy_bins=None),
        total_particles=50_000,
        seed=1,
    )

    def model():
        return yamc.Model(
            geometry=geometry,
            source=source,
            tallies=tallies,
            transport_secondary_photons=True,
            variance_reduction=[windows],
        )

    reused = model()
    reused.simulate_transport(total_particles=20_000, seed=5, threads=1)
    reused.set_material_density(iron, 2.0)
    changed = reused.simulate_transport(total_particles=20_000, seed=5, threads=1)["detector"]
    fresh = model()
    fresh.set_material_density(iron, 2.0)
    expected = fresh.simulate_transport(total_particles=20_000, seed=5, threads=1)["detector"]
    assert list(changed.mean) == list(expected.mean)


@requires_photon_data
def test_no_target_no_aim():
    """A tally binned by material gives nothing to aim at: the run is the
    same bit for bit with aiming on or off (on one thread, so the order the
    scores are summed in is the same)."""
    geometry, source, _, mesh, iron = _duct_model()
    tallies = [yamc.Tally(scores=["flux"], materials=iron, particle="photon", name="iron")]
    windows = yamc.Model(
        geometry=geometry, source=source, tallies=tallies, transport_secondary_photons=True
    ).generate_weight_windows(
        yamc.WeightWindowGeneratorDeGVR(mesh=mesh, particle="photon", energy_bins=None),
        total_particles=50_000,
        seed=1,
    )
    off = _run(geometry, source, tallies, windows, False, 20_000, threads=1)["iron"]
    on = _run(geometry, source, tallies, windows, True, 20_000, threads=1)["iron"]
    assert list(off.mean) == list(on.mean)
    assert list(off.relative_error) == list(on.relative_error)


def test_scatter_aim_setting(tmp_path):
    """On by default for either particle, settable, and kept by the Arrow
    file."""
    mesh = yamc.RegularRectangularMesh(lower_left=[0, 0, 0], upper_right=[1, 1, 1], shape=[1, 1, 1])
    assert yamc.WeightWindowBounds(mesh, [0.5], particle="neutron").scatter_aim is True
    windows = yamc.WeightWindowBounds(mesh, [0.5], particle="photon")
    assert windows.scatter_aim is True
    windows.scatter_aim = False
    assert windows.scatter_aim is False
    path = tmp_path / "windows.arrow"
    windows.to_arrow(path)
    assert yamc.WeightWindowBounds.from_arrow(path).scatter_aim is False
    off = yamc.WeightWindowBounds(mesh, [0.5], particle="photon", scatter_aim=False)
    assert off.scatter_aim is False
