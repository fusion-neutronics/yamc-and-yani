"""TallyResult.extract_mesh_slice and the voxel edges and centres of the
regular meshes, so two runs of one mesh tally can be plotted side by side
without reshaping arrays by hand."""

import numpy as np
import pytest
import yamc


def _mesh():
    return yamc.RegularRectangularMesh(lower_left=(-10, -20, -30), upper_right=(10, 20, 30), shape=(4, 5, 6))


def test_rectangular_mesh_edges_and_centers():
    mesh = _mesh()
    x, y, z = mesh.edges
    assert x == pytest.approx([-10, -5, 0, 5, 10])
    assert y == pytest.approx([-20, -12, -4, 4, 12, 20])
    assert len(z) == 7 and z[0] == -30 and z[-1] == 30
    xc, yc, zc = mesh.centers
    assert xc == pytest.approx([-7.5, -2.5, 2.5, 7.5])
    assert len(yc) == 5 and len(zc) == 6


def test_cylindrical_mesh_edges_and_centers():
    mesh = yamc.RegularCylindricalMesh(r_bounds=(0, 10), phi_bounds=(0, 2 * np.pi), z_bounds=(0, 4), shape=(5, 4, 2))
    r, phi, z = mesh.edges
    assert r == pytest.approx([0, 2, 4, 6, 8, 10])
    assert phi[-1] == pytest.approx(2 * np.pi)
    assert z == pytest.approx([0, 2, 4])
    rc, _, zc = mesh.centers
    assert rc == pytest.approx([1, 3, 5, 7, 9])
    assert zc == pytest.approx([1, 3])


def _run(seed):
    sphere = yamc.Sphere(radius=40.0, boundary="vacuum")
    geometry = yamc.Geometry([yamc.Cell(region=sphere.below)])
    mesh = _mesh()
    tally = yamc.Tally(scores=["flux"], mesh=mesh)
    model = yamc.Model(
        geometry=geometry, tallies=[tally], source=yamc.NeutronSource(position=(0, 0, 0), energy=14e6)
    )
    return tally, mesh, model.simulate_transport(total_particles=2000, seed=seed)


def test_result_slice_matches_the_reshaped_result():
    tally, mesh, results = _run(seed=1)
    result = results[tally]
    nx, ny, nz = mesh.shape
    cube = result.to_numpy("mean")[0]  # (z, y, x)
    s = result.extract_mesh_slice(basis="xz")
    np.testing.assert_allclose(np.array(s), cube[:, ny // 2, :])
    assert (s.h_label, s.v_label) == ("x", "z")
    assert s.h_edges == pytest.approx(mesh.edges[0])
    assert s.v_edges == pytest.approx(mesh.edges[2])
    assert s.extent == pytest.approx((-10, 10, -30, 30))
    errors = result.extract_mesh_slice(basis="xy", slice_coord=-29.0, value="relative_error")
    np.testing.assert_allclose(np.array(errors), result.to_numpy("rel_err")[0][0])


def test_two_runs_slice_side_by_side():
    """The slice is the result's own, not the tally's last run."""
    tally, _, first = _run(seed=1)
    second = yamc.Model(
        geometry=yamc.Geometry([yamc.Cell(region=yamc.Sphere(radius=40.0, boundary="vacuum").below)]),
        tallies=[tally],
        source=yamc.NeutronSource(position=(0, 0, 0), energy=14e6),
    ).simulate_transport(total_particles=2000, seed=2)
    a = np.array(first[tally].extract_mesh_slice(basis="yz"))
    b = np.array(second[tally].extract_mesh_slice(basis="yz"))
    assert a.shape == b.shape and not np.array_equal(a, b)
    np.testing.assert_allclose(b, np.array(tally.extract_mesh_slice(basis="yz")))


def test_scaled_result_slices_in_its_units():
    tally, _, results = _run(seed=1)
    plain = np.array(results[tally].extract_mesh_slice(basis="xy"))
    scaled = np.array(results.with_source_strength(1e10)[tally].extract_mesh_slice(basis="xy"))
    np.testing.assert_allclose(scaled, plain * 1e10)


def _spectrum(shape=(1, 1, 1), seed=1, particles=1000):
    """The same flux with and without energy bins, scored by the same histories."""
    world = yamc.Sphere(radius=1, boundary="vacuum")
    mesh = yamc.RegularRectangularMesh(lower_left=(-2, -2, -2), upper_right=(2, 2, 2), shape=shape)
    tallies = [
        yamc.Tally(name="spectrum", scores=["flux"], mesh=mesh, energy_bins=[0, 2e5, 4e5]),
        yamc.Tally(name="total", scores=["flux"], mesh=mesh),
    ]
    source = yamc.NeutronSource(energy=yamc.sources.Discrete([1e5, 3e5], [1, 1]))
    model = yamc.Model(geometry=yamc.Geometry([yamc.Cell(region=world.below)]),
                       tallies=tallies, source=source, verbose=[])
    return tallies[0], model.simulate_transport(total_particles=particles, seed=seed)


def _assert_sums_match_the_total(results):
    for value in ("standard_deviation", "relative_error"):
        total = np.array(results["total"].extract_mesh_slice(value=value))
        summed = np.array(results["spectrum"].extract_mesh_slice(value=value))
        assert total.max() > 0
        np.testing.assert_allclose(summed, total, rtol=1e-9)


def test_a_constant_path_has_no_error_once_its_energies_are_summed():
    tally, results = _spectrum()
    for source in (tally, results[tally]):
        for value in ("standard_deviation", "relative_error"):
            assert source.extract_mesh_slice(value=value).values[0][0] == pytest.approx(0, abs=1e-14)
        single = source.extract_mesh_slice(energy_index=1, value="standard_deviation")
        assert single.values[0][0] == source.standard_deviation[1] > 0


def test_the_error_of_a_sum_over_energy_is_that_of_a_tally_without_energy_bins(tmp_path):
    """Scaled, pooled, and saved and reloaded, on more bins than a covariance may have."""
    shape = (12, 12, 12)
    _, first = _spectrum(shape)
    _, second = _spectrum(shape, seed=2, particles=1500)
    _assert_sums_match_the_total(first)
    scaled = first.with_source_strength(1e10)
    _assert_sums_match_the_total({n: scaled[n].to("1/(cm2 s)") for n in ("spectrum", "total")})
    path = tmp_path / "first.arrow"
    first.to_arrow(path)
    loaded = yamc.TransportResults.from_arrow(path)
    _assert_sums_match_the_total(loaded)
    pooled = yamc.combine_results([loaded, second])
    _assert_sums_match_the_total(pooled)
    np.testing.assert_array_equal(
        loaded["spectrum"].extract_mesh_slice(value="standard_deviation"),
        first["spectrum"].extract_mesh_slice(value="standard_deviation"),
    )


def test_a_summed_vtkhdf_has_the_error_of_the_total(tmp_path):
    h5py = pytest.importorskip("h5py")
    _, results = _spectrum((4, 4, 4))
    arrays = []
    for name in ("spectrum", "total"):
        path = tmp_path / f"{name}.vtkhdf"
        results[name].to_vtkhdf(path)
        with h5py.File(path) as f:
            arrays.append({k: v[()] for k, v in f["VTKHDF/CellData"].items()})
    for field in ("mean", "standard_deviation", "relative_error"):
        np.testing.assert_allclose(arrays[0][f"flux_{field}"], arrays[1][f"flux_{field}"], rtol=1e-9)


def test_bad_arguments_raise():
    tally, _, results = _run(seed=1)
    with pytest.raises(ValueError, match="value must be"):
        results[tally].extract_mesh_slice(value="variance")
    with pytest.raises(ValueError, match="outside mesh bounds"):
        results[tally].extract_mesh_slice(basis="xy", slice_coord=100.0)
