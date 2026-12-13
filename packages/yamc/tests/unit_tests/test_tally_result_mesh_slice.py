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


def test_bad_arguments_raise():
    tally, _, results = _run(seed=1)
    with pytest.raises(ValueError, match="value must be"):
        results[tally].extract_mesh_slice(value="variance")
    with pytest.raises(ValueError, match="outside mesh bounds"):
        results[tally].extract_mesh_slice(basis="xy", slice_coord=100.0)
