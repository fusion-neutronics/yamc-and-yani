"""What ``to_vtkhdf`` writes for tallies, geometries, sources and models."""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import yamc  # noqa: E402


def _keywords_available():
    try:
        m = yamc.Material(
            composition={"Li6": 1.0},
            density=1.0,
            temperature=294,
        )
        m.read_nuclear_data("endf-b8.1")
        return True
    except Exception:
        return False


requires_keywords = pytest.mark.skipif(
    not _keywords_available(),
    reason="keyword download requires download feature"
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mesh_2x3x4():
    """A 2x3x4 RegularRectangularMesh."""
    mesh = yamc.RegularRectangularMesh(
        lower_left=[0.0, 0.0, 0.0],
        upper_right=[2.0, 3.0, 4.0],
        shape=[2, 3, 4])
    return mesh


# ---------------------------------------------------------------------------
# Tests -- mesh tallies. What the values are, summed, scaled and per volume, is
# tested in crates/yamc-vtkhdf.
# ---------------------------------------------------------------------------


def test_tally_to_vtkhdf_per_nuclide_rejected(tmp_path, mesh_2x3x4):
    """Per-nuclide (microscopic) tallies fail fast with a clear message."""
    # A reaction-rate score: a per-nuclide axis needs a score with a cross
    # section. What is under test is the export rejection.
    tally = yamc.Tally(
        scores=["(n,gamma)"], mesh=mesh_2x3x4, nuclides=["Li6", "Li7"]
    )
    with pytest.raises(ValueError, match="nuclides.*not supported"):
        tally.to_vtkhdf(str(tmp_path / "rejected.vtkhdf"))


def test_tally_to_vtkhdf_unrun_tally(tmp_path, mesh_2x3x4):
    """tally.to_vtkhdf works end-to-end on a real Tally (zeros pre-run)."""
    tally = yamc.Tally(scores=["flux"], mesh=mesh_2x3x4)
    path = tmp_path / "unrun.vtkhdf"
    tally.to_vtkhdf(str(path))

    with h5py.File(str(path), "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"ImageData"
        cd = root["CellData"]
        assert cd["flux_mean"].shape == (4, 3, 2)
        np.testing.assert_array_equal(cd["flux_mean"][...], 0.0)
        np.testing.assert_array_equal(cd["flux_relative_error"][...], 0.0)


@requires_keywords
def test_tally_to_vtkhdf_simulated(tmp_path):
    """tally.to_vtkhdf exports simulated results matching results[tally]."""
    yamc.set_neutron_cross_section_data_entry('fendl-3.2d')

    sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=10.0, boundary='vacuum')
    material = yamc.Material(
        composition={"H1": 1.0},
        density=0.001,
        temperature=294,
    )
    cell = yamc.Cell(name="sphere", region=sphere.below, material=material)
    geometry = yamc.Geometry([cell])
    source = yamc.NeutronSource(
        energy=yamc.sources.Discrete([14.06e6], [1]),
        position=(0, 0, 0)
    )
    mesh = yamc.RegularRectangularMesh(
        lower_left=[-5.0, -5.0, -5.0],
        upper_right=[5.0, 5.0, 5.0],
        shape=[2, 3, 4])
    tally = yamc.Tally(scores=['flux'], mesh=mesh)

    model = yamc.Model(geometry=geometry, tallies=[tally], source=source)
    results = model.simulate_transport(total_particles=1000, seed=42)

    # Tally exposes the same accumulated statistics as results[tally]
    assert tally.mean == results[tally].mean
    assert tally.standard_deviation == results[tally].standard_deviation

    path = tmp_path / "simulated.vtkhdf"
    tally.to_vtkhdf(str(path))

    voxel_volume = 5.0 * (10.0 / 3.0) * 2.5  # dx * dy * dz
    expected = np.array(results[tally].mean).reshape(4, 3, 2) / voxel_volume
    with h5py.File(str(path), "r") as f:
        cd = f["VTKHDF"]["CellData"]
        np.testing.assert_allclose(cd["flux_mean"][...], expected)
    assert expected.any()  # simulation actually scored something


def test_bad_arguments_are_refused(tmp_path, mesh_2x3x4):
    """Each raises ValueError, and leaves no file."""
    path = tmp_path / "refused.vtkhdf"
    tally = yamc.Tally(scores=["flux"], mesh=mesh_2x3x4)
    with pytest.raises(ValueError, match="mesh"):
        yamc.Tally(scores=["flux"]).to_vtkhdf(path)
    for arguments, message in [
        ({"scores": ["nonexistent"]}, "not found"),
        ({"scores": [99]}, "out of range"),
        ({"datasets": ("mean", "bogus")}, "Unknown value type"),
        ({"length_unit": "inch"}, "length_unit must be one of"),
    ]:
        with pytest.raises(ValueError, match=message):
            tally.to_vtkhdf(path, **arguments)
    assert not path.exists()


# ---------------------------------------------------------------------------
# Tests -- geometry / cell / region writers
# ---------------------------------------------------------------------------


@pytest.fixture
def sphere_geometry():
    """Simple sphere geometry for testing to_vtkhdf methods."""
    sphere = yamc.Sphere(
        x0=0.0, y0=0.0, z0=0.0, radius=5.0, boundary="vacuum"
    )
    region = sphere.below
    mat = yamc.Material(
        composition={"H1": 1.0},
        density=0.001,
        name="hydrogen",
        temperature=294,
    )
    cell = yamc.Cell(name="sphere", region=region, material=mat)
    geom = yamc.Geometry([cell])
    return geom, cell, region


def test_geometry_to_vtkhdf(tmp_path, sphere_geometry):
    """geometry.to_vtkhdf produces valid ImageData with cell/material IDs."""
    geom, _, _ = sphere_geometry
    path = str(tmp_path / "geom.vtkhdf")
    geom.to_vtkhdf(path, resolution=125)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"ImageData"
        cd = root["CellData"]
        assert "material_id" in cd
        assert "cell_id" in cd
        # Verify some voxels are inside (material_id != -1)
        assert np.any(cd["material_id"][()] != -1)


def test_cell_bounding_box(sphere_geometry):
    """Cell.bounding_box returns finite bounds from region."""
    _, cell, _ = sphere_geometry
    bb = cell.bounding_box()
    np.testing.assert_allclose(bb.lower_left, [-5.0, -5.0, -5.0])
    np.testing.assert_allclose(bb.upper_right, [5.0, 5.0, 5.0])


def test_cell_to_vtkhdf(tmp_path, sphere_geometry):
    """cell.to_vtkhdf produces valid ImageData."""
    _, cell, _ = sphere_geometry
    path = str(tmp_path / "cell.vtkhdf")
    cell.to_vtkhdf(path, resolution=125)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"ImageData"
        cd = root["CellData"]
        assert "material_id" in cd
        assert "cell_id" in cd
        assert np.any(cd["cell_id"][()] == cell.id)


def test_region_to_vtkhdf(tmp_path, sphere_geometry):
    """region.to_vtkhdf produces valid ImageData with inside/outside."""
    _, _, region = sphere_geometry
    path = str(tmp_path / "region.vtkhdf")
    region.to_vtkhdf(path, resolution=125)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"ImageData"
        cd = root["CellData"]
        assert "region" in cd
        data = cd["region"][()]
        # Center voxel should be inside (1), corners outside (0)
        assert np.any(data == 1)
        assert np.any(data == 0)


# ---------------------------------------------------------------------------
# Tests -- voxelize (Rust core of the geometry writers) matches a find_cell loop
# ---------------------------------------------------------------------------


def test_geometry_voxelize_matches_find_cell():
    """Geometry.voxelize equals the reference per-voxel find_cell loop.

    Uses an offset sphere and an asymmetric (nx != ny != nz) grid so a wrong
    axis order or index formula would show up.
    """
    sph = yamc.Sphere(x0=1.0, y0=-2.0, z0=0.5, radius=3.0, boundary="vacuum")
    mat = yamc.Material(composition={"H1": 1.0}, density=0.001, name="h", temperature=294)
    cell = yamc.Cell(name="s", region=sph.below, material=mat)
    geom = yamc.Geometry([cell])

    bb = geom.bounding_box()
    ll, ur = tuple(bb.lower_left), tuple(bb.upper_right)
    nx, ny, nz = 5, 7, 9
    dx = (ur[0] - ll[0]) / nx
    dy = (ur[1] - ll[1]) / ny
    dz = (ur[2] - ll[2]) / nz

    vox = geom.voxelize(ll, (dx, dy, dz), (nx, ny, nz))
    cell_ids = np.asarray(vox.cell_ids, dtype="int32").reshape(nz, ny, nx)
    mat_ids = np.asarray(vox.material_ids, dtype="int32").reshape(nz, ny, nx)

    ref_cell = np.full((nz, ny, nx), -1, dtype="int32")
    ref_mat = np.full((nz, ny, nx), -1, dtype="int32")
    for iz in range(nz):
        z = ll[2] + (iz + 0.5) * dz
        for iy in range(ny):
            y = ll[1] + (iy + 0.5) * dy
            for ix in range(nx):
                x = ll[0] + (ix + 0.5) * dx
                c = geom.find_cell(x, y, z)
                if c is not None:
                    ref_cell[iz, iy, ix] = c.id if c.id is not None else -1
                    m = c.material
                    if m is not None:
                        ref_mat[iz, iy, ix] = m.id

    np.testing.assert_array_equal(cell_ids, ref_cell)
    np.testing.assert_array_equal(mat_ids, ref_mat)
    assert (mat_ids != -1).any()  # sphere actually intersects the grid
    assert vox.shape == (nx, ny, nz)


def test_region_voxelize_mask(sphere_geometry):
    """Region.voxelize returns a 1/0 inside mask matching region.contains."""
    _, _, region = sphere_geometry
    ll = (-5.0, -5.0, -5.0)
    nx, ny, nz = 4, 5, 6
    dx, dy, dz = 10.0 / nx, 10.0 / ny, 10.0 / nz
    mask = np.asarray(
        region.voxelize(ll, (dx, dy, dz), (nx, ny, nz)), dtype="int32"
    ).reshape(nz, ny, nx)

    for iz in range(nz):
        z = ll[2] + (iz + 0.5) * dz
        for iy in range(ny):
            y = ll[1] + (iy + 0.5) * dy
            for ix in range(nx):
                x = ll[0] + (ix + 0.5) * dx
                expected = 1 if region.contains((x, y, z)) else 0
                assert mask[iz, iy, ix] == expected


def test_source_sample_n_matches_point_source():
    """NeutronSource.sample_n returns per-sample positions and energies."""
    src = yamc.NeutronSource(position=(1.0, 2.0, 3.0), energy=14.06e6)
    positions, energies = src.sample_n(17)
    assert len(positions) == 17
    assert len(energies) == 17
    np.testing.assert_allclose(np.asarray(positions), [[1.0, 2.0, 3.0]] * 17)
    np.testing.assert_allclose(np.asarray(energies), [14.06e6] * 17)


# ---------------------------------------------------------------------------
# Tests -- source writer
# ---------------------------------------------------------------------------


def test_source_single(tmp_path):
    """Single source writes correct point cloud."""
    src = yamc.NeutronSource(
        position=(1, 2, 3),
        energy=14.06e6)
    path = str(tmp_path / "source.vtkhdf")
    src.to_vtkhdf(path, samples=50)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"UnstructuredGrid"
        assert root["NumberOfPoints"][()][0] == 50
        assert root["NumberOfCells"][()][0] == 50
        assert root["Points"].shape == (50, 3)
        # All points should be at (1, 2, 3) since Point is deterministic
        np.testing.assert_allclose(root["Points"][()], [[1, 2, 3]] * 50)
        # PointData
        pd = root["PointData"]
        assert "energy" in pd
        assert "source_id" in pd
        assert np.all(pd["source_id"][()] == 0)


def test_source_multiple(tmp_path):
    """samples is the total, shared out by strength; each point carries the
    index of the source it came from."""
    origins = [(0, 0, 0), (10, 0, 0), (0, 10, 0)]
    sources = [
        yamc.NeutronSource(position=origins[0], energy=14.06e6, strength=2.0),
        yamc.NeutronSource(position=origins[1], energy=2.5e6, strength=1.0),
        yamc.NeutronSource(position=origins[2], energy=1e6, strength=1.0),
    ]
    path = str(tmp_path / "sources.vtkhdf")
    yamc.sources.to_vtkhdf(sources, path, samples=4000)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root["NumberOfPoints"][()][0] == 4000
        assert root["Points"].shape == (4000, 3)
        sid = root["PointData"]["source_id"][()]
        points = root["Points"][()]
    assert np.mean(sid == 0) == pytest.approx(0.5, abs=0.03)
    assert np.mean(sid == 1) == pytest.approx(0.25, abs=0.03)
    assert np.mean(sid == 2) == pytest.approx(0.25, abs=0.03)
    for index, origin in enumerate(origins):
        np.testing.assert_allclose(points[sid == index], [origin] * int(np.sum(sid == index)))


# ---------------------------------------------------------------------------
# Tests -- model writer
# ---------------------------------------------------------------------------


@pytest.fixture
def sphere_model(sphere_geometry):
    """Model with sphere geometry and a deterministic point source."""
    geom, _, _ = sphere_geometry
    src = yamc.NeutronSource(position=(1, 2, 3), energy=14.06e6)
    return yamc.Model(geometry=geom, source=src)


def test_model_to_vtkhdf_combined(tmp_path, sphere_model):
    """Default model.to_vtkhdf writes a two-block PartitionedDataSetCollection."""
    path = str(tmp_path / "model.vtkhdf")
    sphere_model.to_vtkhdf(path, resolution=125, samples=25)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"PartitionedDataSetCollection"

        geo = root["geometry"]
        assert geo.attrs["Type"] == b"ImageData"
        assert geo.attrs["Index"] == 0
        assert np.any(geo["CellData"]["material_id"][()] != -1)

        src = root["source"]
        assert src.attrs["Type"] == b"UnstructuredGrid"
        assert src.attrs["Index"] == 1
        assert src["NumberOfPoints"][()][0] == 25
        np.testing.assert_allclose(src["Points"][()], [[1, 2, 3]] * 25)

        # Assembly softlinks resolve to the block groups
        assembly = root["Assembly"]
        assert assembly["geometry"].attrs["Type"] == b"ImageData"
        assert assembly["source"].attrs["Type"] == b"UnstructuredGrid"


def test_model_to_vtkhdf_geometry_only(tmp_path, sphere_model):
    """include=("geometry",) writes a plain ImageData file."""
    path = str(tmp_path / "geom_only.vtkhdf")
    sphere_model.to_vtkhdf(path, include=("geometry",), resolution=125)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"ImageData"
        assert np.any(root["CellData"]["material_id"][()] != -1)


def test_model_to_vtkhdf_source_only(tmp_path, sphere_model):
    """include=("source",) writes a plain UnstructuredGrid point cloud."""
    path = str(tmp_path / "src_only.vtkhdf")
    sphere_model.to_vtkhdf(path, include=("source",), samples=25)

    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root.attrs["Type"] == b"UnstructuredGrid"
        np.testing.assert_allclose(root["Points"][()], [[1, 2, 3]] * 25)


def test_model_to_vtkhdf_bad_include(tmp_path, sphere_model):
    """Unknown include entries are rejected."""
    with pytest.raises(ValueError, match="Unknown include"):
        sphere_model.to_vtkhdf(
            str(tmp_path / "bad.vtkhdf"), include=("geometry", "tallies"))


def test_model_to_vtkhdf_empty_include(tmp_path, sphere_model):
    """Empty include is rejected."""
    with pytest.raises(ValueError, match="include must contain"):
        sphere_model.to_vtkhdf(str(tmp_path / "empty.vtkhdf"), include=())


def test_model_to_vtkhdf_default_source(tmp_path, sphere_geometry):
    """A model built without an explicit source writes its default source."""
    geom, _, _ = sphere_geometry
    model = yamc.Model(geometry=geom)
    path = str(tmp_path / "default_src.vtkhdf")
    model.to_vtkhdf(path, resolution=125, samples=10)

    with h5py.File(path, "r") as f:
        src = f["VTKHDF"]["source"]
        # Default source: 14.06 MeV point source at the origin
        np.testing.assert_allclose(src["Points"][()], [[0, 0, 0]] * 10)
        np.testing.assert_allclose(
            src["PointData"]["energy"][()], [14.06e6] * 10)
