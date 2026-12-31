"""Every ``to_vtkhdf`` file, opened with VTK's own reader.

``vtkHDFReader`` is the reader ParaView uses. The other VTK-HDF tests read the
files back with h5py, which shows what is in them; these show that the program
the files are written for accepts them and sees the data yamc put in.

They need the ``vtk`` package, which the ``cad`` extra brings in.
"""

import numpy as np
import pytest

vtk = pytest.importorskip("vtk")

import yamc  # noqa: E402
from vtk.util.numpy_support import vtk_to_numpy  # noqa: E402

VTK_VERTEX, VTK_LINE, VTK_POLY_LINE, VTK_TRIANGLE, VTK_TETRA = 1, 3, 4, 5, 10


def read(path):
    """Read ``path`` with vtkHDFReader, failing on any error or warning."""
    reader = vtk.vtkHDFReader()
    events = []
    for kind in ("ErrorEvent", "WarningEvent"):
        reader.AddObserver(kind, lambda _obj, event: events.append(event))
    reader.SetFileName(str(path))
    reader.Update()
    assert events == [], f"vtkHDFReader reported {events} for {path}"
    return reader.GetOutputDataObject(0)


def cell_array(data, name):
    array = data.GetCellData().GetAbstractArray(name)
    assert array is not None, f"no cell array {name!r}"
    return vtk_to_numpy(array)


def point_array(data, name):
    array = data.GetPointData().GetAbstractArray(name)
    assert array is not None, f"no point array {name!r}"
    return vtk_to_numpy(array)


def array_names(field_data):
    return sorted(field_data.GetArrayName(i) for i in range(field_data.GetNumberOfArrays()))


def cell_types(grid):
    return [grid.GetCellType(i) for i in range(grid.GetNumberOfCells())]


def _scored(mesh, **kwargs):
    """A flux tally on ``mesh`` after a run in a vacuum that reaches every bin."""
    tally = yamc.Tally(scores=["flux"], mesh=mesh, **kwargs)
    edge = yamc.Sphere(radius=1000.0, boundary="vacuum")
    model = yamc.Model(
        geometry=yamc.Geometry([yamc.Cell(edge.below)]),
        source=yamc.NeutronSource(
            position=(0.2, 0.2, 0.2), energy=yamc.sources.Discrete([1.0e3, 14.0e6], [0.5, 0.5])
        ),
        tallies=[tally],
        verbose=[],
    )
    # With 2000, one run in twenty leaves a bin of the regular mesh empty.
    model.simulate_transport(total_particles=20000, seed=1)
    assert np.all(tally.mean)
    return tally


@pytest.fixture
def sphere():
    """A hydrogen sphere of radius 5: (geometry, cell, region)."""
    surface = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=5.0, boundary="vacuum")
    material = yamc.Material(
        composition={"H1": 1.0}, density=0.001, name="hydrogen", temperature=294
    )
    cell = yamc.Cell(name="sphere", region=surface.below, material=material)
    return yamc.Geometry([cell]), cell, surface.below


# ---------------------------------------------------------------------------
# ImageData
# ---------------------------------------------------------------------------


def test_regular_mesh_tally(tmp_path):
    mesh = yamc.RegularRectangularMesh(
        lower_left=[1.0, 2.0, 3.0], upper_right=[3.0, 8.0, 7.0], shape=[2, 3, 4]
    )
    tally = _scored(mesh)
    path = tmp_path / "tally.vtkhdf"
    tally.to_vtkhdf(path, volume_normalization=False)

    image = read(path)
    assert image.GetClassName() == "vtkImageData"
    assert image.GetDimensions() == (3, 4, 5)  # points: one more than cells each way
    assert image.GetOrigin() == (1.0, 2.0, 3.0)
    assert image.GetSpacing() == (1.0, 2.0, 1.0)
    assert image.GetNumberOfCells() == 24
    assert array_names(image.GetCellData()) == [
        "flux_mean",
        "flux_relative_error",
        "flux_standard_deviation",
    ]
    # VTK numbers cells x fastest, which is the tally's own bin order.
    mean, standard_deviation = np.array(tally.mean), np.array(tally.standard_deviation)
    np.testing.assert_array_equal(cell_array(image, "flux_mean"), mean)
    np.testing.assert_array_equal(cell_array(image, "flux_standard_deviation"), standard_deviation)
    np.testing.assert_allclose(cell_array(image, "flux_relative_error"), standard_deviation / mean)


def test_mesh_tally_per_energy_bin_and_length_units(tmp_path):
    mesh = yamc.RegularRectangularMesh(
        lower_left=[0.0, 0.0, 0.0], upper_right=[200.0, 100.0, 100.0], shape=[2, 1, 1]
    )
    tally = _scored(mesh, energy_bins=[0.0, 1.0e6, 2.0e7])
    path = tmp_path / "tally.vtkhdf"
    tally.to_vtkhdf(
        path, sum_energy=False, datasets=["mean"], volume_normalization=False,
        length_unit="m",
    )

    image = read(path)
    assert array_names(image.GetCellData()) == ["flux_E0_mean", "flux_E1_mean"]
    # The tally's bins are [energy][mesh].
    assert cell_array(image, "flux_E0_mean").tolist() == tally.mean[:2]
    assert cell_array(image, "flux_E1_mean").tolist() == tally.mean[2:]
    np.testing.assert_allclose(image.GetBounds(), (0.0, 2.0, 0.0, 1.0, 0.0, 1.0))


def test_weight_windows(tmp_path):
    mesh = yamc.RegularRectangularMesh(lower_left=[0, 0, 0], upper_right=[2, 1, 1], shape=[2, 1, 1])
    windows = yamc.WeightWindowBounds(
        mesh=mesh, lower_bounds=[0.5, -1.0, 0.1, 0.2], ratio=5.0, energy_bins=[0.0, 1.0e3, 2.0e7]
    )
    path = tmp_path / "windows.vtkhdf"
    windows.to_vtkhdf(path)

    image = read(path)
    assert image.GetClassName() == "vtkImageData"
    assert array_names(image.GetCellData()) == [
        "lower_bound_E0",
        "lower_bound_E1",
        "upper_bound_E0",
        "upper_bound_E1",
    ]
    lower0 = cell_array(image, "lower_bound_E0")
    assert lower0[0] == 0.5 and np.isnan(lower0[1])  # NaN marks a voxel with no window
    assert cell_array(image, "lower_bound_E1").tolist() == [0.1, 0.2]
    np.testing.assert_allclose(cell_array(image, "upper_bound_E1"), [0.5, 1.0])


def test_geometry_cell_and_region(tmp_path, sphere):
    geometry, cell, region = sphere

    geometry.to_vtkhdf(tmp_path / "geometry.vtkhdf", resolution=125)
    image = read(tmp_path / "geometry.vtkhdf")
    assert image.GetClassName() == "vtkImageData"
    assert image.GetDimensions() == (6, 6, 6)
    np.testing.assert_allclose(image.GetBounds(), (-5, 5, -5, 5, -5, 5))
    assert array_names(image.GetCellData()) == ["cell_id", "material_id"]
    cell_ids = cell_array(image, "cell_id")
    assert cell_ids.dtype == np.int32
    # The centre voxels are inside the sphere, the corner ones outside it.
    assert set(cell_ids.tolist()) == {-1, cell_ids.reshape(5, 5, 5)[2, 2, 2]}
    assert cell_ids.reshape(5, 5, 5)[0, 0, 0] == -1

    cell.to_vtkhdf(tmp_path / "cell.vtkhdf", resolution=125)
    image = read(tmp_path / "cell.vtkhdf")
    assert array_names(image.GetCellData()) == ["cell_id", "material_id"]
    np.testing.assert_array_equal(cell_array(image, "cell_id") != -1, cell_ids != -1)

    region.to_vtkhdf(tmp_path / "region.vtkhdf", resolution=125)
    image = read(tmp_path / "region.vtkhdf")
    assert array_names(image.GetCellData()) == ["region"]
    np.testing.assert_array_equal(cell_array(image, "region") == 1, cell_ids != -1)


# ---------------------------------------------------------------------------
# UnstructuredGrid
# ---------------------------------------------------------------------------

# Two tetrahedra sharing a face.
POINTS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
TETS = [[0, 1, 2, 3], [1, 2, 3, 4]]

needs_mesh = pytest.mark.skipif(
    not hasattr(yamc, "UnstructuredMesh"), reason="built without the mesh feature"
)


@needs_mesh
def test_unstructured_mesh_tally(tmp_path):
    tally = _scored(yamc.UnstructuredMesh(POINTS, TETS))
    path = tmp_path / "tally.vtkhdf"
    tally.to_vtkhdf(path, length_unit="mm")

    grid = read(path)
    assert grid.GetClassName() == "vtkUnstructuredGrid"
    assert grid.GetNumberOfPoints() == 5 and grid.GetNumberOfCells() == 2
    assert cell_types(grid) == [VTK_TETRA, VTK_TETRA]
    np.testing.assert_allclose(vtk_to_numpy(grid.GetPoints().GetData()), np.array(POINTS) * 10.0)
    assert {grid.GetCell(1).GetPointId(i) for i in range(4)} == set(TETS[1])
    # The tets are of 1/6 and 1/3 cm3.
    np.testing.assert_allclose(cell_array(grid, "flux_mean"), np.array(tally.mean) * [6.0, 3.0])


@needs_mesh
def test_meshes(tmp_path):
    yamc.UnstructuredMesh(POINTS, TETS, ["b", "a"]).to_vtkhdf(tmp_path / "tets.vtkhdf")
    grid = read(tmp_path / "tets.vtkhdf")
    assert cell_types(grid) == [VTK_TETRA] * 2
    assert sorted(cell_array(grid, "region_id").tolist()) == [0, 1]

    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.9)
    geometry = yamc.MeshGeometry.from_tets(POINTS, TETS, ["b", "a"], {"a": iron, "b": iron})
    geometry.to_vtkhdf(tmp_path / "mixed.vtkhdf")
    grid = read(tmp_path / "mixed.vtkhdf")
    assert grid.GetClassName() == "vtkUnstructuredGrid"
    triangles = geometry.triangles
    assert cell_types(grid) == [VTK_TRIANGLE] * len(triangles) + [VTK_TETRA] * 2
    assert [grid.GetCell(2).GetPointId(i) for i in range(3)] == list(triangles[2])
    volume = cell_array(grid, "volume_id")
    assert volume[-2:].tolist() == [v + 1 for v in geometry.tet_volume_ids]
    np.testing.assert_array_equal(cell_array(grid, "material_id"), volume - 1)
    np.testing.assert_allclose(vtk_to_numpy(grid.GetPoints().GetData()), geometry.vertices)


def test_source(tmp_path):
    source = yamc.NeutronSource(position=(1, 2, 3), energy=14.06e6)
    path = tmp_path / "source.vtkhdf"
    source.to_vtkhdf(path, samples=50)

    grid = read(path)
    assert grid.GetClassName() == "vtkUnstructuredGrid"
    assert grid.GetNumberOfPoints() == 50
    assert cell_types(grid) == [VTK_VERTEX] * 50
    np.testing.assert_allclose(vtk_to_numpy(grid.GetPoints().GetData()), [[1, 2, 3]] * 50)
    assert array_names(grid.GetPointData()) == ["energy", "source_id"]
    np.testing.assert_allclose(point_array(grid, "energy"), 14.06e6)
    assert set(point_array(grid, "source_id").tolist()) == {0}


# ---------------------------------------------------------------------------
# PartitionedDataSetCollection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("include", [("geometry", "source"), ("source", "geometry")])
def test_model_collection(tmp_path, sphere, include):
    geometry, _, _ = sphere
    model = yamc.Model(
        geometry=geometry, source=yamc.NeutronSource(position=(1, 2, 3), energy=14.06e6)
    )
    path = tmp_path / "model.vtkhdf"
    model.to_vtkhdf(path, include=include, resolution=125, samples=25, length_unit="m")

    collection = read(path)
    assert collection.GetClassName() == "vtkPartitionedDataSetCollection"
    assert collection.GetNumberOfPartitionedDataSets() == 2
    names = [
        collection.GetMetaData(i).Get(vtk.vtkCompositeDataSet.NAME()) for i in range(2)
    ]
    assert names == list(include)
    blocks = {
        name: collection.GetPartitionedDataSet(i).GetPartition(0) for i, name in enumerate(names)
    }

    image = blocks["geometry"]
    assert image.GetClassName() == "vtkImageData"
    assert image.GetDimensions() == (6, 6, 6)
    np.testing.assert_allclose(image.GetBounds(), (-0.05, 0.05) * 3)
    assert array_names(image.GetCellData()) == ["cell_id", "material_id"]

    cloud = blocks["source"]
    assert cloud.GetClassName() == "vtkUnstructuredGrid"
    assert cloud.GetNumberOfPoints() == 25
    np.testing.assert_allclose(
        vtk_to_numpy(cloud.GetPoints().GetData()), [[0.01, 0.02, 0.03]] * 25
    )
    assert array_names(cloud.GetPointData()) == ["energy", "source_id"]

    # The Assembly group names both blocks.
    assembly = collection.GetDataAssembly()
    assert sorted(assembly.GetDataSetIndices(assembly.GetRootNode())) == [0, 1]


# ---------------------------------------------------------------------------
# PolyData
# ---------------------------------------------------------------------------


def test_tracks(tmp_path):
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"}, photon_data={"Fe": "tests/Fe.arrow"})
    model = yamc.Model(
        geometry=yamc.Geometry(
            [yamc.Cell(region=yamc.Sphere(radius=20.0, boundary="vacuum").below, material=iron)]
        ),
        source=yamc.NeutronSource(position=(0, 0, 0), energy=14.0e6),
        transport_secondary_photons=True,
        verbose=[],
    )
    tracks = model.simulate_transport(total_particles=20, seed=1, capture_tracks=20).tracks
    path = tmp_path / "tracks.vtkhdf"
    tracks.to_vtkhdf(path)

    poly = read(path)
    assert poly.GetClassName() == "vtkPolyData"
    assert poly.GetNumberOfLines() == len(tracks.tracks)
    assert poly.GetNumberOfPoints() == tracks.total_events()
    assert poly.GetNumberOfVerts() == poly.GetNumberOfPolys() == poly.GetNumberOfStrips() == 0
    assert array_names(poly.GetPointData()) == ["cell_id", "energy", "event_type", "weight"]
    assert array_names(poly.GetCellData()) == [
        "generation",
        "history",
        "parent_id",
        "particle_id",
        "particle_type",
    ]
    lengths = [poly.GetCell(i).GetNumberOfPoints() for i in range(poly.GetNumberOfCells())]
    assert lengths == [len(track.events) for track in tracks.tracks]
    events = [event for track in tracks.tracks for event in track.events]
    points = vtk_to_numpy(poly.GetPoints().GetData())
    np.testing.assert_allclose(points, [event.position for event in events])
    np.testing.assert_array_equal(point_array(poly, "weight"), [event.weight for event in events])
    # VTK calls a two-point line a line and a longer one a polyline.
    types = [poly.GetCellType(i) for i in range(poly.GetNumberOfCells())]
    assert types == [VTK_LINE if length == 2 else VTK_POLY_LINE for length in lengths]


def test_no_tracks(tmp_path):
    edge = yamc.Sphere(radius=1.0, boundary="vacuum")
    model = yamc.Model(geometry=yamc.Geometry([yamc.Cell(edge.below)]), verbose=[])
    path = tmp_path / "empty.vtkhdf"
    model.simulate_transport(total_particles=1, capture_tracks=[7]).tracks.to_vtkhdf(path)
    poly = read(path)
    assert poly.GetClassName() == "vtkPolyData"
    assert poly.GetNumberOfPoints() == 0 and poly.GetNumberOfCells() == 0
