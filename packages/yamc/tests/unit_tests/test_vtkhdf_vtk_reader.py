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
from yamc import _vtkhdf_writer  # noqa: E402
from yamc.vtkhdf import (  # noqa: E402
    cell_to_vtkhdf,
    geometry_to_vtkhdf,
    mesh_tally_to_vtkhdf,
    polylines_to_vtkhdf,
    region_to_vtkhdf,
    source_to_vtkhdf,
)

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


class _Tally:
    """A stand-in for a scored mesh tally, with known values."""

    parent_nuclides = None
    n_parent_bins = 1

    def __init__(self, mean, standard_deviation, mesh=None, energy_bins=None, vertices=None, tets=None):
        self.scores = ["flux"]
        self.mean = mean
        self.standard_deviation = standard_deviation
        self.mesh = mesh
        self.energy_bins = energy_bins
        self.has_unstructured_mesh = vertices is not None
        self.unstructured_mesh_vertices = vertices
        self.unstructured_mesh_connectivity = tets

    @property
    def n_energy_bins(self):
        return 1 if self.energy_bins is None else len(self.energy_bins) - 1

    @property
    def n_mesh_bins(self):
        if self.has_unstructured_mesh:
            return len(self.unstructured_mesh_connectivity)
        nx, ny, nz = self.mesh.shape
        return nx * ny * nz

    def mesh_element_volumes(self):
        return [1.0] * self.n_mesh_bins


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
    mean = np.arange(1.0, 25.0)
    tally = _Tally(mean.tolist(), (mean * 0.1).tolist(), mesh=mesh)
    path = tmp_path / "tally.vtkhdf"
    mesh_tally_to_vtkhdf(path, tally, volume_normalization=False)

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
    np.testing.assert_array_equal(cell_array(image, "flux_mean"), mean)
    np.testing.assert_allclose(cell_array(image, "flux_standard_deviation"), mean * 0.1)
    np.testing.assert_allclose(cell_array(image, "flux_relative_error"), np.full(24, 0.1))


def test_mesh_tally_per_energy_bin_and_length_units(tmp_path):
    mesh = yamc.RegularRectangularMesh(
        lower_left=[0.0, 0.0, 0.0], upper_right=[200.0, 100.0, 100.0], shape=[2, 1, 1]
    )
    mean = [1.0, 2.0, 10.0, 20.0]  # [energy][mesh]
    tally = _Tally(mean, [0.0] * 4, mesh=mesh, energy_bins=[0.0, 1.0e6, 2.0e7])
    path = tmp_path / "tally.vtkhdf"
    mesh_tally_to_vtkhdf(
        path, tally, sum_energy=False, datasets=["mean"], volume_normalization=False,
        length_units="m",
    )

    image = read(path)
    assert array_names(image.GetCellData()) == ["flux_E0_mean", "flux_E1_mean"]
    assert cell_array(image, "flux_E0_mean").tolist() == [1.0, 2.0]
    assert cell_array(image, "flux_E1_mean").tolist() == [10.0, 20.0]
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

    geometry_to_vtkhdf(tmp_path / "geometry.vtkhdf", geometry, resolution=125)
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

    cell_to_vtkhdf(tmp_path / "cell.vtkhdf", cell, resolution=125)
    image = read(tmp_path / "cell.vtkhdf")
    assert array_names(image.GetCellData()) == ["cell_id", "material_id"]
    np.testing.assert_array_equal(cell_array(image, "cell_id") != -1, cell_ids != -1)

    region_to_vtkhdf(tmp_path / "region.vtkhdf", region, resolution=125)
    image = read(tmp_path / "region.vtkhdf")
    assert array_names(image.GetCellData()) == ["region"]
    np.testing.assert_array_equal(cell_array(image, "region") == 1, cell_ids != -1)


# ---------------------------------------------------------------------------
# UnstructuredGrid
# ---------------------------------------------------------------------------

# Two tetrahedra sharing a face, and that face's four triangles' worth of points.
POINTS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
TETS = [[0, 1, 2, 3], [1, 2, 3, 4]]
TRIANGLES = [[0, 1, 2], [0, 1, 3], [0, 2, 3]]


def test_unstructured_mesh_tally(tmp_path):
    tally = _Tally([3.0, 4.0], [0.3, 0.4], vertices=POINTS, tets=TETS)
    path = tmp_path / "tally.vtkhdf"
    mesh_tally_to_vtkhdf(path, tally, length_units="mm")

    grid = read(path)
    assert grid.GetClassName() == "vtkUnstructuredGrid"
    assert grid.GetNumberOfPoints() == 5 and grid.GetNumberOfCells() == 2
    assert cell_types(grid) == [VTK_TETRA, VTK_TETRA]
    np.testing.assert_allclose(vtk_to_numpy(grid.GetPoints().GetData()), np.array(POINTS) * 10.0)
    assert [grid.GetCell(1).GetPointId(i) for i in range(4)] == TETS[1]
    assert cell_array(grid, "flux_mean").tolist() == [3.0, 4.0]


def test_surface_tet_and_mixed_meshes(tmp_path):
    _vtkhdf_writer.surface_to_vtkhdf(
        tmp_path / "surface.vtkhdf", POINTS, TRIANGLES, cell_data={"volume_id": [1, 1, 2]}
    )
    grid = read(tmp_path / "surface.vtkhdf")
    assert grid.GetClassName() == "vtkUnstructuredGrid"
    assert cell_types(grid) == [VTK_TRIANGLE] * 3
    assert [grid.GetCell(2).GetPointId(i) for i in range(3)] == TRIANGLES[2]
    assert cell_array(grid, "volume_id").tolist() == [1, 1, 2]

    _vtkhdf_writer.tet_to_vtkhdf(
        tmp_path / "tets.vtkhdf", POINTS, TETS, cell_data={"quality": [0.5, 0.25]}
    )
    grid = read(tmp_path / "tets.vtkhdf")
    assert cell_types(grid) == [VTK_TETRA] * 2
    assert cell_array(grid, "quality").tolist() == [0.5, 0.25]

    _vtkhdf_writer.mixed_to_vtkhdf(
        tmp_path / "mixed.vtkhdf", POINTS, TRIANGLES, TETS, cell_data={"id": [0, 1, 2, 3, 4]}
    )
    grid = read(tmp_path / "mixed.vtkhdf")
    assert cell_types(grid) == [VTK_TRIANGLE] * 3 + [VTK_TETRA] * 2
    assert [grid.GetCell(4).GetPointId(i) for i in range(4)] == TETS[1]
    assert cell_array(grid, "id").tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(vtk_to_numpy(grid.GetPoints().GetData()), POINTS)


def test_source(tmp_path):
    source = yamc.NeutronSource(position=(1, 2, 3), energy=14.06e6)
    path = tmp_path / "source.vtkhdf"
    source_to_vtkhdf(path, source, samples=50)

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
    model.to_vtkhdf(path, include=include, resolution=125, samples=25, length_units="m")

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


def test_polylines(tmp_path):
    points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [5, 5, 5], [6, 5, 5]]
    path = tmp_path / "lines.vtkhdf"
    polylines_to_vtkhdf(
        path,
        points,
        [0, 3, 5],
        point_data={"energy": [5.0, 4.0, 3.0, 2.0, 1.0]},
        cell_data={"particle_id": [7, 8]},
    )

    poly = read(path)
    assert poly.GetClassName() == "vtkPolyData"
    assert poly.GetNumberOfPoints() == 5
    assert poly.GetNumberOfLines() == 2 and poly.GetNumberOfCells() == 2
    assert poly.GetNumberOfVerts() == poly.GetNumberOfPolys() == poly.GetNumberOfStrips() == 0
    # VTK calls a two-point line a line and a longer one a polyline.
    assert [poly.GetCellType(i) for i in range(2)] == [VTK_POLY_LINE, VTK_LINE]
    assert [poly.GetCell(0).GetPointId(i) for i in range(3)] == [0, 1, 2]
    assert [poly.GetCell(1).GetPointId(i) for i in range(2)] == [3, 4]
    np.testing.assert_allclose(vtk_to_numpy(poly.GetPoints().GetData()), points)
    assert point_array(poly, "energy").tolist() == [5.0, 4.0, 3.0, 2.0, 1.0]
    assert cell_array(poly, "particle_id").tolist() == [7, 8]


def test_polylines_with_no_lines(tmp_path):
    path = tmp_path / "empty.vtkhdf"
    polylines_to_vtkhdf(path, [], [0])
    poly = read(path)
    assert poly.GetClassName() == "vtkPolyData"
    assert poly.GetNumberOfPoints() == 0 and poly.GetNumberOfCells() == 0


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
