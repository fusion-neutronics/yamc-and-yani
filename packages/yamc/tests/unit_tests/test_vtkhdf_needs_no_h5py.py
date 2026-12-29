"""``to_vtkhdf`` works on a plain ``pip install yamc``, with no h5py.

The files are written by the Rust core. The other VTK-HDF tests use h5py to
read them back, so they cannot show that yamc itself does without it; here
importing h5py is made to fail for the length of each test.
"""

import sys

import pytest

import yamc

HDF5_SIGNATURE = b"\x89HDF\r\n\x1a\n"


@pytest.fixture(autouse=True)
def no_h5py(monkeypatch):
    """Make ``import h5py`` raise ImportError, as on a machine without it."""
    monkeypatch.setitem(sys.modules, "h5py", None)
    with pytest.raises(ImportError):
        import h5py  # noqa: F401


def _is_hdf5(path):
    with open(path, "rb") as f:
        return f.read(8) == HDF5_SIGNATURE


def test_every_kind_of_file_is_written_without_h5py(tmp_path):
    sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=5.0, boundary="vacuum")
    material = yamc.Material(composition={"H1": 1.0}, density=0.001, temperature=294)
    cell = yamc.Cell(name="sphere", region=sphere.below, material=material)
    geometry = yamc.Geometry([cell])
    source = yamc.NeutronSource(position=(1, 2, 3), energy=14.06e6)
    model = yamc.Model(geometry=geometry, source=source)
    mesh = yamc.RegularRectangularMesh(lower_left=[0, 0, 0], upper_right=[2, 1, 1], shape=[2, 1, 1])
    windows = yamc.WeightWindowBounds(mesh=mesh, lower_bounds=[0.5, 0.25], ratio=4.0)
    tally = yamc.Tally(scores=["flux"], mesh=mesh)

    written = {
        "geometry": lambda p: geometry.to_vtkhdf(p, resolution=27),
        "cell": lambda p: cell.to_vtkhdf(p, resolution=27),
        "region": lambda p: sphere.below.to_vtkhdf(p, resolution=27),
        "source": lambda p: source.to_vtkhdf(p, samples=5),
        # ImageData, UnstructuredGrid and the two-block collection in turn.
        "model": lambda p: model.to_vtkhdf(p, resolution=27, samples=5),
        "windows": lambda p: windows.to_vtkhdf(p),
        "tally": lambda p: tally.to_vtkhdf(p),
    }
    if hasattr(yamc, "UnstructuredMesh"):  # not in a build without the mesh feature
        tets = yamc.UnstructuredMesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], [[0, 1, 2, 3]])
        written["tets"] = tets.to_vtkhdf
    for name, write in written.items():
        path = str(tmp_path / f"{name}.vtkhdf")
        write(path)
        assert _is_hdf5(path), f"{name} did not write an HDF5 file"
