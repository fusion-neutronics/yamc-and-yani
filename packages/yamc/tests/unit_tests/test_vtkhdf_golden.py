"""Every ``to_vtkhdf`` file against a committed description of what is in it.

``vtkhdf_golden.json`` holds, for each file written below, its groups, soft
links, datasets and attributes, with their types on disk, shapes and values
(a hash where there are many). A change to what any writer puts in a file
shows as a difference here. If the change is meant, write the descriptions
again with ``python packages/yamc/tests/unit_tests/test_vtkhdf_golden.py``
from the top of the repository, and review them in the diff.

Every value recorded comes from exact arithmetic, so it is the same on every
platform. Where a file holds the outcome of a run that is not, only its names,
types and shapes are recorded, and other tests check its values.
"""

import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import yamc  # noqa: E402

GOLDEN = Path(__file__).with_name("vtkhdf_golden.json")

# Arrays up to this size are recorded value by value, longer ones as a hash.
MOST_VALUES = 32

STATISTICS = ["mean", "standard_deviation", "relative_error"]


# ---------------------------------------------------------------------------
# Describing a file
# ---------------------------------------------------------------------------


def _type(hdf5_id):
    """The type on disk, telling apart the kinds of string."""
    tid = hdf5_id.get_type()
    if tid.get_class() != h5py.h5t.STRING:
        return hdf5_id.dtype.str
    size = "variable" if tid.is_variable_str() else tid.get_size()
    charset = {h5py.h5t.CSET_ASCII: "ascii", h5py.h5t.CSET_UTF8: "utf-8"}[tid.get_cset()]
    padding = {
        h5py.h5t.STR_NULLTERM: "null-terminated",
        h5py.h5t.STR_NULLPAD: "null-padded",
        h5py.h5t.STR_SPACEPAD: "space-padded",
    }[tid.get_strpad()]
    return f"string[{size}] {charset} {padding}"


def _values(value):
    """``value`` for the JSON file: itself, or a hash of a long array."""
    array = np.asarray(value)
    if array.size > MOST_VALUES:
        return "sha256:" + hashlib.sha256(array.tobytes()).hexdigest()
    listed = array.tolist()
    if array.dtype.kind in "OSU":
        decode = np.vectorize(lambda s: s.decode() if isinstance(s, bytes) else s, otypes=[object])
        return decode(array).tolist()
    # NaN is not equal to itself, so it is recorded by name.
    return json.loads(json.dumps(listed), parse_constant=str)


def _describe(obj, path, with_values, out):
    for name in obj.attrs:
        value = obj.attrs[name]
        attribute = h5py.h5a.open(obj.id, name.encode())
        out[f"{path}@{name}"] = [_type(attribute), list(np.shape(value)), _values(value)]
    if isinstance(obj, h5py.Dataset):
        out[path] = [_type(obj.id), list(obj.shape)] + ([_values(obj[()])] if with_values else [])
        return
    tracked = path != "/" and obj.id.get_create_plist().get_link_creation_order()
    out[path] = {"in order": list(obj)} if tracked else "group"
    for name in obj:
        link = obj.get(name, getlink=True)
        member = f"{path.rstrip('/')}/{name}"
        if isinstance(link, h5py.SoftLink):
            out[member] = {"link to": link.path}
        else:
            _describe(obj[name], member, with_values, out)


def describe(path, with_values=True):
    """Everything in the file: each group, dataset ``[type, shape, values]``
    and soft link by its path, and each attribute by ``path@name``."""
    out = {}
    with h5py.File(path, "r") as f:
        _describe(f, "/", with_values, out)
    return dict(sorted(out.items()))


# ---------------------------------------------------------------------------
# The files
# ---------------------------------------------------------------------------

# name -> (function writing the file, whether its values are recorded)
FILES = {}


def file(name, with_values=True):
    def add(write):
        FILES[name] = (write, with_values)
        return write

    return add


def variants(name, options, with_values=True):
    """One file per entry of ``options``, each passed to the function."""

    def add(write):
        for label, kwargs in options.items():
            FILES[f"{name}, {label}"] = (lambda path, kw=kwargs: write(path, **kw), with_values)
        return write

    return add


UNITS = {f"in {unit}": {"length_unit": unit} for unit in ("m", "mm", "km")}


def _shell():
    """A sphere of water in a shell of nothing: (model, cells)."""
    water = yamc.Material(composition={"H1": 2.0, "O16": 1.0}, density=1.0, temperature=294, id=12)
    ball = yamc.Sphere(x0=1.0, radius=3.0)
    edge = yamc.Sphere(x0=1.0, radius=5.0, boundary="vacuum")
    cells = [
        yamc.Cell(ball.below, id=21, name="ball", material=water),
        yamc.Cell(ball.above & edge.below, id=22, name="shell"),
    ]
    source = yamc.NeutronSource(position=(1, 2, 3), energy=14.0e6)
    return yamc.Model(geometry=yamc.Geometry(cells), source=source), cells


def _mesh(shape=(2, 3, 4)):
    return yamc.RegularRectangularMesh(
        lower_left=[-1.0, 2.0, 5.0], upper_right=[3.0, 8.0, 13.0], shape=list(shape)
    )


@variants(
    "geometry",
    {
        "default": {},
        "coarse": {"resolution": 27},
        "one voxel": {"resolution": 1},
        "cell_id only": {"resolution": 27, "datasets": ["cell_id"]},
        "material_id only": {"resolution": 27, "datasets": ("material_id",)},
        "no datasets": {"resolution": 27, "datasets": []},
        **{k: {"resolution": 27, **v} for k, v in UNITS.items()},
    },
)
def _geometry(path, **kwargs):
    _shell()[0].geometry.to_vtkhdf(path, **kwargs)


@variants(
    "cell",
    {
        "default": {},
        "coarse": {"resolution": 27},
        "cell_id only": {"resolution": 27, "datasets": ["cell_id"]},
        "material_id only": {"resolution": 27, "datasets": ["material_id"]},
        **{k: {"resolution": 27, **v} for k, v in UNITS.items()},
    },
)
def _cell(path, **kwargs):
    _shell()[1][0].to_vtkhdf(path, **kwargs)


@file("cell, void")
def _void_cell(path):
    _shell()[1][1].to_vtkhdf(path, resolution=27)


@variants(
    "region",
    {
        "default": {},
        "coarse": {"resolution": 27},
        **{k: {"resolution": 27, **v} for k, v in UNITS.items()},
    },
)
def _region(path, **kwargs):
    (yamc.Sphere(x0=1.0, radius=3.0).above & yamc.Sphere(x0=1.0, radius=5.0).below).to_vtkhdf(
        path, **kwargs
    )


@file("halfspace")
def _halfspace(path):
    yamc.Sphere(x0=1.0, radius=3.0).below.to_vtkhdf(path, resolution=27)


@variants("source", {"default": {}, "one point": {"samples": 1}, **{k: {"samples": 5, **v} for k, v in UNITS.items()}})
def _source(path, **kwargs):
    _shell()[0].source[0].to_vtkhdf(path, **kwargs)


@file("photon source")
def _photon_source(path):
    yamc.PhotonSource(position=(0, 0, 1), energy=1.0e6).to_vtkhdf(path, samples=5)


@variants(
    "model",
    {
        "default": {},
        "source first": {"include": ["source", "geometry"], "resolution": 27, "samples": 5},
        "geometry only": {"include": "geometry", "resolution": 27},
        "source only": {"include": ("source",), "samples": 5},
        "cell_id only": {"resolution": 27, "samples": 5, "datasets": ["cell_id"]},
        **{k: {"resolution": 27, "samples": 5, **v} for k, v in UNITS.items()},
    },
)
def _model(path, **kwargs):
    _shell()[0].to_vtkhdf(path, **kwargs)


# A tally that has not been run is all zeros, which is enough to pin down which
# arrays are written and what they are called.
@variants(
    "tally before a run",
    {
        "default": {},
        "some scores": {"scores": ["heating", 0]},
        "some datasets": {"datasets": ["relative_error", "mean"]},
        "no datasets": {"datasets": []},
        "in m": {"length_unit": "m"},
    },
)
def _unrun_tally(path, **kwargs):
    yamc.Tally(scores=["flux", "heating", 16], mesh=_mesh()).to_vtkhdf(path, **kwargs)


@variants(
    "binned tally before a run",
    {
        "summed": {"datasets": ["mean"]},
        "per energy": {"sum_energy": False, "datasets": ["mean"]},
        "per nuclide": {"sum_nuclides": False, "datasets": ["mean"]},
        "per both": {"sum_energy": False, "sum_nuclides": False},
    },
)
def _unrun_binned_tally(path, **kwargs):
    yamc.Tally(
        scores=["flux"],
        mesh=_mesh((2, 1, 1)),
        particle="photon",
        parent_nuclides=["Co60", "Mn56"],
        energy_bins=[0.0, 1.0e6, 2.0e7],
    ).to_vtkhdf(path, **kwargs)


def _beam(energy_bins=None, covariance=False, tets=False):
    """The flux of a neutron beam in a vacuum, whose track lengths are exact."""
    if tets:
        mesh = yamc.UnstructuredMesh(
            [[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4], [4, 4, 4]], [[0, 1, 2, 3], [1, 2, 3, 4]]
        )
    else:
        mesh = yamc.RegularRectangularMesh(
            lower_left=[0.0, 0.0, 0.0], upper_right=[4.0, 2.0, 2.0], shape=[2, 1, 2]
        )
    tally = yamc.Tally(scores=["flux"], mesh=mesh, energy_bins=energy_bins, covariance=covariance)
    edge = yamc.Sphere(radius=16.0, boundary="vacuum")
    model = yamc.Model(
        geometry=yamc.Geometry([yamc.Cell(edge.below, id=1)]),
        source=yamc.NeutronSource(
            position=(0.5, 0.5, 0.5),
            energy=14.0e6,
            direction=yamc.sources.Monodirectional([1.0, 0.0, 0.0]),
        ),
        tallies=[tally],
        verbose=[],
    )
    return tally, model.simulate_transport(total_particles=16, seed=1, capture_tracks=2)


@variants(
    "tally",
    {
        "default": {},
        "not divided by volume": {"volume_normalization": False},
        "scaled": {"scaling_factor": -2.0},
    },
)
def _tally(path, **kwargs):
    _beam()[0].to_vtkhdf(path, **kwargs)


@variants(
    "tally in energy bins",
    {"summed": {}, "per energy": {"sum_energy": False}, "per energy, some": {"sum_energy": False, "datasets": ["mean"]}},
)
def _energy_tally(path, **kwargs):
    _beam(energy_bins=[0.0, 1.0e6, 2.0e7], covariance=True)[0].to_vtkhdf(path, **kwargs)


@variants("tet mesh tally", {"default": {}, "in mm": {"length_unit": "mm"}})
def _tet_tally(path, **kwargs):
    _beam(tets=True)[0].to_vtkhdf(path, **kwargs)


@variants(
    "tally result",
    {
        "as scored": {},
        "per second": {"strength": 8.0},
        "converted": {"strength": 8.0, "to": "1/(m2 s)", "length_unit": "m"},
        "some datasets": {"datasets": ["mean"], "scores": ["flux"]},
    },
    # The conversion factors are not exact in binary.
    with_values=False,
)
def _result(path, strength=None, to=None, **kwargs):
    tally, results = _beam()
    result = (results if strength is None else results.with_source_strength(strength))[tally]
    (result if to is None else result.to(to)).to_vtkhdf(path, **kwargs)


@variants("tracks", {"default": {}, **UNITS})
def _tracks(path, **kwargs):
    _beam()[1].tracks.to_vtkhdf(path, **kwargs)


def _windows(groups=2):
    mesh = yamc.RegularRectangularMesh(lower_left=[0, 0, 0], upper_right=[2, 1, 1], shape=[2, 1, 1])
    return yamc.WeightWindowBounds(
        mesh=mesh,
        lower_bounds=[0.5, -1.0, 0.125, 0.25][: 2 * groups],
        ratio=4.0,
        energy_bins=[0.0, 1.0e3, 2.0e7] if groups == 2 else None,
    )


@variants("weight windows", {"default": {}, **UNITS})
def _weight_windows(path, **kwargs):
    _windows().to_vtkhdf(path, **kwargs)


@file("weight windows, one energy group")
def _weight_windows_one_group(path):
    _windows(groups=1).to_vtkhdf(path)


@file("weight windows, with direction lobes")
def _weight_windows_lobes(path):
    windows = _windows()
    lobe = ([1.0, 0.0, 0.0], 2.0, 0.5, 0.25)
    windows.direction_lobes = [lobe, None, None, lobe]
    windows.to_vtkhdf(path)


@file("weight windows, with a run's maps", with_values=False)
def _weight_window_maps(path):
    windows = _windows()
    aluminium = yamc.Material(composition={"Al27": 1.0}, density=2.7, temperature=294)
    aluminium.read_nuclear_data({"Al27": "tests/Al27.arrow"})
    edge = yamc.Sphere(radius=4.0, boundary="vacuum")
    model = yamc.Model(
        geometry=yamc.Geometry([yamc.Cell(edge.below, material=aluminium)]),
        source=yamc.NeutronSource(position=(0.5, 0.5, 0.5), energy=1.0e6),
        tallies=[yamc.Tally(scores=["flux"], name="flüx past the wall", mesh=windows.mesh)],
        variance_reduction=[windows],
        verbose=[],
    )
    results = model.simulate_transport(total_particles=50, seed=1, weight_window_maps=True)
    windows.to_vtkhdf(path, results=results)


if hasattr(yamc, "MeshGeometry"):
    CORNERS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]
    TETS = [[0, 1, 2, 3], [1, 2, 3, 4]]

    @variants("unstructured mesh", {"default": {}, **UNITS})
    def _unstructured_mesh(path, **kwargs):
        yamc.UnstructuredMesh(CORNERS, TETS, ["b", "a"]).to_vtkhdf(path, **kwargs)

    @file("unstructured mesh, one cell")
    def _one_tet(path):
        yamc.UnstructuredMesh(CORNERS[:4], TETS[:1]).to_vtkhdf(path)

    @variants("mesh geometry with tets", {"default": {}, **UNITS})
    def _mesh_geometry(path, **kwargs):
        iron = yamc.Material(composition={"Fe56": 1.0}, density=7.9)
        yamc.MeshGeometry.from_tets(
            CORNERS, TETS, ["b", "a"], {"a": iron, "b": iron}
        ).to_vtkhdf(path, **kwargs)

    @variants("mesh geometry of surfaces", {"default": {}, "in m": {"length_unit": "m"}})
    def _surface_mesh_geometry(path, **kwargs):
        iron = yamc.Material(composition={"Fe56": 1.0}, density=7.9)
        yamc.MeshGeometry.from_arrow(
            "crates/yamt/tests/data/two_region.arrow", {"fuel": iron, "moderator": iron}
        ).to_vtkhdf(path, **kwargs)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _described(name, folder):
    write, with_values = FILES[name]
    path = Path(folder) / "out.vtkhdf"
    write(path)
    return describe(path, with_values)


@pytest.fixture(scope="module")
def golden():
    return json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", FILES)
def test_the_file_is_as_recorded(tmp_path, golden, name):
    assert _described(name, tmp_path) == golden[name]


def test_every_record_is_checked(golden):
    if hasattr(yamc, "MeshGeometry"):
        assert set(golden) == set(FILES)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        records = {name: _described(name, folder) for name in FILES}
    # A line for each thing in a file, so that a change reads well in a diff.
    files = [
        f"{json.dumps(name)}: {{\n"
        + ",\n".join(f"  {json.dumps(k, ensure_ascii=False)}: {json.dumps(v, ensure_ascii=False)}" for k, v in record.items())
        + "\n}"
        for name, record in records.items()
    ]
    GOLDEN.write_text("{\n" + ",\n".join(files) + "\n}\n", encoding="utf-8")
