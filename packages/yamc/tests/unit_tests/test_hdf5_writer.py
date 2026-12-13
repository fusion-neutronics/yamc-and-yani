"""The HDF5 writer in the Rust core (``yamc._core._Hdf5File``).

It is what every ``to_vtkhdf`` writes through. These tests write files with it
and read them back with h5py, the reference HDF5 library's Python binding, so
they check the bytes on disk against an independent reader. yamc itself does
not need h5py.
"""

import gc
import sys
import weakref

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

import yamc  # noqa: E402
from yamc import _vtkhdf_writer, vtkhdf  # noqa: E402
from yamc._core import _Hdf5File  # noqa: E402

DTYPES = [
    "float64",
    "float32",
    "int64",
    "int32",
    "int16",
    "int8",
    "uint64",
    "uint32",
    "uint16",
    "uint8",
]


def _type(attr_or_dataset_id):
    """(class, size, charset, padding) of a string type, (class, size) otherwise."""
    tid = attr_or_dataset_id.get_type()
    if tid.get_class() == h5py.h5t.STRING:
        size = "vlen" if tid.is_variable_str() else tid.get_size()
        return ("str", size, tid.get_cset(), tid.get_strpad())
    return (tid.get_class(), tid.get_size())


@pytest.fixture(params=["on close", "in stages"])
def flush_bytes(request):
    """The two ways a file reaches the disk.

    A small file is written in one go when it is closed. Past a size limit it
    is written in stages as datasets are added; a limit of zero does that for
    every dataset, so each test using this runs through both paths.
    """
    return None if request.param == "on close" else 0


def _write(tmp_path, fill, flush_bytes=None):
    """Write one file whose VTKHDF group ``fill`` populates; return its path."""
    path = tmp_path / "out.h5"
    with _Hdf5File(path, flush_bytes=flush_bytes) as f:
        fill(f.create_group("VTKHDF"))
    return path


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_dataset_keeps_dtype_shape_and_values(tmp_path, dtype, flush_bytes):
    info = np.finfo(dtype) if dtype.startswith("float") else np.iinfo(dtype)
    data = np.arange(24).reshape(2, 3, 4).astype(dtype)
    data[0, 0, 0], data[1, 2, 3] = info.min, info.max
    path = _write(tmp_path, lambda g: g.create_dataset("d", data), flush_bytes)
    with h5py.File(path, "r") as f:
        read = f["VTKHDF/d"]
        assert read.dtype == np.dtype(dtype)
        assert read.shape == (2, 3, 4)
        np.testing.assert_array_equal(read[()], data)


def test_float_datasets_keep_nan_and_infinity(tmp_path, flush_bytes):
    data = np.array([np.nan, np.inf, -np.inf, -0.0, 5e-324])
    path = _write(tmp_path, lambda g: g.create_dataset("d", data), flush_bytes)
    with h5py.File(path, "r") as f:
        assert f["VTKHDF/d"][()].tobytes() == data.tobytes()


@pytest.mark.parametrize("shape", [(0,), (1,), (0, 3), (5, 3), (2, 3, 4, 3)])
def test_dataset_shapes(tmp_path, shape, flush_bytes):
    data = np.arange(int(np.prod(shape)), dtype="float64").reshape(shape)
    path = _write(tmp_path, lambda g: g.create_dataset("d", data), flush_bytes)
    with h5py.File(path, "r") as f:
        assert f["VTKHDF/d"].shape == shape
        np.testing.assert_array_equal(f["VTKHDF/d"][()], data)


def test_dtype_argument_fixes_the_type_of_a_sequence(tmp_path, flush_bytes):
    def fill(g):
        g.create_dataset("points", [[0, 0, 0], [1, 2, 3]], dtype="float64")
        g.create_dataset("types", [5, 5, 10], dtype="uint8")
        g.create_dataset("ids", (1, 2, 3), dtype="int64")
        g.create_dataset("recast", np.array([1.0, 2.0]), dtype="int32")

    path = _write(tmp_path, fill, flush_bytes)
    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root["points"].dtype == np.float64 and root["points"].shape == (2, 3)
        assert root["types"].dtype == np.uint8
        assert root["ids"].dtype == np.int64
        assert root["recast"].dtype == np.int32
        assert root["recast"][()].tolist() == [1, 2]


def test_arrays_that_are_not_contiguous_are_written_in_logical_order(tmp_path, flush_bytes):
    base = np.arange(24, dtype="float64").reshape(4, 6)

    def fill(g):
        g.create_dataset("strided", base[::2, ::3])
        g.create_dataset("transposed", base.T)
        g.create_dataset("fortran", np.asfortranarray(base))

    path = _write(tmp_path, fill, flush_bytes)
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["VTKHDF/strided"][()], base[::2, ::3])
        np.testing.assert_array_equal(f["VTKHDF/transposed"][()], base.T)
        np.testing.assert_array_equal(f["VTKHDF/fortran"][()], base)


@pytest.mark.parametrize(
    "data",
    [
        np.array([True, False]),
        np.array([1 + 2j]),
        np.array(["a", "b"]),
        np.array([1.0], dtype=">f8" if sys.byteorder == "little" else "<f8"),
        np.array([1.0], dtype="float16"),
    ],
    ids=["bool", "complex", "text", "swapped", "float16"],
)
def test_unsupported_dataset_dtype_is_rejected(tmp_path, data):
    group = _Hdf5File(tmp_path / "out.h5").create_group("VTKHDF")
    with pytest.raises(TypeError, match="unsupported dtype"):
        group.create_dataset("d", data)


def test_dataset_attributes(tmp_path, flush_bytes):
    attrs = {"units": "W/m3", "energy_low_eV": 0.0, "energy_high_eV": np.float64(2e7), "bin": 3}
    path = _write(tmp_path, lambda g: g.create_dataset("d", [1.0], attrs=attrs), flush_bytes)
    with h5py.File(path, "r") as f:
        read = f["VTKHDF/d"].attrs
        assert dict(read) == {"units": "W/m3", "energy_low_eV": 0.0, "energy_high_eV": 2e7, "bin": 3}
        assert isinstance(read["units"], str)


# ---------------------------------------------------------------------------
# Attributes
# ---------------------------------------------------------------------------


def test_attribute_types_on_disk(tmp_path, flush_bytes):
    """Each Python value lands as the HDF5 type h5py would have given it."""

    def fill(g):
        g.set_attr("version", np.array([2, 1], dtype="int64"))
        g.set_attr("extent", np.array([0, 2, 0, 3], dtype="int32"))
        g.set_attr("origin", np.array([0.5, 1.5, 2.5]))
        g.set_attr("index", 7)
        g.set_attr("numpy_index", np.int64(-7))
        g.set_attr("scale", 0.01)
        g.set_attr("numpy_scale", np.float64(2.5))
        g.set_attr("units", "W/m³")
        g.set_fixed_ascii_attr("Type", "ImageData")
        g.set_ascii_strings_attr("names", ["source", "scatter", ""])

    path = _write(tmp_path, fill, flush_bytes)
    with h5py.File(path, "r") as f:
        attrs = f["VTKHDF"].attrs

        def on_disk(name):
            aid = attrs.get_id(name)
            return _type(aid), aid.shape

        assert on_disk("version") == ((h5py.h5t.INTEGER, 8), (2,))
        assert on_disk("extent") == ((h5py.h5t.INTEGER, 4), (4,))
        assert on_disk("origin") == ((h5py.h5t.FLOAT, 8), (3,))
        assert on_disk("index") == ((h5py.h5t.INTEGER, 8), ())
        assert on_disk("numpy_index") == ((h5py.h5t.INTEGER, 8), ())
        assert on_disk("scale") == ((h5py.h5t.FLOAT, 8), ())
        assert on_disk("numpy_scale") == ((h5py.h5t.FLOAT, 8), ())
        assert on_disk("units") == (("str", "vlen", h5py.h5t.CSET_UTF8, h5py.h5t.STR_NULLTERM), ())
        # The form VTK-HDF requires for Type: fixed length, ASCII, as wide as the text.
        assert on_disk("Type") == (("str", 9, h5py.h5t.CSET_ASCII, h5py.h5t.STR_NULLPAD), ())
        assert on_disk("names") == (("str", "vlen", h5py.h5t.CSET_ASCII, h5py.h5t.STR_NULLTERM), (3,))

        assert attrs["version"].tolist() == [2, 1]
        assert attrs["extent"].tolist() == [0, 2, 0, 3]
        assert attrs["origin"].tolist() == [0.5, 1.5, 2.5]
        assert attrs["index"] == 7 and attrs["numpy_index"] == -7
        assert attrs["scale"] == 0.01 and attrs["numpy_scale"] == 2.5
        assert attrs["units"] == "W/m³"
        assert attrs["Type"] == b"ImageData"
        assert attrs["names"].tolist() == ["source", "scatter", ""]


def test_setting_an_attribute_again_replaces_it(tmp_path, flush_bytes):
    def fill(g):
        g.set_attr("a", 1)
        g.set_attr("b", 2)
        g.set_attr("a", "now text")

    path = _write(tmp_path, fill, flush_bytes)
    with h5py.File(path, "r") as f:
        assert dict(f["VTKHDF"].attrs) == {"a": "now text", "b": 2}


@pytest.mark.parametrize(
    "value",
    [
        True,
        None,
        [1, 2],
        b"bytes",
        np.array([[1, 2], [3, 4]]),
        # One-element and zero-dimensional arrays: older numpy converts these
        # to a Python number on request, which must not make them acceptable.
        np.array([1.0], dtype="float32"),
        np.array([1], dtype="int16"),
        np.array([[1.0]]),
        np.array(1.0),
        np.array(1),
    ],
    ids=["bool", "none", "list", "bytes", "2d", "float32-1", "int16-1", "2d-1", "0d-float", "0d-int"],
)
def test_unsupported_attribute_value_is_rejected(tmp_path, value):
    group = _Hdf5File(tmp_path / "out.h5").create_group("VTKHDF")
    with pytest.raises(TypeError, match="unsupported HDF5 attribute value"):
        group.set_attr("a", value)
    with pytest.raises(TypeError, match="unsupported HDF5 attribute value"):
        group.create_dataset("d", [1.0], attrs={"a": value})


def test_ascii_attributes_reject_other_text(tmp_path):
    group = _Hdf5File(tmp_path / "out.h5").create_group("VTKHDF")
    with pytest.raises(ValueError, match="must be ASCII"):
        group.set_fixed_ascii_attr("Type", "Imagé")
    with pytest.raises(ValueError, match="must be ASCII"):
        group.set_ascii_strings_attr("names", ["ok", "naïve"])


# ---------------------------------------------------------------------------
# Groups and files
# ---------------------------------------------------------------------------


def test_nested_groups(tmp_path, flush_bytes):
    path = tmp_path / "nested.h5"
    with _Hdf5File(path, flush_bytes=flush_bytes) as f:
        root = f.create_group("VTKHDF")
        cell_data = root.create_group("CellData")
        cell_data.create_dataset("flux", [1.0, 2.0])
        lines = root.create_group("Lines")
        lines.create_group("deeper").create_dataset("x", [1], dtype="int64")
        f.create_group("Other").set_attr("note", "second top-level group")
    with h5py.File(path, "r") as read:
        names = []
        read.visit(names.append)
        assert sorted(names) == [
            "Other",
            "VTKHDF",
            "VTKHDF/CellData",
            "VTKHDF/CellData/flux",
            "VTKHDF/Lines",
            "VTKHDF/Lines/deeper",
            "VTKHDF/Lines/deeper/x",
        ]
        assert read["Other"].attrs["note"] == "second top-level group"


def test_names_must_be_valid_and_unique(tmp_path, flush_bytes):
    f = _Hdf5File(tmp_path / "out.h5", flush_bytes=flush_bytes)
    root = f.create_group("VTKHDF")
    root.create_group("CellData")
    # In stages, this dataset is already in the file when its name is tried again.
    root.create_dataset("Points", [1.0])
    for taken in ("CellData", "Points"):
        with pytest.raises(ValueError, match="already has a member"):
            root.create_group(taken)
        with pytest.raises(ValueError, match="already has a member"):
            root.create_dataset(taken, [1.0])
    with pytest.raises(ValueError, match="already has a member"):
        f.create_group("VTKHDF")
    for bad in ("", ".", "a/b"):
        with pytest.raises(ValueError, match="invalid HDF5 name"):
            root.create_group(bad)
        with pytest.raises(ValueError, match="invalid HDF5 name"):
            root.create_dataset(bad, [1.0])
        with pytest.raises(ValueError, match="invalid HDF5 name"):
            root.set_attr(bad, 1)


def test_filename_may_be_a_str_or_a_path(tmp_path):
    for target in (tmp_path / "as_path.h5", str(tmp_path / "as_str.h5")):
        with _Hdf5File(target) as f:
            f.create_group("VTKHDF").create_dataset("d", [1.0])
        assert h5py.is_hdf5(target)


def test_writing_replaces_an_existing_file(tmp_path, flush_bytes):
    path = tmp_path / "out.h5"
    path.write_bytes(b"not an HDF5 file, and much longer than the one about to be written" * 1000)
    with _Hdf5File(path, flush_bytes=flush_bytes) as f:
        f.create_group("VTKHDF").create_dataset("d", [1.0, 2.0])
    assert path.stat().st_size < 60_000
    with h5py.File(path, "r") as read:
        assert read["VTKHDF/d"][()].tolist() == [1.0, 2.0]


def test_a_missing_directory_raises_file_not_found(tmp_path, flush_bytes):
    target = tmp_path / "no_such_dir" / "out.h5"
    for blocks in (None, ["geometry", "source"]):
        f = _Hdf5File(target, blocks=blocks, flush_bytes=flush_bytes)
        root = f.create_group("VTKHDF")
        geometry = root.create_group("geometry")
        root.create_group("source")
        # Wherever the file is first touched: adding a dataset, or closing.
        with pytest.raises(FileNotFoundError):
            geometry.create_dataset("d", [1.0])
            f.close()


def test_an_empty_file_is_still_a_file(tmp_path):
    path = tmp_path / "empty.h5"
    with _Hdf5File(path):
        pass
    with h5py.File(path, "r") as read:
        assert list(read) == []


# ---------------------------------------------------------------------------
# When the file is written
# ---------------------------------------------------------------------------


def test_a_small_file_is_written_when_it_is_closed(tmp_path):
    path = tmp_path / "out.h5"
    f = _Hdf5File(path)
    root = f.create_group("VTKHDF")
    root.create_dataset("d", np.arange(1000.0))
    assert not path.exists()
    f.close()
    assert h5py.is_hdf5(path)
    f.close()  # closing again does nothing
    for add in (
        lambda: f.create_group("Other"),
        lambda: root.create_group("CellData"),
        lambda: root.create_dataset("e", [1.0]),
        lambda: root.set_attr("a", 1),
    ):
        with pytest.raises(ValueError, match="closed"):
            add()


def test_a_large_file_is_written_in_stages(tmp_path):
    """Past the limit, what has been described is written and more is added later."""
    path = tmp_path / "out.h5"
    f = _Hdf5File(path, flush_bytes=800)
    root = f.create_group("VTKHDF")
    root.set_attr("stage", "first")
    root.set_attr("kept", 1)
    cell_data = root.create_group("CellData")
    cell_data.create_dataset("a", np.arange(60.0))  # 480 bytes: waits
    assert not path.exists()
    cell_data.create_dataset("b", np.arange(60.0) + 1)  # 960 bytes waiting: written
    with h5py.File(path, "r") as read:
        assert sorted(read["VTKHDF/CellData"]) == ["a", "b"]
        assert dict(read["VTKHDF"].attrs) == {"stage": "first", "kept": 1}

    # Everything that can come after the first write: an attribute replaced
    # and others added on a group already in the file, a dataset in such a
    # group, and new groups at each level.
    root.set_attr("stage", "second")
    root.set_attr("late", 2.5)
    root.set_fixed_ascii_attr("Type", "ImageData")
    cell_data.create_dataset("c", np.arange(3), dtype="int32", attrs={"units": "b"})
    point_data = root.create_group("PointData")
    point_data.set_attr("n", 3)
    point_data.create_group("deeper").create_dataset("x", np.arange(200.0))  # written
    with h5py.File(path, "r") as read:
        assert sorted(read["VTKHDF"]) == ["CellData", "PointData"]
    f.create_group("Other").set_attr("note", "added last")
    cell_data.create_dataset("d", [9.0])
    f.close()

    with h5py.File(path, "r") as read:
        root = read["VTKHDF"]
        assert dict(root.attrs) == {
            "stage": "second",
            "kept": 1,
            "late": 2.5,
            "Type": b"ImageData",
        }
        assert sorted(root["CellData"]) == ["a", "b", "c", "d"]
        np.testing.assert_array_equal(root["CellData/a"][()], np.arange(60.0))
        np.testing.assert_array_equal(root["CellData/b"][()], np.arange(60.0) + 1)
        assert root["CellData/c"].dtype == np.int32
        assert root["CellData/c"][()].tolist() == [0, 1, 2]
        assert root["CellData/c"].attrs["units"] == "b"
        assert root["CellData/d"][()].tolist() == [9.0]
        assert root["PointData"].attrs["n"] == 3
        np.testing.assert_array_equal(root["PointData/deeper/x"][()], np.arange(200.0))
        assert read["Other"].attrs["note"] == "added last"


def _snapshot(path):
    """Everything h5py can tell about a file: names, types, values, link kinds."""
    out = {}

    def attrs_of(obj):
        return {
            name: (_type(obj.attrs.get_id(name)), obj.attrs.get_id(name).shape, np.asarray(value).tolist())
            for name, value in obj.attrs.items()
        }

    def walk(group, prefix):
        out[prefix or "/"] = ("group", _tracked(group), _creation_order(group), attrs_of(group))
        for name in group:
            link = group.get(name, getlink=True)
            path_ = f"{prefix}/{name}"
            if isinstance(link, h5py.SoftLink):
                out[path_] = ("soft link", link.path)
            elif isinstance(group[name], h5py.Group):
                walk(group[name], path_)
            else:
                d = group[name]
                out[path_] = ("dataset", _type(d.id), d.shape, d[()].tobytes(), attrs_of(d))

    with h5py.File(path, "r") as read:
        walk(read, "")
    return out


@pytest.mark.parametrize("blocks", [None, ("geometry", "source"), ("source", "geometry")])
def test_a_file_written_in_stages_reads_the_same(tmp_path, blocks):
    """Staging is only about memory: h5py cannot tell the two files apart."""

    def write(path, flush_bytes):
        with _Hdf5File(path, blocks=blocks and list(blocks), flush_bytes=flush_bytes) as f:
            root = f.create_group("VTKHDF")
            root.set_attr("Version", np.array([2, 2], dtype="int64"))
            root.set_fixed_ascii_attr("Type", "PartitionedDataSetCollection")
            root.set_attr("units", "cm")
            for index, name in enumerate(blocks or ("geometry", "source")):
                block = root.create_group(name)
                block.set_attr("Index", index)
                block.set_attr("origin", np.array([0.5, 1.5, 2.5]))
                block.create_dataset("Points", np.arange(12.0).reshape(4, 3) + index)
                block.create_dataset("Types", [5, 5, 10], dtype="uint8")
                cell_data = block.create_group("CellData")
                for i in range(10):
                    cell_data.create_dataset(
                        f"score_{i}", np.full((2, 2, 2), float(i)), attrs={"units": "b", "bin": i}
                    )
                block.set_ascii_strings_attr("names", ["a", "b"])
            root.set_attr("late", 1)

    whole, staged = tmp_path / "whole.h5", tmp_path / "staged.h5"
    write(whole, None)
    write(staged, 0)
    assert _snapshot(staged) == _snapshot(whole)


def test_an_array_is_released_once_it_is_written(tmp_path):
    """What staged writing is for: the writer does not hold on to every array."""

    def add(group, name):
        data = np.arange(1000.0)
        group.create_dataset(name, data)
        return weakref.ref(data)

    staged = _Hdf5File(tmp_path / "staged.h5", flush_bytes=0)
    written = add(staged.create_group("VTKHDF"), "d")
    gc.collect()
    assert written() is None
    staged.close()

    whole = _Hdf5File(tmp_path / "whole.h5")
    waiting = add(whole.create_group("VTKHDF"), "d")
    gc.collect()
    assert waiting() is not None
    whole.close()
    gc.collect()
    assert waiting() is None


def test_leaving_the_block_on_an_error_leaves_no_file(tmp_path, flush_bytes):
    path = tmp_path / "out.h5"
    with pytest.raises(RuntimeError, match="the exporter failed"):
        with _Hdf5File(path, flush_bytes=flush_bytes) as f:
            f.create_group("VTKHDF").create_dataset("d", np.arange(10.0))
            # In stages the dataset is on disk by now, so there is a file to remove.
            assert path.exists() == (flush_bytes == 0)
            raise RuntimeError("the exporter failed")
    assert not path.exists()
    with pytest.raises(ValueError, match="abandoned"):
        f.close()
    with pytest.raises(ValueError, match="abandoned"):
        f.create_group("Other")


def test_an_error_before_anything_is_written_leaves_an_existing_file_alone(tmp_path):
    path = tmp_path / "out.h5"
    path.write_bytes(b"an earlier result")
    with pytest.raises(RuntimeError):
        with _Hdf5File(path) as f:
            f.create_group("VTKHDF").create_dataset("d", [1.0])
            raise RuntimeError("the exporter failed")
    assert path.read_bytes() == b"an earlier result"


def test_a_file_that_cannot_be_replaced_is_not_removed(tmp_path):
    target = tmp_path / "a_directory"
    target.mkdir()
    with pytest.raises(OSError):
        with _Hdf5File(target) as f:
            f.create_group("VTKHDF").create_dataset("d", [1.0])
    assert target.is_dir()


def test_abort_removes_what_was_written(tmp_path):
    path = tmp_path / "out.h5"
    f = _Hdf5File(path, flush_bytes=0)
    f.create_group("VTKHDF").create_dataset("d", [1.0])
    assert path.exists()
    f.abort()
    assert not path.exists()
    f.abort()  # aborting again does nothing


# ---------------------------------------------------------------------------
# Block collections (the two-block Model.to_vtkhdf file)
# ---------------------------------------------------------------------------


def _tracked(group):
    flags = group.id.get_create_plist().get_link_creation_order()
    return bool(flags & h5py.h5p.CRT_ORDER_TRACKED)


def _creation_order(group):
    return [
        name
        for _, name in sorted(
            (group.id.links.get_info(name.encode()).corder, name) for name in group
        )
    ]


@pytest.mark.parametrize("order", [("geometry", "source"), ("source", "geometry")])
def test_block_collection_layout(tmp_path, order, flush_bytes):
    path = tmp_path / "collection.vtkhdf"
    with _Hdf5File(path, blocks=list(order), flush_bytes=flush_bytes) as f:
        root = f.create_group("VTKHDF")
        root.set_attr("Version", np.array([2, 2], dtype="int64"))
        root.set_fixed_ascii_attr("Type", "PartitionedDataSetCollection")
        for index, name in enumerate(order):
            block = root.create_group(name)
            block.set_attr("Index", index)
            block.create_dataset("Points", np.full((2, 3), float(index)))
            block.create_group("CellData").create_dataset("id", [index], dtype="int32")

    with h5py.File(path, "r") as read:
        root = read["VTKHDF"]
        assert root.attrs["Type"] == b"PartitionedDataSetCollection"
        assert root.attrs["Version"].tolist() == [2, 2]
        # VTK's reader walks these groups in creation order, so they must track it.
        assert _tracked(root) and _tracked(root["Assembly"])
        assert all(_tracked(root[name]) for name in order)
        assert _creation_order(root) == [*order, "Assembly"]
        assert _creation_order(root["Assembly"]) == list(order)
        for index, name in enumerate(order):
            link = root["Assembly"].get(name, getlink=True)
            assert isinstance(link, h5py.SoftLink) and link.path == f"/VTKHDF/{name}"
            block = root[name]
            assert _creation_order(block) == ["Points", "CellData"]
            assert block.attrs["Index"] == index
            assert block["Points"][()].tolist() == [[float(index)] * 3] * 2
            assert block["CellData/id"][()].tolist() == [index]
            # The soft link resolves to the same block.
            assert root["Assembly"][name].attrs["Index"] == index
        assert sorted(root) == sorted([*order, "Assembly"])


def test_block_collection_holds_many_attributes_and_members(tmp_path, flush_bytes):
    """More than eight of each takes a group past HDF5's compact storage."""
    path = tmp_path / "collection.vtkhdf"
    with _Hdf5File(path, blocks=["geometry", "source"], flush_bytes=flush_bytes) as f:
        root = f.create_group("VTKHDF")
        for name in ("geometry", "source"):
            block = root.create_group(name)
            for i in range(12):
                block.set_attr(f"attr_{i}", i)
                block.create_dataset(f"data_{i}", [float(i)])
    with h5py.File(path, "r") as read:
        for name in ("geometry", "source"):
            block = read["VTKHDF"][name]
            assert {k: int(v) for k, v in block.attrs.items()} == {f"attr_{i}": i for i in range(12)}
            assert {k: block[k][()].tolist() for k in block} == {
                f"data_{i}": [float(i)] for i in range(12)
            }
            assert _creation_order(block) == [f"data_{i}" for i in range(12)]


@pytest.mark.parametrize(
    "blocks",
    [(), ("geometry",), ("geometry", "geometry2"), ("geometry", "source", "tracks"), ("a", "b")],
)
def test_block_collection_rejects_other_blocks(tmp_path, blocks):
    path = tmp_path / "collection.vtkhdf"
    with pytest.raises(ValueError, match="must hold the blocks 'geometry' and 'source'"):
        _Hdf5File(path, blocks=list(blocks))
    assert not path.exists()


@pytest.mark.parametrize(
    "created",
    [(), ("geometry",), ("source", "geometry"), ("geometry", "source", "tracks")],
)
def test_block_collection_must_hold_the_blocks_it_was_opened_for(tmp_path, created, flush_bytes):
    path = tmp_path / "collection.vtkhdf"
    with pytest.raises(ValueError, match="was opened for the blocks"):
        with _Hdf5File(path, blocks=["geometry", "source"], flush_bytes=flush_bytes) as f:
            root = f.create_group("VTKHDF")
            for name in created:
                # In stages, the dataset puts the file on disk before the
                # mistake can be known, so there is one to remove.
                root.create_group(name).create_dataset("d", [1.0])
    assert not path.exists()


def test_block_collection_rejects_other_layouts(tmp_path):
    path = tmp_path / "collection.vtkhdf"

    with pytest.raises(ValueError, match="exactly one top-level group"):
        with _Hdf5File(path, blocks=["geometry", "source"]) as f:
            f.create_group("NotVTKHDF")

    with pytest.raises(ValueError, match="exactly one top-level group"):
        with _Hdf5File(path, blocks=["geometry", "source"]):
            pass

    with pytest.raises(ValueError, match="may hold only block groups"):
        with _Hdf5File(path, blocks=["geometry", "source"]) as f:
            root = f.create_group("VTKHDF")
            root.create_group("geometry")
            root.create_dataset("source", [1.0])
    assert not path.exists()


# ---------------------------------------------------------------------------
# The exporters, written in stages
# ---------------------------------------------------------------------------


def test_every_exporter_writes_the_same_file_in_stages(tmp_path, monkeypatch):
    """The files the tests write are far below the size limit, so on their own
    they would never take the staged path. Here each exporter is run twice,
    the second time with every dataset written as it is added."""
    sphere = yamc.Sphere(x0=0.0, y0=0.0, z0=0.0, radius=5.0, boundary="vacuum")
    material = yamc.Material(composition={"H1": 1.0}, density=0.001, temperature=294)
    cell = yamc.Cell(name="sphere", region=sphere.below, material=material)
    geometry = yamc.Geometry([cell])
    source = yamc.NeutronSource(position=(1, 2, 3), energy=14.06e6)
    model = yamc.Model(geometry=geometry, source=source)
    mesh = yamc.RegularRectangularMesh(lower_left=[0, 0, 0], upper_right=[2, 1, 1], shape=[2, 1, 1])
    windows = yamc.WeightWindowBounds(mesh=mesh, lower_bounds=[0.5, 0.25], ratio=4.0)
    points = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]

    written = {
        "geometry": lambda p: geometry.to_vtkhdf(p, resolution=27),
        "cell": lambda p: cell.to_vtkhdf(p, resolution=27),
        "region": lambda p: sphere.below.to_vtkhdf(p, resolution=27),
        "source": lambda p: source.to_vtkhdf(p, samples=5),
        "model": lambda p: model.to_vtkhdf(p, resolution=27, samples=5),
        "model_reversed": lambda p: model.to_vtkhdf(
            p, resolution=27, samples=5, include=("source", "geometry")
        ),
        "windows": lambda p: windows.to_vtkhdf(p),
        "lines": lambda p: vtkhdf.polylines_to_vtkhdf(
            p, points, [0, 2, 4], point_data={"energy": [1.0, 2.0, 3.0, 4.0]}
        ),
        "tets": lambda p: _vtkhdf_writer.tet_to_vtkhdf(
            p, points, [[0, 1, 2, 3]], cell_data={"volume": [1.0 / 6.0]}
        ),
        "mixed": lambda p: _vtkhdf_writer.mixed_to_vtkhdf(p, points, [[0, 1, 2]], [[0, 1, 2, 3]]),
    }
    whole = {}
    for name, write in written.items():
        path = str(tmp_path / f"{name}.vtkhdf")
        write(path)
        whole[name] = _snapshot(path)

    def staged(filename, blocks=None):
        return _Hdf5File(filename, blocks=blocks, flush_bytes=0)

    monkeypatch.setattr(vtkhdf, "_Hdf5File", staged)
    monkeypatch.setattr(_vtkhdf_writer, "_Hdf5File", staged)
    for name, write in written.items():
        path = str(tmp_path / f"{name}_staged.vtkhdf")
        write(path)
        assert _snapshot(path) == whole[name], f"{name} differs when written in stages"
