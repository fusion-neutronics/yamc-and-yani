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


def _write(tmp_path, fill):
    """Write one file whose VTKHDF group ``fill`` populates; return its path."""
    path = tmp_path / "out.h5"
    with _Hdf5File(path) as f:
        fill(f.create_group("VTKHDF"))
    return path


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_dataset_keeps_dtype_shape_and_values(tmp_path, dtype):
    info = np.finfo(dtype) if dtype.startswith("float") else np.iinfo(dtype)
    data = np.arange(24).reshape(2, 3, 4).astype(dtype)
    data[0, 0, 0], data[1, 2, 3] = info.min, info.max
    path = _write(tmp_path, lambda g: g.create_dataset("d", data))
    with h5py.File(path, "r") as f:
        read = f["VTKHDF/d"]
        assert read.dtype == np.dtype(dtype)
        assert read.shape == (2, 3, 4)
        np.testing.assert_array_equal(read[()], data)


def test_float_datasets_keep_nan_and_infinity(tmp_path):
    data = np.array([np.nan, np.inf, -np.inf, -0.0, 5e-324])
    path = _write(tmp_path, lambda g: g.create_dataset("d", data))
    with h5py.File(path, "r") as f:
        assert f["VTKHDF/d"][()].tobytes() == data.tobytes()


@pytest.mark.parametrize("shape", [(0,), (1,), (0, 3), (5, 3), (2, 3, 4, 3)])
def test_dataset_shapes(tmp_path, shape):
    data = np.arange(int(np.prod(shape)), dtype="float64").reshape(shape)
    path = _write(tmp_path, lambda g: g.create_dataset("d", data))
    with h5py.File(path, "r") as f:
        assert f["VTKHDF/d"].shape == shape
        np.testing.assert_array_equal(f["VTKHDF/d"][()], data)


def test_dtype_argument_fixes_the_type_of_a_sequence(tmp_path):
    def fill(g):
        g.create_dataset("points", [[0, 0, 0], [1, 2, 3]], dtype="float64")
        g.create_dataset("types", [5, 5, 10], dtype="uint8")
        g.create_dataset("ids", (1, 2, 3), dtype="int64")
        g.create_dataset("recast", np.array([1.0, 2.0]), dtype="int32")

    path = _write(tmp_path, fill)
    with h5py.File(path, "r") as f:
        root = f["VTKHDF"]
        assert root["points"].dtype == np.float64 and root["points"].shape == (2, 3)
        assert root["types"].dtype == np.uint8
        assert root["ids"].dtype == np.int64
        assert root["recast"].dtype == np.int32
        assert root["recast"][()].tolist() == [1, 2]


def test_arrays_that_are_not_contiguous_are_written_in_logical_order(tmp_path):
    base = np.arange(24, dtype="float64").reshape(4, 6)

    def fill(g):
        g.create_dataset("strided", base[::2, ::3])
        g.create_dataset("transposed", base.T)
        g.create_dataset("fortran", np.asfortranarray(base))

    path = _write(tmp_path, fill)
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


def test_dataset_attributes(tmp_path):
    attrs = {"units": "W/m3", "energy_low_eV": 0.0, "energy_high_eV": np.float64(2e7), "bin": 3}
    path = _write(tmp_path, lambda g: g.create_dataset("d", [1.0], attrs=attrs))
    with h5py.File(path, "r") as f:
        read = f["VTKHDF/d"].attrs
        assert dict(read) == {"units": "W/m3", "energy_low_eV": 0.0, "energy_high_eV": 2e7, "bin": 3}
        assert isinstance(read["units"], str)


# ---------------------------------------------------------------------------
# Attributes
# ---------------------------------------------------------------------------


def test_attribute_types_on_disk(tmp_path):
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

    path = _write(tmp_path, fill)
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


def test_setting_an_attribute_again_replaces_it(tmp_path):
    def fill(g):
        g.set_attr("a", 1)
        g.set_attr("b", 2)
        g.set_attr("a", "now text")

    path = _write(tmp_path, fill)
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


def test_nested_groups(tmp_path):
    path = tmp_path / "nested.h5"
    with _Hdf5File(path) as f:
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


def test_names_must_be_valid_and_unique(tmp_path):
    f = _Hdf5File(tmp_path / "out.h5")
    root = f.create_group("VTKHDF")
    root.create_group("CellData")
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


def test_writing_replaces_an_existing_file(tmp_path):
    path = tmp_path / "out.h5"
    path.write_bytes(b"not an HDF5 file, and much longer than the one about to be written" * 1000)
    with _Hdf5File(path) as f:
        f.create_group("VTKHDF").create_dataset("d", [1.0, 2.0])
    assert path.stat().st_size < 60_000
    with h5py.File(path, "r") as read:
        assert read["VTKHDF/d"][()].tolist() == [1.0, 2.0]


def test_a_missing_directory_raises_file_not_found(tmp_path):
    target = tmp_path / "no_such_dir" / "out.h5"
    for blocks in (None, ["geometry", "source"]):
        f = _Hdf5File(target, blocks=blocks)
        root = f.create_group("VTKHDF")
        geometry = root.create_group("geometry")
        root.create_group("source")
        geometry.create_dataset("d", [1.0])
        with pytest.raises(FileNotFoundError):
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


def test_a_file_is_written_when_it_is_closed(tmp_path):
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


@pytest.mark.parametrize("dtype", ["float64", "int8"])
def test_a_dataset_larger_than_a_read_block_is_written_whole(tmp_path, dtype):
    """An array is read a MiB at a time while the file is written.

    These span several blocks and end part way into one, so a block placed at
    the wrong offset, or a short last block, would show in the values.
    """
    block = 2**20 // np.dtype(dtype).itemsize
    flat = np.arange(3 * block + 5).astype(dtype)
    table = np.arange(3 * (block + 7)).astype(dtype).reshape(-1, 3)

    def fill(g):
        g.create_dataset("flat", flat)
        g.create_dataset("table", table)

    path = _write(tmp_path, fill)
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["VTKHDF/flat"][()], flat)
        np.testing.assert_array_equal(f["VTKHDF/table"][()], table)


def test_arrays_are_held_until_the_file_is_closed(tmp_path):
    """Each array is read while the file is written, so it is kept until then."""

    def add(group):
        data = np.arange(1000.0)
        group.create_dataset("d", data)
        return weakref.ref(data)

    f = _Hdf5File(tmp_path / "out.h5")
    waiting = add(f.create_group("VTKHDF"))
    gc.collect()
    assert waiting() is not None
    f.close()
    gc.collect()
    assert waiting() is None

    given_up = _Hdf5File(tmp_path / "given_up.h5")
    dropped = add(given_up.create_group("VTKHDF"))
    given_up.abort()
    gc.collect()
    assert dropped() is None


def test_leaving_the_block_on_an_error_leaves_no_file(tmp_path):
    path = tmp_path / "out.h5"
    with pytest.raises(RuntimeError, match="the exporter failed"):
        with _Hdf5File(path) as f:
            f.create_group("VTKHDF").create_dataset("d", np.arange(10.0))
            # Nothing is written before the file is closed.
            assert not path.exists()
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


def test_abort_writes_nothing(tmp_path):
    path = tmp_path / "out.h5"
    f = _Hdf5File(path)
    f.create_group("VTKHDF").create_dataset("d", [1.0])
    f.abort()
    assert not path.exists()
    f.abort()  # aborting again does nothing
    with pytest.raises(ValueError, match="abandoned"):
        f.close()
    assert not path.exists()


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
def test_block_collection_layout(tmp_path, order):
    path = tmp_path / "collection.vtkhdf"
    with _Hdf5File(path, blocks=list(order)) as f:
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


def test_block_collection_holds_many_attributes_and_members(tmp_path):
    """More than eight of each takes a group past HDF5's compact storage."""
    path = tmp_path / "collection.vtkhdf"
    with _Hdf5File(path, blocks=["geometry", "source"]) as f:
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
def test_block_collection_must_hold_the_blocks_it_was_opened_for(tmp_path, created):
    path = tmp_path / "collection.vtkhdf"
    with pytest.raises(ValueError, match="was opened for the blocks"):
        with _Hdf5File(path, blocks=["geometry", "source"]) as f:
            root = f.create_group("VTKHDF")
            for name in created:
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
