"""length_unit on the mesh constructors: a mesh in mm or m is scaled to cm,
the lengths given with it are in the same unit, and a mesh whose size is
implausible in cm is warned about."""

import warnings

import numpy as np
import pytest

import yamc

from test_mesh_geometry_from_tets import _box, _materials


def _scaled(vertices, factor):
    return (np.asarray(vertices) * factor).tolist()


@pytest.mark.parametrize("unit, per_cm", [("mm", 10.0), ("m", 0.01)])
def test_from_tets_in_another_unit_matches_cm(unit, per_cm):
    vertices, tets, names = _box()
    cm = yamc.MeshGeometry.from_tets(vertices, tets, names, _materials(), graveyard_offset=1.0)
    other = yamc.MeshGeometry.from_tets(
        _scaled(vertices, per_cm), tets, names, _materials(),
        graveyard_offset=per_cm, length_unit=unit,
    )
    np.testing.assert_allclose(other.vertices, cm.vertices, rtol=1e-12, atol=1e-12)
    assert other.volume_measures == pytest.approx(cm.volume_measures, rel=1e-12)
    assert other.graveyard_offset == pytest.approx(1.0, rel=1e-12)
    assert other.bounding_box().upper_right == pytest.approx(cm.bounding_box().upper_right)


def test_from_arrow_reads_lengths_in_the_unit_given():
    vertices, tets, names = _box()
    cm = yamc.MeshGeometry.from_tets(vertices, tets, names, _materials())
    metres = yamc.MeshGeometry.from_arrow(cm.to_arrow(), _materials(), length_unit="m")
    np.testing.assert_allclose(metres.vertices, np.asarray(cm.vertices) * 100.0, rtol=1e-12)
    assert metres.volume_measures == pytest.approx([1e6, 1e6], rel=1e-12)
    # to_arrow writes cm, so the file reads back unchanged at the default
    again = yamc.MeshGeometry.from_arrow(metres.to_arrow(), _materials())
    np.testing.assert_allclose(again.vertices, metres.vertices, rtol=1e-12)


def test_unstructured_mesh_in_mm():
    vertices, tets, _ = _box()
    mesh = yamc.UnstructuredMesh(_scaled(vertices, 10.0), tets, length_unit="mm")
    np.testing.assert_allclose(mesh.vertices, vertices, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("unit", ["inch", "CM", "km"])
def test_unknown_unit_is_an_error_naming_the_three(unit):
    vertices, tets, names = _box()
    with pytest.raises(ValueError, match="'mm', 'cm' or 'm'"):
        yamc.MeshGeometry.from_tets(vertices, tets, names, _materials(), length_unit=unit)
    with pytest.raises(ValueError, match="'mm', 'cm' or 'm'"):
        yamc.UnstructuredMesh(vertices, tets, length_unit=unit)


def test_implausible_extent_is_warned_about():
    vertices, tets, names = _box()
    # a 20 m model drawn in mm and read as cm is 200 m across
    with pytest.warns(UserWarning, match="length_unit"):
        yamc.MeshGeometry.from_tets(_scaled(vertices, 1e4), tets, names, _materials())
    with pytest.warns(UserWarning, match="length_unit"):
        yamc.UnstructuredMesh(_scaled(vertices, 1e-2), tets)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yamc.MeshGeometry.from_tets(_scaled(vertices, 1e4), tets, names, _materials(), length_unit="mm")


def test_from_cadquery_in_mm_matches_cm():
    cq = pytest.importorskip("cadquery")

    def mesh(size, unit, per_volume=False):
        # two placements of one shape: the second's translation scales too
        block = cq.Workplane("XY").box(2 * size, 2 * size, 2 * size)
        assembly = cq.Assembly()
        assembly.add(block, name="a")
        assembly.add(block, name="b", loc=cq.Location((3 * size, 0, 0)))
        iron = _materials()["a"]
        return yamc.MeshGeometry.from_cadquery(
            assembly, {"a": iron, "b": iron}, tet_volumes=["a", "b"],
            target_edge_length={"a": 0.5 * size, "b": 0.5 * size} if per_volume else 0.5 * size,
            graveyard_offset=5.0 * size,
            tolerance=0.1 * size, length_unit=unit,
        )

    cm, mm = mesh(1.0, "cm"), mesh(10.0, "mm")
    assert mm.bounding_box().lower_left == pytest.approx(cm.bounding_box().lower_left)
    assert mm.bounding_box().upper_right == pytest.approx(cm.bounding_box().upper_right)
    assert sum(mm.tet_volumes) == pytest.approx(16.0, rel=1e-9)
    assert len(mm.tetrahedra) == len(cm.tetrahedra)
    assert mm.graveyard_offset == pytest.approx(5.0)
    # a size per volume is in the unit given too
    assert len(mesh(10.0, "mm", per_volume=True).tetrahedra) == len(cm.tetrahedra)
