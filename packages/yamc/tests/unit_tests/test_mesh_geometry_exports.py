"""MeshGeometry.to_vtkhdf and MeshGeometry.exterior_surface_ids, and boundary tags given
to MeshGeometry.from_cadquery."""

import pytest

import yamc

cq = pytest.importorskip("cadquery")


def _assembly():
    sphere = cq.Workplane("XY").sphere(3.0)
    box = cq.Workplane("XY").box(10, 10, 10).cut(sphere)
    assembly = cq.Assembly()
    assembly.add(sphere, name="sphere")
    assembly.add(box, name="box")
    return assembly


MESH = dict(tet_volumes=["sphere", "box"], target_edge_length=1.5, tolerance=0.2)


def _iron():
    return yamc.Material(composition={"Fe56": 1.0}, density=7.8)


def _geometry(**kwargs):
    iron = _iron()
    return yamc.MeshGeometry.from_cadquery(
        _assembly(), {"sphere": iron, "box": iron}, **MESH, **kwargs
    )


def test_exterior_surface_ids_are_the_box_outside():
    geometry = _geometry()
    # The box's six faces; the sphere's surface is shared with the box.
    assert len(geometry.exterior_surface_ids()) == 6


def test_the_graveyard_is_not_exterior():
    assert _geometry(graveyard_offset=5.0).exterior_surface_ids() == _geometry().exterior_surface_ids()


def test_a_mesh_made_without_imprinting_has_no_exterior():
    iron = _iron()
    geometry = yamc.MeshGeometry.from_cadquery(
        _assembly(), {"sphere": iron, "box": iron}, imprint=False, tolerance=0.2
    )
    with pytest.raises(ValueError, match="discontinuously"):
        geometry.exterior_surface_ids()


def test_to_vtkhdf_writes_every_cell(tmp_path):
    h5py = pytest.importorskip("h5py")
    geometry = _geometry()
    geometry.to_vtkhdf(tmp_path / "geometry.vtkhdf")
    with h5py.File(tmp_path / "geometry.vtkhdf") as b:
        n_cells = len(geometry.triangles) + len(geometry.tetrahedra)
        assert len(b["VTKHDF/CellData/volume_id"][()]) == n_cells
        assert len(b["VTKHDF/CellData/material_id"][()]) == n_cells


def test_exterior_vacuum_boundary_tag():
    untagged = _geometry()
    tagged = _geometry(boundary_tags={"vacuum": "exterior"})
    assert b"boundary:vacuum" in tagged.to_arrow()
    assert b"boundary:vacuum" not in untagged.to_arrow()
    assert tagged.tetrahedra == untagged.tetrahedra
