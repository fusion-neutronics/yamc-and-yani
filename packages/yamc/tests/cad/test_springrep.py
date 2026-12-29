"""CAD meshing through springrep: ``MeshGeometry.from_step`` and ``from_cadquery``.

Expected volumes are closed forms. A mesh's volume is the divergence theorem over its
triangles, so it lies within the fidelity check's allowance of the exact one, inside for
curved solids.
"""

import math
import os
import re

import pytest

import yamc
from yamc.cad import MeshFidelityError, OverlappingSolidsError, _springrep

cq = pytest.importorskip("cadquery")


def _steel():
    return yamc.Material(composition={"Fe": 1.0}, density=7.9)


def _step(assembly, tmp_path, name="model.step"):
    path = os.path.join(tmp_path, name)
    assembly.export(path)
    return path


def _two_boxes():
    """Two 10 cm cubes sharing the face x = 5, each its own shape so that cadquery writes
    each its own product (and material)."""
    return (
        cq.Assembly()
        .add(cq.Workplane().box(10, 10, 10), name="left", material=cq.Material("steel"))
        .add(
            cq.Workplane().box(10, 10, 10),
            name="right",
            loc=cq.Location((10, 0, 0)),
            material=cq.Material("copper"),
        )
    )


def _nested_spheres():
    """A 5 cm sphere inside a shell out to 10 cm."""
    inner = cq.Workplane().sphere(5)
    outer = cq.Workplane().sphere(10).cut(inner)
    return cq.Assembly().add(inner, name="core").add(outer, name="shell")


def test_two_touching_boxes_share_one_surface():
    geometry = yamc.MeshGeometry.from_cadquery(_two_boxes(), {"left": _steel()})
    assert geometry.volume_names == ["left", "right"]
    assert geometry.volume_measures == pytest.approx([1000.0, 1000.0], rel=1e-9)
    # 6 + 6 faces, one of them shared: 11 surfaces.
    assert len(geometry.exterior_surface_ids()) == 10


def _wave_blocks(n, m):
    """Two blocks meeting on a sine wave, the lower's face a spline through `n` of its points and
    the upper's one through `m`, so that the two lie a little apart."""

    def block(points, y):
        xs = [100.0 * k / (points - 1) for k in range(points)]
        wave = [cq.Vector(x, 10.0 * math.sin(2 * math.pi * x / 100.0), 0) for x in xs]
        corners = [cq.Vector(100, y, 0), cq.Vector(0, y, 0)]
        profile = cq.Wire.assembleEdges(
            [
                cq.Edge.makeSpline(wave),
                cq.Edge.makeLine(wave[-1], corners[0]),
                cq.Edge.makeLine(*corners),
                cq.Edge.makeLine(corners[1], wave[0]),
            ]
        )
        return cq.Solid.extrudeLinear(cq.Face.makeFromWires(profile), cq.Vector(0, 0, 50))

    return cq.Assembly().add(block(n, -30), name="lower").add(block(m, 30), name="upper")


@pytest.mark.parametrize("points", [(60, 60), (300, 301), (100, 101)])
def test_blocks_with_their_own_fits_of_a_shared_face_share_one_surface(points):
    geometry = yamc.MeshGeometry.from_cadquery(
        _wave_blocks(*points), {}, tolerance=0.1, angular_tolerance=0.1
    )
    # 6 + 6 faces, one of them shared.
    assert len(geometry.exterior_surface_ids()) == 10
    assert not geometry.discontinuous
    assert geometry.volume_measures == pytest.approx([150000.0, 150000.0], rel=1e-3)


def test_nested_spheres_match_their_closed_form_volumes():
    geometry = yamc.MeshGeometry.from_cadquery(
        _nested_spheres(), {"core": _steel()}, tolerance=0.05, angular_tolerance=0.05
    )
    core = 4 / 3 * math.pi * 5**3
    shell = 4 / 3 * math.pi * 10**3 - core
    # Facets inscribe a curved surface, so each solid comes out a little small.
    assert geometry.volume_measures == pytest.approx([core, shell], rel=5e-3)


def test_material_tags_from_the_assembly():
    geometry = yamc.MeshGeometry.from_cadquery(
        _two_boxes(), {"steel": _steel()}, material_tags="assembly_materials"
    )
    assert geometry.volume_names == ["steel", "copper"]
    geometry = yamc.MeshGeometry.from_cadquery(
        _two_boxes(), {"a": _steel()}, material_tags=["a", "b"]
    )
    assert geometry.volume_names == ["a", "b"]


def test_a_part_with_two_solids_tags_both():
    pair = cq.Workplane().box(4, 4, 4).union(cq.Workplane().box(4, 4, 4).translate((20, 0, 0)))
    assembly = cq.Assembly().add(pair, name="pair").add(
        cq.Workplane().box(4, 4, 4), name="third", loc=cq.Location((0, 20, 0))
    )
    geometry = yamc.MeshGeometry.from_cadquery(assembly, {"pair": _steel()})
    assert geometry.volume_names == ["pair", "pair", "third"]


def test_from_step_reads_names_materials_and_units(tmp_path):
    path = _step(_two_boxes(), tmp_path)
    # cadquery writes the numbers it was drawn with as millimetres: 1 cm cubes as a file.
    by_name = yamc.MeshGeometry.from_step(path, {"left": _steel()}, material_tags=["left", "right"])
    assert by_name.volume_measures == pytest.approx([1.0, 1.0], rel=1e-9)
    by_material = yamc.MeshGeometry.from_step(
        path, {"steel": _steel()}, material_tags="step_materials"
    )
    assert by_material.volume_names == ["steel", "copper"]
    from_bytes = yamc.MeshGeometry.from_step(
        open(path, "rb").read(), {"steel": _steel()}, material_tags="step_materials"
    )
    assert from_bytes.volume_measures == by_material.volume_measures


def test_from_step_tags_by_instance_only_when_asked(tmp_path):
    text = open(_step(_two_boxes(), tmp_path)).read()
    # The left box's product loses its name and id, and the instance placing it is renamed.
    # cadquery numbers instance ids across the exports of a process, so any id is matched.
    for pattern, replacement in [
        (r"PRODUCT\('left','left'", "PRODUCT('',''"),
        (r"(NEXT_ASSEMBLY_USAGE_OCCURRENCE\('[^']*',)'left'", r"\1'left_box'"),
    ]:
        text, n = re.subn(pattern, replacement, text)
        assert n == 1
    with pytest.raises(ValueError, match="solid 1 of the STEP file has no product name"):
        yamc.MeshGeometry.from_step(text.encode(), {"steel": _steel()})
    geometry = yamc.MeshGeometry.from_step(
        text.encode(), {"left_box": _steel()}, material_tags="step_instances"
    )
    assert geometry.volume_names == ["left_box", "right"]


def test_every_solid_needs_a_material_tag(tmp_path):
    path = _step(_two_boxes(), tmp_path)
    with pytest.raises(ValueError, match="solid 1 of the STEP file has an empty material tag"):
        yamc.MeshGeometry.from_step(path, {"right": _steel()}, material_tags=["", "right"])
    with pytest.raises(ValueError, match="solid 2 of the STEP file has an empty material tag"):
        yamc.MeshGeometry.from_cadquery(_two_boxes(), {"left": _steel()}, material_tags=["left", " "])


def test_length_unit_scales_a_cadquery_assembly():
    geometry = yamc.MeshGeometry.from_cadquery(_two_boxes(), {"left": _steel()}, length_unit="mm")
    assert geometry.volume_measures == pytest.approx([1.0, 1.0], rel=1e-9)
    geometry = yamc.MeshGeometry.from_cadquery(_two_boxes(), {"left": _steel()}, length_unit="m")
    assert geometry.volume_measures == pytest.approx([1e9, 1e9], rel=1e-9)


def test_overlapping_solids_are_refused():
    box = cq.Workplane().box(10, 10, 10)
    assembly = cq.Assembly().add(box, name="a").add(box, name="b", loc=cq.Location((5, 0, 0)))
    with pytest.raises(OverlappingSolidsError, match=r"solid 1 \('a'\) and solid 2 \('b'\)"):
        yamc.MeshGeometry.from_cadquery(assembly, {"a": _steel()})


def _blade():
    """A prism of 9 faces whose outline is an offset spline, a curve STEP has no writer for."""
    points = [(0, 0), (10, 2), (14, 9), (6, 13), (-3, 7)]
    outline = cq.Workplane().spline(points, periodic=True).close()
    return outline.offset2D(-1).extrude(5)


def test_parts_with_offset_curves_keep_their_faces():
    blade = _blade()
    sub = cq.Assembly(name="sub").add(blade, name="again", loc=cq.Location((60, 0, 0)))
    assembly = cq.Assembly().add(cq.Workplane().box(1, 1, 1), name="box")
    assembly.add(blade, name="blade", loc=cq.Location((20, 0, 0)), color=cq.Color("red"))
    assembly.add(sub)
    geometry = yamc.MeshGeometry.from_cadquery(assembly, {}, tolerance=0.01)
    assert len(geometry.exterior_surface_ids()) == 6 + 9 + 9
    assert geometry.volume_names == ["box", "blade", "again"]
    exact = blade.val().Volume()
    assert geometry.volume_measures == pytest.approx([1, exact, exact], rel=1e-3)
    # The assembly itself is left as it was.
    assert [part.name for part in assembly.children] == ["box", "blade", "sub"]
    assert assembly.children[1].obj is blade


def test_a_part_made_into_splines_still_shares_its_contact_faces():
    hole = cq.Workplane().center(6, 6).circle(1.5).extrude(5)
    blade = _blade().cut(hole)
    frame = cq.Workplane().center(5, 6).rect(40, 40).extrude(5).cut(_blade())
    floor = cq.Workplane().center(5, 6).rect(40, 40).extrude(-1)
    assembly = cq.Assembly()
    # The pin and the floor have no offset curve, so they are written as they are.
    for name, part in {"blade": blade, "frame": frame, "pin": hole, "floor": floor}.items():
        assembly.add(part, name=name)
    geometry = yamc.MeshGeometry.from_cadquery(assembly, {})
    # Outside are three tops, and the four sides of the frame, and five faces of the floor.
    assert len(geometry.exterior_surface_ids()) == 3 + 4 + 5


def test_faces_lost_even_as_splines_are_refused_by_part(monkeypatch, tmp_path):
    blade = _blade()
    assembly = cq.Assembly().add(cq.Workplane().box(1, 1, 1), name="box")
    assembly.add(cq.Assembly(name="sub").add(blade, name="blade"))
    with open(_step(assembly, tmp_path), "rb") as f:
        if f.read().count(b"ADVANCED_FACE(") == 6 + 9:
            pytest.skip("this cadquery writes offset curves")
    monkeypatch.setattr(cq.Shape, "toSplines", lambda shape, *_: shape)
    with pytest.raises(ValueError, match=r"loses faces of 'blade' \(9 of 9 faces\)$"):
        yamc.MeshGeometry.from_cadquery(assembly, {})


def test_a_shape_used_many_times_is_exported_once(monkeypatch):
    written = []
    monkeypatch.setattr(
        _springrep, "_step_of", lambda export, f=_springrep._step_of: written.append(1) or f(export)
    )
    pin = cq.Workplane().circle(1).extrude(2)
    assembly = cq.Assembly()
    for k in range(3):
        assembly.add(pin, name=f"pin{k}", loc=cq.Location((5 * k, 0, 0)))
    geometry = yamc.MeshGeometry.from_cadquery(assembly, {})
    assert len(geometry.exterior_surface_ids()) == 9
    assert len(written) == 1


def test_exterior_boundary_tag():
    geometry = yamc.MeshGeometry.from_cadquery(
        _two_boxes(), {"left": _steel()}, boundary_tags={"vacuum": "exterior"}
    )
    assert len(geometry.exterior_surface_ids()) == 10


def test_tets_fill_the_volumes_asked_for():
    geometry = yamc.MeshGeometry.from_cadquery(
        _two_boxes(), {"left": _steel()}, tet_volumes=["left"], target_edge_length=3.0
    )
    assert set(geometry.tet_volume_names) == {"left"}


def _thin_wall():
    """Half a tube 0.05 thick at radius 10, its two curved faces splines through different
    points, so their facets do not line up."""

    def arc(radius, points):
        return [
            cq.Vector(
                radius * math.cos(math.pi * k / (points - 1)),
                radius * math.sin(math.pi * k / (points - 1)),
                0,
            )
            for k in range(points)
        ]

    outer, inner = arc(10.0, 9), arc(9.95, 6)
    profile = cq.Wire.assembleEdges(
        [
            cq.Edge.makeSpline(outer),
            cq.Edge.makeLine(outer[-1], inner[-1]),
            cq.Edge.makeSpline(inner[::-1]),
            cq.Edge.makeLine(inner[0], outer[0]),
        ]
    )
    wall = cq.Solid.extrudeLinear(cq.Face.makeFromWires(profile), cq.Vector(0, 0, 5))
    return cq.Assembly().add(cq.Workplane().add(wall), name="wall")


@pytest.mark.parametrize("imprint", [True, False])
def test_a_finely_faceted_thin_wall_passes(imprint):
    # The wall is 0.05 thick, so its flat ends are held to their area by the sag of the
    # curved edges either side of them, 0.002 at most here.
    geometry = yamc.MeshGeometry.from_cadquery(
        _thin_wall(), {}, tolerance=0.002, angular_tolerance=0.2, imprint=imprint
    )
    assert geometry.num_triangles > 0


@pytest.mark.parametrize("imprint", [True, False])
def test_a_wall_whose_faces_cross_is_refused_unless_asked_not_to(imprint):
    """Meshed far coarser than the wall is thick, its two faces cut through each other: the
    volume hardly changes, and the crossing check finds it."""
    options = {"tolerance": 10.0, "angular_tolerance": 1.0, "imprint": imprint}
    with pytest.raises(MeshFidelityError) as err:
        yamc.MeshGeometry.from_cadquery(_thin_wall(), {}, **options)
    message = str(err.value)
    assert "solid 1 ('wall'): its surface crosses itself" in message
    assert "angular_tolerance tighter than 1" in message
    assert "fidelity_check=False" in message
    yamc.MeshGeometry.from_cadquery(_thin_wall(), {}, fidelity_check=False, **options)


def test_a_file_that_is_not_step_is_refused():
    with pytest.raises(ValueError, match="springrep"):
        yamc.MeshGeometry.from_step(b"not a step file", {})


def _nurbs(shape):
    from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert

    return cq.Solid(BRepBuilderAPI_NurbsConvert(shape.wrapped, True).Shape())


def _shapes(name):
    """Shapes the CAD tests have meshed: splines, seams, thin walls, fillets, contacts."""
    torus = cq.Solid.makeTorus(100.0, 30.0)
    if name == "nurbs_torus":
        return [_nurbs(torus)]
    if name == "nurbs_torus_in_shell":
        return [_nurbs(torus), _nurbs(cq.Solid.makeTorus(100.0, 40.0).cut(torus))]
    if name == "cone_frustum":
        return [cq.Solid.makeCone(10, 4, 20)]
    if name == "thin_wall_cylinders":
        core = cq.Workplane().cylinder(50, 20)
        return [core, cq.Workplane().cylinder(50, 20.05).cut(core)]
    if name == "thin_slab_stack":
        return [cq.Workplane().box(50, 50, 0.1).translate((0, 0, 0.1 * i)) for i in range(8)]
    if name == "filleted_box_in_box":
        core = cq.Workplane().box(10, 10, 10).edges().fillet(2)
        return [core, cq.Workplane().box(20, 20, 20).cut(core)]
    if name == "sphere_in_cylinder":
        ball = cq.Workplane().sphere(5)
        return [ball, cq.Workplane().cylinder(20, 10).cut(ball)]
    if name == "torus_in_box":
        return [cq.Workplane().add(torus), cq.Workplane().box(300, 300, 80).cut(cq.Workplane().add(torus))]
    raise KeyError(name)


@pytest.mark.parametrize(
    "name",
    ["nurbs_torus", "nurbs_torus_in_shell", "cone_frustum", "thin_wall_cylinders",
     "thin_slab_stack", "filleted_box_in_box", "sphere_in_cylinder", "torus_in_box"],
)
def test_shapes_mesh_close_to_their_cad_volume(name):
    shapes = _shapes(name)
    assembly = cq.Assembly()
    for i, shape in enumerate(shapes):
        assembly.add(shape, name=f"part_{i}")
    tolerance = 0.01 if name in ("thin_wall_cylinders", "thin_slab_stack") else 0.1
    geometry = yamc.MeshGeometry.from_cadquery(
        assembly, {}, tolerance=tolerance, angular_tolerance=0.1
    )
    exact = [
        sum(s.Volume() for s in (shape.vals() if hasattr(shape, "vals") else [shape]))
        for shape in shapes
    ]
    # The fidelity check holds each solid to its allowance; this is a looser sanity check.
    assert geometry.volume_measures == pytest.approx(exact, rel=0.02)
