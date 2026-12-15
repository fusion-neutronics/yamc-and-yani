"""Bodies: geometry in its own frame placed in a host cell (``Cell(bodies=...)``).

Geometry-only checks (no nuclear data). Transport agreement with a flat CSG
twin lives in ``packages/yamc/tests/integration_tests/test_body_transport.py``.
"""

import math

import pytest
import yamc

TWO_REGION_ARROW = "crates/yamt/tests/data/two_region.arrow"


def _material(name):
    """Minimal Material (no nuclear data): geometry-only tests."""
    return yamc.Material(
        composition={"H": 1.0}, density=1.0, density_units="g/cc", name=name
    )


def _box(lo, hi):
    """Region inside the axis-aligned box ``lo`` .. ``hi``."""
    region = None
    for axis, a, b in zip("xyz", lo, hi):
        slab = yamc.Plane(axis=axis, offset=a).above & yamc.Plane(axis=axis, offset=b).below
        region = slab if region is None else region & slab
    return region


def _plug(name="plug", **kwargs):
    """An inner sphere (r = 5) in a shell (r = 10) with a lug along +x
    (x in [9, 12]), in the plug's own frame."""
    inner = yamc.Sphere(radius=5.0)
    outer = yamc.Sphere(radius=10.0)
    steel = _material("steel")
    cells = [
        yamc.Cell(region=inner.below, material=steel, name="inner"),
        yamc.Cell(region=inner.above & outer.below, material=steel, name="shell"),
        yamc.Cell(
            region=_box((9, -1, -1), (12, 1, 1)) & outer.above,
            material=steel,
            name="lug",
        ),
    ]
    return yamc.Body(name=name, cells=cells, **kwargs)


def _hall(*bodies, radius=100.0):
    wall = yamc.Sphere(radius=radius, boundary="vacuum")
    return yamc.Cell(
        region=wall.below, material=_material("air"), name="hall", bodies=list(bodies)
    )


def test_a_point_in_a_body_is_in_its_cell_and_elsewhere_in_the_host():
    geometry = yamc.Geometry([_hall(_plug())])
    assert geometry.find_cell(0, 0, 0).name == "inner"
    assert geometry.find_cell(7, 0, 0).name == "shell"
    assert geometry.find_cell(11, 0, 0).name == "lug"
    assert geometry.find_cell(11, 3, 0).name == "hall"
    assert geometry.find_cell(50, 0, 0).name == "hall"
    assert geometry.find_cell(0, 0, 150) is None


def test_translation_and_rotation_place_the_body():
    geometry = yamc.Geometry(
        [_hall(_plug(translation=(0.0, 40.0, 0.0), rotation=(0.0, 0.0, 90.0)))]
    )
    assert geometry.find_cell(0, 40, 0).name == "inner"
    # Turned 90 degrees about z, the lug points along +y.
    assert geometry.find_cell(0, 51, 0).name == "lug"
    assert geometry.find_cell(11, 40, 0).name == "hall"


def test_the_body_cells_join_the_geometry_with_their_own_ids():
    plug = _plug()
    geometry = yamc.Geometry([_hall(plug)])
    by_name = {c.name: c for c in geometry.cells}
    assert set(by_name) == {"hall", "inner", "shell", "lug"}
    for cell in plug.cells:
        assert by_name[cell.name].id == cell.id


def test_body_properties():
    plug = _plug(translation=(1.0, 2.0, 3.0), rotation=(0.0, 0.0, 45.0))
    assert plug.name == "plug"
    assert [c.name for c in plug.cells] == ["inner", "shell", "lug"]
    assert plug.mesh is None
    assert plug.translation == (1.0, 2.0, 3.0)
    assert plug.rotation == (0.0, 0.0, 45.0)
    assert plug.allow_clipping is False
    assert "plug" in repr(plug)
    hall = _hall(plug)
    assert [b.name for b in hall.bodies] == ["plug"]


def test_a_body_needs_cells_or_a_mesh_and_not_both():
    with pytest.raises(ValueError, match="needs cells"):
        yamc.Body(name="empty")
    mesh = yamc.MeshGeometry.from_arrow(
        TWO_REGION_ARROW, {"fuel": _material("fuel"), "moderator": _material("moderator")}
    )
    cell = yamc.Cell(region=yamc.Sphere(radius=1.0).below)
    with pytest.raises(ValueError, match="not both"):
        yamc.Body(name="both", cells=[cell], mesh=mesh)


def test_bodies_do_not_nest():
    inner = yamc.Cell(region=yamc.Sphere(radius=20.0).below, bodies=[_plug()])
    with pytest.raises(ValueError, match="do not nest"):
        yamc.Body(name="outer", cells=[inner])


def test_a_protruding_body_is_refused_unless_clipping_is_allowed():
    with pytest.raises(ValueError, match="protrudes"):
        yamc.Geometry([_hall(_plug(translation=(95.0, 0.0, 0.0)))])
    geometry = yamc.Geometry(
        [_hall(_plug(translation=(95.0, 0.0, 0.0), allow_clipping=True))]
    )
    assert geometry.find_cell(88, 0, 0).name == "shell"


def test_overlapping_bodies_are_refused():
    with pytest.raises(ValueError, match="overlap"):
        yamc.Geometry([_hall(_plug("a"), _plug("b", translation=(5.0, 0.0, 0.0)))])
    geometry = yamc.Geometry(
        [_hall(_plug("a", translation=(-40.0, 0.0, 0.0)), _plug("b", translation=(40.0, 0.0, 0.0)))]
    )
    assert geometry.find_cell(-40, 0, 0).name == "inner"
    assert geometry.find_cell(40, 0, 0).name == "inner"


def test_body_names_are_unique():
    with pytest.raises(ValueError, match="unique"):
        yamc.Geometry(
            [_hall(_plug("a", translation=(-40.0, 0.0, 0.0)), _plug("a", translation=(40.0, 0.0, 0.0)))]
        )


def test_each_cell_and_body_is_in_one_place_only():
    plug = _plug()
    with pytest.raises(ValueError, match="one place only"):
        yamc.Geometry([_hall(plug), plug.cells[0]])
    wall = yamc.Sphere(radius=100.0, boundary="vacuum")
    other = yamc.Sphere(radius=300.0, boundary="vacuum")
    first = yamc.Cell(region=wall.below, bodies=[plug])
    second = yamc.Cell(region=wall.above & other.below, bodies=[plug])
    with pytest.raises(ValueError, match="more than one cell"):
        yamc.Geometry([first, second])


def test_body_surfaces_transmit_and_are_the_bodys_own():
    wall = yamc.Sphere(radius=100.0, boundary="vacuum")
    hall = yamc.Cell(region=wall.below, bodies=[yamc.Body(name="b", cells=[yamc.Cell(region=wall.below)])])
    with pytest.raises(ValueError, match="must transmit"):
        yamc.Geometry([hall])
    ball = yamc.Sphere(radius=5.0)
    hall = yamc.Cell(
        region=wall.below & ball.above,
        bodies=[yamc.Body(name="b", cells=[yamc.Cell(region=ball.below)])],
    )
    with pytest.raises(ValueError, match="shares a surface"):
        yamc.Geometry([hall, yamc.Cell(region=ball.below)])


def test_body_cells_must_be_bounded():
    half = yamc.Plane(axis="x", offset=0.0)
    hall = _hall(yamc.Body(name="b", cells=[yamc.Cell(region=half.below)]))
    with pytest.raises(ValueError, match="unbounded"):
        yamc.Geometry([hall])


def test_the_host_volume_leaves_out_its_bodies():
    ball = yamc.Sphere(radius=5.0)
    body = yamc.Body(name="ball", cells=[yamc.Cell(region=ball.below)])
    hall = yamc.Cell(region=_box((-10, -10, -10), (10, 10, 10)), bodies=[body])
    result = hall.calculate_volume(samples=200_000, seed=3)
    expected = 20.0**3 - 4.0 / 3.0 * math.pi * 5.0**3
    assert result.volume == pytest.approx(expected, rel=4 * result.standard_deviation / expected + 1e-3)


def test_a_mesh_body_is_placed_and_named_after_the_body():
    mesh = yamc.MeshGeometry.from_arrow(
        TWO_REGION_ARROW, {"fuel": _material("fuel"), "moderator": _material("moderator")}
    )
    body = yamc.Body(name="cube", mesh=mesh, translation=(0.0, 0.0, 1.2))
    assert body.mesh is not None and body.cells == []
    sphere = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    chamber = yamc.Cell(region=sphere.below, material=_material("gas"), name="chamber", bodies=[body])
    geometry = yamc.Geometry([chamber])
    assert geometry.find_cell(0.25, 0.5, 1.7).material.name == "fuel"
    assert geometry.find_cell(0.25, 0.5, 0.5).name == "chamber"
    names = [c.name for c in geometry.cells[1:]]
    assert names and all(n.startswith("cube/") for n in names)


def test_cells_of_a_geometry_with_bodies_cannot_seed_another():
    geometry = yamc.Geometry([_hall(_plug())])
    with pytest.raises(ValueError, match="cannot seed"):
        yamc.Geometry(geometry.cells)


def test_delta_tracking_refuses_bodies():
    geometry = yamc.Geometry([_hall(_plug())])
    source = yamc.NeutronSource(
        position=[50.0, 0.0, 0.0], energy=yamc.sources.Discrete([14.06e6], [1.0])
    )
    for mode in ("woodcock", "hybrid"):
        model = yamc.Model(geometry=geometry, source=source, tracking_mode=mode)
        with pytest.raises(ValueError, match="does not support bodies"):
            model.simulate_transport(total_particles=100, seed=1)


def test_a_host_has_no_exact_volume_but_a_body_cell_keeps_its_own():
    """A plain sphere cell takes its exact volume when it is built. A host's
    material fills only the space around its bodies, so a host has none until
    it is calculated; a body's cell keeps the volume of its own region, which
    a rigid placement does not change."""
    plain = yamc.Cell(region=yamc.Sphere(radius=5.0).below)
    assert plain.volume == pytest.approx(4.0 / 3.0 * math.pi * 5.0**3)
    hall = _hall(_plug(translation=(30, 0, 0)))
    assert hall.volume is None
    geometry = yamc.Geometry([hall])
    inner = next(c for c in geometry.cells if c.name == "inner")
    assert inner.volume == pytest.approx(4.0 / 3.0 * math.pi * 5.0**3)


def test_a_clipped_body_has_the_volume_left_inside_its_host():
    """Half of a clipped ball lies past its host's face at x = 10: its cell
    and its material have no volume until calculated, and then have the
    volume of the half ball left inside."""
    ball = yamc.Body(
        name="ball",
        cells=[yamc.Cell(region=yamc.Sphere(radius=5.0).below, material=_material("steel"), name="ball")],
        translation=(10.0, 0.0, 0.0),
        allow_clipping=True,
    )
    hall = yamc.Cell(region=_box((-10, -10, -10), (10, 10, 10)), material=_material("air"), bodies=[ball])
    geometry = yamc.Geometry([hall])
    cell = next(c for c in geometry.cells if c.name == "ball")
    assert cell.volume is None and cell.material.volume is None

    result = geometry.calculate_volume(samples_per_cell=400_000, seed=3)[cell.id]
    half_ball = 2.0 / 3.0 * math.pi * 5.0**3
    assert result.volume == pytest.approx(half_ball, abs=4 * result.standard_deviation)
    cell = next(c for c in geometry.cells if c.name == "ball")
    assert cell.volume == result.volume and cell.material.volume == result.volume


def test_check_overlaps_finds_no_overlap_between_a_host_and_its_bodies():
    """A body overlays its host by design: point search finds the host and
    the body's cells through it, so the check sees neither an overlap nor a
    gap."""
    geometry = yamc.Geometry([_hall(_plug(translation=(30, 0, 0)))])
    report = geometry.check_overlaps(samples=50_000, seed=1)
    assert report.overlaps == []
    assert report.gap_volume == 0.0
