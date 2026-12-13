"""Hybrid geometry: a MeshGeometry body placed in a CSG Cell.

CI-safe construction and geometry-query tests using the cadquery-free
two-region fixture (a unit cube split at x=0.5 into "fuel" (x in [0, 0.5])
and "moderator" volumes). Transport agreement lives in
``packages/yamc/tests/integration_tests/test_mesh_body_transport.py``.
"""

import numpy as np
import pytest
import yamc

TWO_REGION_ARROW = "crates/yamt/tests/data/two_region.arrow"


def _dummy_material(name, **kwargs):
    """Minimal Material (no nuclear data): geometry-only tests."""
    return yamc.Material(
        composition={"H": 1.0}, density=1.0, density_units="g/cc", name=name, **kwargs,
    )


def _mesh(fuel=None, moderator=None, **kwargs):
    return yamc.MeshGeometry.from_arrow(
        TWO_REGION_ARROW,
        {
            "fuel": fuel or _dummy_material("fuel"),
            "moderator": moderator or _dummy_material("moderator"),
        },
        **kwargs,
    )


def _hosting_cell(mesh=None, **kwargs):
    """Sphere chamber (r=3 around the unit cube) holding the mesh as a body."""
    sphere = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    return yamc.Cell(
        region=sphere.below,
        material=_dummy_material("complement"),
        name="chamber",
        bodies=[yamc.Body(mesh=mesh or _mesh(), **kwargs)],
    )


def test_a_mesh_body_flattens_its_volumes_into_cells():
    cell = _hosting_cell()
    geometry = yamc.Geometry([cell])

    cells = geometry.cells
    assert len(cells) == 3, "host + two mesh volumes"
    ids = [c.id for c in cells]
    assert len(set(ids)) == 3, f"cell ids must be unique: {ids}"
    names = [c.name for c in cells]
    assert names[0] == "chamber"
    assert any("fuel" in n for n in names[1:])
    assert any("moderator" in n for n in names[1:])
    assert all(n.startswith("chamber/") for n in names[1:])
    # The volumes carry the mesh's analytic volume (0.5 cm^3 each).
    for c in cells[1:]:
        assert c.volume == pytest.approx(0.5, rel=0.1)


def test_point_location_resolves_the_body():
    geometry = yamc.Geometry([_hosting_cell()])

    assert geometry.find_cell(0.25, 0.5, 0.5).material.name == "fuel"
    assert geometry.find_cell(0.75, 0.5, 0.5).material.name == "moderator"
    # Gap between the cube and the sphere: the cell's own material.
    assert geometry.find_cell(0.5, 0.5, 2.0).material.name == "complement"
    # Outside the region entirely.
    assert geometry.find_cell(0.5, 0.5, 5.0) is None


def test_translation_moves_the_body():
    cell = _hosting_cell(translation=(0.0, 0.0, 1.2))
    geometry = yamc.Geometry([cell])
    assert geometry.find_cell(0.25, 0.5, 1.7).material.name == "fuel"
    assert geometry.find_cell(0.25, 0.5, 0.5).material.name == "complement"


def test_rotation_turns_the_body():
    # 90 degrees about z maps mesh (x, y) to world (-y, x): the fuel half
    # (x_mesh < 0.5) becomes the y_world < 0.5 half at x_world in [-1, 0].
    cell = _hosting_cell(rotation=(0.0, 0.0, 90.0))
    geometry = yamc.Geometry([cell])
    assert geometry.find_cell(-0.5, 0.25, 0.5).material.name == "fuel"
    assert geometry.find_cell(-0.5, 0.75, 0.5).material.name == "moderator"
    assert geometry.find_cell(0.5, 0.5, 0.5).material.name == "complement"


def test_mesh_body_accessors():
    cell = _hosting_cell(translation=(1.0, 2.0, 3.0), rotation=(0.0, 0.0, 45.0))
    (body,) = cell.bodies
    assert body.name is None
    assert body.mesh is not None
    assert body.mesh.num_volumes == 2
    assert body.cells == []
    assert body.translation == (1.0, 2.0, 3.0)
    assert body.rotation == (0.0, 0.0, 45.0)
    assert body.allow_clipping is False
    plain = yamc.Cell(region=yamc.Sphere(radius=1.0).below)
    assert plain.bodies == []


def test_sample_slice_shows_the_body():
    geometry = yamc.Geometry([_hosting_cell()])
    fuel_id = geometry.find_cell(0.25, 0.5, 0.5).material.id
    comp_id = geometry.find_cell(0.5, 0.5, 2.0).material.id

    slice_data = geometry.sample_slice(
        origin=(0.5, 0.5, 0.5), width=(4.0, 4.0), resolution=(41, 41), basis="xy"
    )
    material_ids = np.asarray(slice_data.material_ids)
    centre = material_ids[20, 18]  # x ~ 0.3, y ~ 0.5: inside the fuel half
    gap = material_ids[20, 3]  # x ~ -1.2: inside the sphere, outside the cube
    assert centre == fuel_id
    assert gap == comp_id


def test_protrusion_is_a_construction_error():
    small = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=0.4, boundary="vacuum")
    cell = yamc.Cell(
        region=small.below,
        material=_dummy_material("complement"),
        bodies=[yamc.Body(mesh=_mesh())],
    )
    with pytest.raises(ValueError, match="protrudes"):
        yamc.Geometry([cell])


def test_allow_clipping_permits_protrusion():
    small = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=0.4, boundary="vacuum")
    cell = yamc.Cell(
        region=small.below,
        material=_dummy_material("complement"),
        bodies=[yamc.Body(mesh=_mesh(), allow_clipping=True)],
    )
    geometry = yamc.Geometry([cell])
    assert geometry.find_cell(0.45, 0.5, 0.5).material.name == "fuel"
    # Beyond the sphere the body is clipped away.
    assert geometry.find_cell(0.95, 0.5, 0.5) is None


def test_a_body_mesh_must_be_a_mesh_geometry():
    with pytest.raises(TypeError, match="MeshGeometry"):
        yamc.Body(mesh=_dummy_material("oops"))


def test_a_graveyard_mesh_body_is_rejected():
    mesh = _mesh(graveyard_offset=1.0)
    cell = _hosting_cell(mesh=mesh)
    with pytest.raises(ValueError, match="graveyard"):
        yamc.Geometry([cell])


def test_an_implicit_complement_material_mesh_body_is_rejected():
    mesh = yamc.MeshGeometry.from_arrow(
        TWO_REGION_ARROW,
        {"fuel": _dummy_material("fuel"), "moderator": _dummy_material("moderator")},
        implicit_complement_material=_dummy_material("air"),
    )
    cell = _hosting_cell(mesh=mesh)
    with pytest.raises(ValueError, match="implicit_complement_material"):
        yamc.Geometry([cell])


def test_rebuilding_geometry_from_its_cell_views_is_rejected():
    """Cell views of a geometry with bodies do not carry the bodies;
    rebuilding from them would silently drop the mesh bodies."""
    geometry = yamc.Geometry([_hosting_cell()])
    with pytest.raises(ValueError, match="cannot seed"):
        yamc.Geometry(geometry.cells)


def _two_bodies(collide):
    """Two chambers 10 cm apart, each holding a mesh body, the second of
    unrelated materials. With ``collide`` its "water" is given the first
    body's fuel id."""
    fuel = _dummy_material("fuel")
    water = _dummy_material("water", id=fuel.id if collide else None)
    sphere_a = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    sphere_b = yamc.Sphere(x0=10.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    cell_a = yamc.Cell(
        region=sphere_a.below,
        material=_dummy_material("gap_a"),
        bodies=[yamc.Body(mesh=_mesh(fuel=fuel))],
    )
    cell_b = yamc.Cell(
        region=sphere_b.below,
        material=_dummy_material("gap_b"),
        bodies=[
            yamc.Body(
                mesh=yamc.MeshGeometry.from_arrow(
                    TWO_REGION_ARROW, {"fuel": water, "moderator": _dummy_material("oil")},
                ),
                translation=(10.0, 0.0, 0.0),
            )
        ],
    )
    return [cell_a, cell_b]


def test_two_mesh_bodies_with_default_ids_are_allowed():
    """Every material gets its own id when it is built, so two bodies of
    unrelated materials do not collide (they did when each MeshGeometry
    numbered its materials from 1)."""
    geometry = yamc.Geometry(_two_bodies(collide=False))
    assert geometry.find_cell(0.25, 0.5, 0.5).material.name == "fuel"
    assert geometry.find_cell(10.25, 0.5, 0.5).material.name == "water"


def test_two_mesh_bodies_with_colliding_ids_are_rejected():
    """A different material given the id of another body's material must fail
    fast instead of silently conflating the two."""
    with pytest.raises(ValueError, match='materials "fuel" and "water" are different'):
        yamc.Geometry(_two_bodies(collide=True))


@pytest.mark.parametrize("name", [None, "iron"], ids=["unnamed", "same_name"])
def test_a_body_material_given_the_host_material_id_is_rejected(name):
    """The host material keeps its automatic id and a different body material
    is given the same id explicitly. Accepted, the two would share one tally
    bin and one transmutation result."""
    host = _dummy_material(name)
    fuel = yamc.Material(composition={"H": 1.0}, density=7.0, name=name, id=host.id)
    sphere = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    cell = yamc.Cell(
        region=sphere.below, material=host, bodies=[yamc.Body(mesh=_mesh(fuel=fuel))]
    )
    with pytest.raises(ValueError, match=f"Duplicate Material id {host.id} found"):
        yamc.Geometry([cell])


def test_the_host_material_can_also_be_a_body_material():
    """One Material object as the host cell's material and a body material is
    one material, under its one id."""
    shared = _dummy_material("shared")
    sphere = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    cell = yamc.Cell(
        region=sphere.below, material=shared, bodies=[yamc.Body(mesh=_mesh(fuel=shared))]
    )
    geometry = yamc.Geometry([cell])
    assert geometry.find_cell(0.5, 0.5, 2.0).material.id == shared.id
    assert geometry.find_cell(0.25, 0.5, 0.5).material.id == shared.id


def test_two_mesh_bodies_sharing_materials_are_allowed():
    fuel = _dummy_material("fuel")
    moderator = _dummy_material("moderator")
    sphere_a = yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    sphere_b = yamc.Sphere(x0=10.5, y0=0.5, z0=0.5, radius=3.0, boundary="vacuum")
    mesh = {"fuel": fuel, "moderator": moderator}
    cell_a = yamc.Cell(
        region=sphere_a.below,
        material=_dummy_material("gap"),
        bodies=[yamc.Body(mesh=yamc.MeshGeometry.from_arrow(TWO_REGION_ARROW, mesh))],
    )
    cell_b = yamc.Cell(
        region=sphere_b.below,
        bodies=[
            yamc.Body(
                mesh=yamc.MeshGeometry.from_arrow(TWO_REGION_ARROW, mesh),
                translation=(10.0, 0.0, 0.0),
            )
        ],
    )
    geometry = yamc.Geometry([cell_a, cell_b])
    assert geometry.find_cell(0.25, 0.5, 0.5).material.name == "fuel"
    assert geometry.find_cell(10.25, 0.5, 0.5).material.name == "fuel"


def test_host_cell_calculate_volume_excludes_the_body():
    """The host material occupies region minus body: the cell-level
    stochastic volume must not count points inside the body."""
    cell = _hosting_cell()
    result = cell.calculate_volume(samples=200_000, seed=3)
    sphere_volume = 4.0 / 3.0 * 3.14159265358979 * 27.0
    assert result.volume == pytest.approx(sphere_volume - 1.0, rel=0.02)
    plain = yamc.Cell(
        region=yamc.Sphere(x0=0.5, y0=0.5, z0=0.5, radius=3.0).below
    )
    plain_result = plain.calculate_volume(samples=200_000, seed=3)
    assert plain_result.volume == pytest.approx(sphere_volume, rel=0.02)


def test_woodcock_tracking_rejects_mesh_bodies():
    geometry = yamc.Geometry([_hosting_cell()])
    source = yamc.NeutronSource(
        position=[0.5, 0.5, 2.0], energy=yamc.sources.Discrete([14.06e6], [1.0])
    )
    for mode in ("woodcock", "hybrid"):
        model = yamc.Model(geometry=geometry, source=source, tracking_mode=mode)
        with pytest.raises(ValueError, match="does not support bodies"):
            model.simulate_transport(total_particles=100, seed=1)


def test_model_saves_fingerprint_but_does_not_load():
    geometry = yamc.Geometry([_hosting_cell()])
    source = yamc.NeutronSource(
        position=[0.5, 0.5, 2.0], energy=yamc.sources.Discrete([14.06e6], [1.0])
    )
    model = yamc.Model(geometry=geometry, source=source)
    text = model.to_json()
    assert b"bodies" in text
    with pytest.raises(ValueError, match="cannot be deserialized"):
        yamc.Model.from_json(text)


def test_a_discontinuously_tracked_mesh_can_be_a_body():
    """A mesh tracked discontinuously (as one made without imprinting is)
    is a body like any other; transport through it is checked in
    tests/cad/test_discontinuous_mesh.py."""
    mesh = _mesh(contact_tolerance=1e-3)
    assert mesh.discontinuous
    cells = yamc.Geometry([_hosting_cell(mesh)]).cells
    assert len(cells) == 3, "host + two mesh volumes"
