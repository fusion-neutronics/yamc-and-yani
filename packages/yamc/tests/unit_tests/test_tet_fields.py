"""Per-tet fields on a mesh geometry: density factors, temperatures and
materials match the same state set on the volumes' materials (history for
history under Woodcock), the model reads them from the geometry each run, and
to_arrow / from_arrow save them."""

import math

import pytest

import yamc

MESH = "crates/yamt/tests/data/two_region_tets.arrow"
RHO = 40.0


def _iron(density, temperature=294, name=None):
    iron = yamc.Material(
        composition={"Fe56": 1.0}, density=density, temperature=temperature, name=name
    )
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"})
    return iron


def _model(fuel, moderator, tallied=None):
    mesh = yamc.MeshGeometry.from_arrow(MESH, {"fuel": fuel, "moderator": moderator})
    tally = yamc.Tally(scores=["heating"], materials=tallied or [fuel, moderator])
    model = yamc.Model(
        geometry=mesh,
        source=yamc.NeutronSource(position=(0.25, 0.5, 0.5), energy=14.06e6),
        tallies=[tally],
        tracking_mode="woodcock",
        verbose=[],
    )
    return model, mesh, tally


def _heating(model, tally):
    return list(model.simulate_transport(total_particles=20_000, seed=3)[tally].mean)


def _by_volume(mesh, fuel, moderator):
    by_name = {"fuel": fuel, "moderator": moderator}
    names = mesh.volume_names
    return [by_name[names[v]] for v in mesh.tet_volume_ids]


def test_tet_volume_ids_follow_the_tets():
    _, mesh, _ = _model(_iron(RHO), _iron(RHO))
    ids = mesh.tet_volume_ids
    assert len(ids) == len(mesh.tetrahedra)
    vertices = mesh.vertices
    for tet, v in zip(mesh.tetrahedra, ids):
        x = sum(vertices[i][0] for i in tet) / 4
        assert mesh.volume_names[v] == ("fuel" if x < 0.5 else "moderator")


def test_factors_match_material_densities_and_are_read_each_run():
    model, mesh, tally = _model(_iron(RHO), _iron(RHO))
    unscaled = _heating(model, tally)
    mesh.tet_density_factors = _by_volume(mesh, 0.5, 1.5)
    scaled = _heating(model, tally)
    reference = _heating(*_model(_iron(0.5 * RHO), _iron(1.5 * RHO))[::2])
    assert scaled == pytest.approx(reference, rel=1e-12)
    assert scaled != pytest.approx(unscaled, rel=0.05)
    mesh.tet_density_factors = None
    assert _heating(model, tally) == pytest.approx(unscaled, rel=1e-12)


def test_temperatures_match_the_material_at_that_temperature():
    model, mesh, tally = _model(_iron(RHO), _iron(RHO))
    mesh.tet_temperatures = _by_volume(mesh, 600.0, math.nan)
    hot = _heating(model, tally)
    reference = _heating(*_model(_iron(RHO, temperature=600), _iron(RHO))[::2])
    assert hot == pytest.approx(reference, rel=1e-12)


def test_materials_match_the_volume_given_that_material():
    fuel, moderator, light = _iron(RHO), _iron(RHO), _iron(0.5 * RHO)
    model, mesh, tally = _model(fuel, moderator, tallied=[light, moderator])
    mesh.tet_materials = _by_volume(mesh, light, None)
    assert any(m is light for m in mesh.tet_materials)
    swapped = _heating(model, tally)
    assert swapped == pytest.approx(_heating(*_model(light, moderator)[::2]), rel=1e-12)


def test_bad_fields_raise():
    model, mesh, _ = _model(_iron(RHO), _iron(RHO))
    n = len(mesh.tetrahedra)
    assert mesh.tet_density_factors is None
    assert mesh.tet_temperatures is None
    assert mesh.tet_materials is None
    with pytest.raises(ValueError, match="one density factor per tet"):
        mesh.tet_density_factors = [1.0] * (n - 1)
    with pytest.raises(ValueError, match="non-negative"):
        mesh.tet_density_factors = [-1.0] * n
    with pytest.raises(ValueError, match="positive"):
        mesh.tet_temperatures = [0.0] * n
    with pytest.raises(ValueError, match="one material per tet"):
        mesh.tet_materials = [None] * (n - 1)
    with pytest.raises(TypeError):
        mesh.tet_density_factors = ["one"] * n
    with pytest.raises(TypeError):
        mesh.tet_materials = ["fuel"] * n
    mesh.tet_temperatures = [10.0] * n
    with pytest.raises(ValueError, match="outside"):
        model.simulate_transport(total_particles=10)
    mesh.tet_temperatures = None
    mesh.tet_density_factors = [1.0] * n
    model.tracking_mode = "surface"
    with pytest.raises(Exception, match="hybrid"):
        model.simulate_transport(total_particles=10)


def test_fields_take_any_iterable_of_numbers():
    _, mesh, _ = _model(_iron(RHO), _iron(RHO))
    n = len(mesh.tetrahedra)
    mesh.tet_density_factors = (1.0 for _ in range(n))
    assert mesh.tet_density_factors == [1.0] * n
    np = pytest.importorskip("numpy")
    mesh.tet_temperatures = np.full(n, 600.0)
    assert mesh.tet_temperatures == [600.0] * n


def test_to_arrow_saves_the_fields():
    fuel, moderator = _iron(RHO, name="fuel"), _iron(RHO, name="moderator")
    _, mesh, _ = _model(fuel, moderator)
    light = _iron(0.5 * RHO, name="light")
    n = len(mesh.tetrahedra)
    factors = [1.0 + i / n for i in range(n)]
    temperatures = _by_volume(mesh, 600.0, math.nan)
    mesh.tet_density_factors = factors
    mesh.tet_temperatures = temperatures
    mesh.tet_materials = _by_volume(mesh, light, None)
    saved = mesh.to_arrow()

    with pytest.raises(ValueError, match="'light', which has no entry in materials"):
        yamc.MeshGeometry.from_arrow(saved, {"fuel": fuel, "moderator": moderator})
    loaded = yamc.MeshGeometry.from_arrow(
        saved, {"fuel": fuel, "moderator": moderator, "light": light}
    )
    assert loaded.tet_density_factors == pytest.approx(factors)
    assert [t if t == t else None for t in loaded.tet_temperatures] == [
        t if t == t else None for t in temperatures
    ]
    assert [m is light for m in loaded.tet_materials] == [
        m is light for m in mesh.tet_materials
    ]
    # survives a new graveyard, as the mesh is rebuilt
    loaded.graveyard_offset = 5.0
    assert loaded.tet_density_factors == pytest.approx(factors)

    unnamed = _iron(RHO)
    mesh.tet_materials = [unnamed] * n
    with pytest.raises(ValueError, match="give each a name"):
        mesh.to_arrow()
