"""A source outside the geometry is refused before transport with a
ValueError that says so, rather than running until max_lost_particles is
exceeded and stopping with a message about vacuum boundaries."""

import os
import tempfile

import pytest
import yamc
from yamc._core import mesh_to_arrow


def _void_sphere():
    sphere = yamc.Sphere(radius=10.0, boundary="vacuum")
    return yamc.Geometry([yamc.Cell(region=sphere.below)])


def _source(position, strength=1.0):
    return yamc.NeutronSource(position=position, energy=14.06e6, strength=strength)


def test_a_source_outside_a_csg_geometry_is_refused():
    model = yamc.Model(geometry=_void_sphere(), source=_source((50.0, 0.0, 0.0)))
    with pytest.raises(ValueError) as excinfo:
        model.simulate_transport(total_particles=100, seed=1)
    message = str(excinfo.value)
    assert "the source is outside the geometry" in message
    assert "1000 of 1000" in message
    assert "(50.0000, 0.0000, 0.0000) cm" in message
    assert "x [-10.0000, 10.0000]" in message
    assert len(model.lost_particles) == 0


def test_raising_max_lost_particles_lets_it_run():
    """Lost particles accepted on purpose still run, and are collected."""
    model = yamc.Model(
        geometry=_void_sphere(),
        source=_source((50.0, 0.0, 0.0)),
        max_lost_particles=5000,
    )
    model.simulate_transport(total_particles=100, seed=1)
    assert len(model.lost_particles) == 100


def test_the_error_names_the_source_that_misses():
    model = yamc.Model(
        geometry=_void_sphere(),
        source=[_source((0.0, 0.0, 0.0)), _source((0.0, 30.0, 0.0))],
    )
    with pytest.raises(ValueError, match=r"\(0\.0000, 30\.0000, 0\.0000\) cm \(from source 1\)"):
        model.simulate_transport(total_particles=100, seed=1)


def test_a_source_inside_runs():
    model = yamc.Model(geometry=_void_sphere(), source=_source((1.0, 2.0, 3.0)))
    model.simulate_transport(total_particles=100, seed=1)
    assert len(model.lost_particles) == 0


def _cube_mesh_geometry():
    """A 10 cm cube of Li6 from (0, 0, 0), with no vacuum boundary: the
    model closes it with a vacuum box 10 cm outside."""
    path = os.path.join(tempfile.mkdtemp(prefix="yamc_source_outside_"), "cube.arrow")
    v = [
        [0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0],
        [0, 0, 10], [10, 0, 10], [10, 10, 10], [0, 10, 10],
    ]
    faces = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5)]
    tris = [i for a, b, c, d in faces for i in (a, b, c, a, c, d)]
    n = len(tris) // 3
    mesh_to_arrow(
        path,
        [float(c) for p in v for c in p],
        tris,
        [1] * n,
        [1] * n,
        physical_groups_json='{"1": {"name": "mat:a", "dim": 3}}',
        surface_volumes_json="[[0, null]]",
    )
    lithium = yamc.Material(composition={"Li6": 1.0}, density=1e-3, temperature=294)
    lithium.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    return yamc.MeshGeometry.from_arrow(path, {"a": lithium})


def test_a_source_outside_a_mesh_geometry_and_its_vacuum_box_is_refused():
    """The case from the examples: a CAD body away from the default point
    source at the origin. The vacuum box spans -10 to 20 cm, so a source at
    x = 50 is outside it."""
    model = yamc.Model(geometry=_cube_mesh_geometry(), source=_source((50.0, 5.0, 5.0)))
    with pytest.raises(ValueError, match="the source is outside the geometry") as excinfo:
        model.simulate_transport(total_particles=100, seed=1)
    assert "x [-10.0000, 20.0000]" in str(excinfo.value)


def test_a_source_in_the_void_inside_the_vacuum_box_runs():
    """Outside the mesh body but inside its vacuum box is inside the
    geometry: the particle starts in the void complement."""
    model = yamc.Model(geometry=_cube_mesh_geometry(), source=_source((15.0, 5.0, 5.0)))
    model.simulate_transport(total_particles=100, seed=1)
    assert len(model.lost_particles) == 0
