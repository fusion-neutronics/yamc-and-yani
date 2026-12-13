"""Stellarator-symmetric planes: Plane(boundary="stellarator").

Half a field period of a stellarator, between two planes through its axis
(here the z axis): a particle leaving through either plane comes back in
through the same plane, turned 180° about the line in it along the
midplane z = 0, so (R, φ, Z) becomes (R, -φ, -Z) about that plane.

Void geometry, so no nuclear data: a particle's path is set by its source
direction alone, so the half period and the whole machine give the same
track lengths. Transport through material is checked in
``integration_tests/test_stellarator_transport.py``.
"""

import numpy as np
import pytest
import yamc

SOURCE = (5.0, 1.0, 0.5)  # at φ ≈ 11.3°, inside a 36° half period


def _faces(degrees, boundary="stellarator"):
    """The planes y = 0 and the one at `degrees` to it, through the z axis,
    as the half-spaces holding the half period between them."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    floor = yamc.Plane(axis="y", offset=0.0, boundary=boundary)
    side = yamc.Plane(axis=(s, -c, 0.0), offset=0.0, boundary=boundary)
    return floor.above & side.above


def _lump(degrees, z):
    a = np.radians(degrees)
    return yamc.Sphere(x0=5.0 * np.cos(a), y0=5.0 * np.sin(a), z0=z, radius=1.0)


def _flux(cells, tallies, particles=4000):
    model = yamc.Model(
        geometry=yamc.Geometry(cells),
        tallies=tallies,
        source=yamc.NeutronSource(position=SOURCE, energy=14.1e6),
    )
    results = model.simulate_transport(total_particles=particles, seed=1)
    return [float(np.sum(results[t].mean)) for t in tallies]


def test_boundary_is_set_read_and_shown():
    plane = yamc.Plane(axis="y", offset=0.0, boundary="stellarator")
    assert plane.boundary == "stellarator"
    assert "boundary='stellarator'" in repr(plane)


def test_a_half_period_has_the_track_length_of_the_whole_machine():
    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    half = yamc.Cell(region=world.below & _faces(36.0))
    whole = yamc.Cell(region=yamc.Sphere(radius=10.0, boundary="vacuum").below)
    t_half, t_whole = yamc.Tally(scores=["flux"], cells=half), yamc.Tally(scores=["flux"], cells=whole)
    # Each crossing moves a particle 1e-8 cm without scoring it.
    assert _flux([half], [t_half])[0] == pytest.approx(_flux([whole], [t_whole])[0], rel=1e-8)


def test_a_lump_in_the_half_period_sees_all_its_images_in_the_whole_machine():
    """A lump above the midplane at φ = 18° stands for ten in a five-period
    machine: above the midplane at 18° + 72°k and, turned by the faces,
    below it at -18° + 72°k. Mirrors would put the images at the wrong
    heights."""

    def half(boundary):
        world = yamc.Sphere(radius=10.0, boundary="vacuum")
        lump = _lump(18.0, 2.0)
        cells = [yamc.Cell(region=lump.below), yamc.Cell(region=lump.above & world.below & _faces(36.0, boundary))]
        return _flux(cells, [yamc.Tally(scores=["flux"], cells=cells[0])])[0]

    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    images = [_lump(18.0 + 72.0 * k, 2.0) for k in range(5)] + [_lump(-18.0 + 72.0 * k, -2.0) for k in range(5)]
    lumps = [yamc.Cell(region=image.below) for image in images]
    rest = world.below
    for image in images:
        rest = rest & image.above
    whole = sum(_flux([*lumps, yamc.Cell(region=rest)], [yamc.Tally(scores=["flux"], cells=lumps)]))
    assert whole > 0.01
    assert half("stellarator") == pytest.approx(whole, rel=1e-8)
    assert half("reflective") != pytest.approx(whole, rel=1e-2)


@pytest.mark.parametrize("degrees", [72.0, 50.0])
def test_faces_that_do_not_bound_half_a_field_period_are_refused(degrees):
    """72° is a whole period of a five-period machine, and 50° no part of a
    turn at all."""
    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    with pytest.raises(ValueError, match="not half a field period"):
        yamc.Geometry([yamc.Cell(region=world.below & _faces(degrees))])


def test_one_face_parallel_faces_or_a_curved_one_are_refused():
    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    lone = yamc.Plane(axis="y", offset=0.0, boundary="stellarator")
    with pytest.raises(ValueError, match="exactly two"):
        yamc.Geometry([yamc.Cell(region=world.below & lone.above)])
    lo = yamc.Plane(axis="y", offset=-1.0, boundary="stellarator")
    hi = yamc.Plane(axis="y", offset=1.0, boundary="stellarator")
    with pytest.raises(ValueError, match="parallel"):
        yamc.Geometry([yamc.Cell(region=world.below & lo.above & hi.below)])
    ball = yamc.Sphere(radius=5.0, boundary="stellarator")
    with pytest.raises(ValueError, match="only planes"):
        yamc.Geometry([yamc.Cell(region=ball.below)])


def test_delta_tracking_refuses_stellarator_surfaces():
    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    cell = yamc.Cell(region=world.below & _faces(36.0))
    for mode in ("woodcock", "hybrid"):
        model = yamc.Model(
            geometry=yamc.Geometry([cell]),
            source=yamc.NeutronSource(position=SOURCE, energy=14.1e6),
            tracking_mode=mode,
        )
        with pytest.raises(ValueError, match="stellarator"):
            model.simulate_transport(total_particles=10, seed=1)
