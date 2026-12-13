"""Reflective surfaces: Surface(boundary="reflective").

Void geometry, so no nuclear data: in a void a particle's path is set by its
source direction alone, which makes a half model cut by a mirror and the full
model it stands for agree exactly. Transport through material is checked
against the full model in ``integration_tests/test_reflective_transport.py``.
"""

import math

import numpy as np
import pytest
import yamc


def _run(geometry, tallies, position=(3.0, 0.0, 0.0), particles=4000, **kwargs):
    model = yamc.Model(
        geometry=geometry,
        tallies=tallies,
        source=yamc.NeutronSource(position=position, energy=14.1e6),
        **kwargs,
    )
    return model.simulate_transport(total_particles=particles, seed=1)


def _half_sphere():
    mirror = yamc.Plane(axis="x", offset=0.0, boundary="reflective")
    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    return mirror, world, yamc.Cell(region=world.below & mirror.above, name="half")


def test_boundary_is_set_read_and_shown():
    plane = yamc.Plane(axis="x", offset=0.0, boundary="reflective")
    assert plane.boundary == "reflective"
    assert "boundary='reflective'" in repr(plane)
    plane.boundary = None
    assert plane.boundary is None
    with pytest.raises(ValueError, match="'reflective'"):
        yamc.Plane(axis="x", offset=0.0, boundary="mirror")


def test_a_half_model_has_the_track_length_of_the_full_model():
    """Folding a straight path at a mirror keeps its length, so the track
    length in the half sphere equals that in the full sphere, history by
    history."""
    _, _, half = _half_sphere()
    full = yamc.Cell(region=yamc.Sphere(radius=10.0, boundary="vacuum").below, name="full")
    folded = yamc.Tally(scores=["flux"], cells=half)
    straight = yamc.Tally(scores=["flux"], cells=full)
    a = _run(yamc.Geometry([half]), [folded])[folded].mean
    b = _run(yamc.Geometry([full]), [straight])[straight].mean
    assert a == pytest.approx(b, rel=1e-9)


def test_a_mirror_turns_back_every_particle_reaching_it():
    """From (3, 0, 0) the particles heading for x < 0 meet the mirror when
    |u_x| > 3 / sqrt(109); each leaves through the sphere exactly once."""
    mirror, world, half = _half_sphere()
    tally = yamc.Tally(
        scores=["current-net", "current-above", "current-below"], surfaces=[mirror, world]
    )
    model_result = _run(yamc.Geometry([half]), [tally], particles=20000)[tally]
    (net_m, net_w), (above_m, above_w), (below_m, below_w) = np.reshape(model_result.mean, (3, 2))
    hit = (1.0 - 3.0 / math.sqrt(109.0)) / 2.0
    assert below_m == pytest.approx(hit, abs=0.01)
    assert above_m == below_m
    assert net_m == 0.0
    assert net_w == pytest.approx(1.0, abs=1e-12)


def test_the_space_beyond_a_mirror_is_not_a_gap():
    _, _, half = _half_sphere()
    report = yamc.Geometry([half]).check_overlaps(samples=20000, seed=1)
    assert report.overlaps == []
    assert report.gap_volume == 0.0


def test_a_void_closed_by_mirrors_loses_its_particles():
    """A particle in a void with no way out would bounce forever: after many
    reflections without a collision it is taken as lost."""
    box = None
    for axis in "xyz":
        slab = (
            yamc.Plane(axis=axis, offset=-5.0, boundary="reflective").above
            & yamc.Plane(axis=axis, offset=5.0, boundary="reflective").below
        )
        box = slab if box is None else box & slab
    model = yamc.Model(
        geometry=yamc.Geometry([yamc.Cell(region=box)]),
        source=yamc.NeutronSource(position=(1.0, 2.0, 3.0), energy=14.1e6),
        max_lost_particles=100,
    )
    model.simulate_transport(total_particles=20, seed=1)
    assert len(model.lost_particles) == 20


def test_delta_tracking_refuses_reflective_surfaces():
    _, _, half = _half_sphere()
    for mode in ("woodcock", "hybrid"):
        with pytest.raises(ValueError, match="reflective"):
            _run(yamc.Geometry([half]), [], tracking_mode=mode)
