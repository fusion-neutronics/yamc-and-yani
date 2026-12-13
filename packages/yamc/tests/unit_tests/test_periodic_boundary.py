"""Periodic planes: Plane(boundary="periodic").

Void geometry, so no nuclear data: a particle's path is set by its source
direction alone, so a short bar with periodic ends and a very long bar give
the same track lengths, and so do a sector of a sphere with periodic sides
and the whole sphere. Transport through material is checked against
mirrors in ``integration_tests/test_periodic_transport.py``.
"""

import numpy as np
import pytest
import yamc


def _box(half, x_boundary, yz_boundary="vacuum"):
    region = None
    for axis, h, boundary in (("x", half[0], x_boundary), ("y", half[1], yz_boundary), ("z", half[2], yz_boundary)):
        slab = (
            yamc.Plane(axis=axis, offset=-h, boundary=boundary).above
            & yamc.Plane(axis=axis, offset=h, boundary=boundary).below
        )
        region = slab if region is None else region & slab
    return region


def _run(cell, tallies=(), particles=4000, **kwargs):
    model = yamc.Model(
        geometry=yamc.Geometry([cell]),
        tallies=list(tallies),
        source=yamc.NeutronSource(position=(1.0, 2.0, 0.5), energy=14.1e6),
        **kwargs,
    )
    return model.simulate_transport(total_particles=particles, seed=1)


def test_boundary_is_set_read_and_shown():
    plane = yamc.Plane(axis="x", offset=0.0, boundary="periodic")
    assert plane.boundary == "periodic"
    assert "boundary='periodic'" in repr(plane)


def test_a_periodic_bar_has_the_track_length_of_an_endless_one():
    """Leaving one end of the bar, a particle comes back in at the other, so
    its path is the straight path along an endless bar."""
    short = yamc.Cell(region=_box((5.0, 5.0, 5.0), "periodic"))
    long = yamc.Cell(region=_box((1e5, 5.0, 5.0), "vacuum"))
    tally_short = yamc.Tally(scores=["flux"], cells=short)
    tally_long = yamc.Tally(scores=["flux"], cells=long)
    a = _run(short, [tally_short])[tally_short].mean
    b = _run(long, [tally_long])[tally_long].mean
    assert a == pytest.approx(b, rel=1e-6)


def test_a_particle_leaving_one_plane_comes_in_through_the_other():
    """A particle leaving through x = -5 (towards -x) comes in through
    x = +5 still heading for -x, and one leaving through x = +5 comes in
    through x = -5: each plane's crossings one way match the other's."""
    lo = yamc.Plane(axis="x", offset=-5.0, boundary="periodic")
    hi = yamc.Plane(axis="x", offset=5.0, boundary="periodic")
    region = lo.above & hi.below & _box((1e9, 5.0, 5.0), "vacuum")
    cell = yamc.Cell(region=region)
    tally = yamc.Tally(scores=["current-above", "current-below"], surfaces=[lo, hi])
    (above_lo, above_hi), (below_lo, below_hi) = np.reshape(_run(cell, [tally])[tally].mean, (2, 2))
    assert below_lo > 0.1 and above_hi > 0.1
    assert below_lo == pytest.approx(below_hi, rel=1e-12)
    assert above_hi == pytest.approx(above_lo, rel=1e-12)


def test_a_lone_periodic_plane_or_a_curved_one_is_refused():
    lo = yamc.Plane(axis="x", offset=-5.0, boundary="periodic")
    hi = yamc.Plane(axis="x", offset=5.0, boundary="vacuum")
    with pytest.raises(ValueError, match="exactly two"):
        yamc.Geometry([yamc.Cell(region=lo.above & hi.below & _box((9.0, 5.0, 5.0), "vacuum"))])
    ball = yamc.Sphere(radius=5.0, boundary="periodic")
    with pytest.raises(ValueError, match="only planes"):
        yamc.Geometry([yamc.Cell(region=ball.below)])


def test_a_void_closed_by_periodic_planes_loses_its_particles():
    cell = yamc.Cell(region=_box((5.0, 5.0, 5.0), "periodic", "periodic"))
    model = yamc.Model(
        geometry=yamc.Geometry([cell]),
        source=yamc.NeutronSource(position=(1.0, 2.0, 0.5), energy=14.1e6),
        max_lost_particles=100,
    )
    model.simulate_transport(total_particles=20, seed=1)
    assert len(model.lost_particles) == 20


def test_delta_tracking_refuses_periodic_surfaces():
    cell = yamc.Cell(region=_box((5.0, 5.0, 5.0), "periodic"))
    for mode in ("woodcock", "hybrid"):
        with pytest.raises(ValueError, match="periodic"):
            _run(cell, tracking_mode=mode)


def _sector(degrees, boundary="periodic"):
    """The sector of a vacuum sphere between y = 0 and the plane at
    `degrees` to it, both through the z axis."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    floor = yamc.Plane(axis="y", offset=0.0, boundary=boundary)
    side = yamc.Plane(axis=(s, -c, 0.0), offset=0.0, boundary=boundary)
    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    return yamc.Cell(region=world.below & floor.above & side.above, name="sector")


@pytest.mark.parametrize("degrees", [90.0, 60.0, 36.0])
def test_a_periodic_sector_has_the_track_length_of_the_whole_sphere(degrees):
    """A particle leaving the sector through one side comes back in through
    the other, turned by the sector's angle: its path is the straight path
    through the whole sphere, folded."""
    sector = _sector(degrees)
    whole = yamc.Cell(region=yamc.Sphere(radius=10.0, boundary="vacuum").below)
    t_sector = yamc.Tally(scores=["flux"], cells=sector)
    t_whole = yamc.Tally(scores=["flux"], cells=whole)
    position = (3.0 * np.cos(np.radians(degrees / 3)), 3.0 * np.sin(np.radians(degrees / 3)), 1.0)

    def run(cell, tally):
        return yamc.Model(
            geometry=yamc.Geometry([cell]),
            tallies=[tally],
            source=yamc.NeutronSource(position=position, energy=14.1e6),
        ).simulate_transport(total_particles=4000, seed=1)[tally].mean

    # Each move puts the particle 1e-8 cm inside the plane it re-enters
    # through, without scoring that hair of track.
    assert run(sector, t_sector) == pytest.approx(run(whole, t_whole), rel=1e-8)


def test_a_sector_that_does_not_divide_a_turn_is_refused():
    with pytest.raises(ValueError, match="does not divide 360"):
        yamc.Geometry([_sector(70.0)])


def test_three_planes_without_parallel_partners_are_refused():
    planes = [yamc.Plane(axis=axis, offset=0.0, boundary="periodic") for axis in "xyz"]
    world = yamc.Sphere(radius=10.0, boundary="vacuum")
    region = world.below & planes[0].above & planes[1].above & planes[2].above
    with pytest.raises(ValueError, match="exactly two"):
        yamc.Geometry([yamc.Cell(region=region)])
