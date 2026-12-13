"""A Tally on cells can be made before the Geometry that holds them: every cell
has an id from construction, so the order the objects are built in does not
matter. Void cells need no nuclear data, and a point source at the centre of
void spheres gives exact track lengths."""

import pytest
import yamc


def _run(geometry, tallies):
    model = yamc.Model(
        geometry=geometry,
        tallies=tallies,
        source=yamc.NeutronSource(position=(0.0, 0.0, 0.0), energy=14.1e6),
    )
    return model.simulate_transport(total_particles=1000, seed=1)


def test_tally_made_before_the_geometry_scores_its_cells():
    inner = yamc.Sphere(radius=5.0)
    outer = yamc.Sphere(radius=12.0, boundary="vacuum")
    core = yamc.Cell(region=inner.below, name="core")
    shell = yamc.Cell(region=inner.above & outer.below, name="shell")

    # Tallies first, then the geometry.
    both = yamc.Tally(scores=["flux"], cells=[shell, core])
    single = yamc.Tally(scores=["flux"], cells=shell)
    geometry = yamc.Geometry([core, shell])

    results = _run(geometry, [both, single])
    # Every history crosses 5 cm of core and 7 cm of shell (to within the
    # tracker's 1e-8 cm nudge across each surface).
    assert results[both].mean == pytest.approx([7.0, 5.0], rel=1e-6)
    assert results[single].mean == pytest.approx([7.0], rel=1e-6)
    assert both.cells == [shell.id, core.id]


def test_order_makes_no_difference():
    def build(tally_first):
        inner = yamc.Sphere(radius=5.0)
        outer = yamc.Sphere(radius=12.0, boundary="vacuum")
        core = yamc.Cell(region=inner.below)
        shell = yamc.Cell(region=inner.above & outer.below)
        if tally_first:
            tally = yamc.Tally(scores=["flux"], cells=[core, shell])
            geometry = yamc.Geometry([core, shell])
        else:
            geometry = yamc.Geometry([core, shell])
            tally = yamc.Tally(scores=["flux"], cells=[core, shell])
        return list(_run(geometry, [tally])[tally].mean)

    # Threads may sum the tracks in a different order, so not bit for bit.
    assert build(tally_first=True) == pytest.approx(build(tally_first=False), rel=1e-12)
