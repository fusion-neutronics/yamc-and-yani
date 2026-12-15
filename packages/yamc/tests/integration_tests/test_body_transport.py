"""Transport agreement for a CSG body placed in a host cell.

A body is a list of cells in its own frame, translated and rotated into its
host. The same model built as ordinary cells (the body's surfaces moved by
hand) must give the same flux in every cell, within statistics. This checks
point location through the body, the min-of-two-boundaries tracking between
host and body, the placement transform of positions and directions, and the
tally addressing of the body's cells.
"""

import numpy as np
import yamc

N_PARTICLES = 400_000
Z_MAX = 4.0


def _material(name, nuclide, density):
    m = yamc.Material(
        composition={nuclide: 1.0}, density=density, name=name, temperature=294
    )
    m.read_nuclear_data({nuclide: f"tests/{nuclide}.arrow"})
    return m


def _box(lo, hi):
    region = None
    for axis, a, b in zip("xyz", lo, hi):
        slab = yamc.Plane(axis=axis, offset=a).above & yamc.Plane(axis=axis, offset=b).below
        region = slab if region is None else region & slab
    return region


def _run(cells, geometry):
    tallies = [yamc.Tally(scores=["flux"], name=c.name, cells=c) for c in cells]
    source = yamc.NeutronSource(
        position=[0.0, 0.0, 0.0], energy=yamc.sources.Discrete([14.06e6], [1.0])
    )
    model = yamc.Model(geometry=geometry, tallies=tallies, source=source)
    results = model.simulate_transport(total_particles=N_PARTICLES, seed=7)
    return {
        t.name: (float(results[t].aggregate_mean), float(results[t].aggregate_standard_deviation))
        for t in tallies
    }


def test_a_placed_body_matches_its_flat_twin():
    host_mat = _material("host", "Be9", 0.9)
    core_mat = _material("core", "Li6", 1.5)
    shell_mat = _material("shell", "Be9", 1.85)
    lug_mat = _material("lug", "Fe56", 7.874)

    # The body in its own frame: a core sphere in a shell, and a lug along +x.
    core = yamc.Sphere(radius=1.0)
    outer = yamc.Sphere(radius=2.0)
    body_cells = [
        yamc.Cell(region=core.below, material=core_mat, name="core"),
        yamc.Cell(region=core.above & outer.below, material=shell_mat, name="shell"),
        yamc.Cell(
            region=_box((1.9, -0.5, -0.5), (3.0, 0.5, 0.5)) & outer.above,
            material=lug_mat,
            name="lug",
        ),
    ]
    # Placed at (3, 0, 0) and turned 90 degrees about z: the lug points +y.
    body = yamc.Body(
        name="plug", cells=body_cells, translation=(3.0, 0.0, 0.0), rotation=(0.0, 0.0, 90.0)
    )
    wall = yamc.Sphere(radius=10.0, boundary="vacuum")
    host = yamc.Cell(region=wall.below, material=host_mat, name="host", bodies=[body])
    placed = _run([host, *body_cells], yamc.Geometry([host]))

    # The flat twin: the same surfaces moved by hand.
    core2 = yamc.Sphere(x0=3.0, radius=1.0)
    outer2 = yamc.Sphere(x0=3.0, radius=2.0)
    lug_box = _box((2.5, 1.9, -0.5), (3.5, 3.0, 0.5))
    wall2 = yamc.Sphere(radius=10.0, boundary="vacuum")
    twin_cells = [
        yamc.Cell(region=wall2.below & outer2.above & ~lug_box, material=host_mat, name="host"),
        yamc.Cell(region=core2.below, material=core_mat, name="core"),
        yamc.Cell(region=core2.above & outer2.below, material=shell_mat, name="shell"),
        yamc.Cell(region=lug_box & outer2.above, material=lug_mat, name="lug"),
    ]
    twin = _run(twin_cells, yamc.Geometry(twin_cells))

    for name, (mean, std) in placed.items():
        twin_mean, twin_std = twin[name]
        assert mean > 0.0 and twin_mean > 0.0
        z = abs(mean - twin_mean) / np.sqrt(std**2 + twin_std**2)
        assert z < Z_MAX, (
            f"{name}: placed {mean} +/- {std} vs twin {twin_mean} +/- {twin_std} "
            f"({z:.2f} sigma)"
        )
