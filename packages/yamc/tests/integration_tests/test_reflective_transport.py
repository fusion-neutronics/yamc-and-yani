"""Transport through material in a half model cut by a reflective plane.

A half model folds the full model's paths at the mirror, so the flux in each
of its cells is the full model's flux in that cell plus in its mirror image,
within statistics.
"""

import numpy as np
import yamc

N_PARTICLES = 200_000
Z_MAX = 4.0


def _material(name, nuclide, density):
    m = yamc.Material(composition={nuclide: 1.0}, density=density, name=name, temperature=294)
    m.read_nuclear_data({nuclide: f"tests/{nuclide}.arrow"})
    return m


def _run(cells):
    tallies = [yamc.Tally(scores=["flux"], name=c.name, cells=c) for c in cells]
    source = yamc.NeutronSource(
        position=[3.0, 0.0, 0.0], energy=yamc.sources.Discrete([14.06e6], [1.0])
    )
    model = yamc.Model(geometry=yamc.Geometry(cells), tallies=tallies, source=source)
    results = model.simulate_transport(total_particles=N_PARTICLES, seed=7)
    return {
        t.name: (float(results[t].aggregate_mean), float(results[t].aggregate_standard_deviation))
        for t in tallies
    }


def test_a_half_model_matches_the_full_model_folded():
    core_mat = _material("core", "Be9", 1.85)
    shell_mat = _material("shell", "Fe56", 7.874)
    core, outer = yamc.Sphere(radius=4.0), yamc.Sphere(radius=10.0, boundary="vacuum")

    def cells(side, suffix):
        return [
            yamc.Cell(region=core.below & side, material=core_mat, name=f"core{suffix}"),
            yamc.Cell(region=core.above & outer.below & side, material=shell_mat, name=f"shell{suffix}"),
        ]

    mirror = yamc.Plane(axis="x", offset=0.0, boundary="reflective")
    half = _run(cells(mirror.above, ""))
    cut = yamc.Plane(axis="x", offset=0.0)
    full = _run(cells(cut.above, "+") + cells(cut.below, "-"))

    for name, (mean, std) in half.items():
        (plus, plus_std), (minus, minus_std) = full[name + "+"], full[name + "-"]
        folded, folded_std = plus + minus, np.hypot(plus_std, minus_std)
        assert mean > 0.0 and minus > 0.0
        z = abs(mean - folded) / np.hypot(std, folded_std)
        assert z < Z_MAX, f"{name}: half {mean} +/- {std} vs folded {folded} +/- {folded_std}"
