"""Transport through material in half a field period of a stellarator.

Spherical shells are stellarator symmetric: (R, φ, Z) to (R, -φ, -Z) leaves
them unchanged. Half a field period of them with stellarator-symmetric faces
folds the whole shells' paths into it, so its flux is the whole shells'
flux, within statistics.
"""

import numpy as np
import yamc

N_PARTICLES = 100_000
Z_MAX = 4.0


def _material(name, nuclide, density):
    m = yamc.Material(composition={nuclide: 1.0}, density=density, name=name, temperature=294)
    m.read_nuclear_data({nuclide: f"tests/{nuclide}.arrow"})
    return m


def test_half_a_field_period_matches_the_whole_shells():
    core_mat, shell_mat = _material("core", "Be9", 1.85), _material("shell", "Fe56", 7.874)
    core, outer = yamc.Sphere(radius=4.0), yamc.Sphere(radius=10.0, boundary="vacuum")
    c, s = np.cos(np.radians(36.0)), np.sin(np.radians(36.0))
    floor = yamc.Plane(axis="y", offset=0.0, boundary="stellarator")
    side = yamc.Plane(axis=(s, -c, 0.0), offset=0.0, boundary="stellarator")

    def run(wedge):
        cells = [
            yamc.Cell(region=core.below & wedge, material=core_mat, name="core"),
            yamc.Cell(region=core.above & outer.below & wedge, material=shell_mat, name="shell"),
        ]
        tallies = [yamc.Tally(scores=["flux"], name=x.name, cells=x) for x in cells]
        source = yamc.NeutronSource(position=[5.0, 1.0, 0.5], energy=yamc.sources.Discrete([14.06e6], [1.0]))
        model = yamc.Model(geometry=yamc.Geometry(cells), tallies=tallies, source=source)
        results = model.simulate_transport(total_particles=N_PARTICLES, seed=7)
        return {t.name: (float(results[t].aggregate_mean), float(results[t].aggregate_standard_deviation)) for t in tallies}

    half = run(floor.above & side.above)
    whole = run(outer.below)
    for name, (mean, std) in half.items():
        other, other_std = whole[name]
        z = abs(mean - other) / np.hypot(std, other_std)
        assert z < Z_MAX, f"{name}: half period {mean} +/- {std} vs whole {other} +/- {other_std}"
