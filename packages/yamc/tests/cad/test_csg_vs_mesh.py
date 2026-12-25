"""CSG-vs-mesh transport agreement.

A solid meshed from CAD must transport like the analytic CSG solid. The sphere is the key
guard: its mesh closes at the two poles and along its seam, where vertices meshed apart are
welded into one. Without that weld the surface leaks in ray-fire (about 66% of the flux escaped
before the fix); these tests pin that the mesh agrees with CSG to within statistics.
"""

import numpy as np
import pytest
import yamc

cq = pytest.importorskip("cadquery")


def _material():
    m = yamc.Material(composition={"Be9": 1.0}, density=1.85, name="beryllium", temperature=294)
    m.read_nuclear_data({"Be9": "tests/Be9.arrow"})
    return m


def _total_flux(geometry, material, source):
    # Over the material only: the mesh model gets a void margin out to its vacuum box,
    # which the CSG model (vacuum at its surface) does not have.
    tally = yamc.Tally(scores=["flux"], materials=material, name="flux")
    model = yamc.Model(geometry=geometry, tallies=[tally], source=source)
    results = model.simulate_transport(total_particles=50_000, seed=42)
    assert len(model.lost_particles) == 0
    return float(np.sum(results[tally].mean))


@pytest.mark.parametrize("shape", ["sphere", "torus"])
def test_mesh_matches_csg(shape):
    source = yamc.NeutronSource(
        energy=yamc.sources.Discrete([14.06e6], [1.0]),
        position=(0, 0, 0) if shape == "sphere" else (20, 0, 0),
    )
    csg_material = _material()
    if shape == "sphere":
        region = yamc.Sphere(radius=10, boundary="vacuum").below
        solid = cq.Workplane().sphere(10)
    else:
        torus = yamc.Torus(axis="z", r_major=20, r_minor=5)
        box = yamc.Sphere(radius=40, boundary="vacuum")
        region = torus.below
        solid = cq.Workplane().add(cq.Solid.makeTorus(20, 5))
    cells = [yamc.Cell(name="s", region=region, material=csg_material)]
    if shape == "torus":
        cells.append(yamc.Cell(name="void", region=torus.above & box.below))
    f_csg = _total_flux(yamc.Geometry(cells), csg_material, source)

    mesh_material = _material()
    geometry = yamc.MeshGeometry.from_cadquery(
        cq.Assembly().add(solid, name="beryllium"),
        {"beryllium": mesh_material},
        tolerance=0.01,
        angular_tolerance=0.05,
    )
    f_mesh = _total_flux(geometry, mesh_material, source)

    assert f_csg > 0.0 and f_mesh > 0.0
    rel = abs(f_mesh - f_csg) / f_csg
    assert rel < 0.02, f"mesh {shape} flux {f_mesh:.4e} differs from CSG {f_csg:.4e} by {rel:.1%}"
