"""Per-mass units on a response= tally use the response material's density,
not the cell's own material (issue #2)."""

from pathlib import Path

import pytest
import yamc

_ROOT = Path(__file__).resolve().parents[4]
SILICON = {f"Si{a}": _ROOT / "tests" / f"Si{a}.arrow" for a in (28, 29, 30)}
pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in SILICON.values()), reason="silicon fixtures missing"
)


def _silicon_detector(cell_material=None):
    yamc.neutron_cross_section_data = {name: str(path) for name, path in SILICON.items()}
    silicon = yamc.Material(composition={"Si": 1.0}, density=2.33, temperature=294)
    sphere = yamc.Sphere(radius=10.0, boundary="vacuum")
    cell = yamc.Cell(region=sphere.below, material=cell_material, volume=4000.0)
    geometry = yamc.Geometry([cell])
    tally = yamc.Tally(scores=["heating"], cells=cell, response=silicon, particle="neutron")
    model = yamc.Model(
        geometry=geometry, tallies=[tally], source=yamc.NeutronSource(energy=14.06e6), verbose=[]
    )
    return model.simulate_transport(total_particles=2_000, seed=1)[tally]


def test_a_void_cell_reads_in_gy_of_the_response_material():
    """The cell has no material; the silicon response still has a mass."""
    result = _silicon_detector()
    per_g = result.to("eV/g").mean[0]
    assert per_g == pytest.approx(result.mean[0] / (4000.0 * 2.33), rel=1e-12)
    assert result.to("eV/cm3").mean[0] / 2.33 == pytest.approx(per_g, rel=1e-12)


def test_the_cells_own_material_does_not_set_the_mass():
    """In a cell of a much lighter material the silicon dose is the same
    per unit of silicon mass, not scaled by the cell's density."""
    light = yamc.Material(composition={"Si": 1.0}, density=0.001, temperature=294)
    result = _silicon_detector(cell_material=light)
    assert result.to("eV/g").mean[0] == pytest.approx(result.mean[0] / (4000.0 * 2.33), rel=1e-12)
