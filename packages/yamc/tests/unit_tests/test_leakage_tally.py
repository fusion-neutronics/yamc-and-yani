"""The leakage score: Tally(scores=["leakage"]), with no surfaces listed."""

import pytest
import yamc


def _void_spheres():
    inner = yamc.Sphere(radius=5.0)
    outer = yamc.Sphere(radius=10.0, boundary="vacuum")
    cells = [
        yamc.Cell(region=inner.below),
        yamc.Cell(region=inner.above & outer.below),
    ]
    return cells, yamc.Geometry(cells)


def _run(geometry, tallies):
    model = yamc.Model(
        geometry=geometry,
        tallies=tallies,
        source=yamc.NeutronSource(position=(0.0, 0.0, 0.0), energy=14.1e6),
    )
    return model.simulate_transport(total_particles=2000, seed=1)


def test_every_particle_leaks_from_a_void_sphere_through_its_outer_cell():
    cells, geometry = _void_spheres()
    total = yamc.Tally(scores=["leakage"])
    by_cell = yamc.Tally(scores=["leakage"], cells=cells, energy_bins=[1e6, 1e7, 2e7])
    photons = yamc.Tally(scores=["leakage"], particle="photon")
    results = _run(geometry, [total, by_cell, photons])
    assert results[total].mean == pytest.approx([1.0], abs=1e-12)
    assert results[by_cell].mean == pytest.approx([0.0, 0.0, 0.0, 1.0], abs=1e-12)
    assert results[photons].mean == pytest.approx([0.0], abs=1e-12)
    assert total.scores == ["leakage"]


def test_a_leakage_tally_takes_only_leakage_and_exit_filters():
    with pytest.raises(ValueError, match="'flux'"):
        yamc.Tally(scores=["leakage", "flux"])
    with pytest.raises(ValueError, match="leakage"):
        yamc.Tally(scores=["leakage"], surfaces=yamc.Sphere(radius=1.0))
