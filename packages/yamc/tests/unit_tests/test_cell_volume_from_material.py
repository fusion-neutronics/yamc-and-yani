"""A cell tally converts to a per-volume unit with its material's volume when
the cell has none of its own and the material fills no other cell."""

import pytest

import yamc


def _run(material_volume, cell_volume=None, second_cell=False):
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, volume=material_volume)
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"})
    # Cut by a plane, so the cell has no exact volume of its own.
    inner = yamc.Sphere(radius=5.0).below & yamc.Plane(axis="x", offset=4.0).below
    outer = yamc.Sphere(radius=10.0, boundary="vacuum")
    cell = yamc.Cell(region=inner, material=iron, volume=cell_volume)
    other = yamc.Cell(region=~inner & outer.below, material=iron if second_cell else None)
    geometry = yamc.Geometry([cell, other])
    tally = yamc.Tally(scores=["flux"], cells=cell)
    model = yamc.Model(geometry=geometry, source=yamc.NeutronSource(), tallies=[tally], verbose=[])
    result = model.simulate_transport(total_particles=100, seed=1).with_source_strength(1.0)[tally]
    return result


def test_material_volume_is_used():
    result = _run(material_volume=523.6)
    assert result.to("1/(cm2 s)").mean[0] == pytest.approx(result.mean[0] / 523.6)


def test_cell_volume_wins():
    result = _run(material_volume=523.6, cell_volume=100.0)
    assert result.to("1/(cm2 s)").mean[0] == pytest.approx(result.mean[0] / 100.0)


def test_shared_material_volume_is_not_used():
    result = _run(material_volume=523.6, second_cell=True)
    with pytest.raises(ValueError, match="has no volume"):
        result.to("1/(cm2 s)")
