"""Materials, sources, tallies, geometries, models and results pickle and copy."""

import copy
import pickle

import pytest

import yamc


@pytest.fixture
def model():
    yamc.neutron_cross_section_data = {"Fe56": "tests/Fe56.arrow"}
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294, name="iron", id=7)
    sphere = yamc.Sphere(radius=10.0, boundary="vacuum")
    cell = yamc.Cell(region=sphere.below, material=iron)
    return yamc.Model(
        geometry=yamc.Geometry(cell),
        source=yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6),
        tallies=yamc.Tally(scores="flux", cells=cell, name="flux"),
        verbose=[],
    )


def test_a_material_keeps_its_specification():
    steel = yamc.Material(
        composition={"Fe": 0.7, "Cr": 0.3}, density=7.9, density_units="g/cm3", name="steel",
        id=12, volume=1 / 3, temperature=600, transmutable=True,
    )
    for same in (pickle.loads(pickle.dumps(steel)), copy.copy(steel), copy.deepcopy(steel)):
        assert (same.id, same.name, same.volume, same.temperature) == (12, "steel", 1 / 3, steel.temperature)
        assert same.get_atoms_per_barn_cm() == steel.get_atoms_per_barn_cm()


def test_a_copied_material_is_its_own():
    iron = yamc.Material(composition={"Fe": 1.0}, density=7.874, name="iron")
    other = copy.deepcopy(iron)
    other.name = "other"
    assert iron.name == "iron"


@pytest.mark.parametrize("cls", [yamc.NeutronSource, yamc.PhotonSource])
def test_a_source_keeps_its_distributions(cls):
    source = cls(
        position=(1, 2, 3),
        energy=yamc.sources.Discrete([1e6, 2e6], [0.1, 0.9]),
        direction=yamc.sources.Monodirectional([0, 0, 1]),
        strength=0.1,
    )
    same = pickle.loads(pickle.dumps(source))
    assert type(same) is cls
    assert repr(same) == repr(source)
    assert same.strength == 0.1


def test_a_model_gives_the_same_answer(model):
    same = pickle.loads(pickle.dumps(model))
    first, second = (m.simulate_transport(total_particles=200, seed=3, threads=1)["flux"] for m in (model, same))
    assert first.mean == second.mean


def test_a_geometry_and_a_tally(model):
    assert repr(pickle.loads(pickle.dumps(model.geometry))) == repr(model.geometry)
    assert repr(pickle.loads(pickle.dumps(model.tallies[0]))) == repr(model.tallies[0])


def test_transport_results(model):
    results = model.simulate_transport(total_particles=200, seed=3)
    same = pickle.loads(pickle.dumps(results))
    assert same["flux"].mean == results["flux"].mean
    assert same["flux"].standard_deviation == results["flux"].standard_deviation


def test_results_with_tracks_are_refused_rather_than_losing_them(model):
    results = model.simulate_transport(total_particles=20, seed=3, capture_tracks=2)
    with pytest.raises(ValueError, match="captured tracks"):
        pickle.dumps(results)


def test_what_json_cannot_hold_is_refused_when_pickled():
    steel = yamc.Material(composition={"Fe": 1.0}, density=7.874)
    outer = yamc.Sphere(radius=10.0, boundary="vacuum")
    pellet = yamc.Body(cells=[yamc.Cell(region=yamc.Sphere(radius=1.0).below, material=steel)], name="p")
    geometry = yamc.Geometry(yamc.Cell(region=outer.below, material=steel, bodies=[pellet]))
    with pytest.raises(ValueError, match="cannot pickle this.*bodies"):
        pickle.dumps(geometry)
