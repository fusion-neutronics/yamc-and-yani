"""Single items where a list is expected, and messages that name the mistake."""

import math
import warnings

import pytest

import yamc


@pytest.fixture
def model():
    yamc.neutron_cross_section_data = {"Fe56": "tests/Fe56.arrow"}
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    sphere = yamc.Sphere(radius=10.0, boundary="vacuum")
    return yamc.Model(
        geometry=yamc.Geometry(yamc.Cell(region=sphere.below, material=iron)),
        source=yamc.NeutronSource(position=(0, 0, 0), energy=14.06e6),
        tallies=yamc.Tally(scores="flux", name="flux"),
        verbose=[],
    )


def test_combine_results_takes_a_list(model):
    runs = [model.simulate_transport(total_particles=100, seed=s) for s in (1, 2)]
    assert yamc.combine_results(runs)["flux"].mean == yamc.combine_results(*runs)["flux"].mean


def test_one_particle_has_no_standard_deviation(model):
    flux = model.simulate_transport(total_particles=1, seed=1)["flux"]
    assert math.isnan(flux.standard_deviation[0])


def test_a_run_without_tallies_counts_its_particles(model):
    bare = yamc.Model(geometry=model.geometry, source=yamc.NeutronSource(energy=1e6), verbose=[])
    assert "particles=50" in repr(bare.simulate_transport(total_particles=50, seed=1))


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"threads": -1}, "threads must be a whole number of at least 1"),
        ({"total_particles": -1}, "total_particles must be a whole number of at least 1"),
        ({"compute": "tpu"}, "compute must be 'cpu', 'gpu'"),
    ],
)
def test_a_bad_run_argument_is_named(model, arguments, message):
    with pytest.raises(ValueError, match=message):
        model.simulate_transport(**{"total_particles": 10, "seed": 1, **arguments})


def test_a_negative_sample_count_is_named():
    with pytest.raises(ValueError, match="n must be a whole number"):
        yamc.NeutronSource(energy=1e6).sample_n(-1)


def test_a_nuclide_that_does_not_exist_is_refused_at_once():
    with pytest.raises(ValueError, match="Fe999"):
        yamc.Material(composition={"Fe999": 1.0}, density=7.874)


def test_an_element_may_be_named():
    named = yamc.Material(composition={"Iron": 1.0}, density=7.874)
    symbol = yamc.Material(composition={"Fe": 1.0}, density=7.874)
    assert named.get_atoms_per_barn_cm() == symbol.get_atoms_per_barn_cm()


def test_a_mix_with_void_warns():
    iron = yamc.Material(composition={"Fe": 1.0}, density=7.874)
    with pytest.warns(UserWarning, match="sum to 0.8"):
        yamc.Material.mix_materials([iron], [0.8], fraction_type="volume")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yamc.Material.mix_materials([iron], [1.0], fraction_type="volume")


def test_a_step_path_given_to_from_cadquery_points_to_from_step():
    with pytest.raises(TypeError, match="from_step"):
        yamc.MeshGeometry.from_cadquery("part.step", {})


def test_a_transfer_takes_one_component():
    tank = yamc.Material(composition={"Fe": 1.0}, density=7.874, volume=1.0)
    with pytest.raises(TypeError, match="add a transfer for each"):
        yamc.Processing().add_transfer(tank, ["H", "He"], rate=1e-3)


def test_sampling_a_material_builds_what_it_needs():
    yamc.neutron_cross_section_data = {"Fe56": "tests/Fe56.arrow"}
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    assert iron.sample_distance_to_collision_neutron(1e6, seed=1) > 0
    assert iron.sample_interacting_nuclide_neutron(1e6, seed=1) == "Fe56"


def test_the_data_queries_give_energies_first():
    yamc.neutron_cross_section_data = {"Fe56": "tests/Fe56.arrow"}
    iron = yamc.Material(composition={"Fe56": 1.0}, density=7.874, temperature=294)
    for energy, xs in (
        yamc.Nuclide("Fe56").microscopic_cross_section(1, "294"),
        iron.macroscopic_cross_section(1),
    ):
        assert len(energy) == len(xs)
        assert all(a <= b for a, b in zip(energy, energy[1:]))
