"""A material's photon mean free path and the sampling built on it."""

import math

import numpy as np
import pytest

import yamc

IRON = {"Fe": "tests/Fe.arrow"}


def _iron(**kwargs):
    return yamc.Material(composition={"Fe56": 1.0}, density=7.874, **kwargs)


def _iron_and_lithium():
    yamc.photon_cross_section_data = {**IRON, "Li": "tests/Li.arrow"}
    return yamc.Material(composition={"Fe56": 0.2, "Li7": 0.8}, density=2.0)


@pytest.mark.parametrize("energy", [2e4, 1e5, 1e6, 6e6, 1.4e7])
def test_mean_free_path_agrees_with_the_nist_attenuation_coefficient(energy):
    """NIST XCOM is a separate evaluation from the library transport reads."""
    yamc.photon_cross_section_data = IRON
    iron = yamc.Material(composition={"Fe": 1.0}, density=7.874)
    nist = 1 / (7.874 * yamc.data.mass_attenuation_coefficient("Fe").interpolate(energy))
    assert iron.mean_free_path_photon(energy) == pytest.approx(nist, rel=0.02)


def test_mean_free_path_scales_inversely_with_density():
    yamc.photon_cross_section_data = IRON
    dense = yamc.Material(composition={"Fe56": 1.0}, density=8.0)
    light = yamc.Material(composition={"Fe56": 1.0}, density=2.0)
    assert light.mean_free_path_photon(1e6) == pytest.approx(4 * dense.mean_free_path_photon(1e6))


def test_photon_queries_need_no_neutron_data():
    yamc.neutron_cross_section_data = None
    yamc.photon_cross_section_data = IRON
    assert _iron().mean_free_path_photon(1e6) > 0


def test_photon_data_given_to_the_material_is_used():
    yamc.photon_cross_section_data = None
    iron = _iron(temperature=294)
    iron.read_nuclear_data({"Fe56": "tests/Fe56.arrow"}, photon_data=IRON)
    assert iron.mean_free_path_photon(1e6) > 0


def test_mean_free_path_is_the_one_transport_flies():
    """The uncollided fraction through a slab is exp(-thickness / path)."""
    yamc.photon_cross_section_data = IRON
    iron = _iron()
    energy = 1e6
    path = iron.mean_free_path_photon(energy)
    thickness = 2 * path
    front = yamc.Plane(axis="x", offset=0.0, boundary="vacuum")
    back = yamc.Plane(axis="x", offset=thickness, boundary="vacuum")
    slab = yamc.Cell(region=front.above & back.below, material=iron)
    source = yamc.PhotonSource(
        energy=yamc.sources.Discrete([energy], [1.0]),
        position=(1e-9, 0.0, 0.0),
        direction=yamc.sources.Monodirectional((1.0, 0.0, 0.0)),
    )
    # Only uncollided photons keep the source energy to within 1 eV, apart
    # from coherent scatters, which keep it too: 0.4% of iron's total here.
    leaked = yamc.Tally(
        scores=["current-above"],
        surfaces=back,
        particle="photon",
        energy_bins=[energy - 1.0, energy + 1.0],
        name="leaked",
    )
    model = yamc.Model(geometry=yamc.Geometry([slab]), source=source, tallies=[leaked])
    n = 100_000
    result = model.simulate_transport(total_particles=n, seed=3)["leaked"]
    expected = math.exp(-2)
    sigma = math.sqrt(expected * (1 - expected) / n)
    assert np.sum(result.mean) == pytest.approx(expected, abs=4 * sigma + 0.01 * expected)


@pytest.mark.parametrize("energy", [0.0, -1e6, math.nan, math.inf])
def test_an_energy_that_is_not_positive_and_finite_is_refused(energy):
    yamc.photon_cross_section_data = IRON
    with pytest.raises(ValueError, match="positive and finite"):
        _iron().mean_free_path_photon(energy)


@pytest.mark.parametrize("energy", [1e-3, 1e15])
def test_an_energy_outside_the_data_is_refused(energy):
    yamc.photon_cross_section_data = IRON
    with pytest.raises(ValueError, match="outside the Fe data"):
        _iron().mean_free_path_photon(energy)


@pytest.mark.parametrize(
    "query",
    ["mean_free_path_photon", "sample_distance_to_collision_photon", "sample_interacting_element_photon"],
)
def test_missing_photon_data_names_the_setting(query):
    yamc.photon_cross_section_data = None
    with pytest.raises(ValueError, match="photon_cross_section_data"):
        getattr(_iron(), query)(1e6)


def test_sampled_photon_distances_average_the_mean_free_path():
    yamc.photon_cross_section_data = IRON
    iron = _iron()
    n = 4000
    distances = [iron.sample_distance_to_collision_photon(1e6, seed=seed) for seed in range(n)]
    path = iron.mean_free_path_photon(1e6)
    assert np.mean(distances) == pytest.approx(path, rel=4 / math.sqrt(n))
    assert iron.sample_distance_to_collision_photon(1e6, seed=1) == distances[1]


def test_elements_are_sampled_by_their_share_of_the_cross_section():
    mixture = _iron_and_lithium()
    # Each element's share, from the mixture and from its iron alone.
    atoms = mixture.get_atoms_per_barn_cm()
    iron = yamc.Material.from_atom_densities({"Fe56": atoms["Fe56"]})
    share = mixture.mean_free_path_photon(1e6) / iron.mean_free_path_photon(1e6)
    n = 4000
    chosen = [mixture.sample_interacting_element_photon(1e6, seed=seed) for seed in range(n)]
    assert set(chosen) == {"Fe", "Li"}
    sigma = math.sqrt(share * (1 - share) / n)
    assert chosen.count("Fe") / n == pytest.approx(share, abs=4 * sigma)
