"""Cross-section lookups: element cross sections, the names tallies score,
reaction_mts before any data is loaded, and errors rather than panics."""

import numpy as np
import pytest
import yamc


@pytest.fixture(autouse=True)
def _lithium_fixtures():
    yamc.neutron_cross_section_data = {"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"}


def test_tally_score_names_are_reactions_too():
    """"H3-production" is MT 205, (n,Xt), in the lookups as in a Tally."""
    li6 = yamc.Nuclide("Li6")
    by_score = li6.microscopic_cross_section(reaction="H3-production", temperature="294")
    by_endf = li6.microscopic_cross_section(reaction="(n,Xt)", temperature="294")
    by_mt = li6.microscopic_cross_section(reaction=205, temperature="294")
    assert by_score == by_endf == by_mt
    assert max(by_score[0]) > 0


def test_material_lookup_takes_score_names_and_raises_on_unknown_ones():
    lithium = yamc.Material(composition={"Li6": 1.0}, density=0.5)
    energy, xs = lithium.macroscopic_cross_section(reaction="H3-production")
    assert (energy, xs) == lithium.macroscopic_cross_section(reaction="(n,Xt)")
    # Was a pyo3_runtime.PanicException.
    with pytest.raises(ValueError, match='Did you mean "H3-production"'):
        lithium.macroscopic_cross_section(reaction="h3-production")
    with pytest.raises(ValueError, match="unknown reaction name"):
        yamc.Nuclide("Li6").microscopic_cross_section(reaction="tritium", temperature="294")


def test_material_lookup_without_data_for_the_reaction_raises():
    lithium = yamc.Material(composition={"Li6": 1.0}, density=0.5)
    with pytest.raises(ValueError, match="no nuclide of the material has cross section data for MT 18"):
        lithium.macroscopic_cross_section(reaction="fission")


def test_element_cross_section_is_the_abundance_weighted_isotopes():
    energy, xs = yamc.Element("Li").microscopic_cross_section(reaction="H3-production", temperature="294")
    abundance = yamc.data.natural_abundance()
    energies = [1e-2, 1e3, 1e6, 1.4e7]
    expected = np.zeros(len(energies))
    for nuclide in ("Li6", "Li7"):
        n_energy, n_xs = yamc.Nuclide(nuclide).microscopic_cross_section(
            reaction="H3-production", temperature="294"
        )
        expected += abundance[nuclide] * np.interp(energies, n_energy, n_xs, right=0.0)
    np.testing.assert_allclose(np.interp(energies, energy, xs), expected, rtol=1e-6)


def test_element_cross_section_equals_a_material_at_one_atom_per_barn_cm():
    """An element is looked up as a material holding one atom per barn-cm of it."""
    by_element = yamc.Element("Li").microscopic_cross_section(reaction=205, temperature="294")
    material = yamc.Material(composition={"Li": 1.0}, density=1.0, density_units="atom/barn-cm")
    assert by_element == material.macroscopic_cross_section(reaction=205, temperature="294")


def test_reaction_mts_loads_on_first_use():
    mts = yamc.Nuclide("Li7").reaction_mts
    assert isinstance(mts, list)
    assert 1 in mts and 205 in mts


def test_reaction_mts_without_a_library_raises():
    yamc.neutron_cross_section_data = {"Li6": "tests/Li6.arrow"}
    with pytest.raises(ValueError):
        yamc.Nuclide("Be9").reaction_mts
