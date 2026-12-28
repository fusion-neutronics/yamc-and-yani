"""The products of a nuclide's reactions, and sampling their distributions."""

import statistics

import pytest
import yamc

DATA = "crates/yamc/tests"


def _reactions(nuclide):
    data = yamc.Nuclide(nuclide)
    data.read_nuclear_data(f"{DATA}/{nuclide}.arrow")
    return data.reactions["294"]


@pytest.fixture(scope="module")
def li6():
    return _reactions("Li6")


def test_a_reaction_has_its_data(li6):
    absorption = li6[105]  # (n,t)
    assert absorption.mt_number == 105
    assert absorption.q_value == pytest.approx(4.78e6, rel=0.01)
    assert len(absorption.cross_section) == len(absorption.energy_grid) > 100
    assert li6[2].scatter_in_cm


def test_a_product_says_what_it_is(li6):
    elastic, capture = li6[2].products[0], li6[102].products[0]
    assert (elastic.particle, elastic.emission_mode) == ("neutron", "prompt")
    assert elastic.decay_rate == 0.0
    assert capture.particle == "photon"
    kinds = {mt: li6[mt].products[0].distribution_types for mt in (2, 32, 41)}
    assert kinds == {
        2: ["UncorrelatedAngleEnergy"],
        32: ["CorrelatedAngleEnergy"],
        41: ["NBodyPhaseSpace"],
    }


def test_fission_has_delayed_products_that_decay():
    products = [p for p in _reactions("U235")[18].products if p.particle == "neutron"]
    delayed = [p for p in products if p.emission_mode == "delayed"]
    assert len(delayed) == 6
    # The precursor groups' half-lives run from a fraction of a second to a minute.
    assert all(0.01 < p.decay_rate < 10 for p in delayed)
    assert [p.decay_rate for p in products if p.emission_mode == "prompt"] == [0.0]


@pytest.mark.parametrize("mt", [32, 41])
def test_sampled_energies_and_cosines_are_physical(li6, mt):
    product = li6[mt].products[0]
    draws = [product.sample(14.06e6) for _ in range(500)]
    assert all(0 < energy < 14.06e6 and -1 <= mu <= 1 for energy, mu in draws)
    assert len(set(draws)) > 400


def test_n_body_emission_is_isotropic(li6):
    cosines = [li6[41].products[0].sample(14.06e6)[1] for _ in range(20_000)]
    # Uniform on [-1, 1]: the mean's sigma is 0.004 and the variance is 1/3.
    assert abs(statistics.mean(cosines)) < 0.025
    assert statistics.pvariance(cosines) == pytest.approx(1 / 3, abs=0.015)


def test_elastic_scattering_has_an_angle_but_no_energy(li6):
    elastic = li6[2].products[0]
    assert -1 <= elastic.angle_distribution.sample(1e6) <= 1
    assert elastic.angle_distribution.energy == sorted(elastic.angle_distribution.energy)
    with pytest.raises(ValueError, match="sample angle_distribution instead"):
        elastic.sample(1e6)
    assert li6[41].products[0].angle_distribution is None
