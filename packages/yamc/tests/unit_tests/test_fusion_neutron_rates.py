"""Neutrons per second, their mean energy and the share of each fusion reaction."""

import pytest
import yamc

EV = 1.602176634e-19
# Energy released by each reaction (eV), and the D-D branch that makes no neutron
Q_DT, Q_DD_N, Q_DD_P = 17.589e6, 3.269e6, 4.033e6


def test_rate_of_dt():
    """D-T makes nearly all the power, so the rate is close to the power over 17.6 MeV.
    It is a little above, as T-T releases less energy for each neutron."""
    rate = yamc.sources.fusion_neutron_rate(500e6, 20e3)
    pure = 500e6 / (Q_DT * EV)
    assert pure < rate < 1.01 * pure


def test_rate_of_deuterium_alone():
    """Half of the D-D reactions or so make a neutron, and all of them make power"""
    rate = yamc.sources.fusion_neutron_rate(1e6, 20e3, fuel={"D": 1.0})
    reactions = 1e6 / ((Q_DD_N + Q_DD_P) / 2 * EV)
    assert rate == pytest.approx(reactions / 2, rel=0.05)


def test_rate_is_proportional_to_the_power():
    rate = yamc.sources.fusion_neutron_rate(1.0, 15e3)
    assert yamc.sources.fusion_neutron_rate(3e8, 15e3) == pytest.approx(3e8 * rate)
    assert yamc.sources.fusion_neutron_rate(0.0, 15e3) == 0.0


@pytest.mark.parametrize(
    "fuel, only", [({"D": 1.0}, "DD"), ({"T": 1.0}, "TT"), ({"D": 1.0, "T": 0.0}, "DD")]
)
def test_one_isotope_has_one_reaction(fuel, only):
    fractions = yamc.sources.fusion_neutron_fractions(20e3, fuel=fuel)
    assert fractions == {
        reactants: float(reactants == only) for reactants in ("DT", "DD", "TT")
    }


@pytest.mark.parametrize("fuel", [None, {"D": 0.3, "T": 0.7}, {"D": 0.9, "T": 0.1}])
@pytest.mark.parametrize("ion_temp", [2e3, 20e3, 80e3])
def test_fractions_follow_the_source_density(fuel, ion_temp):
    """The same shares as from the neutron source density of each reaction"""
    d, t = (0.5, 0.5) if fuel is None else (fuel["D"], fuel["T"])
    pairs = {"DT": d * t, "DD": d**2 / 2, "TT": t**2 / 2}
    density = {
        reaction: yamc.sources.tokamak_neutron_source_density(
            ion_density=1e40 * product, ion_temperature=ion_temp, reaction=reaction
        )
        for reaction, product in pairs.items()
    }
    fractions = yamc.sources.fusion_neutron_fractions(ion_temp, fuel=fuel)
    assert sum(fractions.values()) == pytest.approx(1.0, rel=1e-14)
    for reaction, fraction in fractions.items():
        assert fraction == pytest.approx(density[reaction] / sum(density.values()))


@pytest.mark.parametrize("fuel", [None, {"D": 1.0}, {"T": 1.0}])
def test_mean_energy_is_that_of_the_sampled_neutrons(fuel):
    """Sampling a source for each reaction gives the mean energy"""
    fractions = yamc.sources.fusion_neutron_fractions(20e3, fuel=fuel)
    number, mean, variance = 200_000, 0.0, 0.0
    for reactants, fraction in fractions.items():
        if fraction == 0.0:
            continue
        spectrum = yamc.sources.fusion_neutron_spectrum(20e3, reactants)
        source = yamc.NeutronSource(energy=spectrum)
        _, energies = yamc.sources.sample_n(source, number, seed=1)
        average = sum(energies) / number
        mean += fraction * average
        variance += fraction**2 * sum((e - average) ** 2 for e in energies) / number**2
    expected = yamc.sources.fusion_neutron_mean_energy(20e3, fuel=fuel)
    assert abs(mean - expected) < 4 * variance**0.5


@pytest.mark.parametrize("ion_temp", [0.0, -1.0, 100.1e3, float("nan")])
def test_bad_temperature(ion_temp):
    for call in (
        lambda: yamc.sources.fusion_neutron_rate(1e6, ion_temp),
        lambda: yamc.sources.fusion_neutron_mean_energy(ion_temp),
        lambda: yamc.sources.fusion_neutron_fractions(ion_temp),
    ):
        with pytest.raises(ValueError, match="[Ii]on temperature"):
            call()


def test_bad_power_and_fuel():
    for power in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="fusion_power"):
            yamc.sources.fusion_neutron_rate(power, 20e3)
    for fuel in ({"D": 0.5}, {"D": 0.5, "He3": 0.5}):
        with pytest.raises(ValueError):
            yamc.sources.fusion_neutron_mean_energy(20e3, fuel=fuel)
