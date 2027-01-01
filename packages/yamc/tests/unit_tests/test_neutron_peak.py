"""The peak of D-T and D-D neutrons. Its shape is tested against the collisions of the
ions in fusion_neutron_utils, where it is; these cover the Python class and its use."""

import math

import pytest
import yamc


@pytest.mark.parametrize("reactants, low, high", [("DT", 14.07e6, 14.09e6), ("DD", 2.50e6, 2.52e6)])
def test_peak_of_a_plasma_is_lopsided(reactants, low, high):
    peak = yamc.sources.fusion_neutron_spectrum(20e3, reactants)
    assert isinstance(peak, yamc.sources.NeutronPeak)
    mean, sd = peak.mean, peak.standard_deviation
    assert low < mean < high

    step = 0.01
    z = [(i + 0.5) * step for i in range(-800, 800)]
    share = [peak.density(mean + x * sd) * sd * step for x in z]
    assert sum(share) == pytest.approx(1, abs=1e-6)
    assert sum(p * x for p, x in zip(share, z)) == pytest.approx(0, abs=1e-6)
    assert sum(p * x**2 for p, x in zip(share, z)) == pytest.approx(1, abs=1e-5)
    # The square of a Gaussian number has this skewness, a Gaussian has none
    assert sum(p * x**3 for p, x in zip(share, z)) == pytest.approx(1.5 * sd / mean, rel=0.01)
    assert peak.density(mean + 4 * sd) > 1.2 * peak.density(mean - 4 * sd)


def test_peak_is_made_from_its_mean_and_standard_deviation():
    peak = yamc.sources.NeutronPeak(14.1e6, 0.3e6)
    assert peak.mean == pytest.approx(14.1e6, rel=1e-12)
    assert peak.standard_deviation == pytest.approx(0.3e6, rel=1e-9)
    assert repr(peak).startswith("NeutronPeak(mean=14")
    assert peak.density(0.0) == 0.0
    assert peak.density(-1.0) == 0.0


@pytest.mark.parametrize("mean, sd", [(1e6, 0.0), (1e6, -1.0), (1e6, 2e6), (math.nan, 1.0), (1e6, math.nan)])
def test_impossible_peaks_are_refused(mean, sd):
    with pytest.raises(ValueError, match="standard deviation"):
        yamc.sources.NeutronPeak(mean, sd)


def test_source_samples_the_peak():
    source = yamc.NeutronSource(energy=yamc.sources.NeutronPeak(14.1e6, 0.5e6))
    assert isinstance(source.energy, yamc.sources.NeutronPeak)
    assert "NeutronPeak(mean=" in repr(source)
    n = 200_000
    _, energies = yamc.sources.sample_n(source, n, seed=1)
    z = [(e - 14.1e6) / 0.5e6 for e in energies]
    # Within 5 standard errors, which are sqrt(1, 2 and 15) / sqrt(n)
    assert sum(z) / n == pytest.approx(0, abs=5 / math.sqrt(n))
    assert sum(x**2 for x in z) / n == pytest.approx(1, abs=5 * math.sqrt(2 / n))
    assert sum(x**3 for x in z) / n == pytest.approx(1.5 * 0.5 / 14.1, abs=5 * math.sqrt(15 / n))
