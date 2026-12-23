"""Every hosted neutron library, checked on the light nuclides fusion models use.

Three kinds of check, each aimed at a fault that has happened:

- A library's own sums. The stored MT 3 must be MT 1 less MT 2. A converter
  that summed Li7's breakup levels into MT 33 and then added MT 33 to MT 3
  beside those levels put Li7's MT 3 22% above it (#301).
- The total transport samples. The uncollided part of a 14.06 MeV beam through
  a slab gives the total the flight distances were drawn with, which must be
  the library's own MT 1. The same double count put it 20% high.
- The libraries against each other: Be9 (n,2n), Li6 (n,t), Li7's tritium
  production and the leakage of a beryllium sphere, each within a band around
  the median of the libraries. JEFF-4.0's Be9, whose (n,2n) was summed both
  as MT 16 and as its levels, put a total 35% too high. A library's known gap is named
  below rather than widening the band for everyone.
"""

import math

import numpy as np
import pytest

import yamc

LIBRARIES = ["endf-b8.1", "jeff-4.0", "jendl-5.0", "fendl-3.2d", "tendl-2017", "tendl-2025"]
NUCLIDES = ["Li6", "Li7", "Be9", "B10", "C12", "N14", "O16"]
E_DT = 14.06e6
E_THERMAL = 0.0253

# Gaps in an evaluation as published, by (library, quantity). A check that
# finds the gap closed fails, so the entry is removed when a library is fixed.
KNOWN_GAPS = {
    # No triton channel below 30 MeV (the warning in release_cache.rs).
    ("tendl-2025", "Li6 (n,t)"): "TENDL-2025's Li6 has no (n,t)",
    ("tendl-2025", "Li6 H3-production"): "TENDL-2025's Li6 has no triton channel",
    ("tendl-2025", "Li7 H3-production"): "TENDL-2025's Li7 has no triton channel",
    # Its Be9 total at 14.06 MeV is 18% above the other libraries', and its
    # elastic at 5 MeV 38% above ENDF/B-VIII.1's, so the sphere leaks 1.47 neutrons
    # per source neutron against 1.60 to 1.61 (nuclear_data_libraries.md).
    ("tendl-2025", "Be9 sphere leakage"): "TENDL-2025's Be9 MT 3 exceeds its partials",
}


@pytest.fixture(autouse=True)
def _keep_the_library_setting():
    before = yamc.neutron_cross_section_data
    yield
    yamc.neutron_cross_section_data = before


def _load(library, name):
    """The nuclide from the library, or None where the library does not carry it."""
    nuclide = yamc.Nuclide(name)
    try:
        nuclide.read_nuclear_data(library)
    except Exception as error:  # TENDL-2017 has no B10
        if "not available" in str(error):
            return None
        raise
    return nuclide


def _nuclide(library, name):
    nuclide = _load(library, name)
    if nuclide is None:
        pytest.skip(f"{name} is not in {library}")
    return nuclide


def _on_grid(nuclide, mt, grid):
    xs, energy = nuclide.microscopic_cross_section(mt, temperature="294")
    return np.interp(grid, np.asarray(energy), np.asarray(xs), left=0.0, right=0.0)


def _at(nuclide, mt, energy):
    try:
        return float(_on_grid(nuclide, mt, np.array([energy]))[0])
    except Exception:
        return 0.0


@pytest.mark.parametrize("name", NUCLIDES)
@pytest.mark.parametrize("library", LIBRARIES)
def test_the_stored_non_elastic_is_the_total_less_elastic(library, name):
    nuclide = _nuclide(library, name)
    _, grid = nuclide.microscopic_cross_section(1, temperature="294")
    grid = np.asarray(grid)
    total = _on_grid(nuclide, 1, grid)
    elastic = _on_grid(nuclide, 2, grid)
    non_elastic = _on_grid(nuclide, 3, grid)
    off = np.abs(elastic + non_elastic - total) / np.maximum(total, 1e-30)
    worst = int(np.argmax(off))
    assert off[worst] < 1e-3, (
        f"{library} {name}: MT 2 + MT 3 is {off[worst]:.1%} off MT 1 at {grid[worst]:.4g} eV"
    )


@pytest.mark.parametrize("name", NUCLIDES)
@pytest.mark.parametrize("library", LIBRARIES)
def test_transport_samples_the_evaluated_total(library, name):
    nuclide = _nuclide(library, name)
    evaluated = _at(nuclide, 1, E_DT)
    yamc.neutron_cross_section_data = library
    density = 0.05  # atoms per barn-cm
    thickness = 1.0 / (density * evaluated)  # one mean free path
    front = yamc.Plane(axis="z", offset=-1.0, boundary="vacuum")
    entry = yamc.Plane(axis="z", offset=0.0)
    exit_plane = yamc.Plane(axis="z", offset=thickness)
    back = yamc.Plane(axis="z", offset=thickness + 1.0, boundary="vacuum")
    slab = yamc.Material.from_atom_densities({name: density}, temperature=294)
    cells = [
        yamc.Cell(region=front.above & entry.below),
        yamc.Cell(region=entry.above & exit_plane.below, material=slab),
        yamc.Cell(region=exit_plane.above & back.below),
    ]
    # A scatter of even 1.6 degrees off a light nucleus leaves the bin, so what
    # crosses at full energy has not collided.
    uncollided = yamc.Tally(scores=["current-above"], surfaces=exit_plane, energy_bins=[E_DT - 1e3, E_DT + 1e3])
    source = yamc.NeutronSource(energy=E_DT, position=(0.0, 0.0, -0.5), direction=yamc.sources.Monodirectional([0, 0, 1]))
    model = yamc.Model(geometry=yamc.Geometry(cells=cells), tallies=[uncollided], source=source)
    results = model.simulate_transport(total_particles=20_000, seed=1)
    transmitted = float(results[uncollided].mean[0])
    sampled = -math.log(transmitted) / (density * thickness)
    # 20,000 histories put about 1% on the sampled total; 4% is four of those,
    # and the double count this guards against was 20%.
    assert sampled == pytest.approx(evaluated, rel=0.04), (
        f"{library} {name}: transport samples {sampled:.4f} b at 14.06 MeV, "
        f"the evaluation's MT 1 is {evaluated:.4f} b"
    )


def _per_library(compute):
    values = {library: compute(library) for library in LIBRARIES}
    return {library: v for library, v in values.items() if v is not None}


def _agree(quantity, values, rel):
    expected_gaps = {lib for (lib, q) in KNOWN_GAPS if q == quantity}
    compared = {lib: v for lib, v in values.items() if lib not in expected_gaps}
    median = float(np.median(list(compared.values())))
    outside = {lib: v for lib, v in compared.items() if abs(v / median - 1) > rel}
    assert not outside, f"{quantity}: median {median:.4g}, outside {rel:.0%}: {outside}"
    for lib in expected_gaps & set(values):
        assert abs(values[lib] / median - 1) > rel, (
            f"{quantity} on {lib} now agrees with the other libraries "
            f"({values[lib]:.4g} against {median:.4g}): remove the entry from KNOWN_GAPS"
        )


@pytest.mark.parametrize(
    "quantity, name, mt, energy, rel",
    [
        ("Be9 (n,2n)", "Be9", 16, E_DT, 0.02),
        ("Li6 (n,t)", "Li6", 105, E_THERMAL, 0.01),
        ("Li6 H3-production", "Li6", 205, E_DT, 0.10),
        ("Li7 H3-production", "Li7", 205, E_DT, 0.02),
    ],
)
def test_the_libraries_agree_on_a_reaction(quantity, name, mt, energy, rel):
    def value(library):
        nuclide = _load(library, name)
        return None if nuclide is None else _at(nuclide, mt, energy)

    _agree(quantity, _per_library(value), rel)


def test_the_libraries_agree_on_a_beryllium_spheres_leakage():
    def leakage(library):
        yamc.neutron_cross_section_data = library
        beryllium = yamc.Material(composition={"Be9": 1.0}, density=1.85, temperature=294)
        outer = yamc.Sphere(radius=10.0, boundary="vacuum")
        cell = yamc.Cell(region=outer.below, material=beryllium)
        tally = yamc.Tally(scores=["current-above"], surfaces=outer)
        model = yamc.Model(
            geometry=yamc.Geometry(cells=[cell]),
            tallies=[tally],
            source=yamc.NeutronSource(energy=E_DT, position=(0.0, 0.0, 0.0)),
        )
        results = model.simulate_transport(total_particles=20_000, seed=1)
        return float(results[tally].mean[0])

    # Neutrons out per source neutron, about 1.61 from (n,2n): the libraries
    # agree to 0.5%, against a statistical error of 0.4% at 20,000 histories.
    _agree("Be9 sphere leakage", _per_library(leakage), 0.02)
