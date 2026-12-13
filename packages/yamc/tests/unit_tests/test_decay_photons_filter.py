"""Tests for ParentNuclideFilter → parent_nuclides kwarg on Tally."""

import pytest
import yamc as mmc


def test_parent_nuclide_tally_creation():
    """Test creating a tally with parent_nuclides kwarg."""
    tally = mmc.Tally(
        scores=["flux"],
        parent_nuclides=["Co60", "Mn56", "Fe59"],
        particle="photon",
    )
    assert tally.parent_nuclides == ["Co60", "Mn56", "Fe59"]
    assert tally.n_parent_bins == 3


def test_parent_nuclide_tally_single():
    """Test tally with a single parent nuclide."""
    tally = mmc.Tally(
        scores=["flux"],
        parent_nuclides=["Co60"],
        particle="photon",
    )
    assert tally.parent_nuclides == ["Co60"]
    assert tally.n_parent_bins == 1


def test_parent_nuclide_empty():
    """An empty parent_nuclides list is allowed and is distinct from None: it is
    a decay-photon tally whose material has no gamma-emitting activation
    products, so it scores zero rather than raising. None means no parent filter
    at all and keeps the default single bin."""
    tally = mmc.Tally(
        scores=["flux"],
        parent_nuclides=[],
        particle="photon",
    )
    assert tally.parent_nuclides == []
    assert tally.n_parent_bins == 0

    no_filter = mmc.Tally(scores=["flux"], particle="photon")
    assert no_filter.parent_nuclides is None
    assert no_filter.n_parent_bins == 1


def test_parent_nuclide_in_tally():
    """Test that parent_nuclides and particle can be set on a tally."""
    tally = mmc.Tally(
        scores=["flux"],
        parent_nuclides=["Co60", "Mn56"],
        particle="photon",
    )

    # Verify properties were set
    assert tally.parent_nuclides == ["Co60", "Mn56"]
    assert tally.particle == "photon"
    assert tally.n_parent_bins == 2


def test_a_second_run_scores_each_emitter_in_its_own_bin():
    """A model run twice with one seed gives the same emitter bins both times.

    Every run interns nuclide names in a registry of its own, in an order
    that can change from run to run, and a model keeps its tallies between
    runs. The emitter bins of a ``parent_nuclides`` tally must follow the
    run that scores them: holding on to the first run's ids put each
    emitter's photons in another emitter's bin from the second run on, so
    a shutdown dose (each bin times its own time correction) came out
    several times too high or too low.
    """
    chain = "tests/transmutation-endf-b8.1-sfr.arrow"
    mmc.transmutation_decay_data = chain
    mmc.transmutation_reactions = chain
    mmc.transmutation_fission_yields = chain
    isotopes = {"Fe54": 0.058, "Fe56": 0.917, "Fe57": 0.022, "Fe58": 0.003}
    iron = mmc.Material(composition=isotopes, density=7.87, temperature=294)
    iron.read_nuclear_data(
        {n: f"tests/{n}.arrow" for n in isotopes}, photon_data={"Fe": "tests/Fe.arrow"}
    )
    cylinder = mmc.Cylinder(axis="z", radius=10.0, boundary="vacuum")
    bottom = mmc.Plane(axis="z", offset=-10.0, boundary="vacuum")
    top = mmc.Plane(axis="z", offset=10.0, boundary="vacuum")
    cell = mmc.Cell(region=cylinder.below & bottom.above & top.below, material=iron)
    geometry = mmc.Geometry([cell])
    source = mmc.NeutronSource(position=(0, 0, 0), energy=mmc.sources.Discrete([14.06e6], [1.0]))
    emitters = mmc.Model(geometry=geometry, source=source).radionuclides()
    tally = mmc.Tally(
        scores=["flux"], cells=cell, particle="photon", parent_nuclides=emitters, name="dose"
    )
    model = mmc.Model(
        geometry=geometry, source=source, tallies=[tally],
        transport_secondary_photons=True, use_decay_photons=True, verbose=[],
    )
    first = list(model.simulate_transport(total_particles=2000, seed=1)["dose"].mean)
    second = list(model.simulate_transport(total_particles=2000, seed=1)["dose"].mean)
    assert sum(m > 0 for m in first) >= 3, "too few emitters scored to tell the bins apart"
    # Threads add their scores in any order, so the last digit may differ.
    assert second == pytest.approx(first, rel=1e-9)
