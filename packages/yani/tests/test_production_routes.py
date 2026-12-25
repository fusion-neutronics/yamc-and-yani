"""Production routes and dominant nuclides from a solve.

A tungsten foil irradiated for a day and cooled for a day: W185 is made by
capture on W184 and by (n,2n) on W186, straight or through its isomer, and the
routes must account for what the solve made of it. The case downloads
ENDF/B-VIII.1 data, as the other transmutation tests download theirs.
"""

import pytest

yani = pytest.importorskip("yani", reason="standalone yani wheel not installed")


@pytest.fixture(scope="module")
def foil():
    for setting in (
        "neutron_cross_section_data",
        "transmutation_decay_data",
        "transmutation_reactions",
        "transmutation_branch_ratios",
        "transmutation_fission_yields",
    ):
        setattr(yani, setting, "endf-b8.1")
    material = yani.Material({"W": 1.0}, density=19.3, volume=1.0)
    return material.id, material.transmute(schedule=_schedule())


def _schedule():
    spectrum = yani.NeutronSource(
        energy=yani.sources.Histogram(
            boundaries=[1e-5, 1.0, 1e5, 1e6, 1.5e7], probabilities=[0.3, 0.3, 0.2, 0.2]
        )
    )
    return yani.PulseSchedule(
        steps=[
            yani.Pulse(rate=1e12, duration=(1, "d"), source=spectrum),
            yani.Cooldown(duration=(1, "d")),
        ]
    )


def test_routes_account_for_what_the_solve_made(foil):
    mid, results = foil
    for step in (1, 2):
        paths = results.get_production_routes(mid, "W185", step)
        made = results.get_material(mid, step).get_atoms_per_barn_cm()["W185"]
        assert paths["produced"] == pytest.approx(made, rel=1e-12)
        assert 0.999 <= paths["explained"] <= 1.0 + 1e-9
        shares = [r["share"] for r in paths["routes"]]
        assert shares == sorted(shares, reverse=True)
        assert sum(shares) == pytest.approx(paths["explained"], rel=1e-12)
        routes = {r["route"]: r for r in paths["routes"]}
        assert {
            "W184(n,gamma)W185",
            "W186(n,2n)W185",
            "W186(n,2n)W185_m1(IT)W185",
        } <= set(routes)
        first = paths["routes"][0]
        assert first["density"] == pytest.approx(
            first["share"] * paths["produced"], rel=1e-12
        )
        assert first["steps"][0][0] in {"W184", "W186"}


def test_cooling_decays_each_route_as_its_last_nuclide(foil):
    mid, results = foil
    irradiated, cooled = (
        {
            r["route"]: r["density"]
            for r in results.get_production_routes(mid, "W185", s)["routes"]
        }
        for s in (1, 2)
    )
    direct = cooled["W184(n,gamma)W185"] / irradiated["W184(n,gamma)W185"]
    assert direct < 1.0
    assert cooled["W186(n,2n)W185"] / irradiated["W186(n,2n)W185"] == pytest.approx(
        direct, rel=1e-9
    )
    # The isomer left at shutdown still feeds W185 during the cooling.
    isomer = "W186(n,2n)W185_m1(IT)W185"
    assert cooled[isomer] / irradiated[isomer] > direct


def test_routes_need_a_step(foil):
    mid, results = foil
    with pytest.raises(IndexError, match="initial composition"):
        results.get_production_routes(mid, "W185", 0)
    with pytest.raises(KeyError, match="no material with id"):
        results.get_production_routes(mid + 1000, "W185", 1)
    with pytest.raises(ValueError, match="not a nuclide name"):
        results.get_nuclide_evolution(mid, "tungsten")
    with pytest.raises(IndexError, match="out of range"):
        results.get_material(mid, 99)
    assert results.get_nuclide_density(mid, "Co60", -1) == 0.0
    last = results.get_nuclide_evolution(mid, "W185")[-1]
    assert results.get_nuclide_density(mid, "W185", -1) == last


def test_dominant_nuclides_make_up_the_quantity(foil):
    mid, results = foil
    dominant = results.get_dominant_nuclides(mid, 2, units="Bq")
    total = results.get_material(mid, 2).activity(units="Bq")
    shares = [d["share"] for d in dominant]
    assert shares == sorted(shares, reverse=True)
    assert sum(shares) >= 0.99
    assert sum(shares[:-1]) < 0.99, "no more nuclides than 99% needs"
    for d in dominant:
        assert d["value"] == pytest.approx(d["share"] * total, rel=1e-9)
        assert d["explained"] >= 0.999
        assert d["routes"][0]["route"].endswith(d["nuclide"])


def test_a_processed_material_has_no_routes(foil):
    # No route follows an extraction, so the routes would not add up.
    material = yani.Material({"W": 1.0}, density=19.3, volume=1.0)
    tank = yani.Material.from_atom_densities({}, volume=1.0, name="tank")
    processing = yani.Processing()
    processing.add_transfer(
        material=material,
        component="W185",
        rate=1e-6,
        rate_units="1/s",
        destination=tank,
    )
    results = yani.transmute(
        materials=[material], schedules=_schedule(), processing=processing
    )
    for processed in (material, tank):
        with pytest.raises(ValueError, match="continuous processing"):
            results.get_production_routes(processed.id, "W185", 1)
        with pytest.raises(ValueError, match="continuous processing"):
            results.get_dominant_nuclides(processed.id, 1, units="Bq")


def test_a_saved_result_gives_the_same_routes(foil):
    mid, results = foil
    loaded = yani.TransmutationResults.from_arrow(results.to_arrow())
    for step in (1, 2):
        assert loaded.get_production_routes(
            mid, "W185", step
        ) == results.get_production_routes(mid, "W185", step)
    assert loaded.get_dominant_nuclides(
        mid, 2, units="Bq"
    ) == results.get_dominant_nuclides(mid, 2, units="Bq")
