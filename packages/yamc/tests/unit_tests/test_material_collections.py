"""Tests for the curated material collections (yamc.materials).

The density and nuclides of every material are tested in Rust, against the
reference in crates/yamc-materials/tests/collections_reference.txt.
"""

import re
from pathlib import Path

import pytest

import yamc

pnnl = yamc.materials.pnnl


def test_collections_lists_every_collection():
    assert yamc.materials.collections() == ["nmm", "pnnl"]


def test_dotted_import_works():
    import yamc.materials

    assert yamc.materials.pnnl is pnnl


def test_length_is_the_bundled_count():
    assert len(pnnl) == 411
    assert len(pnnl.names()) == 411


def test_lookup_returns_a_material():
    steel = pnnl["Steel, Stainless 304"]
    assert isinstance(steel, yamc.Material)
    assert steel.name == "Steel, Stainless 304"
    assert steel.density == pytest.approx(8.03)
    assert steel.density_units == "g/cm3"


def test_lookup_returns_a_fresh_object_each_time():
    """Mutating one lookup must not affect the collection or another."""
    a = pnnl["Steel, Stainless 304"]
    a.name = "firstwall_material"
    b = pnnl["Steel, Stainless 304"]
    assert b.name == "Steel, Stainless 304"
    assert a.name == "firstwall_material"


def test_material_can_be_renamed_for_mesh_geometry():
    steel = pnnl["Steel, Stainless 304"]
    steel.name = "firstwall_material"
    assert steel.name == "firstwall_material"


def test_natural_elements_expand_to_yamc_abundances():
    steel = pnnl["Steel, Stainless 304"]
    names = [n for n, _ in steel.nuclides]
    assert "Fe56" in names and "Fe54" in names
    assert "Cr52" in names


def test_enriched_entries_keep_their_own_isotopics():
    comp = pnnl.entry("Water, Heavy")["composition"]
    assert "H2" in comp and "H" not in comp
    heavy = pnnl["Water, Heavy"]
    names = [n for n, _ in heavy.nuclides]
    assert "H2" in names
    assert "H1" not in names


def test_search_is_case_insensitive_substring():
    hits = pnnl.search("stainless")
    assert "Steel, Stainless 304" in hits
    assert hits == pnnl.search("STAINLESS")
    assert pnnl.search("no such material anywhere") == []


def test_search_results_can_be_looked_up_directly():
    for name in pnnl.search("concrete"):
        assert isinstance(pnnl[name], yamc.Material)


def test_contains_and_iteration():
    assert "Steel, Stainless 304" in pnnl
    assert "Steel, Stainless 999" not in pnnl
    names = list(pnnl)
    assert len(names) == 411
    assert names == pnnl.names()


def test_unknown_name_raises_keyerror_with_suggestions():
    with pytest.raises(KeyError) as exc:
        pnnl["Steel, Stainless 999"]
    message = str(exc.value)
    assert "Did you mean" in message
    assert "Stainless" in message


def test_entry_carries_provenance():
    e = pnnl.entry("Steel, Stainless 304")
    assert e["number"] == 331
    assert e["citation"] == "PNNL-15870, Rev. 2"
    assert e["url"].endswith("PNNL-15870Rev2.pdf")
    assert e["composition"]["Fe"] == pytest.approx(0.667972)
    assert e["fraction"] == "atom" and e["source"] is None


def test_entry_composition_is_atom_fractions_summing_to_one():
    for name in pnnl.names():
        comp = pnnl.entry(name)["composition"]
        assert comp, f"{name}: empty composition"
        assert sum(comp.values()) == pytest.approx(1.0, abs=5e-3), name


def test_material_applies_overrides():
    m = pnnl.material(
        "Concrete, Ordinary (NIST)",
        name="bioshield",
        density=1.8,
        temperature=600,
        volume=100.0,
        transmutable=True,
        id=7,
    )
    assert m.name == "bioshield"
    assert m.density == pytest.approx(1.8)
    assert m.temperature == 600
    assert m.volume == pytest.approx(100.0)
    assert m.transmutable is True
    assert m.id == 7


def test_material_without_overrides_matches_subscript():
    a = pnnl.material("Steel, Stainless 304")
    b = pnnl["Steel, Stainless 304"]
    assert a.name == b.name
    assert a.density == pytest.approx(b.density)
    assert a.nuclides == b.nuclides


def test_material_rejects_a_bad_density():
    for bad in (0.0, -1.0, float("inf")):
        with pytest.raises(ValueError):
            pnnl.material("Steel, Stainless 304", density=bad)


def test_material_sets_temperature_in_one_call():
    steel = pnnl.material("Steel, Stainless 316", temperature=600)
    assert steel.temperature == 600
    assert steel.density == pytest.approx(pnnl["Steel, Stainless 316"].density)


@pytest.mark.parametrize(
    "density, units", [(7.2, "g/cm3"), (7.2, "g/cc"), (7200.0, "kg/m3")]
)
def test_material_density_in_other_units(density, units):
    m = pnnl.material("Steel, Stainless 316", density=density, density_units=units)
    assert m.density == pytest.approx(density)
    assert m.density_units == units.replace("g/cc", "g/cm3")
    assert m.get_mass_density() == pytest.approx(7.2)


def test_material_density_in_atoms_matches_the_reference():
    ref = pnnl["Steel, Stainless 316"]
    atoms = sum(ref.get_atoms_per_barn_cm().values())
    m = pnnl.material("Steel, Stainless 316", density=atoms, density_units="atom/barn-cm")
    assert m.get_mass_density() == pytest.approx(ref.density)


def test_material_denser_than_the_reference_warns():
    with pytest.warns(UserWarning, match="times the reference density"):
        pnnl.material("Steel, Stainless 316", density=9000, density_units="kg/m3")


def test_material_lighter_than_the_reference_does_not_warn(recwarn):
    pnnl.material("Steel, Stainless 316", density=0.5)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]


def test_material_rejects_bad_density_units():
    with pytest.raises(ValueError, match="Unsupported density unit"):
        pnnl.material("Steel, Stainless 316", density=7.0, density_units="lb/ft3")
    with pytest.raises(ValueError, match="without a density"):
        pnnl.material("Steel, Stainless 316", density_units="kg/m3")


def test_material_unknown_name_raises_keyerror():
    with pytest.raises(KeyError):
        pnnl.material("Not A Material")


def test_entries_that_are_wrong_in_the_report():
    """The report has FeB2 for Fe2B, and repeats Stainless 304 for 304L"""
    boride = pnnl.entry("Iron Boride (Fe2B)")
    assert boride["number"] == 173
    assert boride["composition"] == {"B": 0.333333, "Fe": 0.666667}
    low_carbon = pnnl.entry("Steel, Stainless 304L")["composition"]
    assert low_carbon["C"] == 0.001366
    assert low_carbon["C"] < 0.5 * pnnl.entry("Steel, Stainless 304")["composition"]["C"]


def test_every_entry_builds_a_material():
    """The whole collection must be constructible, not just the spot checks."""
    for name in pnnl.names():
        m = pnnl[name]
        assert m.name == name
        assert m.nuclides, f"{name}: no nuclides"
        assert m.density > 0.0


def test_entries_are_numbered_as_in_the_report():
    assert [pnnl.entry(name)["number"] for name in pnnl] == list(range(1, 412))


@pytest.mark.parametrize("key", yamc.materials.collections())
def test_every_entry_has_every_field(key):
    collection = getattr(yamc.materials, key)
    for name in collection:
        entry = collection.entry(name)
        assert list(entry) == [
            "name",
            "number",
            "density",
            "formula",
            "composition",
            "fraction",
            "enrichment_target",
            "source",
            "citation",
            "url",
        ]
        assert entry["name"] == name
        if entry["density"] is not None:
            assert entry["density"] == pytest.approx(collection[name].get_mass_density())
        assert entry["citation"] == collection.citation
        assert entry["url"] == collection.url


@pytest.mark.parametrize("key", yamc.materials.collections())
def test_a_density_changes_every_nuclide_by_as_much(key):
    collection = getattr(yamc.materials, key)
    for name in collection:
        at = {}
        if collection.entry(name)["density"] is None:
            at = {"temperature": 600, "pressure": 8e6}
        full = collection.material(name, **at)
        reference = full.get_atoms_per_barn_cm()
        density = 500 * full.get_mass_density()
        porous = collection.material(name, density=density, density_units="kg/m3", **at)
        halved = {nuclide: 0.5 * atoms for nuclide, atoms in reference.items()}
        assert porous.get_atoms_per_barn_cm() == pytest.approx(halved), name


def test_the_materials_that_the_docs_use_exist():
    """The docs examples are type-checked but not run, which misses a wrong name."""
    root = Path(__file__).parents[4]
    keys = "|".join(yamc.materials.collections())
    use = re.compile(rf"""\b({keys})(?:\.material\(|\.entry\(|\[)\s*(?:key=)?(["'])(.+?)\2""")
    used = set()
    for folder in ("docs", "examples", "online", "tools"):
        for path in (root / folder).rglob("*"):
            if path.suffix in (".md", ".py") and "node_modules" not in path.parts:
                for key, _, name in use.findall(path.read_text(encoding="utf-8")):
                    used.add((key, name))
    assert len(used) > 15
    used.remove(("pnnl", "Steel, Stainless 999"))  # shows the error message
    missing = [(key, name) for key, name in used if name not in getattr(yamc.materials, key)]
    assert missing == []


def test_collection_repr_names_the_source():
    text = repr(pnnl)
    assert "411" in text
    assert "PNNL-15870" in text


def test_citation_and_url_are_exposed():
    assert pnnl.citation == "PNNL-15870, Rev. 2"
    assert pnnl.url.startswith("https://")


nmm = yamc.materials.nmm


def test_nmm_entries_have_their_own_source():
    assert len(nmm) == 65
    for name in nmm:
        entry = nmm.entry(name)
        assert entry["source"] and entry["number"] is None, name


def test_nmm_impurities_are_in_the_with_impurities_entries_only():
    steel = nmm["316L(N)-IG-with-impurities"]
    assert nmm.entry("316L(N)-IG-with-impurities")["composition"]["Co"] == pytest.approx(0.0005)
    assert {"Co59", "Nb93", "Ta181"} <= set(steel.get_nuclide_names())
    assert not {"Co59", "Nb93", "Ta181"} & set(nmm["316L(N)-IG"].get_nuclide_names())
    assert "U238" in nmm["Beryllium S-65C-with-impurities"].get_nuclide_names()
    assert nmm["Beryllium S-65C"].get_nuclide_names() == ["Be9"]


def test_unknown_name_suggests_the_entry_or_the_other_collection():
    with pytest.raises(KeyError, match="nmm library.*Eurofer97"):
        nmm["Eurofer 97"]
    with pytest.raises(KeyError, match="It is in the pnnl library"):
        nmm["Steel, Stainless 304"]


def test_a_coolant_needs_a_temperature_and_a_pressure():
    assert nmm.entry("He")["density"] is None
    with pytest.raises(ValueError, match="temperature is needed.*use material()"):
        nmm["He"]
    with pytest.raises(ValueError, match="pressure is needed"):
        nmm.material("He", temperature=673)
    # CoolProp 8.2.0 gives these for issue 432
    for name, temperature, pressure, density in [
        ("He", 573.15, 8e6, 0.00660),
        ("He", 773.15, 8e6, 0.00492),
        ("H2O", 568.15, 15.5e6, 0.737),
        ("CO2", 673.15, 8e6, 0.0631),
    ]:
        coolant = nmm.material(name, temperature=temperature, pressure=pressure)
        assert coolant.density == pytest.approx(density, rel=2e-3)
        assert coolant.temperature == temperature


def test_a_coolant_can_have_a_density_of_your_own(recwarn):
    assert nmm.material("He", density=5e-3).density == pytest.approx(5e-3)
    assert not [w for w in recwarn if issubclass(w.category, UserWarning)]
    with pytest.warns(UserWarning, match="times the reference density of 'He'"):
        nmm.material("He", density=9e-3, temperature=673, pressure=8e6)


@pytest.mark.parametrize("name", ["He", "H2O", "Pb-17Li"])
@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), float("inf")])
def test_bad_conditions_are_refused(name, bad):
    with pytest.raises(ValueError):
        nmm.material(name, temperature=bad, pressure=1e5)
    with pytest.raises(ValueError):
        nmm.material(name, temperature=600, pressure=bad)


def test_a_breeder_follows_its_temperature_and_warns_outside_the_fit():
    cold = nmm.material("Pb-17Li", temperature=550)
    hot = nmm.material("Pb-17Li", temperature=800)
    assert cold.density > hot.density
    with pytest.warns(UserWarning, match="extrapolated to 2000 K"):
        nmm.material("Pb-17Li", temperature=2000)


def test_enrichment_changes_the_isotopes_and_the_density():
    natural = nmm["Li4SiO4"]
    assert nmm.entry("Li4SiO4")["enrichment_target"] == "Li6"
    enriched = nmm.material("Li4SiO4", enrichment=60)
    atoms = enriched.get_atoms_per_barn_cm()
    assert atoms["Li6"] / (atoms["Li6"] + atoms["Li7"]) == pytest.approx(0.6)
    # the crystal has the same number of atoms, and Li6 is lighter
    assert sum(atoms.values()) == pytest.approx(sum(natural.get_atoms_per_barn_cm().values()))
    assert enriched.density < natural.density
    porous = nmm.material("Li4SiO4", enrichment=60, density=0.9 * enriched.density)
    halves = porous.get_atoms_per_barn_cm()
    assert halves["Li6"] / (halves["Li6"] + halves["Li7"]) == pytest.approx(0.6)


def test_enrichment_is_refused_where_it_has_no_meaning():
    with pytest.raises(ValueError, match="can not be enriched"):
        nmm.material("tungsten", enrichment=60)
    for bad in (-1, 101, float("nan")):
        with pytest.raises(ValueError, match="between 0 and 100"):
            nmm.material("Li4SiO4", enrichment=bad)
