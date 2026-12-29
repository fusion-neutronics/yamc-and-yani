import inspect
import math
import re
from pathlib import Path

import yamc
import pytest
from yamc import Material, enriched, Enriched

CHAIN_FILE = str(
    Path(__file__).resolve().parents[4]
    / "crates"
    / "yamc"
    / "tests"
    / "transmutation-endf-b8.1-sfr.arrow"
)


def _keywords_available():
    """Check if keyword download tests can work (requires download feature)."""
    try:
        m = Material(composition={"Li6": 1.0}, density=1.0)
        m.read_nuclear_data("endf-b8.1")
        return True
    except Exception:
        return False


requires_keywords = pytest.mark.skipif(
    not _keywords_available(),
    reason="keyword download requires download feature"
)


# ---------------------------------------------------------------------------
# Constructor basics
# ---------------------------------------------------------------------------

def test_composition_with_nuclides():
    """Material.nuclides preserves the user's input order."""
    mat = Material(composition={"H1": 1.0, "Fe56": 0.5}, density=1.0)
    assert mat.nuclides == [("H1", 1.0), ("Fe56", 0.5)]


def test_composition_preserves_input_order():
    """Material.nuclides must return entries in the order the user provided.

    Three nuclides given in non-alphabetical order should come back in the
    same order, not alphabetised."""
    mat = Material(
        composition={"H1": 0.5, "Fe56": 0.3, "Be9": 0.2},
        density=1.0,
    )
    names = [n for n, _ in mat.nuclides]
    assert names == ["H1", "Fe56", "Be9"]


def test_composition_order_preserved_with_element_expansion():
    """Element-expanded nuclides keep the user's top-level key order; expanded
    nuclides within a single key come out alphabetically."""
    mat = Material(
        composition={"Fe": 0.4, "Li": 0.6},
        density=1.0,
    )
    names = [n for n, _ in mat.nuclides]
    fe_idx = [i for i, n in enumerate(names) if n.startswith("Fe")]
    li_idx = [i for i, n in enumerate(names) if n.startswith("Li")]
    # All Fe nuclides come before all Li nuclides
    assert max(fe_idx) < min(li_idx)
    # Fe nuclides are alphabetised within
    fe_names = [names[i] for i in fe_idx]
    assert fe_names == sorted(fe_names)


def test_composition_order_with_nuclide_object_keys_keeps_order():
    """Nuclide-object keys also keep input order."""
    fe56 = yamc.Nuclide("Fe56")
    li6 = yamc.Nuclide("Li6")
    mat = Material(composition={fe56: 0.5, li6: 0.5}, density=1.0)
    names = [n for n, _ in mat.nuclides]
    assert names == ["Fe56", "Li6"]


def test_composition_with_nuclide_object_keys():
    """Nuclide objects can be used as composition keys interchangeably with strings."""
    li6 = yamc.Nuclide("Li6")
    li7 = yamc.Nuclide("Li7")
    mat = Material(composition={li6: 0.5, li7: 0.5}, density=0.534)
    nuclides = dict(mat.nuclides)
    assert nuclides == {"Li6": 0.5, "Li7": 0.5}


def test_composition_mixed_str_and_nuclide_keys():
    """A composition dict can mix string and Nuclide keys."""
    fe56 = yamc.Nuclide("Fe56")
    mat = Material(composition={fe56: 0.5, "H1": 1.0}, density=1.0)
    assert dict(mat.nuclides) == {"Fe56": 0.5, "H1": 1.0}


def test_composition_invalid_key_type():
    """Non-string, non-Nuclide keys are rejected."""
    with pytest.raises(ValueError, match="composition keys must be"):
        Material(composition={42: 1.0}, density=1.0)


def test_composition_with_elements():
    mat = Material(composition={"Li": 1.0}, density=0.534)
    nuclides = dict(mat.nuclides)
    assert "Li6" in nuclides
    assert "Li7" in nuclides
    assert abs(nuclides["Li6"] - 0.07589) < 1e-5
    assert abs(nuclides["Li7"] - 0.92411) < 1e-5


def test_composition_with_element_name():
    mat = Material(composition={"lithium": 1.0}, density=0.534)
    nuclides = dict(mat.nuclides)
    assert "Li6" in nuclides
    assert "Li7" in nuclides
    assert abs(nuclides["Li6"] - 0.07589) < 1e-5
    assert abs(nuclides["Li7"] - 0.92411) < 1e-5


def test_composition_with_formula():
    water = Material(composition={"H2O": 1.0}, density=1.0)
    nuclides = dict(water.nuclides)
    # H should be ~2/3, O should be ~1/3 (after natural isotope expansion)
    h_total = sum(v for k, v in nuclides.items() if k.startswith("H"))
    o_total = sum(v for k, v in nuclides.items() if k.startswith("O"))
    assert abs(h_total - 2.0 / 3.0) < 1e-3
    assert abs(o_total - 1.0 / 3.0) < 1e-3


@pytest.mark.parametrize("formula,explicit", [("SiC", "Si1C1"), ("NaCl", "Na1Cl1"), ("LiF", "Li1F1"), ("CO", "C1O1")])
def test_formula_with_implicit_counts(formula, explicit):
    actual = Material({formula: 1}, density=1)
    expected = Material({explicit: 1}, density=1)
    assert dict(actual.nuclides) == pytest.approx(dict(expected.nuclides))


def test_composition_formula_mass_fraction():
    """With fraction_type="mass" a formula splits into elements by mass."""
    water = Material(composition={"H2O": 1.0}, density=1.0, fraction_type="mass")
    nuclides = dict(water.nuclides)
    h_total = sum(v for k, v in nuclides.items() if k.startswith("H"))
    o_total = sum(v for k, v in nuclides.items() if k.startswith("O"))
    # 2 x 1.008 / 18.015 of water's mass is hydrogen
    assert abs(h_total - 0.1119) < 1e-3
    assert abs(o_total - 0.8881) < 1e-3


def test_composition_formula_scaling():
    """Formula fraction scales the stoichiometric amounts."""
    mat = Material(composition={"H2O": 0.5, "Fe": 0.5}, density=3.0)
    nuclides = dict(mat.nuclides)
    h_total = sum(v for k, v in nuclides.items() if k.startswith("H"))
    o_total = sum(v for k, v in nuclides.items() if k.startswith("O"))
    fe_total = sum(v for k, v in nuclides.items() if k.startswith("Fe"))
    assert abs(h_total - 1.0 / 3.0) < 1e-3
    assert abs(o_total - 1.0 / 6.0) < 1e-3
    assert abs(fe_total - 0.5) < 1e-3


def test_composition_mixed():
    """Elements, nuclides, and formulas in one composition dict."""
    mat = Material(
        composition={"Fe": 0.4, "Li6": 0.3, "H2O": 0.3},
        density=5.0,
    )
    nuclides = dict(mat.nuclides)
    assert "Li6" in nuclides
    assert nuclides["Li6"] == 0.3
    assert any(k.startswith("Fe") for k in nuclides)
    assert any(k.startswith("H") for k in nuclides)


# ---------------------------------------------------------------------------
# Enrichment
# ---------------------------------------------------------------------------

def test_enriched_helper():
    e = enriched(0.5, target="Li6", percent=60.0)
    assert isinstance(e, Enriched)
    assert e.fraction == 0.5
    assert e.target == "Li6"
    assert e.percent == 60.0
    assert e.fraction_type == "atom"


def test_enriched_element():
    mat = Material(
        composition={"Li": enriched(1.0, target="Li6", percent=60.0)},
        density=0.534,
    )
    nuclides = dict(mat.nuclides)
    assert abs(nuclides["Li6"] - 0.6) < 1e-10
    assert abs(nuclides["Li7"] - 0.4) < 1e-10


def test_enriched_formula():
    mat = Material(
        composition={"Li4SiO4": enriched(1.0, target="Li6", percent=60.0)},
        density=2.4,
    )
    nuclides = dict(mat.nuclides)
    li6 = nuclides.get("Li6", 0)
    li7 = nuclides.get("Li7", 0)
    assert li6 / (li6 + li7) == pytest.approx(0.6)


@pytest.mark.parametrize("target", ["li6", "B10"])
def test_enriched_formula_rejects_a_target_it_cannot_apply(target):
    with pytest.raises(ValueError, match=target):
        Material({"Li4SiO4": enriched(1, target=target, percent=60)}, density=2.4)


def test_enriched_nuclide_error():
    """Enrichment on a specific nuclide should error."""
    with pytest.raises(ValueError, match="enrichment is not supported for nuclide"):
        Material(
            composition={"Li6": enriched(1.0, target="Li6", percent=60.0)},
            density=1.0,
        )


# ---------------------------------------------------------------------------
# Density
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
def test_nonfinite_material_inputs_are_rejected(value):
    with pytest.raises(ValueError, match="finite"):
        Material({"Co60": value}, density=7.87)
    with pytest.raises(ValueError, match="finite"):
        Material({"Co": value, "Fe56": 1}, density=7.87)
    with pytest.raises(ValueError, match="finite"):
        Material.from_atom_densities({"Co60": value})
    with pytest.raises(ValueError, match="Density must be finite"):
        Material({"Co60": 1}, density=value)
    m = Material.from_atom_densities({"Co60": 1e-15}, volume=1)
    with pytest.raises(ValueError, match="Volume must be finite"):
        m.volume = value
    assert m.volume == 1


def test_relative_fractions_need_a_positive_total_but_absolute_tanks_can_be_empty():
    for composition in ({}, {"Co60": 0}):
        with pytest.raises(ValueError, match="positive sum"):
            Material(composition, density=7.87)
    assert Material({"Co60": 0, "Fe56": 1}, density=7.87).get_atoms_per_barn_cm()["Co60"] == 0
    assert Material.from_atom_densities({}, volume=10).nuclides == []


def test_density_float():
    mat = Material(composition={"W184": 0.5}, density=19.3)
    assert mat.density == 19.3
    assert mat.density_units == "g/cm3"


@pytest.mark.parametrize("density_units, expected", [
    ("g/cm3", "g/cm3"),
    ("g/cc", "g/cm3"),
    ("kg/m3", "kg/m3"),
    ("atom/barn-cm", "atom/barn-cm"),
])
def test_density_units_keyword(density_units, expected):
    mat = Material(composition={"Fe56": 1.0}, density=1.0, density_units=density_units)
    assert mat.density == 1.0
    assert mat.density_units == expected


def test_material_constructor_signature_uses_density_units():
    parameters = inspect.signature(Material).parameters
    assert "units" not in parameters
    assert parameters["density_units"].kind is inspect.Parameter.KEYWORD_ONLY
    assert parameters["density_units"].default == "g/cm3"


def test_material_constructor_rejects_old_units_keyword():
    with pytest.raises(TypeError, match="unexpected keyword argument 'units'"):
        Material(composition={"Fe56": 1.0}, density=1.0, units="g/cm3")


def test_density_units_rejects_unknown_units():
    with pytest.raises(ValueError, match="Unsupported density unit"):
        Material(composition={"Fe56": 1.0}, density=1.0, density_units="unknown")


def test_density_atom_per_barn_cm():
    # Total atom density + relative atom fractions.
    mat = Material(composition={"Li6": 0.625, "Li7": 0.375}, density=0.08,
                   density_units="atom/barn-cm")
    assert mat.density == 0.08
    assert mat.density_units == "atom/barn-cm"
    apbc = mat.get_atoms_per_barn_cm()
    assert abs(apbc["Li6"] - 0.05) < 1e-12
    assert abs(apbc["Li7"] - 0.03) < 1e-12


def test_atom_per_barn_cm_requires_atom_fractions():
    with pytest.raises(ValueError, match="atom"):
        Material(composition={"Li6": 1.0}, density=0.08,
                 density_units="atom/barn-cm", fraction_type="mass")


def test_from_atom_densities():
    # Absolute per-nuclide atom densities, stored verbatim; density is the sum.
    mat = Material.from_atom_densities({"Li6": 0.05, "Li7": 0.03})
    assert abs(mat.density - 0.08) < 1e-12
    assert mat.density_units == "atom/barn-cm"
    apbc = mat.get_atoms_per_barn_cm()
    assert apbc["Li6"] == 0.05
    assert apbc["Li7"] == 0.03


def test_isomer_keys_match_the_decay_chain_in_both_constructors():
    relative = Material({"Tc99_m1": 1}, density=1e-15, density_units="atom/barn-cm", volume=1)
    absolute = Material.from_atom_densities({"Tc99_m1": 1e-15}, volume=1)
    assert relative.activity() == absolute.activity() > 0


@pytest.mark.parametrize("name, meant", [
    ("Tc99m", "Tc99_m1"), ("Tc99m1", "Tc99_m1"), ("Tc99_m", "Tc99_m1"),
    ("Tc-99m", "Tc99_m1"), ("tc99m", "Tc99_m1"), ("99mTc", "Tc99_m1"),
    ("Am242m1", "Am242_m1"), ("Hf178m2", "Hf178_m2"),
])
def test_a_misspelled_isomer_is_told_its_name(name, meant):
    message = f"Invalid nuclide name '{name}'. Did you mean '{meant}'?"
    with pytest.raises(ValueError, match=re.escape(message)):
        Material({name: 1}, density=1)
    with pytest.raises(ValueError, match=re.escape(message)):
        Material.from_atom_densities({name: 1e-15})


def test_decay_heat_total_from_atom_densities():
    mat = Material.from_atom_densities({"Mn56": 1.0e-12}, volume=2.0)
    heat = mat.decay_heat()

    atoms = 1.0e-12 * 1.0e24 * 2.0
    activity = atoms * 0.6931471805599453 / 9284.04
    expected = activity * 2522640.3 * 1.602176634e-19

    assert heat == pytest.approx(expected)


def test_decay_heat_by_nuclide_skips_stable_nuclides():
    mat = Material.from_atom_densities({"Mn56": 1.0e-12, "Fe56": 1.0e-12}, volume=1.0)
    heat = mat.decay_heat(by_nuclide=True)

    assert set(heat) == {"Mn56"}
    assert heat["Mn56"] > 0.0


def test_decay_heat_requires_volume():
    mat = Material.from_atom_densities({"Mn56": 1.0e-12})
    with pytest.raises(ValueError, match="volume"):
        mat.decay_heat()


def test_activity_total_from_atom_densities():
    mat = Material.from_atom_densities({"Mn56": 1.0e-12}, volume=2.0)
    activity = mat.activity()

    atoms = 1.0e-12 * 1.0e24 * 2.0
    expected = atoms * 0.6931471805599453 / 9284.04

    assert activity == pytest.approx(expected)


def test_activity_by_nuclide_skips_stable_nuclides():
    mat = Material.from_atom_densities({"Mn56": 1.0e-12, "Fe56": 1.0e-12}, volume=1.0)
    activity = mat.activity(by_nuclide=True)

    assert set(activity) == {"Mn56"}
    assert activity["Mn56"] > 0.0


def test_activity_requires_volume():
    mat = Material.from_atom_densities({"Mn56": 1.0e-12})
    with pytest.raises(ValueError, match="volume"):
        mat.activity()


# ---------------------------------------------------------------------------
# Clearance index
# ---------------------------------------------------------------------------

# A trace of Co60 in iron, in atoms/(barn·cm). UK EPR 2016 limits Co60 to
# 0.1 Bq/g, so its ratio is just its specific activity over 0.1.
_ACTIVATED_IRON = {"Fe56": 0.0849, "Co60": 1.0e-10}


def test_clearance_index_uses_the_chain_half_lives():
    """The ratio comes from the same chain half-life activity() uses."""
    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    result = mat.clearance_index("UK_EPR16_out_of_scope")
    bq_per_g = mat.activity(units="Bq/g", by_nuclide=True)["Co60"]

    assert result.limits_used["Co60"] == 0.1
    assert result.by_nuclide["Co60"] == pytest.approx(bq_per_g / 0.1, rel=1e-6)
    assert result.index == pytest.approx(bq_per_g / 0.1, rel=1e-6)
    assert result.units == "Bq/g"
    assert not result.clearable


def test_clearance_index_of_a_stable_material_is_zero():
    result = Material.from_atom_densities({"Fe56": 0.0849}).clearance_index("UK_EPR16_out_of_scope")
    assert result.index == 0.0
    assert result.clearable


def test_the_uk_waste_categories_limit_gross_activity():
    """Co60 is all beta-gamma: UK_LLW's index is its Bq/g over 12 kBq/g, and
    UK_VLLW's over 4 Bq/g, each the largest of the set's gross limits."""
    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    bq_per_g = mat.activity(units="Bq/g")

    llw = mat.clearance_index("UK_LLW")
    assert llw.index == pytest.approx(bq_per_g / 12e3, rel=1e-6)
    assert llw.gross == pytest.approx({"beta_gamma": bq_per_g / 12e3, "alpha": 0.0}, rel=1e-6)
    assert list(llw.gross)[0] == "beta_gamma"

    vllw = mat.clearance_index("UK_VLLW")
    assert vllw.index == pytest.approx(bq_per_g / 4.0, rel=1e-6)
    assert mat.clearance_index("UK_EPR16_out_of_scope").gross == {}


def test_clearance_indices_needs_a_volume_only_for_the_total_activity_sets():
    """Atom densities fix the mass density, so the Ci/m3 sets need nothing more."""
    without_volume = Material.from_atom_densities(_ACTIVATED_IRON).clearance_indices()
    assert without_volume["NRC_long"].units == "Ci/m3"
    assert "StrlSchV_exemption_activity" not in without_volume

    with_volume = Material.from_atom_densities(_ACTIVATED_IRON, volume=1000.0).clearance_indices()
    assert with_volume["StrlSchV_exemption_activity"].units == "Bq"


def test_clearance_indices_can_be_restricted_to_named_sets():
    results = Material.from_atom_densities(_ACTIVATED_IRON).clearance_indices(
        ["UK_EPR16_out_of_scope", "EU_BSS_clearance"]
    )
    assert set(results) == {"UK_EPR16_out_of_scope", "EU_BSS_clearance"}


def test_clearance_index_names_the_available_sets_for_an_unknown_one():
    with pytest.raises(KeyError, match="Available"):
        Material.from_atom_densities(_ACTIVATED_IRON).clearance_index("NOT_A_SET")


def _co60_decay_constant(mat):
    """Co60's decay constant in the configured chain, read back from activity()."""
    bq_per_cm3 = mat.activity(units="Bq/cm3", by_nuclide=True)["Co60"]
    return bq_per_cm3 / (mat.get_atoms_per_barn_cm()["Co60"] * 1e24)


def test_time_below_is_the_exponential_decay_time():
    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    start = mat.activity(units="Bq/g")
    expected = math.log(1000.0) / _co60_decay_constant(mat)
    assert mat.time_below(start / 1000.0, "Bq/g") == pytest.approx(expected, rel=1e-5)
    assert mat.time_below(start / 1000.0, "Bq/g", time_units="a") == pytest.approx(
        expected / (365.25 * 86400), rel=1e-5
    )


def test_time_below_a_limit_already_met_is_zero():
    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    assert mat.time_below(mat.activity(units="Bq/g") * 2, "Bq/g") == 0.0


def test_time_below_a_limit_reached_within_the_first_second():
    mat = Material.from_atom_densities({"Po212": 1e-20})
    start = mat.activity(units="Bq/cm3")
    half_life = math.log(2) * 1e4 / start
    assert mat.time_below(start / 2, "Bq/cm3") == pytest.approx(half_life, rel=1e-6)


def test_stable_iron_is_clear_from_the_start():
    iron = Material({"Fe56": 1.0}, density=7.87)
    assert iron.time_to_clear("UK_LLW") == 0.0


def test_time_below_reads_the_quantity_off_the_units():
    """A dose rate in Sv/h is effective dose, and the decay is the same."""
    mat = Material.from_atom_densities(_COBALT_IN_IRON)
    start = mat.contact_dose(units="uSv/h")
    expected = math.log(10.0) / _co60_decay_constant(mat)
    assert mat.time_below(start / 10.0, "uSv/h") == pytest.approx(expected, rel=1e-5)


@pytest.mark.parametrize("units", ["W/kg", "mW/g"])
def test_specific_heat_limits_and_contributors_use_decay_heat(units):
    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    heat = mat.decay_heat(units=units)
    half_life = math.log(2) / _co60_decay_constant(mat)
    assert mat.time_below(heat / 2, units) == pytest.approx(half_life, rel=1e-6)
    assert yamc.largest_contributors([mat], units=units)["Co60"] == pytest.approx([heat])


def test_heat_and_absorbed_contact_dose_are_distinct_despite_matching_dimensions():
    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    results = mat.transmute(yamc.PulseSchedule([yamc.Cooldown(60)]))
    cooled = results.get_material(mat.id, 1)
    heat = results.get_dominant_nuclides(mat.id, 1, units="W/kg")
    dose = results.get_dominant_nuclides(mat.id, 1, units="mGy/h")
    assert heat[0]["value"] == pytest.approx(cooled.decay_heat(units="W/kg"))
    assert dose[0]["value"] == pytest.approx(cooled.contact_dose(units="mGy/h"))


def test_time_to_clear_is_when_the_index_decays_to_one():
    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    index = mat.clearance_index("UK_EPR16_out_of_scope").index
    expected = math.log(index) / _co60_decay_constant(mat)
    assert mat.time_to_clear("UK_EPR16_out_of_scope") == pytest.approx(expected, rel=1e-5)


def test_time_to_clear_names_the_available_sets_for_an_unknown_one():
    with pytest.raises(KeyError, match="Available"):
        Material.from_atom_densities(_ACTIVATED_IRON).time_to_clear("NOT_A_SET")


def test_clearance_result_serialises():
    import json

    mat = Material.from_atom_densities(_ACTIVATED_IRON)
    mat.name = "activated iron"
    result = mat.clearance_index("UK_EPR16_out_of_scope")
    payload = json.loads(result.to_json())
    assert payload["material"] == "activated iron"
    assert payload["clearable"] is False
    assert result.dominant(1)[0][0] == "Co60"
    assert "NOT CLEARABLE" in str(result)


# ---------------------------------------------------------------------------
# Contact dose rate
# ---------------------------------------------------------------------------

# A trace of Co60 in iron at 7.874 g/cm3, in atoms/(barn·cm). Co60 is the clean
# case: two gammas either side of 1.2 MeV, emitted on essentially every decay.
_COBALT_IN_IRON = {"Fe56": 0.084912, "Co60": 1.0e-6}


def test_contact_dose_matches_openmc():
    """The same inventory through OpenMC's get_photon_contact_dose_rate.

    Both codes fold the same chain's Co60 lines against the same NIST XCOM
    mu/rho, NIST-126 air mu_en/rho and ICRP-116 photon coefficients, so the
    reference values below are what OpenMC's own algorithm returns for this
    material to ten digits, with the constant build-up of 2 OpenMC takes.
    """
    mat = Material.from_atom_densities(_COBALT_IN_IRON)

    assert mat.contact_dose(build_up=2.0) == pytest.approx(380.0531883582, rel=1e-9)
    assert mat.contact_dose(units="Sv/h", build_up=2.0) == pytest.approx(
        380.6934275503, rel=1e-9
    )


def test_contact_dose_by_nuclide_only_lists_photon_emitters():
    mat = Material.from_atom_densities(_COBALT_IN_IRON)
    by_nuclide = mat.contact_dose(by_nuclide=True)

    assert set(by_nuclide) == {"Co60"}
    assert by_nuclide["Co60"] == pytest.approx(mat.contact_dose())


def test_contact_dose_needs_no_volume():
    """Unlike activity and decay heat, the slab estimate is intensive."""
    without_volume = Material.from_atom_densities(_COBALT_IN_IRON)
    with_volume = Material.from_atom_densities(_COBALT_IN_IRON, volume=1000.0)

    assert without_volume.contact_dose() == pytest.approx(with_volume.contact_dose())


def test_contact_dose_scales_with_build_up():
    mat = Material.from_atom_densities(_COBALT_IN_IRON)
    assert mat.contact_dose(build_up=1.0) == pytest.approx(mat.contact_dose(build_up=2.0) / 2.0)
    with pytest.raises(ValueError, match="build_up must be positive"):
        mat.contact_dose(build_up=0.0)


def test_contact_dose_of_stable_material_is_zero():
    mat = Material.from_atom_densities({"Fe56": 0.084912})
    assert mat.contact_dose() == 0.0
    assert mat.contact_dose(by_nuclide=True) == {}


def test_contact_dose_self_shielding_lowers_a_denser_host():
    """The same Co60 in lead reads lower: lead stops more of its own photons."""
    in_iron = Material.from_atom_densities(_COBALT_IN_IRON).contact_dose()
    in_lead = Material.from_atom_densities(
        {"Pb208": 0.032991, "Co60": 1.0e-6}
    ).contact_dose()

    assert in_lead < in_iron


def test_contact_dose_rejects_units_that_name_no_dose_quantity():
    mat = Material.from_atom_densities(_COBALT_IN_IRON)
    with pytest.raises(ValueError, match="Sv"):
        mat.contact_dose(units="banana")


def test_contact_dose_rejects_a_non_positive_build_up():
    mat = Material.from_atom_densities(_COBALT_IN_IRON)
    with pytest.raises(ValueError, match="build_up must be positive"):
        mat.contact_dose(build_up=0.0)


def test_density_kg_m3():
    mat = Material(composition={"Fe56": 1.0}, density=7870.0, density_units="kg/m3")
    assert mat.density == 7870.0
    assert mat.density_units == "kg/m3"


def test_density_string_rejected():
    # density must be numeric: there is no "sum" sentinel.
    with pytest.raises(TypeError):
        Material(composition={"Fe": 1.0}, density="sum")



# ---------------------------------------------------------------------------
# Optional constructor parameters
# ---------------------------------------------------------------------------

def test_name():
    mat = Material(composition={"Fe56": 1.0}, density=7.87, name="steel")
    assert mat.name == "steel"


def test_material_id():
    mat = Material(
        composition={"Fe56": 1.0}, density=7.87, id=42
    )
    assert mat.id == 42


def test_percent_type_mass():
    mat = Material(
        composition={"Fe": 0.7, "Cr": 0.3},
        density=7.87,
        fraction_type="mass",
    )
    assert mat.fraction_type == "mass"


def test_percent_type_weight_rejected():
    # "mass" is the spelling; "weight" is not accepted and fails hard.
    import pytest

    with pytest.raises((ValueError, Exception)):
        Material(
            composition={"Fe": 0.7, "Cr": 0.3},
            density=7.87,
            fraction_type="weight",
        )


def test_transmutable():
    mat = Material(
        composition={"Fe56": 1.0}, density=7.87, transmutable=True
    )
    assert mat.transmutable is True


def test_transmutable_default_false():
    mat = Material(composition={"Fe56": 1.0}, density=7.87)
    assert mat.transmutable is False


def test_volume_kwarg():
    mat = Material(
        composition={"Fe56": 1.0}, density=7.87, volume=100.0
    )
    assert mat.volume == 100.0


def test_temperature_kwarg():
    mat = Material(
        composition={"Fe56": 1.0}, density=7.87, temperature=600.0
    )
    assert mat.temperature == 600.0


def test_temperature_round_trips_through_its_own_setter():
    """Assigning a material's own temperature back to it must work.

    Reads no nuclear data.
    """
    mat = Material(composition={"Fe56": 1.0}, density=7.87)
    assert mat.temperature is None
    mat.temperature = 450.5
    mat.temperature = mat.temperature
    assert mat.temperature == 450.5


@pytest.mark.parametrize("bad", [0, -3, float("nan"), float("inf")])
def test_a_temperature_no_material_can_be_at_is_refused(bad):
    mat = Material(composition={"Fe56": 1.0}, density=7.87)
    with pytest.raises(ValueError, match="temperature must be a positive"):
        mat.temperature = bad
    with pytest.raises(ValueError, match="temperature must be a positive"):
        Material(composition={"Fe56": 1.0}, density=7.87, temperature=bad)
    with pytest.raises(TypeError):
        mat.temperature = "banana"


# ---------------------------------------------------------------------------
# Property setters (post-construction)
# ---------------------------------------------------------------------------

def test_volume_set_and_get():
    mat = Material(composition={"Fe56": 1.0}, density=7.87)
    mat.volume = 100.0
    assert mat.volume == 100.0
    mat.volume = 200.0
    assert mat.volume == 200.0
    with pytest.raises(ValueError, match="Volume must be positive"):
        mat.volume = -50.0
    assert mat.volume == 200.0


def test_material_id_set_and_get():
    mat = Material(composition={"Fe56": 1.0}, density=7.87)
    assert isinstance(mat.id, int)
    mat.id = 42
    assert mat.id == 42
    mat.id = 999
    assert mat.id == 999


def test_material_id_with_constructor():
    mat1 = Material(
        composition={"Fe56": 1.0}, density=7.87, id=10, name="mat1"
    )
    assert mat1.id == 10
    mat2 = Material(composition={"Fe56": 1.0}, density=7.87)
    mat2.id = 20
    assert mat1.id == 10
    assert mat2.id == 20


def test_material_id_large_values():
    mat = Material(composition={"Fe56": 1.0}, density=7.87, name="test")
    large_u32 = 4294967294
    mat.id = large_u32
    assert mat.id == large_u32


def test_material_name_set_and_get():
    mat = Material(composition={"Fe56": 1.0}, density=7.87)
    assert mat.name is None
    mat.name = "TestPyName"
    assert mat.name == "TestPyName"
    mat.name = "OtherName"
    assert mat.name == "OtherName"
    mat2 = Material(
        composition={"Fe56": 1.0}, density=7.87, name="InitialName"
    )
    assert mat2.name == "InitialName"


# ---------------------------------------------------------------------------
# get_nuclide_names
# ---------------------------------------------------------------------------

def test_get_nuclide_names():
    mat = Material(
        composition={"U235": 0.05, "U238": 0.95, "O16": 2.0}, density=10.0
    )
    assert mat.get_nuclide_names() == ["O16", "U235", "U238"]


# ---------------------------------------------------------------------------
# Invalid composition keys
# ---------------------------------------------------------------------------

def test_invalid_element():
    with pytest.raises(Exception, match="not a recognized element symbol"):
        Material(composition={"Xx": 1.0}, density=1.0)


# ---------------------------------------------------------------------------
# Nuclear data and cross sections
# ---------------------------------------------------------------------------

def test_global_default_cross_section_keyword():
    yamc.set_neutron_cross_section_data_entry("Li6", "tests/Li6.arrow")
    mat = Material(
        composition={"Li6": 1.0}, density=1.0, temperature=294
    )
    grid = mat.unified_energy_grid_neutron()
    assert len(grid) > 0


def test_mean_free_path_lithium_14mev():
    import math
    yamc.neutron_cross_section_data = ({"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"})
    mat = Material(
        composition={"Li": 1.0}, density=0.534, temperature=294
    )
    mfp = mat.mean_free_path_neutron(14e6)
    assert mfp is not None
    # endf-b8.1 value (the VIII.0 fixtures gave ~14.963); matches the Rust pin
    # in test_mean_free_path_lithium_real_data.
    assert math.isclose(mfp, 14.97826945, rel_tol=1e-4), f"Expected ~14.978 cm, got {mfp}"


def test_material_reaction_mts_lithium():
    yamc.neutron_cross_section_data = ({"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"})
    mat = Material(
        composition={"Li": 1.0}, density=0.534, temperature=294
    )
    mts = mat.reaction_mts
    essential_mts = [1, 2, 3, 101, 102]
    for mt in essential_mts:
        assert mt in mts, f"Material lithium should have MT {mt}, got {mts}"


def test_calculate_microscopic_xs_neutron_lithium():
    yamc.neutron_cross_section_data = ({"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"})
    mat = Material(
        composition={"Li": 1.0}, density=0.534, temperature=294
    )
    micro_xs = mat.calculate_microscopic_xs_neutron()
    assert "Li6" in micro_xs
    assert "Li7" in micro_xs
    assert 2 in micro_xs["Li6"]
    assert 2 in micro_xs["Li7"]
    grid = mat.unified_energy_grid_neutron()
    assert len(micro_xs["Li6"][2]) == len(grid)
    assert len(micro_xs["Li7"][2]) == len(grid)


def test_material_vs_nuclide_microscopic_xs_li6():
    from yamc import Nuclide
    import numpy as np
    yamc.neutron_cross_section_data = ({"Li6": "tests/Li6.arrow"})
    mat = Material(
        composition={"Li6": 1.0}, density=0.534, temperature=294
    )
    micro_xs_mat = mat.calculate_microscopic_xs_neutron()
    grid = mat.unified_energy_grid_neutron()
    nuclide = Nuclide("Li6")
    nuclide.read_nuclear_data("tests/Li6.arrow")
    temperature = mat.temperature
    reactions = nuclide.reactions
    assert reactions is not None
    energy_map = nuclide.energy
    assert energy_map is not None
    energy_grid = energy_map.get(f"{temperature:g}")
    assert energy_grid is not None
    for mt, xs_mat in micro_xs_mat["Li6"].items():
        if mt in reactions:
            reaction = reactions[mt]
            threshold_idx = reaction.threshold_idx
            nuclide_energy = energy_grid[threshold_idx:]
            xs_nuclide = reaction.cross_section
            xs_nuclide_interp = []
            for g in grid:
                if g < nuclide_energy[0]:
                    xs_nuclide_interp.append(0.0)
                else:
                    xs = np.interp(g, nuclide_energy, xs_nuclide)
                    xs_nuclide_interp.append(xs)
            np.testing.assert_allclose(
                xs_mat, xs_nuclide_interp, rtol=1e-10, err_msg=f"Mismatch for MT {mt}"
            )


def test_calculate_microscopic_xs_neutron_mt_filter():
    mat = Material(
        composition={"Li": 1.0}, density=0.534, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"})
    xs_all = mat.calculate_microscopic_xs_neutron()
    xs_mt2 = mat.calculate_microscopic_xs_neutron(mt_filter=[2])
    for nuclide in ["Li6", "Li7"]:
        assert nuclide in xs_mt2
        assert list(xs_mt2[nuclide].keys()) == [2]
        assert xs_all[nuclide][2] == xs_mt2[nuclide][2]


def test_macroscopic_xs_neutron_mt_filter():
    mat = Material(
        composition={"Li": 1.0}, density=1.0, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"})
    energy_mt2, xs_mt2 = mat.macroscopic_cross_section(2)
    assert len(xs_mt2) == len(energy_mt2)
    assert len(xs_mt2) > 0
    assert all(xs >= 0 for xs in xs_mt2)


def test_hierarchical_mt3_generated_for_li6():
    mat = Material(
        composition={"Li6": 1.0}, density=0.534, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    energies, xs_mt3 = mat.macroscopic_cross_section(3)
    assert len(xs_mt3) > 0


def test_macroscopic_xs_mt3_does_not_generate_mt1():
    mat = Material(
        composition={"Li6": 1.0}, density=0.534, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    _, xs_mt3 = mat.macroscopic_cross_section(3)
    assert len(xs_mt3) > 0


def test_macroscopic_xs_partial_mt_does_not_generate_mt1():
    # A partial reaction's macroscopic cross section must load without
    # fabricating MT=1 (total). Uses Li6 MT=105 (n,t), its dominant channel;
    # MT=24 (used pre-VIII.1) was dropped from Li6 in endf-b8.1.
    mat = Material(
        composition={"Li6": 1.0}, density=0.534, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    _, xs_mt105 = mat.macroscopic_cross_section(105)
    assert len(xs_mt105) > 0


def test_sample_distance_to_collision_statistical():
    mat = Material(
        composition={"Li6": 1.0}, density=1.0, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    mat.macroscopic_cross_section(1)
    energy = 14e6
    samples = []
    for seed in range(1000):
        d = mat.sample_distance_to_collision_neutron(energy, seed=seed)
        assert d is not None
        assert d >= 0.0
        samples.append(d)
    avg = sum(samples) / len(samples)
    assert abs(avg - 6.9) < 0.1, f"Average sampled distance {avg} not within 0.1 of 6.9"


def test_sample_interacting_nuclide_li6_li7():
    mat = Material(
        composition={"Li6": 0.5, "Li7": 0.5}, density=1.0, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"})
    mat.macroscopic_cross_section(1)
    energy = 100_000.0
    n_samples = 10000
    counts = {"Li6": 0, "Li7": 0}
    for seed in range(n_samples):
        nuclide = mat.sample_interacting_nuclide_neutron(energy, seed=seed)
        counts[nuclide] = counts.get(nuclide, 0) + 1
    frac_li6 = counts["Li6"] / n_samples
    frac_li7 = counts["Li7"] / n_samples
    assert frac_li6 > 0.0 and frac_li7 > 0.0
    assert abs(frac_li6 + frac_li7 - 1.0) < 1e-6
    assert frac_li6 > frac_li7


def test_material_be9_selective_temperature_load():
    from yamc.data import clear_nuclide_cache
    clear_nuclide_cache()
    mat = Material(
        composition={"Be9": 1.0}, density=1.85, temperature=294
    )
    yamc.neutron_cross_section_data = ({"Be9": "tests/Be9.arrow"})
    mat.read_nuclear_data({"Be9": "tests/Be9.arrow"})


@requires_keywords
def test_read_nuclides_keyword():
    mat = Material(
        composition={"Li": 1.0}, density=2.0, volume=1.0, temperature=294
    )
    mat.read_nuclear_data("endf-b8.1")
    grid = mat.unified_energy_grid_neutron()
    assert len(grid) > 0


def test_read_nuclides_dict():
    mat = Material(
        composition={"Li": 1.0}, density=2.0, volume=1.0, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow", "Li7": "tests/Li7.arrow"})


@requires_keywords
def test_material_different_data_sources():
    mat1 = Material(composition={"Li6": 1.0}, density=1.0, temperature=294)
    mat1.read_nuclear_data("endf-b8.1")
    mat2 = Material(
        composition={"Li6": 1.0}, density=1.0, temperature=294
    )
    mat2.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    grid1 = mat1.unified_energy_grid_neutron()
    grid2 = mat2.unified_energy_grid_neutron()
    assert len(grid1) > 0
    assert len(grid2) > 0


@requires_keywords
def test_material_file_and_keyword_sources():
    mat = Material(
        composition={"Li6": 1.0, "Li7": 1.0}, density=1.0, temperature=294
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow", "Li7": "endf-b8.1"})
    grid = mat.unified_energy_grid_neutron()
    assert len(grid) > 0


@requires_keywords
def test_material_cache_respects_data_source_boundaries():
    from yamc.data import clear_nuclide_cache
    clear_nuclide_cache()
    mat1 = Material(composition={"Li6": 1.0}, density=1.0, temperature=294)
    mat1.read_nuclear_data("endf-b8.1")
    mat2 = Material(
        composition={"Li6": 1.0}, density=1.0, temperature=294
    )
    mat2.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    grid1 = mat1.unified_energy_grid_neutron()
    grid2 = mat2.unified_energy_grid_neutron()
    assert len(grid1) > 0
    assert len(grid2) > 0


def test_material_path_normalization_in_cache():
    import os
    mat_rel = Material(
        composition={"Li6": 1.0}, density=1.0, temperature=294
    )
    mat_rel.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    mat_abs = Material(
        composition={"Li6": 1.0}, density=1.0, temperature=294
    )
    abs_path = os.path.abspath("tests/Li6.arrow")
    mat_abs.read_nuclear_data({"Li6": abs_path})
    _, xs_rel = mat_rel.macroscopic_cross_section("(n,gamma)")
    _, xs_abs = mat_abs.macroscopic_cross_section("(n,gamma)")
    assert xs_rel == xs_abs


def test_macroscopic_cross_section_without_temperature():
    """An unset temperature resolves to the 294 K default, not an error."""
    mat = Material(
        composition={"Li6": 1.0}, density=1.0
    )
    mat.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    energy, xs = mat.macroscopic_cross_section(reaction="(n,total)")
    assert len(xs) > 0
    assert len(xs) == len(energy)
    assert mat.temperature == 294

    explicit = Material(
        composition={"Li6": 1.0}, density=1.0, temperature=294
    )
    explicit.read_nuclear_data({"Li6": "tests/Li6.arrow"})
    energy_294, xs_294 = explicit.macroscopic_cross_section(reaction="(n,total)")
    assert xs == xs_294
    assert energy == energy_294


# ---------------------------------------------------------------------------
# String representation
# ---------------------------------------------------------------------------

def test_str_repr():
    mat = Material(
        composition={"Fe56": 1.0}, density=7.87, name="test"
    )
    s = str(mat)
    assert "Material:" in s
    assert "7.87" in s
    assert "Fe56" in s
