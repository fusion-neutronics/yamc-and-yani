//! The PNNL compendium collection.
//!
//! Compositions from the *Compendium of Material Composition Data for
//! Radiation Transport Modeling*, PNNL-15870 Rev. 2 (R.J. McConn Jr et al.,
//! Pacific Northwest National Laboratory, 2021):
//! <https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-15870Rev2.pdf>
//!
//! All 411 of the report's entries are bundled. The compositions of two are
//! wrong in the report, and come from the JSON file that PNNL made for the
//! same compendium. Entry 173 "Iron Boride (Fe2B)" has the composition of
//! FeB2 in the report, and entry 332 "Steel, Stainless 304L" repeats the
//! composition of entry 331, Stainless 304, with 0.08 wt% C where 304L has at
//! most 0.03.
//!
//! Names are the report's own, verbatim, so an entry can be quoted straight
//! back to it: `"Steel, Stainless 304"` is entry 331. The exception is entry
//! 321, a lithium doped sodium iodide: the report's name says 8 wt% lithium,
//! but its composition has 0.8.

use super::Collection;

/// The compendium, in report order.
pub static PNNL: Collection = Collection::new(
    "pnnl",
    "PNNL-15870, Rev. 2",
    "https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-15870Rev2.pdf",
    "atom",
    include_str!("pnnl_15870_rev2.txt"),
);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn density_can_be_given_in_any_material_unit() {
        let e = PNNL.entry("Steel, Stainless 304").unwrap();
        let reference = e.to_material().unwrap();
        assert!((e.density_ratio(&reference).unwrap() - 1.0).abs() < 1e-12);
        // 10% void, in kg/m3.
        let porous = e
            .to_material_at_density(0.9 * e.density * 1000.0, "kg/m3")
            .unwrap();
        assert!((e.density_ratio(&porous).unwrap() - 0.9).abs() < 1e-12);
        // The reference atom density round-trips to the reference mass density.
        let atoms = reference.total_atom_density().unwrap();
        let by_atoms = e.to_material_at_density(atoms, "atom/barn-cm").unwrap();
        assert!((e.density_ratio(&by_atoms).unwrap() - 1.0).abs() < 1e-9);
        assert!(e.to_material_at_density(1.0, "lb/ft3").is_err());
    }

    #[test]
    fn bundles_the_expected_number_of_entries() {
        assert_eq!(PNNL.entries().len(), 411);
    }

    #[test]
    fn names_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for e in PNNL.entries().iter() {
            assert!(seen.insert(e.name), "duplicate entry name {:?}", e.name);
        }
    }

    #[test]
    fn every_entry_has_a_sane_density_and_composition() {
        for e in PNNL.entries().iter() {
            assert!(
                e.density > 0.0 && e.density < 25.0,
                "{}: implausible density {}",
                e.name,
                e.density
            );
            assert!(!e.composition.is_empty(), "{}: empty composition", e.name);
            let total: f64 = e.composition.iter().map(|(_, v)| v).sum();
            assert!(
                (total - 1.0).abs() < 5e-3,
                "{}: atom fractions sum to {total}",
                e.name
            );
            for (_, v) in &e.composition {
                assert!(*v > 0.0, "{}: non-positive fraction", e.name);
            }
        }
    }

    #[test]
    fn every_entry_builds_a_material() {
        for e in PNNL.entries().iter() {
            let m = e
                .to_material()
                .unwrap_or_else(|err| panic!("{}: {err}", e.name));
            assert_eq!(m.name.as_deref(), Some(e.name));
            assert!(!m.nuclides.is_empty(), "{}: no nuclides", e.name);
        }
    }

    /// The atoms of each element in a formula such as "Ca(OH)2", up to the end
    /// or a closing bracket.
    fn atoms_in(formula: &mut std::iter::Peekable<std::str::Chars>) -> BTreeMap<String, f64> {
        let mut atoms = BTreeMap::new();
        while let Some(c) = formula.next() {
            let mut part = BTreeMap::new();
            match c {
                ')' => break,
                '(' => part = atoms_in(formula),
                _ => {
                    let mut element = c.to_string();
                    while let Some(c) = formula.next_if(char::is_ascii_lowercase) {
                        element.push(c);
                    }
                    part.insert(element, 1.0);
                }
            }
            let mut count = String::new();
            while let Some(c) = formula.next_if(char::is_ascii_digit) {
                count.push(c);
            }
            let count: f64 = count.parse().unwrap_or(1.0);
            for (element, n) in part {
                *atoms.entry(element).or_insert(0.0) += n * count;
            }
        }
        atoms
    }

    /// The report prints a formula for 227 of its materials, apart from the
    /// composition, so a mistake in either shows.
    #[test]
    fn compositions_agree_with_the_formulas_in_the_report() {
        let mut checked = 0;
        for e in PNNL.entries() {
            let Some(formula) = e.formula else { continue };
            // "(Ce)" says that cerium is the dopant, and is not part of it.
            let formula = formula.trim_end_matches("(Ce)");
            let expected = atoms_in(&mut formula.chars().peekable());
            let mut found = BTreeMap::new();
            for (key, fraction) in &e.composition {
                let element = key.trim_end_matches(|c: char| !c.is_alphabetic());
                *found.entry(element.to_string()).or_insert(0.0) += fraction;
            }
            assert!(found.keys().eq(expected.keys()), "{}: {formula}", e.name);
            let (atoms, total): (f64, f64) = (expected.values().sum(), found.values().sum());
            for (element, n) in &expected {
                let difference = (found[element] / total - n / atoms).abs();
                assert!(difference < 2e-5, "{}: {element} in {formula}", e.name);
            }
            checked += 1;
        }
        assert_eq!(checked, 227);
    }

    #[test]
    fn stainless_304_matches_the_report() {
        // Entry 331, the worked example in the issue. Atom fractions are the
        // report's Elemental column verbatim.
        let e = PNNL.entry("Steel, Stainless 304").expect("entry 331");
        assert_eq!(e.number, 331);
        assert_eq!(e.density, 8.03);
        let fe = e
            .composition
            .iter()
            .find(|(k, _)| *k == "Fe")
            .expect("Fe present");
        assert_eq!(fe.1, 0.667971);
        let cr = e
            .composition
            .iter()
            .find(|(k, _)| *k == "Cr")
            .expect("Cr present");
        assert_eq!(cr.1, 0.199443);
    }

    #[test]
    fn elements_expand_but_enriched_nuclides_do_not() {
        // Natural iron in stainless expands to yamc's abundances...
        let steel = PNNL.material("Steel, Stainless 304").unwrap();
        assert!(steel.nuclides.contains_key("Fe56"));
        assert!(steel.nuclides.contains_key("Fe54"));
        // ...while an enriched entry keeps the report's own isotopics.
        let lgb = PNNL.entry("Lithium Gadolinium Borate (LGB)").unwrap();
        let keys: Vec<&str> = lgb.composition.iter().map(|(k, _)| *k).collect();
        assert!(
            keys.contains(&"Li6"),
            "LGB should be Li6-enriched: {keys:?}"
        );
        assert!(
            keys.contains(&"B10"),
            "LGB should be B10-enriched: {keys:?}"
        );
        assert!(!keys.contains(&"Li"), "LGB must not use natural Li");
    }

    #[test]
    fn heavy_water_is_deuterated() {
        let e = PNNL.entry("Water, Heavy").unwrap();
        let keys: Vec<&str> = e.composition.iter().map(|(k, _)| *k).collect();
        assert!(keys.contains(&"H2"), "expected D2O, got {keys:?}");
        assert!(!keys.contains(&"H"));
    }

    #[test]
    fn iron_boride_has_the_composition_of_its_formula() {
        // The report has these two fractions the other way round.
        let e = PNNL.entry("Iron Boride (Fe2B)").expect("entry 173");
        assert_eq!(e.number, 173);
        assert_eq!(e.composition, [("B", 0.333333), ("Fe", 0.666667)]);
    }

    #[test]
    fn stainless_304l_is_the_low_carbon_grade() {
        // The report repeats 304 here. UNS S30403 has at most 0.03 wt% C.
        let carbon_in_wt_percent = |name: &str| {
            let atomic_mass = |element: &str| match element {
                "C" => 12.011,
                "Mn" => 54.938,
                "P" => 30.974,
                "S" => 32.06,
                "Si" => 28.085,
                "Cr" => 51.996,
                "Ni" => 58.693,
                "Fe" => 55.845,
                other => panic!("{other} is not in this steel"),
            };
            let e = PNNL.entry(name).unwrap();
            let mass = |only: Option<&str>| -> f64 {
                e.composition
                    .iter()
                    .filter(|(k, _)| only.is_none_or(|o| o == *k))
                    .map(|(k, v)| v * atomic_mass(k))
                    .sum()
            };
            100.0 * mass(Some("C")) / mass(None)
        };
        assert!((carbon_in_wt_percent("Steel, Stainless 304L") - 0.03).abs() < 1e-4);
        assert!((carbon_in_wt_percent("Steel, Stainless 304") - 0.08).abs() < 1e-4);
    }

    #[test]
    fn search_is_case_insensitive_and_substring() {
        let hits = PNNL.search("stainless");
        assert!(hits.contains(&"Steel, Stainless 304"));
        assert!(
            hits.len() > 5,
            "expected several stainless steels: {hits:?}"
        );
        assert_eq!(PNNL.search("STAINLESS"), hits);
        assert!(PNNL.search("no such material anywhere").is_empty());
    }

    #[test]
    fn unknown_names_suggest_alternatives() {
        let err = PNNL.material("Steel, Stainless 999").unwrap_err();
        assert!(err.contains("did you mean"), "unhelpful error: {err}");
        assert!(err.contains("Stainless"), "unhelpful error: {err}");
        let err = PNNL.material("steel 316").unwrap_err();
        assert!(
            err.contains("'Steel, Stainless 316'"),
            "unhelpful error: {err}"
        );
    }

    #[test]
    fn names_that_wrap_in_the_report_are_complete() {
        for (number, end) in [
            (54, "0.3 wt% Cerium doped"),
            (80, "with 95% Li6 Enrichment"),
            (186, "0.10 wt% Strontium doped"),
        ] {
            let e = PNNL.entries().iter().find(|e| e.number == number);
            let name = e.unwrap().name;
            assert!(name.ends_with(end), "entry {number}: {name}");
        }
    }

    #[test]
    fn lithium_doped_sodium_iodide_is_named_after_its_composition() {
        let e = PNNL
            .entry("Sodium Iodide with 0.8 wt% Lithium - 0.10 wt% Thalium doped")
            .expect("entry 321");
        let (mut lithium, mut total) = (0.0, 0.0);
        for (key, atoms) in &e.composition {
            let atomic_mass = match *key {
                "I" => 126.904,
                "Na" => 22.990,
                "Li6" => 6.015,
                "Li7" => 7.016,
                "Tl" => 204.38,
                other => panic!("{other} is not in this crystal"),
            };
            total += atoms * atomic_mass;
            if key.starts_with("Li") {
                lithium += atoms * atomic_mass;
            }
        }
        assert!((100.0 * lithium / total - 0.8).abs() < 0.05);
    }

    #[test]
    fn entry_numbers_are_the_reports_own() {
        // A spot check of the numbering.
        assert_eq!(
            PNNL.entry("A-150 Tissue-Equivalent Plastic")
                .unwrap()
                .number,
            1
        );
        assert_eq!(PNNL.entry("Iron Boride (FeB)").unwrap().number, 174);
    }
}
