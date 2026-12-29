//! The PNNL compendium collection.
//!
//! Compositions from the *Compendium of Material Composition Data for
//! Radiation Transport Modeling*, PNNL-15870 Rev. 2 (R.J. McConn Jr et al.,
//! Pacific Northwest National Laboratory, 2021):
//! <https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-15870Rev2.pdf>
//!
//! 410 of the report's 411 entries are bundled. Entry 173 "Iron Boride
//! (Fe2B)" is omitted because the report contradicts itself there: the
//! stated formula and molecular weight are Fe2B's, while every composition
//! number in the row describes FeB2.
//!
//! Names are the report's own, verbatim, so an entry can be quoted straight
//! back to it: `"Steel, Stainless 304"` is entry 331.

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
        // 411 in the report, less the self-contradictory Fe2B entry.
        assert_eq!(PNNL.entries().len(), 410);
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
    fn the_self_contradictory_iron_boride_entry_is_absent() {
        // Entry 173 is omitted; entry 174 (FeB) is not.
        assert!(PNNL.entry("Iron Boride (Fe2B)").is_none());
        let feb = PNNL.entry("Iron Boride (FeB)").expect("entry 174 kept");
        assert_eq!(feb.number, 174);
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
    fn entry_numbers_are_the_reports_own() {
        // A spot check that numbering was not renumbered by the omission.
        assert_eq!(
            PNNL.entry("A-150 Tissue-Equivalent Plastic")
                .unwrap()
                .number,
            1
        );
        assert_eq!(PNNL.entry("Iron Boride (FeB)").unwrap().number, 174);
    }
}
