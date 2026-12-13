//! The fusion materials collection.
//!
//! The structural, armour, breeder and multiplier materials of fusion
//! blankets and divertors, at their specified compositions, by mass. The
//! impurities that decide activation (cobalt, niobium, tantalum, uranium...)
//! are at their specified maxima wherever a specification gives them. Each
//! entry's `source` says which values are specified targets, which are maxima
//! and which are a heat's analysis, and where they come from.

use super::Collection;

/// The fusion materials, in table order.
pub static FUSION: Collection = Collection::new(
    "fusion",
    "specified compositions of fusion materials; each entry cites its own source",
    "https://github.com/fusion-neutronics/yamc-and-yani/blob/main/crates/yamc-materials/src/collections/fusion.txt",
    "mass",
    include_str!("fusion.txt"),
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_is_whole_cited_and_builds() {
        assert_eq!(FUSION.entries().len(), 10);
        for e in FUSION.entries() {
            let total: f64 = e.composition.iter().map(|(_, v)| v).sum();
            assert!(
                (total - 1.0).abs() < 1e-6,
                "{}: fractions sum to {total}",
                e.name
            );
            assert!(
                e.source.is_some_and(|s| !s.is_empty()),
                "{}: no source",
                e.name
            );
            let m = e
                .to_material()
                .unwrap_or_else(|err| panic!("{}: {err}", e.name));
            assert!((m.get_mass_density().unwrap() - e.density).abs() < 1e-9 * e.density);
        }
    }

    #[test]
    fn fractions_are_by_mass() {
        // Pb-17Li is 17 atom % lithium, 0.68 % by mass: built from mass
        // fractions it must come back 17 atom %.
        let n = FUSION
            .material("Pb-17Li")
            .unwrap()
            .get_atoms_per_barn_cm()
            .unwrap();
        let li: f64 = ["Li6", "Li7"].iter().map(|k| n[*k]).sum();
        let all: f64 = n.values().sum();
        assert!((li / all - 0.17).abs() < 1e-4, "{}", li / all);
        // Activation-deciding impurities are present in the steels.
        let steel = FUSION.material("316L(N)-IG").unwrap();
        assert!(steel.nuclides.contains_key("Co59") && steel.nuclides.contains_key("Nb93"));
    }

    #[test]
    fn unknown_names_name_the_collection() {
        let err = FUSION.material("Eurofer").unwrap_err();
        assert!(err.contains("fusion") && err.contains("Eurofer97"), "{err}");
    }
}
