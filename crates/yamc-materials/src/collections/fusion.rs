//! The fusion materials collection.
//!
//! The structural, armour, breeder and multiplier materials of fusion
//! blankets and divertors, at their specified compositions, by mass. Where a
//! source gives impurities, a material comes twice: `NAME` with its specified
//! elements only, and `NAME-with-impurities` adding the impurities that decide
//! activation (cobalt, niobium, tantalum, uranium...) at their specified
//! maxima or a heat's analysis. Each entry's `source` says which values are
//! specified targets, which are maxima and which are a heat's analysis, and
//! where they come from.

use super::Collection;

/// The fusion materials, in table order.
pub static FUSION: Collection = Collection::new(
    "fusion",
    "specified compositions of fusion materials; each entry cites its own source",
    "https://github.com/fusion-energy/yamc-and-yani/blob/main/crates/yamc-materials/src/collections/fusion.txt",
    "mass",
    include_str!("fusion.txt"),
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_entry_is_whole_cited_and_builds() {
        assert_eq!(FUSION.entries().len(), 16);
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
        // Activation-deciding impurities are in the -with-impurities alloys
        // only.
        for name in ["316L(N)-IG", "CuCrZr-IG"] {
            let clean = FUSION.material(name).unwrap();
            let impure = FUSION.material(&format!("{name}-with-impurities")).unwrap();
            for nuclide in ["Co59", "Nb93", "Ta181"] {
                assert!(impure.nuclides.contains_key(nuclide), "{name}: {nuclide}");
                assert!(!clean.nuclides.contains_key(nuclide), "{name}: {nuclide}");
            }
        }
    }

    #[test]
    fn impurity_free_entries_are_their_impure_twin_without_impurities() {
        // Every impurity-free entry with a twin keeps the twin's alloying
        // elements, iron or the base metal taking up the balance.
        for e in FUSION.entries() {
            let Some(twin) = FUSION.entry(&format!("{}-with-impurities", e.name)) else {
                continue;
            };
            assert_eq!(e.density, twin.density, "{}", e.name);
            assert!(e.composition.len() < twin.composition.len(), "{}", e.name);
            for (element, fraction) in &e.composition[1..] {
                let theirs = twin.composition.iter().find(|(t, _)| t == element);
                assert!(
                    theirs.is_some_and(|(_, f)| f == fraction),
                    "{}: {element} differs from its twin",
                    e.name
                );
            }
        }
    }

    #[test]
    fn lithium_ceramics_have_the_density_of_their_measured_cells() {
        // Formula units in the unit cell, and its volume in cubic angstrom.
        for (name, units, volume) in [("Li4SiO4", 14.0, 1164.31), ("Li2TiO3", 8.0, 427.01)] {
            let e = FUSION.entry(name).unwrap();
            let atoms = e
                .to_material()
                .unwrap()
                .get_atoms_per_barn_cm()
                .unwrap()
                .values()
                .sum::<f64>();
            let per_formula = if name == "Li4SiO4" { 9.0 } else { 6.0 };
            // One cubic angstrom is 1 barn cm.
            let expected = units * per_formula / volume;
            assert!((atoms / expected - 1.0).abs() < 1e-3, "{name}: {atoms}");
        }
    }

    #[test]
    fn unknown_names_name_the_collection() {
        let err = FUSION.material("Eurofer").unwrap_err();
        assert!(err.contains("fusion") && err.contains("Eurofer97"), "{err}");
    }
}
