//! Every bundled material against a reference that was not made by yamc: its
//! name, its place in the collection, its density and the atoms of each nuclide.
//! See the header of `collections_reference.txt` for where that comes from.

use std::collections::{BTreeMap, HashMap};
use yamc_materials::collections::{all, Collection};

const REFERENCE: &str = include_str!("collections_reference.txt");

/// The reports give densities to 3 or more digits, and yamc and the reference
/// round them differently.
const DENSITY_TOLERANCE: f64 = 1e-3;
/// Of the atoms of a nuclide, on top of the difference in density.
const NUCLIDE_TOLERANCE: f64 = 1e-3;
/// Of all the atoms in the material: the reports give fractions to 6 decimals.
const FRACTION_TOLERANCE: f64 = 2e-6;

struct Expected {
    name: &'static str,
    density: f64,
    /// atoms/barn-cm
    atoms: BTreeMap<String, f64>,
}

fn pairs(text: &'static str) -> Vec<(&'static str, f64)> {
    let words: Vec<&str> = text.split_whitespace().collect();
    words
        .chunks(2)
        .map(|pair| (pair[0], pair[1].parse().unwrap()))
        .collect()
}

/// The materials of each collection in the reference, natural elements expanded
/// with the abundances that are given there.
fn reference() -> Vec<(&'static str, Vec<Expected>)> {
    let mut abundance: HashMap<&str, Vec<(&str, f64)>> = HashMap::new();
    let mut collections: Vec<(&str, Vec<Expected>)> = Vec::new();
    for line in REFERENCE.lines().filter(|l| !l.starts_with('#')) {
        if let Some(section) = line.strip_prefix('[').and_then(|l| l.strip_suffix(']')) {
            if section != "abundance" {
                collections.push((section, Vec::new()));
            }
            continue;
        }
        let fields: Vec<&str> = line.split('|').collect();
        let Some((_, materials)) = collections.last_mut() else {
            abundance.insert(fields[0], pairs(fields[1]));
            continue;
        };
        let mut atoms = BTreeMap::new();
        for (key, amount) in pairs(fields[2]) {
            let isotopes = match abundance.get(key) {
                Some(isotopes) => isotopes.clone(),
                None => vec![(key, 1.0)],
            };
            for (nuclide, fraction) in isotopes {
                *atoms.entry(nuclide.to_string()).or_insert(0.0) += amount * fraction;
            }
        }
        materials.push(Expected {
            name: fields[0],
            density: fields[1].parse().unwrap(),
            atoms,
        });
    }
    collections
}

/// What is wrong with yamc's material, if anything.
fn differences(collection: &Collection, expected: &Expected) -> Vec<String> {
    let material = match collection.material(expected.name) {
        Ok(material) => material,
        Err(error) => return vec![error],
    };
    let mut wrong = Vec::new();
    let density = material.get_mass_density().unwrap();
    if (density / expected.density - 1.0).abs() > DENSITY_TOLERANCE {
        wrong.push(format!("{density} g/cm3 and not {}", expected.density));
    }
    let atoms = material.get_atoms_per_barn_cm().unwrap();
    let total: f64 = expected.atoms.values().sum();
    let scale = total / atoms.values().sum::<f64>();
    let mut nuclides: Vec<&String> = atoms.keys().chain(expected.atoms.keys()).collect();
    nuclides.sort();
    nuclides.dedup();
    for nuclide in nuclides {
        let found = scale * atoms.get(nuclide).copied().unwrap_or(0.0);
        let wanted = expected.atoms.get(nuclide).copied().unwrap_or(0.0);
        let tolerance = NUCLIDE_TOLERANCE * wanted + FRACTION_TOLERANCE * total;
        // A nuclide that should not be there is wrong however little there is.
        if (found - wanted).abs() > tolerance || (found > 0.0) != (wanted > 0.0) {
            wrong.push(format!("{nuclide} {found:.4e} and not {wanted:.4e}"));
        }
    }
    wrong
}

#[test]
fn every_collection_has_the_materials_of_the_reference_in_order() {
    let reference = reference();
    let keys: Vec<&str> = reference.iter().map(|(key, _)| *key).collect();
    assert_eq!(all().map(|c| c.key).to_vec(), keys);
    for (collection, (_, expected)) in all().into_iter().zip(&reference) {
        let names: Vec<&str> = expected.iter().map(|e| e.name).collect();
        assert_eq!(collection.names(), names);
    }
}

#[test]
fn every_material_has_the_density_and_nuclides_of_the_reference() {
    let mut wrong = Vec::new();
    for (collection, (key, expected)) in all().into_iter().zip(&reference()) {
        for material in expected {
            for difference in differences(collection, material) {
                wrong.push(format!("{key} '{}': {difference}", material.name));
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} differences:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}
