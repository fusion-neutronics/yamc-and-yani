//! Every bundled material against a reference that was not made by yamc: its
//! name, its place in the collection, its density and the atoms of each nuclide.
//! See the header of `collections_reference.txt` for where that comes from.

use std::collections::{BTreeMap, HashMap};
use yamc_materials::collections::{libraries, to_material, Conditions, Library};

const REFERENCE: &str = include_str!("collections_reference.txt");

/// The reference is rounded to 6 digits, and the density of a crystal follows
/// the atomic masses, which are not all of the same evaluation.
const DENSITY_TOLERANCE: f64 = 1e-4;
/// Of the atoms of a nuclide, on top of the difference in density.
const NUCLIDE_TOLERANCE: f64 = 1e-3;
/// Of all the atoms in the material: the reports give fractions to 6 decimals.
const FRACTION_TOLERANCE: f64 = 2e-6;

struct Expected {
    name: &'static str,
    conditions: Conditions,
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
        let mut conditions = Conditions::default();
        for (key, value) in pairs(fields[1]) {
            match key {
                "temperature" => conditions.temperature = Some(value),
                "pressure" => conditions.pressure = Some(value),
                "enrichment" => conditions.enrichment = Some(value),
                _ => panic!("unknown condition {key}"),
            }
        }
        for (key, amount) in pairs(fields[3]) {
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
            conditions,
            density: fields[2].parse().unwrap(),
            atoms,
        });
    }
    collections
}

/// What is wrong with yamc's material, if anything.
fn differences(library: &Library, expected: &Expected) -> Vec<String> {
    let made = library
        .lookup(expected.name)
        .map_err(|e| e.to_string())
        .and_then(|entry| to_material(entry, &expected.conditions));
    let material = match made {
        Ok((material, _)) => material,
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
    assert_eq!(libraries().map(|l| l.name).to_vec(), keys);
    for (library, (_, expected)) in libraries().into_iter().zip(&reference) {
        let mut names: Vec<&str> = expected.iter().map(|e| e.name).collect();
        names.dedup(); // some are there at more than one temperature
        let found: Vec<&str> = library.entries().iter().map(|e| e.name.as_str()).collect();
        assert_eq!(found, names);
    }
}

#[test]
fn every_material_has_the_density_and_nuclides_of_the_reference() {
    let mut wrong = Vec::new();
    for (library, (key, expected)) in libraries().into_iter().zip(&reference()) {
        for material in expected {
            for difference in differences(library, material) {
                let at = &material.conditions;
                wrong.push(format!("{key} '{}' {at:?}: {difference}", material.name));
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
