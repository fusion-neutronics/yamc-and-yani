//! The bundled collections of published materials.
//!
//! They are the libraries of the `neutronics-material-maker` crate: [`NMM`],
//! its fusion materials, and [`PNNL`], the Compendium of Material Composition
//! Data for Radiation Transport Modeling (PNNL-15870, Rev. 2). That crate has
//! the compositions and works out the densities. This makes an ordinary
//! [`Material`] of an entry, with yamc's own abundances and atomic masses.

use crate::material::Material;
use std::collections::HashMap;
use yamc_nuclide::composition;

pub use neutronics_material_maker::{libraries, Conditions, Density, Entry, Fraction, Library};
pub use neutronics_material_maker::{NMM, PNNL};

/// `"atom"` or `"mass"`: what the amounts in the entry's composition are.
pub fn fraction_type(entry: &Entry) -> &'static str {
    match entry.fraction {
        Fraction::Atom => "atom",
        Fraction::Weight => "mass",
    }
}

/// The density in g/cm3 of the entry with natural isotopes, or `None` if it
/// needs a temperature or a pressure.
pub fn reference_density(entry: &Entry) -> Option<f64> {
    let material = entry.material(&Conditions::default(), &atomic_mass);
    material.ok().map(|m| m.density)
}

/// A [`Material`] with the name, composition and density of the entry at the
/// given conditions, and a warning if its density is extrapolated.
///
/// Everything else (id, volume, temperature, transmutable) is left at the
/// `Material` default for the caller to set.
pub fn to_material(
    entry: &Entry,
    conditions: &Conditions,
) -> Result<(Material, Option<String>), String> {
    let at = entry
        .material(conditions, &atomic_mass)
        .map_err(|e| e.to_string())?;
    let material = build(entry, &at.composition, at.density, "g/cm3")?;
    Ok((material, at.warning))
}

/// As [`to_material`], at `density` in `units` (any [`Material::new`] unit) in
/// place of the entry's own density, e.g. for a porous form of the material.
pub fn to_material_at_density(
    entry: &Entry,
    enrichment: Option<f64>,
    density: f64,
    units: &str,
) -> Result<Material, String> {
    let composition = match enrichment {
        Some(percent) => entry.enriched(percent).map_err(|e| e.to_string())?,
        None => entry.composition.clone(),
    };
    build(entry, &composition, density, units)
}

fn build(
    entry: &Entry,
    amounts: &[(String, f64)],
    density: f64,
    units: &str,
) -> Result<Material, String> {
    let fraction_type = fraction_type(entry);
    let mut nuclides: HashMap<String, f64> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    // An enrichment of 0 or 100% leaves none of one isotope.
    for (key, amount) in amounts.iter().filter(|(_, amount)| *amount > 0.0) {
        let expanded = if is_nuclide(key) {
            composition::validate_nuclide_name(key)?;
            HashMap::from([(key.clone(), *amount)])
        } else {
            composition::expand_element(key, *amount, fraction_type)?
        };
        let mut names: Vec<&String> = expanded.keys().collect();
        names.sort();
        for name in names {
            if !order.contains(name) {
                order.push(name.clone());
            }
        }
        composition::merge_nuclides(&mut nuclides, &expanded);
    }
    let mut material = Material::new(nuclides, fraction_type, units, Some(density))?;
    material.nuclide_input_order = Some(order);
    material.name = Some(entry.name.clone());
    Ok(material)
}

/// Elements are given by their symbol, which has no digits.
fn is_nuclide(key: &str) -> bool {
    key.contains(|c: char| c.is_ascii_digit())
}

/// The atomic mass in u of a nuclide, or of an element with natural isotopes.
fn atomic_mass(key: &str) -> Option<f64> {
    if is_nuclide(key) {
        return composition::atomic_mass(key).ok();
    }
    let isotopes = composition::expand_element(key, 1.0, "atom").ok()?;
    let mut names: Vec<&String> = isotopes.keys().collect();
    names.sort(); // so that the sum is always rounded the same way
    names
        .into_iter()
        .map(|name| Some(isotopes[name] * composition::atomic_mass(name).ok()?))
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(name: &str, conditions: Conditions) -> Material {
        to_material(NMM.lookup(name).unwrap(), &conditions)
            .unwrap()
            .0
    }

    #[test]
    fn a_coolant_needs_its_conditions_and_a_density_of_your_own_does_not() {
        let helium = NMM.lookup("He").unwrap();
        assert_eq!(reference_density(helium), None);
        let error = to_material(helium, &Conditions::default()).unwrap_err();
        assert!(error.contains("temperature is needed"), "{error}");
        let own = to_material_at_density(helium, None, 5.0, "kg/m3").unwrap();
        assert!((own.get_mass_density().unwrap() - 5e-3).abs() < 1e-12);
        let blanket = Conditions {
            temperature: Some(573.15),
            pressure: Some(8e6),
            ..Default::default()
        };
        // CoolProp 8.2.0 gives 0.00660 g/cm3.
        assert!((at("He", blanket).get_mass_density().unwrap() - 6.60e-3).abs() < 1e-5);
    }

    #[test]
    fn enriching_a_ceramic_keeps_its_number_of_atoms() {
        let enriched = |percent| Conditions {
            enrichment: Some(percent),
            ..Default::default()
        };
        let natural = at("Li4SiO4", Conditions::default());
        let atoms = natural.total_atom_density().unwrap();
        for percent in [0.0, 7.5, 60.0, 100.0] {
            let material = at("Li4SiO4", enriched(percent));
            assert!((material.total_atom_density().unwrap() / atoms - 1.0).abs() < 1e-9);
            let n = material.get_atoms_per_barn_cm().unwrap();
            let li6 = n.get("Li6").copied().unwrap_or(0.0);
            let li7 = n.get("Li7").copied().unwrap_or(0.0);
            assert!((100.0 * li6 / (li6 + li7) - percent).abs() < 1e-9);
        }
        assert!(!at("Li4SiO4", enriched(100.0)).nuclides.contains_key("Li7"));
        assert!(
            at("Li4SiO4", enriched(60.0)).get_mass_density().unwrap()
                < natural.get_mass_density().unwrap()
        );
    }

    #[test]
    fn an_extrapolated_density_comes_with_a_warning() {
        let lead = PNNL.lookup("Lead").unwrap();
        assert!(to_material(lead, &Conditions::default())
            .unwrap()
            .1
            .is_none());
        let hot = Conditions {
            temperature: Some(5000.0),
            ..Default::default()
        };
        assert!(to_material(lead, &hot).unwrap().1.is_none());
        let lead = NMM.lookup("Pb").unwrap();
        assert!(to_material(lead, &hot)
            .unwrap()
            .1
            .unwrap()
            .contains("extrapolated"));
    }
}
