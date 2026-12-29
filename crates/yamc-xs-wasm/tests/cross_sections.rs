//! What the page is given, against what the full loader holds. Self-skips
//! without the fixtures (`python3 scripts/fetch_test_fixtures.py`).

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Mutex;

use yamc_materials::Material;
use yamc_nuclide::heating_local::{makes_photons, MT_HEATING, MT_HEATING_LOCAL};
use yamc_nuclide::nuclide::{load_nuclide, Nuclide};
use yamc_nuclide::storage::{set_storage, NativeStorage};
use yamc_nuclide::LoadScope;
use yamc_xs_wasm::CrossSections;

const FILES: [&str; 7] = [
    "version.json",
    "nuclide.arrow",
    "energy.arrow",
    "reactions.arrow",
    "products.arrow",
    "distributions.arrow",
    "fission_photon.arrow",
];

/// The storage backend is process-global, so one test uses it at a time.
static STORAGE: Mutex<()> = Mutex::new(());

/// What transport reads for `names` at 294 K, and a page's session holding
/// their files under `/lib`. `None` when a fixture is not fetched.
fn load(names: &[&str]) -> Option<(Vec<Nuclide>, CrossSections)> {
    set_storage(Box::new(NativeStorage));
    let scope = LoadScope::full().with_temperatures(Some(HashSet::from(["294".to_string()])));
    let dirs: Vec<String> = names
        .iter()
        .map(|n| yamc_test_cache::transport_nuclide(n))
        .collect::<Option<_>>()?;
    let nuclides = dirs
        .iter()
        .map(|d| load_nuclide(d, &scope).expect("load"))
        .collect();
    let page = CrossSections::new();
    for (name, dir) in names.iter().zip(&dirs) {
        for file in FILES {
            if let Ok(bytes) = std::fs::read(Path::new(dir).join(file)) {
                page.add_file(&format!("/lib/{name}.arrow/{file}"), bytes);
            }
        }
    }
    Some((nuclides, page))
}

/// The row is the loader's own to the last bit, on a nuclide with discrete and
/// tabulated photons, one whose fission photons are scaled, and one with none
/// but capture's. The MTs named for the download are the ones that feed it.
#[test]
fn heating_local_is_what_transport_reads() {
    let _lock = STORAGE.lock().unwrap_or_else(|e| e.into_inner());
    for name in ["Fe56", "W184", "U235", "H1"] {
        let Some((nuclides, page)) = load(&[name]) else {
            eprintln!("skipping {name}: fixture not fetched");
            continue;
        };
        let reactions = &nuclides[0].reactions[0];
        let dir = format!("/lib/{name}.arrow");
        let expected = &reactions[&MT_HEATING_LOCAL];
        let curve = page.heating_local(&dir, "294K").unwrap().expect("MT 901");
        assert_eq!(curve.xs, expected.cross_section.as_slice(), "{name}");
        assert_eq!(curve.energy, expected.energy.as_slice(), "{name}");
        let named = page.heating_local_mts(&dir).unwrap();
        assert!(named.contains(&MT_HEATING), "{name}");
        for (mt, _) in reactions.iter().filter(|(_, r)| makes_photons(r)) {
            assert!(named.contains(mt), "{name}: MT {mt} makes photons");
        }
        let mts = page.reaction_mts(&dir, "294K").unwrap();
        assert!(mts.contains(&102) && !mts.contains(&MT_HEATING_LOCAL));
    }
}

/// A material's curves are `Material`'s, heating-local included, whichever
/// nuclides have their photon data in hand.
#[test]
fn a_material_matches_the_one_transport_builds() {
    let _lock = STORAGE.lock().unwrap_or_else(|e| e.into_inner());
    let names = ["Li6", "Li7", "O16"];
    let Some((nuclides, page)) = load(&names) else {
        eprintln!("skipping: fixtures not fetched");
        return;
    };
    let definition = r#"{"elements": [{"name": "Li", "fraction": 2.0}],
        "nuclides": [{"name": "O16", "fraction": 1.0}],
        "density": {"unit": "g/cm3", "value": 2.0}}"#;
    let mut fractions = yamc_nuclide::composition::expand_element("Li", 2.0, "atom").unwrap();
    fractions.insert("O16".to_string(), 1.0);
    let mut material = Material::new(fractions, "atom", "g/cm3", Some(2.0)).unwrap();
    material.set_temperature("294");
    material.nuclide_data = names
        .iter()
        .map(|n| n.to_string())
        .zip(nuclides.into_iter().map(std::sync::Arc::new))
        .collect::<HashMap<_, _>>();
    for mt in [1, 102, 205, MT_HEATING, MT_HEATING_LOCAL] {
        let (xs, energy) = material.macroscopic_cross_section(mt, Some("294")).unwrap();
        let curve = page.macroscopic("/lib", definition, mt, "294K").unwrap();
        assert_eq!(curve.energy, energy, "MT {mt}");
        assert_eq!(curve.xs, xs, "MT {mt}");
    }
    let error = page
        .macroscopic("/lib", definition, 18, "294K")
        .err()
        .unwrap();
    assert!(error.contains("MT 18"), "{error}");
}
