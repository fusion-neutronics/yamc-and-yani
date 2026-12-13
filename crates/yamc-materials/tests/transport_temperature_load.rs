//! A transport run loads only the temperature it runs at.
//!
//! A material with no temperature runs at the default, 294 K, so loading every
//! temperature the library carries (six for ENDF/B-VIII.1) cost about 800 MB
//! on three ordinary materials, and 2.7 GB with N1S, for data nothing read.
//!
//! In its own test binary because it sets the process-global data
//! configuration. Needs the multi-temperature Fe56 fixture, so it self-skips
//! without it (`scripts/fetch_test_fixtures.py` fetches it).

use std::collections::HashMap;
use yamc_materials::Material;

fn iron(temperature: Option<&str>) -> Material {
    let mut m = Material::new(
        HashMap::from([("Fe56".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.87),
    )
    .expect("Fe56 material");
    if let Some(t) = temperature {
        m.set_temperature(t);
    }
    m
}

fn loaded(m: &Material) -> Vec<String> {
    let mut temps = m.nuclide_data["Fe56"].loaded_temperatures.clone();
    temps.sort();
    temps
}

#[test]
fn a_transport_load_reads_only_the_temperature_it_runs_at() {
    let Some(fe56) = yamc_test_cache::nuclide("Fe56") else {
        eprintln!("a_transport_load_reads_only_the_temperature_it_runs_at: skip (data missing)");
        return;
    };
    yamc_nuclide::config::CONFIG
        .lock()
        .unwrap()
        .set_cross_section("Fe56", Some(&fe56));

    // No temperature: only the 294 K default.
    let mut unset = iron(None);
    unset.ensure_nuclides_loaded_for_transport().unwrap();
    assert_eq!(loaded(&unset), ["294"]);
    assert!(unset.nuclide_data["Fe56"].available_temperatures.len() > 1);
    assert_eq!(unset.try_resolve_temperature(None).unwrap(), "294");

    // A set temperature: that one, as before. The process-wide nuclide cache
    // widens the 294 K entry still held above rather than loading Fe56 twice,
    // so 294 K comes along, but not the rest of the ladder.
    let mut hot = iron(Some("600"));
    hot.ensure_nuclides_loaded_for_transport().unwrap();
    assert!(loaded(&hot).contains(&"600".to_string()));
    assert!(loaded(&hot).len() < hot.nuclide_data["Fe56"].available_temperatures.len());

    // Outside transport, an unset temperature still loads every one, so a
    // query at any of them works.
    let mut query = iron(None);
    query.ensure_nuclides_loaded().unwrap();
    assert_eq!(
        loaded(&query).len(),
        query.nuclide_data["Fe56"].available_temperatures.len()
    );
}
