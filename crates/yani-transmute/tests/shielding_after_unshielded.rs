//! A shielded transmute shields whatever ran before it on the same material.
//!
//! An unshielded call loads each nuclide without MT=1 and MT=2, which only the
//! shielding needs, and keeps it on the material. A shielded call after it
//! reused that copy, found no elastic for the slowing-down solve, and gave the
//! dilute answer with no warning (issue #62).
//!
//! Self-skips when the nuclear-data fixtures are missing.

use std::collections::HashMap;
use std::sync::Arc;

use yamc_materials::Material;
use yani_transmute::{
    transmute_material_shielded, MultigroupSpectrum, Shielding, TransmutationResults, TransmuteStep,
};

/// Thermal, a group holding the 18.8 eV resonance, the rest of the epithermal
/// range, and fast.
const GROUPS: [f64; 5] = [1.0e-5, 0.625, 1.0e2, 1.0e5, 2.0e7];
const MASSES: [f64; 4] = [0.1, 0.3, 0.3, 0.3];
const ABSORBER: &str = "W186";
const CAPTURE: &str = "(n,gamma)";

fn loaded() -> &'static (Arc<HashMap<String, yani::ChainNuclide>>, yani::BranchTable) {
    static LOADED: std::sync::OnceLock<(
        Arc<HashMap<String, yani::ChainNuclide>>,
        yani::BranchTable,
    )> = std::sync::OnceLock::new();
    LOADED.get_or_init(|| {
        let dir = yamc_test_cache::chain_dir()
            .expect("the transmutation chain fixture: run scripts/fetch_test_fixtures.py");
        let (chain, branch) = yani::parse_chain_dir(&dir).expect("parse the chain fixture");
        (Arc::new(chain), branch)
    })
}

/// Tungsten with CONFIG pointed at the fixture, so the driver's own activation
/// load (the narrow one) is what reads it.
fn tungsten(path: &str) -> Material {
    yamc_nuclide::config::CONFIG
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .set_cross_section(ABSORBER, Some(path));
    let mut m = Material::new(
        HashMap::from([(ABSORBER.to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(19.3),
    )
    .expect("W186 material");
    m.set_temperature("294");
    m
}

fn run(material: &mut Material, shielding: Option<&Shielding>) -> TransmutationResults {
    let spectrum = MultigroupSpectrum {
        boundaries: GROUPS.to_vec(),
        masses: MASSES.to_vec(),
        flux_error: None,
    };
    let step = TransmuteStep {
        dt: 86400.0,
        irradiation: Some((0, 1.0e14)),
    };
    let (chain, branch) = loaded();
    transmute_material_shielded(
        material,
        &[spectrum],
        &[step],
        Arc::clone(chain),
        branch,
        Default::default(),
        None,
        shielding,
    )
    .expect("transmute")
}

fn capture_rate(results: &TransmutationResults) -> f64 {
    results
        .get_reaction_rates(0, 0)
        .and_then(|r| r.get(ABSORBER))
        .and_then(|r| r.get(CAPTURE))
        .map(|edges| edges.iter().map(|(_, rate)| rate).sum())
        .expect("the step drove W186 capture")
}

#[test]
fn shielding_after_an_unshielded_call_matches_shielding_first() {
    let Some(path) = yamc_test_cache::nuclide(ABSORBER) else {
        eprintln!("skipping: W186 fixture missing");
        return;
    };
    let shielding = Shielding::new(2.0).expect("a positive chord");

    // The unshielded call has to come first in the process: one shielded call
    // anywhere before it leaves the wider entry in the process-wide cache.
    let mut reused = tungsten(&path);
    let dilute = run(&mut reused, None);
    let after = run(&mut reused, Some(&shielding));
    let first = run(&mut tungsten(&path), Some(&shielding));

    let info = after.shielding_info.get(&0).expect("a shielding report");
    assert!(info.not_shielded.is_empty(), "{:?}", info.not_shielded);
    assert!(info.shielded.iter().any(|n| n == ABSORBER), "{info:?}");
    // The resonance shields itself, so the shielded rate is well below the
    // dilute one, and the order of the calls does not change it.
    assert!(capture_rate(&after) < 0.9 * capture_rate(&dilute));
    assert_eq!(capture_rate(&after), capture_rate(&first));
}
