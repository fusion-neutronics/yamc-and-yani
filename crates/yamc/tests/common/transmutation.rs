//! Chains, evaluations and results for the coupled transmutation tests.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use yani::{ChainNuclide, ChainReaction};
use yani_transmute::{Schedule, ScheduleStep, TransmutationResults};

const W186_ENDF: &[u8] = include_bytes!("../../../endf/fixtures/n-074_W_186_mf2_mf32.endf.xz");

/// A stable nuclide with `reactions` and nothing else stated.
pub fn chain_nuclide(name: &str, reactions: Vec<ChainReaction>) -> ChainNuclide {
    ChainNuclide {
        name: name.to_string(),
        half_life: None,
        decay_energy: 0.0,
        reactions: reactions.into(),
        decays: vec![],
        fission_yields: None,
        sources: Default::default(),
        half_life_uncertainty: None,
        decay_energy_uncertainty: None,
        decay_evaluated: true,
        excitation_energy: None,
        level_index: None,
        decay_energy_components: Default::default(),
    }
}

/// W186 captures to a stable W187, and nothing else happens.
pub fn tungsten_capture_chain() -> Arc<HashMap<String, ChainNuclide>> {
    let capture = ChainReaction {
        kind: "(n,gamma)".to_string(),
        target: Some("W187".to_string()),
        branching: 1.0,
        q_value: None,
        branching_uncertainty: None,
        evaluated_branching: None,
        multiplicity: None,
    };
    Arc::new(HashMap::from([
        ("W186".to_string(), chain_nuclide("W186", vec![capture])),
        ("W187".to_string(), chain_nuclide("W187", vec![])),
    ]))
}

/// The chain fixture, or `None` when it is missing.
pub fn chain() -> Option<Arc<HashMap<String, yani::ChainNuclide>>> {
    let dir = yamc_test_cache::chain_dir()?;
    Some(Arc::new(yani::parse_chain_dir(&dir).expect("chain").0))
}

/// The chain fixture's branching table, which carries its (n,X) multiplicities.
pub fn branch() -> Arc<yani::BranchTable> {
    static BRANCH: std::sync::OnceLock<Arc<yani::BranchTable>> = std::sync::OnceLock::new();
    Arc::clone(BRANCH.get_or_init(|| {
        let dir = yamc_test_cache::chain_dir()
            .expect("the transmutation chain fixture: run scripts/fetch_test_fixtures.py");
        Arc::new(
            yani::parse_chain_dir(&dir)
                .expect("parse the chain fixture")
                .1,
        )
    }))
}

/// A copy of the cached W186 directory with the converter's covariance and
/// resonance parameters, under `tmp`.
pub fn w186(tmp: &Path) -> Option<PathBuf> {
    let cached = PathBuf::from(yamc_test_cache::nuclide("W186")?);
    let dir = tmp.join("W186.arrow");
    std::fs::create_dir_all(&dir).expect("mkdir");
    for entry in std::fs::read_dir(&cached).expect("read cached W186") {
        let entry = entry.expect("dir entry");
        if entry.path().is_file() {
            std::fs::copy(entry.path(), dir.join(entry.file_name())).expect("copy section");
        }
    }
    let mut raw = Vec::new();
    lzma_rs::xz_decompress(&mut &W186_ENDF[..], &mut raw).expect("fixture decompresses");
    let text = String::from_utf8(raw).expect("ENDF is text");
    let evaluation = endf::Material::from_str(&text).expect("W186 parses");
    assert!(yamc_convert::covariance::write_covariance(&evaluation, &dir).expect("covariance"));
    assert!(
        yamc_convert::resonance_parameters::write_resonance_parameters(&evaluation, &dir)
            .expect("resonance parameters")
    );
    Some(dir)
}

/// Every step's inventory of material 1.
pub fn inventories(results: &TransmutationResults, steps: usize) -> Vec<HashMap<String, f64>> {
    (1..=steps)
        .map(|i| results.get_material(1, i).expect("step").nuclides.clone())
        .collect()
}

/// Replica `k`'s every-step inventory, as the ensemble holds it.
pub fn replica(
    results: &TransmutationResults,
    k: usize,
    steps: usize,
) -> Vec<HashMap<String, f64>> {
    (1..=steps)
        .map(|i| results.uncertainty_inventories(1, i).expect("replicas")[k].clone())
        .collect()
}

/// A one-second pulse, short enough that W187 is its capture rate times the
/// pulse, so each replica's W187 over the nominal is its capture rate over
/// the nominal one.
pub fn short_pulse() -> Schedule {
    Schedule::new(vec![ScheduleStep {
        rate: 1.0e10,
        dt: 1.0,
        is_pulse: true,
    }])
    .expect("schedule")
}
