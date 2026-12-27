//! Fixtures shared by more than one test binary.

// A test binary of its own uses only some of these.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use yamc_materials::Material;
use yamc_nuclide::reaction::Reaction;
use yani::{BranchState, BranchTable, ChainNuclide, ChainReaction};
use yani_transmute::TransmuteStep;

type Loaded = (Arc<HashMap<String, ChainNuclide>>, BranchTable);

const FE56_ENDF: &[u8] = include_bytes!("../../../endf/fixtures/n-026_Fe_056_trimmed.endf.xz");

/// A copy of the cached Fe56 directory with `covariance.arrow` written into it
/// from the committed ENDF evaluation, or `None` when the nuclear-data
/// fixtures are missing.
pub fn fe56_with_covariance(tmp: &Path) -> Option<PathBuf> {
    let cached = PathBuf::from(yamc_test_cache::nuclide("Fe56")?);
    let dir = tmp.join("Fe56.arrow");
    std::fs::create_dir_all(&dir).expect("mkdir");
    for entry in std::fs::read_dir(&cached).expect("read cached Fe56") {
        let entry = entry.expect("dir entry");
        if entry.path().is_file() {
            std::fs::copy(entry.path(), dir.join(entry.file_name())).expect("copy section");
        }
    }

    let evaluation = tmp.join("fe56.endf");
    let mut raw = Vec::new();
    lzma_rs::xz_decompress(&mut &FE56_ENDF[..], &mut raw).expect("fixture decompresses");
    std::fs::write(&evaluation, raw).expect("write evaluation");
    let material = endf::Material::from_file(&evaluation).expect("Fe56 parses");
    assert!(
        yamc_convert::covariance::write_covariance(&material, &dir).expect("covariance writes"),
        "the fixture must carry MF=33 for this test to mean anything"
    );
    Some(dir)
}

/// The transmutation chain fixture, parsed once per process.
pub fn loaded() -> &'static Loaded {
    static LOADED: OnceLock<Loaded> = OnceLock::new();
    LOADED.get_or_init(|| {
        let dir = yamc_test_cache::chain_dir()
            .expect("the transmutation chain fixture: run scripts/fetch_test_fixtures.py");
        let (chain, branch) = yani::parse_chain_dir(&dir).expect("parse the chain fixture");
        (Arc::new(chain), branch)
    })
}

/// The fixture's decay and reaction chain.
pub fn chain() -> Arc<HashMap<String, ChainNuclide>> {
    Arc::clone(&loaded().0)
}

/// The fixture's energy-dependent branching.
pub fn branch() -> &'static BranchTable {
    &loaded().1
}

/// The fixture's chain with [`clear_stated_uncertainties`] applied, for a test
/// that states the only uncertainty it draws.
pub fn chain_without_uncertainties() -> HashMap<String, ChainNuclide> {
    let mut chain = (*loaded().0).clone();
    clear_stated_uncertainties(&mut chain);
    chain
}

/// Take out every uncertainty the evaluation states.
pub fn clear_stated_uncertainties(chain: &mut HashMap<String, ChainNuclide>) {
    for nuc in chain.values_mut() {
        nuc.half_life_uncertainty = None;
        nuc.decay_energy_uncertainty = None;
        for part in nuc.decay_energy_components.iter_mut().flatten() {
            part.uncertainty = None;
        }
        for mode in nuc.decays.iter_mut() {
            mode.branching_uncertainty = None;
        }
        for rx in Arc::make_mut(&mut nuc.reactions).iter_mut() {
            rx.branching_uncertainty = None;
        }
        for source in Arc::make_mut(&mut nuc.sources).iter_mut() {
            source.uncertainty = None;
        }
        if let Some(set) = nuc.fission_yields.as_mut() {
            for y in Arc::make_mut(set).yields.iter_mut() {
                for evaluated in [y.independent.as_mut(), y.cumulative.as_mut()]
                    .into_iter()
                    .flatten()
                {
                    evaluated.uncertainties.iter_mut().for_each(|u| *u = None);
                }
            }
        }
    }
}

/// A stable nuclide with `reactions` and nothing else stated.
pub fn stable_nuclide(name: &str, reactions: Vec<ChainReaction>) -> ChainNuclide {
    ChainNuclide {
        name: name.to_string(),
        half_life: None,
        half_life_uncertainty: None,
        decay_energy: 0.0,
        decay_energy_uncertainty: None,
        decay_evaluated: true,
        excitation_energy: None,
        level_index: None,
        decay_energy_components: Default::default(),
        reactions: reactions.into(),
        decays: vec![],
        fission_yields: None,
        sources: Default::default(),
    }
}

/// A threshold-free reaction with no products.
pub fn reaction(mt: i32, energy: Vec<f64>, cross_section: Vec<f64>) -> Reaction {
    Reaction {
        cross_section: cross_section.into(),
        threshold_idx: 0,
        energy: energy.into(),
        mt_number: mt,
        q_value: 0.0,
        products: vec![].into(),
        scatter_in_cm: false,
        redundant: false,
    }
}

/// Branching that lists a product's first isomer alone, as an evaluation that
/// leaves the ground state out does.
pub fn isomer_only(mt: i32) -> Arc<[BranchState]> {
    Arc::from(vec![BranchState {
        mt,
        lfs: 1,
        lmf: Some(10),
        list_complete: false,
        level_route: "energy".to_string(),
        level_energy: 0.0,
        level_energy_difference: Some(0.0),
        match_energy: None,
        match_half_life: None,
        mf3_cross_section: None,
    }])
}

/// A material of one nuclide whose density the test sets.
pub fn nuclide_material(nuclide: &str) -> Material {
    let nuclides = HashMap::from([(nuclide.to_string(), 1.0)]);
    Material::new(nuclides, "atom", "sum", None).unwrap()
}

/// `dt` seconds under the first spectrum at `rate`.
pub fn irradiation_step(dt: f64, rate: f64) -> TransmuteStep {
    TransmuteStep {
        dt,
        irradiation: Some((0, rate)),
    }
}

/// `dt` seconds with no flux.
pub fn cooling_step(dt: f64) -> TransmuteStep {
    TransmuteStep {
        dt,
        irradiation: None,
    }
}
