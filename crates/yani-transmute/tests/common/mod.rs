//! Fixtures shared by more than one test binary.

// A test binary of its own uses only some of these.
#![allow(dead_code)]

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

use yamc_materials::Material;
use yamc_nuclide::reaction::Reaction;
use yani::{BranchState, BranchTable, ChainNuclide, ChainReaction};
use yani_transmute::uncertainty::{DataUncertainty, Source as UqSource};
use yani_transmute::{MultigroupSpectrum, TransmuteStep};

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

/// A normalised spectrum with no stated flux error.
pub fn group_spectrum(boundaries: Vec<f64>, masses: Vec<f64>) -> MultigroupSpectrum {
    MultigroupSpectrum {
        boundaries,
        masses,
        flux_error: None,
    }
}

/// `samples` replicas drawn from `sources`, without attribution.
pub fn replicas(samples: usize, seed: u64, sources: Vec<UqSource>) -> DataUncertainty {
    DataUncertainty {
        seed,
        samples: Some(samples),
        sources,
        attribution: false,
        ..Default::default()
    }
}

/// In115's (n,n') grafted to its isomer and its (n,2n) to the ground state at
/// 1.0 with the isomer grafted at 0.0. Every product is stable, so over a
/// short step each density is its production rate times the step.
pub fn indium_chain() -> Arc<HashMap<String, ChainNuclide>> {
    let edge = |kind: &str, target: &str, branching: f64| ChainReaction {
        kind: kind.to_string(),
        target: Some(target.to_string()),
        branching,
        branching_uncertainty: None,
        evaluated_branching: None,
        multiplicity: None,
        q_value: Some(0.0),
    };
    let mut map = HashMap::new();
    map.insert(
        "In115".to_string(),
        stable_nuclide(
            "In115",
            vec![
                edge("(n,n')", "In115_m1", 0.0),
                edge("(n,2n)", "In114", 1.0),
                edge("(n,2n)", "In114_m1", 0.0),
            ],
        ),
    );
    for name in ["In115_m1", "In114", "In114_m1"] {
        map.insert(name.to_string(), stable_nuclide(name, vec![]));
    }
    Arc::new(map)
}

/// Iron at 294 K with its data read from `data`.
pub fn iron_from(data: impl AsRef<Path>) -> Material {
    let mut m = nuclide_material("Fe56");
    m.density = Some(7.87);
    m.set_temperature("294");
    m.read_nuclear_data(
        &HashMap::from([(
            "Fe56".to_string(),
            data.as_ref().to_string_lossy().into_owned(),
        )]),
        None,
    )
    .expect("read Fe56");
    m
}

/// A cm3 of Fe56 at 294 K, or `None` when its data is missing.
pub fn cached_iron() -> Option<Material> {
    let path = yamc_test_cache::nuclide("Fe56")?;
    let mut m = nuclide_material("Fe56");
    m.nuclides.insert("Fe56".to_string(), 8.5e-2);
    m.volume = Some(1.0);
    m.set_temperature("294");
    m.read_nuclear_data(&HashMap::from([("Fe56".to_string(), path)]), None)
        .expect("read Fe56");
    Some(m)
}

/// The group average of a lin-lin tabulation, written out on its own: the
/// trapezoid over the group's end points and every tabulated point between.
pub fn group_average(reaction: &Reaction, lo: f64, hi: f64) -> f64 {
    let mut points = vec![(lo, reaction.cross_section_at(lo).unwrap())];
    for (&e, &xs) in reaction.energy.iter().zip(reaction.cross_section.iter()) {
        if e > lo && e < hi {
            points.push((e, xs));
        }
    }
    points.push((hi, reaction.cross_section_at(hi).unwrap()));
    let integral: f64 = points
        .windows(2)
        .map(|w| 0.5 * (w[0].1 + w[1].1) * (w[1].0 - w[0].0))
        .sum();
    integral / (hi - lo)
}

/// Say that a test needs a fixture that is missing.
pub fn skip(what: &str) {
    eprintln!("skipping: {what} (nuclear-data fixtures missing)");
}

/// A trace of Co60 in 1 cm3.
pub fn cobalt() -> Material {
    let mut m = nuclide_material("Co60");
    m.nuclides.insert("Co60".to_string(), 1.0e-6);
    m.volume = Some(1.0);
    m
}

/// The fixture's chain, to change.
pub fn owned_chain() -> HashMap<String, ChainNuclide> {
    (*loaded().0).clone()
}

thread_local! {
    /// Set by a test on its own thread, so the interrupt reaches only its run.
    static INTERRUPTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Run `f` with Ctrl-C pressed during its first block.
pub fn interrupted<T>(f: impl FnOnce() -> T) -> T {
    yani_transmute::uncertainty::set_interrupt_check(|| INTERRUPTED.with(|c| c.get()));
    INTERRUPTED.with(|c| c.set(true));
    let out = f();
    INTERRUPTED.with(|c| c.set(false));
    out
}
