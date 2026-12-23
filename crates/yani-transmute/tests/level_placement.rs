//! How a run places the product levels a branching source writes as evaluated
//! (`"In118@L3"`) on the isomers of the decay data it was given.
//!
//! Energy and level index go first. The levels of a nuclide neither places go
//! to its isomers nothing claimed, in order, when there are as many of each
//! and the order holds. Anything else is not the ground state: the level stays
//! a product of unknown fate, under its as-evaluated name, which the run's data
//! gaps report.

use std::collections::HashMap;
use std::path::Path;

use endf::radionuclide_production::LevelRoute;
use yani::{ChainNuclide, ChainReaction};
use yani_convert::branching::{write_branching, BranchingRow, StateFacts};

fn nuclide(
    name: &str,
    excitation: Option<f64>,
    level: Option<i64>,
    reactions: Vec<ChainReaction>,
) -> ChainNuclide {
    ChainNuclide {
        name: name.to_string(),
        half_life: Some(100.0),
        half_life_uncertainty: None,
        decay_energy: 1.0e5,
        decay_energy_uncertainty: None,
        decay_evaluated: true,
        excitation_energy: excitation,
        level_index: level,
        decay_energy_components: Default::default(),
        reactions: reactions.into(),
        decays: vec![],
        fission_yields: None,
        sources: Default::default(),
    }
}

/// Sn118 with an (n,p) to In118, and In118's states as `isomers` gives them:
/// `(ordinal, excitation energy in eV, level index)`.
fn chain(dir: &Path, isomers: &[(u32, f64, i64)]) {
    let np = ChainReaction {
        kind: "(n,p)".to_string(),
        target: Some("In118".to_string()),
        branching: 1.0,
        q_value: Some(-4.0e6),
        branching_uncertainty: None,
        evaluated_branching: None,
        multiplicity: None,
    };
    let mut nuclides = vec![
        nuclide("Sn118", None, None, vec![np]),
        nuclide("In118", Some(0.0), Some(0), vec![]),
    ];
    for &(m, energy, level) in isomers {
        nuclides.push(nuclide(
            &format!("In118_m{m}"),
            Some(energy),
            Some(level),
            vec![],
        ));
    }
    let chain: HashMap<String, ChainNuclide> =
        nuclides.into_iter().map(|n| (n.name.clone(), n)).collect();
    yani::export_chain_parts(&chain, dir, Some("test"), "test").expect("chain exports");
}

/// One as-evaluated (n,p) state of Sn118 at `level`, `energy` eV.
fn level_row(level: i64, energy: f64) -> BranchingRow {
    BranchingRow {
        nuclide: "Sn118".to_string(),
        reaction: "(n,p)".to_string(),
        target: endf::radionuclide_production::placeholder(49, 118, level),
        quantity: "cross_section".to_string(),
        energy: vec![1.0e6, 2.0e7],
        values: vec![0.01, 0.02],
        states: vec![StateFacts {
            mt: 103,
            lfs: level,
            lmf: Some(10),
            list_complete: false,
            level_route: LevelRoute::AsEvaluated,
            level_energy: energy,
            level_energy_difference: None,
            match_energy: Some(energy),
            match_half_life: None,
            mf3: None,
        }],
        normalisation: None,
    }
}

/// What a load says about Sn118's (n,p).
struct Loaded {
    chain: HashMap<String, ChainNuclide>,
    /// The targets of the reaction, sorted.
    targets: Vec<String>,
    /// Each branching curve's target with the route that placed it, sorted.
    curves: Vec<(String, String)>,
}

/// Load the chain with TENDL-2017's In118 levels (60 keV level 1, 200 keV
/// level 3) as the branching source.
fn load(dir: &Path) -> Loaded {
    let source = dir.join("tendl");
    write_branching(&[level_row(1, 6.0e4), level_row(3, 2.0e5)], &source).expect("branching");
    let (chain, branch) = yani::parse_chain_parts(
        &dir.join("decay"),
        Some(&dir.join("reactions")),
        None,
        &[("tendl", source.as_path())],
    )
    .expect("the chain loads");
    let mut targets: Vec<String> = chain["Sn118"]
        .reactions
        .iter()
        .filter(|r| r.kind == "(n,p)")
        .filter_map(|r| r.target.clone())
        .collect();
    targets.sort();
    let mut curves: Vec<(String, String)> = branch.curves()["Sn118"]["(n,p)"]
        .iter()
        .map(|c| (c.target.clone(), c.states[0].level_route.clone()))
        .collect();
    curves.sort();
    Loaded {
        chain,
        targets,
        curves,
    }
}

/// UKAEA's decay_2012 has In118's isomers at 100 keV (level 1) and 140 keV
/// (level 2). Neither level is within 3 keV of either, so the two pair with the
/// two in order: level 3 goes to the second isomer, where it was once sent to
/// the ground state.
#[test]
fn levels_no_energy_places_pair_with_the_isomers_in_order() {
    let tmp = tempfile::tempdir().expect("tmp");
    chain(tmp.path(), &[(1, 1.0e5, 1), (2, 1.4e5, 2)]);
    let Loaded {
        chain,
        targets,
        curves,
    } = load(tmp.path());
    assert_eq!(targets, ["In118", "In118_m1", "In118_m2"]);
    assert_eq!(
        curves,
        [
            ("In118_m1".to_string(), "isomer_order".to_string()),
            ("In118_m2".to_string(), "isomer_order".to_string()),
        ]
    );
    assert!(!chain.contains_key("In118@L3"));
    assert!(yani_transmute::data_gaps::ChainGaps::of(&chain)
        .fate_unknown
        .is_empty());
}

/// With only the 100 keV isomer in the decay data, the 60 keV level, nearer
/// it, takes it, and the 200 keV level is left over above it. That is not the
/// ground state, which a level above an isomer can cascade past: it stays
/// `In118@L3`, a product of unknown fate that the data gaps name, with what
/// produces it.
#[test]
fn a_level_left_over_above_an_isomer_is_a_product_of_unknown_fate() {
    let tmp = tempfile::tempdir().expect("tmp");
    chain(tmp.path(), &[(1, 1.0e5, 1)]);
    let Loaded {
        chain,
        targets,
        curves,
    } = load(tmp.path());
    assert_eq!(targets, ["In118", "In118@L3", "In118_m1"]);
    assert_eq!(
        curves,
        [
            ("In118@L3".to_string(), "unresolved".to_string()),
            ("In118_m1".to_string(), "isomer_order".to_string()),
        ]
    );
    let sink = &chain["In118@L3"];
    assert!(!sink.decay_evaluated && sink.half_life.is_none() && sink.reactions.is_empty());
    let gaps = yani_transmute::data_gaps::ChainGaps::of(&chain);
    assert_eq!(gaps.fate_unknown["In118@L3"], ["Sn118 (n,p)"]);
}
