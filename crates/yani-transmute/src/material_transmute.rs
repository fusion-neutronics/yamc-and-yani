use crate::branching_rule::{
    build_lists, measure_unmodelled_mt5, refuse_clipped_or_held, removal_rate,
    unmodelled_mt5_warning, weigh_placeholders, Bound, BranchingChannel, BranchingReport,
    BranchingState, Denominator, DroppedChannel, ListRates, ListRule, Lists, ANYTHING, INELASTIC,
    MT_ANYTHING, MT_INELASTIC,
};
use crate::covariance_fold::{fold_rate_covariance, reachable_mts, FoldSpectrum};
use crate::covariance_sample::Sampler;
use crate::cross_material::CrossMaterial;
use crate::damage::DamageRequest;
use crate::isomer_branching_uncertainty::{
    IsomerCovariance, IsomerIntervalProductions, IsomerRun, IsomerSpectrum,
};
use crate::multigroup::{collapse_with_lists, fold_list, scale_rates, CollapseMemo, Collapsed};
use crate::processing::{Member, Processing};
use crate::results::TransmutationResults;
use crate::screening::ProductScreening;
use crate::self_shielding::{Shielding, ShieldingInfo};
use crate::transmutation_tallies::{PartialRates, ReplicaTallied};
use crate::uncertainty::{
    check_convergence, densities_of, DataUncertainty, Ensemble, Info, BLOCK, MAX_SAMPLES,
};
use crate::{reaction_type_to_mt, ForwardEulerStepper, TransmutationStepper};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::Arc;
use yamc_materials::material::{DensityUnits, Material};
use yamc_nuclide::load_scope::LoadScope;
use yamc_nuclide::nuclide::get_or_load_nuclide;
use yani::{
    per_edge_rates, reaction_loss_rates, BranchTable, ChainNuclide, FissionYieldWeights,
    ReactionRates,
};

mod batch;
mod replicas;
pub use batch::{transmute_materials, TransmuteCase};
use replicas::ReplicaInputs;

/// One spectrum's collapsed rates, fission-yield weights and folded chain.
///
/// The three travel together because they are computed together, once per
/// distinct spectrum, and every step and every replica reads all three.
pub(crate) type PerSpectrum = (
    ReactionRates,
    FissionYieldWeights,
    Arc<HashMap<String, ChainNuclide>>,
);

/// A multigroup neutron spectrum over energy bins.
///
/// `boundaries` are `masses.len() + 1` strictly ascending bin edges (eV);
/// `masses` are the per-group probability mass (shape). Only the shape matters
/// for collapsing cross sections (the per-step `rate` carries the magnitude),
/// so these are normalized by the caller.
#[derive(Clone, Debug)]
pub struct MultigroupSpectrum {
    pub boundaries: Vec<f64>,
    pub masses: Vec<f64>,
    /// The flux's stated error, when the caller knows it.
    ///
    /// Relative rather than absolute, as a per-group standard deviation or a
    /// full covariance, because `masses` is a normalized shape and the pulse
    /// `rate` carries the magnitude, so an absolute error would be in units
    /// this struct does not have. A relative one is invariant under that split
    /// and is what the perturbation multiplies by.
    ///
    /// `None` is the common case and is NOT zero. A spectrum taken from a
    /// published reference set has no stated error, and that has to stay
    /// distinguishable from one measured to be exact.
    pub flux_error: Option<crate::flux_uncertainty::FluxError>,
}

/// One step of a standalone-transmutation timeline.
#[derive(Clone, Debug)]
pub struct TransmuteStep {
    /// Step duration in seconds.
    pub dt: f64,
    /// `Some((spectrum_index, rate))` for an irradiation step, where `rate` is
    /// the total flux magnitude [n/cm^2/s]; `None` for a decay-only step.
    pub irradiation: Option<(usize, f64)>,
}

/// The MTs a transport-free collapse will ask for across a whole chain.
///
/// Three sources, all needed. The chain's own reaction kinds give the transport
/// cross sections the rate collapse folds against. The branching overlay adds
/// the totals its lists split (see [`crate::branching_rule`]), MT=4 among them
/// for `(n,n')`, which has no chain total of its own. And MT=5, which is the
/// `(n,X)` total where the chain carries that reaction and is read for every
/// parent so the share whose residuals it does not model can be reported (see
/// `crate::branching_rule::measure_unmodelled_mt5`).
pub fn activation_mts(
    chain: &HashMap<String, yani::ChainNuclide>,
    branch: &BranchTable,
) -> HashSet<i32> {
    let mut mts = HashSet::new();
    for cn in chain.values() {
        for rxn in cn.reactions.iter() {
            if let Some(mt) = reaction_type_to_mt(&rxn.kind) {
                mts.insert(mt);
            }
        }
    }
    for kinds in branch.curves().values() {
        for kind in kinds.keys() {
            if kind == INELASTIC {
                mts.insert(MT_INELASTIC);
            } else if let Some(mt) = reaction_type_to_mt(kind) {
                mts.insert(mt);
            }
        }
    }
    if !mts.is_empty() {
        mts.insert(MT_ANYTHING);
    }
    mts
}

/// The MTs a transport-free collapse loads: [`activation_mts`], and with a
/// shielding chord the total and elastic the correction needs.
fn collapse_mts(activation: &HashSet<i32>, shielding: Option<&Shielding>) -> HashSet<i32> {
    let mut mts = activation.clone();
    if shielding.is_some() {
        mts.insert(1);
        mts.insert(2);
    }
    mts
}

/// Transmute a material over a timeline of per-step multigroup spectra.
///
/// Performs standalone transmutation without re-running transport. Each
/// irradiation step references one of `spectra` (the spectrum shape) and a
/// `rate` (the total flux magnitude); reaction rates are collapsed once per
/// distinct spectrum from the initial material and scaled by `rate` per step.
/// A self-shielded step after the first collapses again at the composition it
/// starts from, since the shielding depends on it.
/// Decay-only steps (`irradiation = None`) just let the material decay.
///
/// # Arguments
/// * `material` - Material to transmute. The cross sections this needs are
///   loaded INTO it, so a second call finds them already there and does no
///   Arrow decoding at all; the composition is not touched. Call
///   [`Material::release_nuclear_data`] to give the memory back, which a sweep
///   over thousands of distinct compositions should do.
/// * `spectra` - Distinct multigroup spectra referenced by the steps
/// * `steps` - The irradiation/cooling timeline
/// * `chain` - Parsed transmutation chain data
///
/// # Returns
/// [`TransmutationResults`], the same type the coupled path returns, keyed by
/// the material's own `material_id` (0 when it has none). Index 0 of its
/// materials is the initial composition and index `i` is the state after step
/// `i - 1`, so it carries one entry more than there are steps. It also carries
/// the per-edge reaction rates each step was solved with, which the solve
/// computes to build the burnup matrix.
///
/// `uncertainty` asks for nuclear-data uncertainty on the inventory, from the
/// MF=33 activation cross-section covariance. `None` is the
/// default path: no covariance is read, nothing is folded or factorized, the
/// step loop runs once, and the result is bit-identical to a build without any
/// of it.
#[allow(clippy::too_many_arguments)]
pub fn transmute_material(
    material: &mut Material,
    spectra: &[MultigroupSpectrum],
    steps: &[TransmuteStep],
    chain: Arc<HashMap<String, yani::ChainNuclide>>,
    branch: &BranchTable,
    parts: yani::ChainParts,
    uncertainty: Option<&DataUncertainty>,
) -> Result<TransmutationResults, Box<dyn std::error::Error>> {
    transmute_material_shielded(
        material,
        spectra,
        steps,
        chain,
        branch,
        parts,
        uncertainty,
        None,
    )
}

/// As [`transmute_material`], optionally correcting the collapse for resonance
/// self-shielding.
///
/// `shielding` of `None` is [`transmute_material`] exactly: no flux shape is
/// built, MT=1 and MT=2 are not read, and the inventories are bit-identical to
/// a build without [`crate::self_shielding`].
#[allow(clippy::too_many_arguments)]
pub fn transmute_material_shielded(
    material: &mut Material,
    spectra: &[MultigroupSpectrum],
    steps: &[TransmuteStep],
    chain: Arc<HashMap<String, yani::ChainNuclide>>,
    branch: &BranchTable,
    parts: yani::ChainParts,
    uncertainty: Option<&DataUncertainty>,
    shielding: Option<&Shielding>,
) -> Result<TransmutationResults, Box<dyn std::error::Error>> {
    transmute_materials(
        vec![TransmuteCase {
            material,
            spectra: spectra.to_vec(),
            steps: steps.to_vec(),
            shielding: shielding.copied(),
            product_threshold: crate::DEFAULT_PRODUCT_THRESHOLD,
        }],
        chain,
        branch,
        parts,
        uncertainty,
        None,
        None,
    )
}

/// The libraries a solve read, as [`TransmutationResults::data_releases`]
/// records them: the transmutation sources its chain was built from (the
/// decay data, the reactions and fission yields where `parts` says the chain
/// has them, and each of `branch`'s branching sources), and the releases
/// `files`, the nuclide data the solve loaded, lie in.
///
/// The chain's sources are read from the settings in force, which are what it
/// was loaded from, as [`TransmutationResults::set_chain`] names its decay
/// data. The process records every library it has read
/// (`yamc_nuclide::url_cache::data_releases`), so this leaves out the ones an
/// earlier solve read and this one did not.
pub fn data_releases_read(
    parts: yani::ChainParts,
    branch: &BranchTable,
    files: &[std::path::PathBuf],
) -> BTreeMap<String, yamc_nuclide::storage::release::DataRelease> {
    // Owned, so the settings are not held locked while the releases are read.
    let mut subsections: Vec<(String, &str)> = Vec::new();
    {
        let config = yamc_nuclide::config::Config::global();
        if let Some(decay) = &config.transmutation_decay_data {
            subsections.push((decay.clone(), "decay"));
        }
        if parts.reactions
            && let Some(source) = config.transmutation_reactions.source()
        {
            subsections.push((source.to_string(), "reactions"));
        }
        if parts.fission_yields
            && let Some(source) = config.transmutation_fission_yields.source()
        {
            subsections.push((source.to_string(), "fission_yields"));
        }
    }
    for source in branch.sources() {
        subsections.push((source.name.clone(), "branching"));
    }
    let subsections: Vec<(&str, &str)> = subsections
        .iter()
        .map(|(source, subsection)| (source.as_str(), *subsection))
        .collect();
    yamc_nuclide::url_cache::data_releases_read(&subsections, files)
}

/// The spectra and steps of one material, checked before anything is loaded.
fn validate_case(
    spectra: &[MultigroupSpectrum],
    steps: &[TransmuteStep],
) -> Result<(), Box<dyn std::error::Error>> {
    for (i, s) in spectra.iter().enumerate() {
        if s.boundaries.len() != s.masses.len() + 1 {
            return Err(format!(
                "spectrum {i}: boundaries ({}) must be one longer than masses ({})",
                s.boundaries.len(),
                s.masses.len()
            )
            .into());
        }
        // Before the ascending check below, which a NaN passes: every
        // comparison against a NaN is false. A NaN boundary reaching the
        // collapse gives a NaN group average and an inventory of NaNs, with no
        // error anywhere along the way. `Histogram::new` refuses one at the
        // Python boundary too; this is the guard for the Rust entry point, and
        // it is also what leaves the collapse's point set a function of an
        // ascending grid alone.
        if let Some(bad) = s.boundaries.iter().position(|e| !e.is_finite()) {
            return Err(format!(
                "spectrum {i}: boundary {bad} is {}, not a finite energy",
                s.boundaries[bad]
            )
            .into());
        }
        if let Some(bad) = s.boundaries.windows(2).position(|w| w[1] <= w[0]) {
            return Err(format!(
                "spectrum {i}: boundaries must ascend strictly, but boundary {bad} is {} and \
                 boundary {} is {}",
                s.boundaries[bad],
                bad + 1,
                s.boundaries[bad + 1]
            )
            .into());
        }
        if s.masses.iter().any(|&m| !m.is_finite() || m < 0.0) {
            return Err(format!("spectrum {i}: masses must be finite and non-negative").into());
        }
        // A flux error that does not line up with the bins would be truncated
        // to the shorter of the two where the deviates meet the per-group
        // rates, silently leaving bins exact or dropping entries.
        if let Some(error) = &s.flux_error {
            if error.len() != s.masses.len() {
                return Err(format!(
                    "spectrum {i}: the flux error describes {} bins but the spectrum has {}",
                    error.len(),
                    s.masses.len()
                )
                .into());
            }
            if let crate::flux_uncertainty::FluxError::RelativeStandardDeviation(sigma) = error {
                crate::flux_uncertainty::check_standard_deviation(sigma)
                    .map_err(|e| format!("spectrum {i}: {e}"))?;
            }
        }
    }
    for (i, st) in steps.iter().enumerate() {
        if st.dt < 0.0 {
            return Err(format!("step {i}: dt = {} is negative", st.dt).into());
        }
        if let Some((idx, rate)) = st.irradiation {
            if idx >= spectra.len() {
                return Err(format!(
                    "step {i}: spectrum index {idx} out of range ({} spectra)",
                    spectra.len()
                )
                .into());
            }
            crate::check_pulse_rate(rate).map_err(|e| format!("step {i}: {e}"))?;
        }
    }
    Ok(())
}

/// Whether two schedules step through the same durations and irradiate on the
/// same steps, so their materials can be solved as one batch.
fn same_timeline(a: &[TransmuteStep], b: &[TransmuteStep]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.dt == y.dt && x.irradiation.is_some() == y.irradiation.is_some())
}

/// Materials `processing` solves together step by step must step through the
/// same durations and irradiate on the same steps. The rates and spectra are
/// each material's own.
fn check_same_timeline(first: &[TransmuteStep], other: &[TransmuteStep]) -> Result<(), String> {
    if first.len() != other.len() {
        return Err(format!(
            "its schedule has {} steps and the first material's has {}; materials \
             solved with processing must share one timeline",
            other.len(),
            first.len()
        ));
    }
    for (i, (a, b)) in first.iter().zip(other).enumerate() {
        if a.dt != b.dt {
            return Err(format!(
                "step {i} lasts {} s and the first material's lasts {} s; materials \
                 solved with processing must share one timeline",
                b.dt, a.dt
            ));
        }
        if a.irradiation.is_some() != b.irradiation.is_some() {
            let what = |st: &TransmuteStep| {
                if st.irradiation.is_some() {
                    "an irradiation"
                } else {
                    "a cooldown"
                }
            };
            return Err(format!(
                "step {i} is {} and the first material's is {}; materials solved with \
                 processing must irradiate on the same steps",
                what(b),
                what(a)
            ));
        }
    }
    Ok(())
}

/// Warn, once per process, when an irradiated material holds Li6 and the
/// reaction network gives Li6 no triton channel, so the lithium breeds no
/// tritium whatever the cross sections say. TENDL-2025's network is the known
/// case. Read off the network rather than its name, so a library with the same
/// gap is caught too; Li6 rather than Li7, whose tritium even ENDF/B-VIII.1's
/// network carries only as a light product.
fn warn_lithium_breeds_nothing(
    material: &Material,
    steps: &[TransmuteStep],
    chain: &HashMap<String, ChainNuclide>,
) {
    static WARNED: std::sync::Once = std::sync::Once::new();
    if lithium_breeds_nothing(material, steps, chain) {
        WARNED.call_once(|| {
            yamc_nuclide::output::warn(
                "the transmutation_reactions network gives Li6 no triton channel, so \
                 the lithium in this run breeds no tritium (tendl-2025's has none below \
                 30 MeV). For a breeder, blanket or lithium-bearing shield, set \
                 transmutation_reactions to another library, e.g. \"endf-b8.1\".",
            )
        });
    }
}

fn lithium_breeds_nothing(
    material: &Material,
    steps: &[TransmuteStep],
    chain: &HashMap<String, ChainNuclide>,
) -> bool {
    steps.iter().any(|st| st.irradiation.is_some())
        && material.nuclides.get("Li6").is_some_and(|&n| n > 0.0)
        && chain.get("Li6").is_none_or(|li6| {
            !li6.reactions
                .iter()
                .any(|r| r.kind.starts_with("(n,") && r.kind.ends_with("t)"))
        })
}

/// A chain that can drive none of this material's nuclides.
///
/// Every reaction it holds has a parent the material does not contain, so the
/// irradiation produces nothing and the schedule solves to the composition it
/// started with. That is a silent zero: no step fails, no rate is negative,
/// and the mistake surfaces only as a decay heat of exactly zero much later,
/// which names neither the chain nor what it was built for.
///
/// It happens whenever chains are scoped per material and two of them share a
/// path, since the second conversion replaces the first and leaves a directory
/// whose name still says otherwise. The manifest records the parents each
/// subsection covers; this is the check that acts on them.
///
/// Stronger than the membership check in `preload_activation_data`, which asks
/// whether any of the material's nuclides appear in the chain at all.
/// Appearing is not enough: a nuclide can be in the chain purely as somebody
/// else's product, carrying no reactions of its own, and a material made only
/// of those is exactly as undrivable as one that is absent. The two guards are
/// kept separate because that one must also cover the decay-only path, where
/// having no reactions is not a fault.
///
/// Only when something is actually irradiated. A decay-only schedule drives no
/// reactions by construction, and a chain holding none of this material's
/// parents is the right chain for it.
fn check_chain_drives(
    material: &Material,
    steps: &[TransmuteStep],
    chain: &HashMap<String, ChainNuclide>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !steps.iter().any(|st| st.irradiation.is_some()) {
        return Ok(());
    }
    let has_reactions = |name: &String| chain.get(name).is_some_and(|cn| !cn.reactions.is_empty());
    // Already sorted by `get_nuclides`, which the message relies on.
    let held = material.get_nuclides();
    if held.iter().any(has_reactions) {
        return Ok(());
    }
    let mut parents: Vec<&str> = chain
        .values()
        .filter(|cn| !cn.reactions.is_empty())
        .map(|cn| cn.name.as_str())
        .collect();
    parents.sort_unstable();
    let covers = if parents.is_empty() {
        "nothing".to_string()
    } else {
        parents.join(" ")
    };
    Err(format!(
        "this chain drives none of the material's nuclides, so the irradiation would \
         produce nothing and every step would return the starting composition.\n  \
         material holds: {}\n  chain has reactions for: {covers}\n\
         A chain is scoped to the nuclides it was built from, so build one for this \
         material rather than reusing one built for another.",
        held.join(" "),
    )
    .into())
}

/// Refuse to irradiate a material when its own nuclides have no neutron cross
/// sections to be found.
///
/// The products are another matter: a library may legitimately not publish
/// some of them, and a product with no data still decays. But the composition
/// with no cross sections cannot activate at all, and with no library
/// configured the solve would return pure decay of an unirradiated material,
/// zero activity, without a word. Only the chain's reactive nuclides count,
/// since nothing reads the cross sections of the others, and only when a step
/// irradiates.
fn check_cross_sections_found(
    material: &Material,
    steps: &[TransmuteStep],
    chain: &HashMap<String, ChainNuclide>,
) -> Result<(), Box<dyn std::error::Error>> {
    if !steps.iter().any(|st| st.irradiation.is_some()) {
        return Ok(());
    }
    let cfg = yamc_nuclide::config::CONFIG
        .lock()
        .unwrap_or_else(|p| p.into_inner());
    let mut missing: Vec<&str> = material
        .nuclides
        .keys()
        .filter(|n| chain.get(*n).is_some_and(|cn| !cn.reactions.is_empty()))
        .filter(|n| !material.nuclide_data.contains_key(*n))
        .filter(|n| cfg.get_cross_section(n).is_none())
        .map(String::as_str)
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    missing.sort_unstable();
    Err(cfg.missing_cross_sections(&missing).into())
}

/// Everything a collapse reads, so two materials with equal keys collapse to
/// identical rates, fission-yield weights, folded chain and shielding report.
///
/// The composition is in it although a dilute collapse does not read the
/// densities for the rates themselves: the report's would-shield indicator
/// does, and a shielded collapse depends on them outright. The loaded data is
/// compared by identity, so two materials share only when they hold the same
/// decoded nuclides, which the shared cache makes the normal case.
#[derive(PartialEq, Eq, Hash)]
struct CollapseKey {
    boundaries: Vec<u64>,
    masses: Vec<u64>,
    flux_error: Option<Vec<u64>>,
    temperature: String,
    composition: Vec<(String, u64)>,
    data: Vec<(String, usize)>,
    chord: Option<u64>,
}

impl CollapseKey {
    fn new(material: &Material, s: &MultigroupSpectrum, shielding: Option<&Shielding>) -> Self {
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<u64>>();
        let mut composition: Vec<(String, u64)> = material
            .nuclides
            .iter()
            .map(|(n, d)| (n.clone(), d.to_bits()))
            .collect();
        composition.sort_unstable();
        let mut data: Vec<(String, usize)> = material
            .nuclide_data
            .iter()
            .map(|(n, nd)| (n.clone(), Arc::as_ptr(nd) as usize))
            .collect();
        data.sort_unstable();
        CollapseKey {
            boundaries: bits(&s.boundaries),
            masses: bits(&s.masses),
            flux_error: s.flux_error.as_ref().map(|e| e.key_bits()),
            temperature: material.temperature().to_string(),
            composition,
            data,
            chord: shielding.map(|sh| sh.chord_cm.to_bits()),
        }
    }
}

/// One collapse: the rates, yield weights and folded chain for one spectrum
/// against one material, and what the shielding did.
fn collapse_one(
    material: &Material,
    s: &MultigroupSpectrum,
    chain: &Arc<HashMap<String, ChainNuclide>>,
    lists: &Lists,
    activation: &HashSet<i32>,
    shielding: Option<&Shielding>,
    memo: Option<&CollapseMemo>,
) -> Result<(PerSpectrum, ShieldingInfo, BranchingReport), Box<dyn std::error::Error>> {
    // Where an evaluation ends the cross section is unknown, and the fold
    // treats it as zero. A sliver of flux there is a rounding matter; more
    // than that and every rate on the nuclide would be understated by data
    // that does not exist, so the run stops and says which nuclide and how
    // much rather than answering as if it knew. The top is over the MTs a
    // collapse loads and not over whatever the material holds: an
    // uncertainty run also holds the partials an NC derivation names
    // (`ensure_derivations_loaded`), and the global cache can hand a later
    // run that wider entry, so a top over every held reaction would let the
    // same spectrum be refused or accepted by what was loaded before.
    let mts = collapse_mts(activation, shielding);
    let above =
        crate::multigroup::spectrum_above_evaluation(material, &s.masses, &s.boundaries, &mts);
    if let Some((name, top, fraction)) = above
        .iter()
        .find(|(_, _, fraction)| *fraction > crate::multigroup::ABOVE_EVALUATION_TOLERANCE)
    {
        return Err(format!(
            "{:.3}% of the spectrum lies above {top:.4e} eV, the last energy point in \
             {name}'s evaluation. No cross section exists there, so the rates on {name} \
             would be understated by that share. Cut the spectrum at the evaluation's \
             top energy, or use a library evaluated to higher energy.",
            fraction * 100.0
        )
        .into());
    }
    Ok(collapse_and_fold(
        material, s, chain, lists, shielding, memo,
    )?)
}

/// What one material's step solve produces.
struct CaseOutcome {
    /// The state after each step.
    states: Vec<Material>,
    /// The per-edge rates each step was solved with, and the rate reactions
    /// removed each nuclide at.
    rates: Vec<(yani::EdgeRates, HashMap<String, f64>)>,
    /// The perturbed ensemble and its report, when uncertainty was asked for.
    uncertainty: Option<(Ensemble, Info)>,
    /// Per step, its own collapse when the step re-collapsed: a shielded
    /// step that starts from a composition the schedule has changed.
    collapses: Vec<Option<StepCollapse>>,
}

/// One material's inputs to the uncertainty replicas, in its own indexing.
struct Replicas<'a> {
    spectra: Vec<MultigroupSpectrum>,
    steps: Vec<TransmuteStep>,
    per_spectrum: Vec<PerSpectrum>,
    /// The spectrum each of `per_spectrum` was collapsed from, which keys
    /// that spectrum's own random draws.
    draw_spectrum: Vec<usize>,
    /// The composition each of `per_spectrum` was shielded at, `None` for
    /// the starting composition.
    composition: Vec<Option<Material>>,
    request: &'a DataUncertainty,
    shielding: Option<&'a Shielding>,
    /// The branching lists the nominal fold applied, which a flux replica
    /// re-folds under its own perturbation.
    lists: &'a Lists,
    /// The run's cross-material covariance, over every material.
    cross: &'a CrossMaterial,
    /// The MF=40 covariance placed on `lists`, when the isomer source is on.
    isomer: Option<&'a IsomerCovariance>,
    /// What moves the material's damage energy, when displacement damage
    /// was asked for.
    damage: Option<crate::damage::ReplicaDamage<'a>>,
    /// The run's nuclides loaded whole whose fields are widened to every
    /// partial their total sums, which a shielded collapse's replicas perturb
    /// point by point ([`crate::shielded_replicas`]); empty on a run that
    /// shields no material.
    partials: &'a crate::covariance_fold::WholeNuclides,
    /// The material as specified, when any of its composition is a range.
    ranged: Option<&'a Material>,
}

/// What a shielded case needs to collapse a step at the composition the step
/// starts from: the shielding mixture, and so every shielded rate, moves as
/// the irradiation changes the composition.
struct Recollapse<'a> {
    /// The spectra, indexed as the shared collapses.
    spectra: &'a [MultigroupSpectrum],
    lists: &'a Lists,
    activation: &'a HashSet<i32>,
    shielding: &'a Shielding,
}

/// A step's own collapse, at the composition it started from.
struct StepCollapse {
    collapse: PerSpectrum,
    info: ShieldingInfo,
    report: Arc<BranchingReport>,
    /// The composition, with the material's data.
    composition: Material,
}

/// One material's timeline, stepped from `initial` with steps whose spectrum
/// indices point into the shared `per_spectrum`.
///
/// `edges` asks for each step's per-edge rates; the screening reads only the
/// states, so it does not pay for them.
#[allow(clippy::too_many_arguments)]
fn solve_case(
    initial: &Material,
    steps: &[TransmuteStep],
    per_spectrum: &[PerSpectrum],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    parts: yani::ChainParts,
    replicas: Option<Replicas<'_>>,
    recollapse: Option<&Recollapse<'_>>,
    edges: bool,
) -> Result<CaseOutcome, Box<dyn std::error::Error>> {
    let stepper = ForwardEulerStepper;
    let no_fission: FissionYieldWeights = HashMap::new();
    let mut current_material = initial.clone();
    let mut states = Vec::with_capacity(steps.len());
    let mut edge_rates = Vec::with_capacity(steps.len());
    let mut collapses: Vec<Option<StepCollapse>> = Vec::with_capacity(steps.len());
    for (k, st) in steps.iter().enumerate() {
        // A shielded step after the first starts from a composition the
        // schedule has changed, and the shielding mixture with it, so it
        // collapses at that composition. The memo holds one composition's
        // collapses, so none is shared here.
        let own = match (recollapse, st.irradiation) {
            (Some(r), Some((idx, _))) if k > 0 => {
                let mut at = current_material.clone();
                at.nuclide_data = initial.nuclide_data.clone();
                let (collapse, info, report) = collapse_one(
                    &at,
                    &r.spectra[idx],
                    chain,
                    r.lists,
                    r.activation,
                    Some(r.shielding),
                    None,
                )?;
                Some(StepCollapse {
                    collapse,
                    info,
                    report: Arc::new(report),
                    composition: at,
                })
            }
            _ => None,
        };
        // The fission-yield weights are a normalized shape, so `scale_rates`
        // (which carries the magnitude) leaves them correct as they are.
        let (step_rates, step_weights, step_chain) = match (st.irradiation, &own) {
            (Some((_, rate)), Some(o)) => (
                scale_rates(&o.collapse.0, rate),
                &o.collapse.1,
                &o.collapse.2,
            ),
            (Some((idx, rate)), None) => (
                scale_rates(&per_spectrum[idx].0, rate),
                &per_spectrum[idx].1,
                &per_spectrum[idx].2,
            ),
            // Decay-only step: no reaction rates, so the base chain suffices
            // and no fission rate can demand a fold.
            (None, _) => (HashMap::new(), &no_fission, chain),
        };
        current_material = stepper.step(
            &current_material,
            step_chain,
            &step_rates,
            step_weights,
            parts,
            st.dt,
        )?;
        // The per-edge rates are the matrix's own products, which the solve
        // computes to build the burnup matrix. Taken from the same chain
        // and rates the step was solved with, isomeric overlay included, so
        // a decay-only step records an empty map.
        if edges {
            edge_rates.push((
                per_edge_rates(step_chain, &step_rates),
                reaction_loss_rates(step_chain, &step_rates),
            ));
        }
        states.push(current_material.clone());
        collapses.push(own);
    }

    // A re-collapsed step's replicas perturb its own collapse: appended in
    // step order, under the spectrum it was collapsed from, at the
    // composition it was collapsed at.
    let replicas = replicas.map(|mut r| {
        for (k, own) in collapses.iter().enumerate() {
            let (Some(own), Some((i, rate))) = (own, r.steps[k].irradiation) else {
                continue;
            };
            let spectrum = r.spectra[i].clone();
            if let Some(d) = r.damage.as_mut() {
                d.per_group.extend(crate::damage::per_group_rates(
                    &own.composition,
                    std::slice::from_ref(&spectrum),
                    r.shielding,
                ));
            }
            r.steps[k].irradiation = Some((r.per_spectrum.len(), rate));
            r.per_spectrum.push(own.collapse.clone());
            r.spectra.push(spectrum);
            r.draw_spectrum.push(r.draw_spectrum[i]);
            r.composition.push(Some(own.composition.clone()));
        }
        r
    });
    let uncertainty = replicas
        .map(|r| {
            let composition: Vec<&Material> = r
                .composition
                .iter()
                .map(|m| m.as_ref().unwrap_or(initial))
                .collect();
            ReplicaInputs {
                initial,
                spectra: &r.spectra,
                steps: &r.steps,
                per_spectrum: &r.per_spectrum,
                draw_spectrum: &r.draw_spectrum,
                composition: &composition,
                chain,
                parts,
                stepper: &stepper,
                request: r.request,
                shielding: r.shielding,
                lists: r.lists,
                isomer: r.isomer,
                statistical: None,
                transport_isomer: None,
                cross: r.cross,
                damage: r.damage.as_ref(),
                partials: r.partials,
                ranged: r.ranged,
            }
            .run()
        })
        .transpose()?;
    Ok(CaseOutcome {
        states,
        rates: edge_rates,
        uncertainty,
        collapses,
    })
}

/// Every case's timeline, and the receivers', stepped together under
/// `processing`: step by step rather than material by material, since a
/// transfer couples the materials it links within each step.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn solve_processed(
    initial: &[Material],
    receivers: &[Material],
    ids: &[u32],
    steps: &[Vec<TransmuteStep>],
    per_spectrum: &[PerSpectrum],
    recollapse: &[Option<Recollapse<'_>>],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    parts: yani::ChainParts,
    processing: &Processing,
) -> Result<(Vec<CaseOutcome>, Vec<Vec<Material>>), Box<dyn std::error::Error>> {
    let no_rates: ReactionRates = HashMap::new();
    let no_fission: FissionYieldWeights = HashMap::new();
    let mut current: Vec<Material> = initial.iter().chain(receivers).cloned().collect();
    let member_ids: Vec<u32> = ids
        .iter()
        .copied()
        .chain(receivers.iter().map(|m| m.get_material_id().unwrap_or(0)))
        .collect();
    let mut outcomes: Vec<CaseOutcome> = initial
        .iter()
        .map(|_| CaseOutcome {
            states: Vec::new(),
            rates: Vec::new(),
            uncertainty: None,
            collapses: Vec::new(),
        })
        .collect();
    let mut receiver_states: Vec<Vec<Material>> = receivers.iter().map(|_| Vec::new()).collect();
    let mut t0 = 0.0;
    for k in 0..steps.first().map_or(0, Vec::len) {
        let dt = steps[0][k].dt;
        // As in `solve_case`: a shielded step after the first collapses at
        // the composition its material starts the step from.
        let mut own: Vec<Option<StepCollapse>> = Vec::with_capacity(steps.len());
        for (c, s) in steps.iter().enumerate() {
            own.push(match (&recollapse[c], s[k].irradiation) {
                (Some(r), Some((idx, _))) if k > 0 => {
                    let mut at = current[c].clone();
                    at.nuclide_data = initial[c].nuclide_data.clone();
                    let (collapse, info, report) = collapse_one(
                        &at,
                        &r.spectra[idx],
                        chain,
                        r.lists,
                        r.activation,
                        Some(r.shielding),
                        None,
                    )
                    .map_err(|e| format!("material {}: {e}", member_ids[c]))?;
                    Some(StepCollapse {
                        collapse,
                        info,
                        report: Arc::new(report),
                        composition: at,
                    })
                }
                _ => None,
            });
        }
        let per_case: Vec<(
            ReactionRates,
            &FissionYieldWeights,
            &Arc<HashMap<String, ChainNuclide>>,
        )> = steps
            .iter()
            .zip(&own)
            .map(|(s, own)| match (s[k].irradiation, own) {
                (Some((_, rate)), Some(o)) => (
                    scale_rates(&o.collapse.0, rate),
                    &o.collapse.1,
                    &o.collapse.2,
                ),
                (Some((idx, rate)), None) => (
                    scale_rates(&per_spectrum[idx].0, rate),
                    &per_spectrum[idx].1,
                    &per_spectrum[idx].2,
                ),
                (None, _) => (HashMap::new(), &no_fission, chain),
            })
            .collect();
        let members: Vec<Member<'_>> = current
            .iter()
            .enumerate()
            .map(|(i, material)| {
                let (rates, fy_weights, chain) = per_case
                    .get(i)
                    .map_or((&no_rates, &no_fission, chain), |(r, f, c)| (r, *f, *c));
                Member {
                    id: member_ids[i],
                    material,
                    chain,
                    rates,
                    fy_weights,
                }
            })
            .collect();
        let next: Vec<Material> = processing
            .step(&members, k, t0, dt, parts)
            .into_iter()
            .zip(&member_ids)
            .map(|(r, id)| r.map_err(|e| format!("material {id}: {e}")))
            .collect::<Result<_, _>>()?;
        for (c, (rates, _, step_chain)) in per_case.iter().enumerate() {
            outcomes[c].rates.push((
                per_edge_rates(step_chain, rates),
                reaction_loss_rates(step_chain, rates),
            ));
            outcomes[c].states.push(next[c].clone());
        }
        drop(per_case);
        for (c, o) in own.into_iter().enumerate() {
            outcomes[c].collapses.push(o);
        }
        for (r, state) in next[initial.len()..].iter().enumerate() {
            receiver_states[r].push(state.clone());
        }
        current = next;
        t0 += dt;
    }
    Ok((outcomes, receiver_states))
}

/// Load the cross sections of `nuclides` for a transport-free solve, into the
/// material itself.
///
/// `nuclides` are normally what [`screen_activation_products`] decides the
/// schedule needs; names with no neutron reactions in `chain` are skipped,
/// since nothing would read their cross sections.
///
/// Into the caller's own `Material` rather than a local clone, which is the
/// point. `GLOBAL_NUCLIDE_CACHE` holds `Weak` references and the stepper's
/// per-step materials drop `nuclide_data`, so `Arc<Nuclide>`s loaded into a
/// clone would survive a call only inside the returned
/// `TransmutationResults`. A sweep that drops the previous results would
/// then re-decode every reachable nuclide's Arrow directory on every call:
/// 1.8 s of a 2.3 s call on a steel against ENDF/B-8.1.
///
/// The material owns them, so this is a no-op on the second call and the
/// memory is the caller's to release with
/// [`Material::release_nuclear_data`] -- which a sweep over thousands of
/// DISTINCT compositions should do, and which is why the cache is not simply
/// made strong (that would pin every loaded nuclide for the life of the
/// process, on every code path in the workspace).
///
/// Idempotent, and safe to call yourself before a batch of transmutes.
pub fn preload_activation_data(
    material: &mut Material,
    chain: &HashMap<String, yani::ChainNuclide>,
    activation: &HashSet<i32>,
    uncertainty: Option<&DataUncertainty>,
    shielding: Option<&Shielding>,
    nuclides: &BTreeSet<String>,
) -> Result<(), Box<dyn std::error::Error>> {
    // Covariance rides on the same load rather than a second pass over the
    // same directories, and it is its own axis of the scope so the cache
    // can tell an entry loaded for an ordinary transmute apart from one
    // loaded for an uncertainty run.
    let want_covariance =
        uncertainty.is_some_and(|u| u.wants(crate::uncertainty::Source::CrossSections));

    // Every temperature the files carry while the material has none, as
    // transport loads an unlabelled material: the rule that resolves it below
    // reads each nuclide's ladder. Once resolved, the label is the material's
    // own, so the products a later screening round loads are read at it alone.
    let temp_filter = if !material.temperature().is_empty() {
        let mut s = HashSet::new();
        s.insert(material.temperature().to_string());
        Some(s)
    } else {
        None
    };

    // Self-shielding needs two MTs the network never names: the total, which
    // is what depresses the flux, and elastic, which is the in-scattering that
    // fills the dips again. They are the expensive full-grid kind (Fe56's are
    // 1.36 MB each against 0.14 MB for a threshold reaction), so they are read
    // only when a chord was given and the correction is going to be applied.
    // MF=2 and MF=32 ride along with the covariance: a replica samples the
    // resonance parameters where a folder carries them (`resonance_rates`),
    // and a folder without them still loads.
    let scope = LoadScope::activation(collapse_mts(activation, shielding))
        .with_temperatures(temp_filter)
        .with_covariance(want_covariance)
        .with_resonance_parameters(want_covariance);

    // Collect (name, path, scope) while holding CONFIG lock, then drop it.
    // Skip nuclides whose chain entry has no neutron reactions: they are
    // decay-only sinks (e.g. fission products pulled in by yield edges)
    // and don't need cross-section data.
    let to_load: Vec<(String, String, LoadScope)> = {
        let cfg = yamc_nuclide::config::CONFIG
            .lock()
            .unwrap_or_else(|p| p.into_inner());
        nuclides
            .iter()
            .filter(|name| chain.get(*name).is_some_and(|cn| !cn.reactions.is_empty()))
            // Already loaded is enough only when what is held covers this
            // request. An entry loaded for an unshielded call has no MT=1 or
            // MT=2, and one loaded without covariance cannot serve an
            // uncertainty run; reusing either silently drops the shielding or
            // the uncertainty. Reloaded at the union, so nothing held is lost.
            .filter_map(|name| {
                let scope = match material.nuclide_data.get(name) {
                    None => scope.clone(),
                    Some(nd) if nd.load_scope.covers(&scope) => return None,
                    Some(nd) => nd.load_scope.union(&scope),
                };
                cfg.get_cross_section(name)
                    .map(|path| (name.clone(), path, scope))
            })
            .collect()
    };

    // Nothing to load is the common case on every call after the first.
    if !to_load.is_empty() {
        // This path runs no transport, so it needs the union energy grid and
        // the cross sections of the MTs the network names, and nothing else.
        // On the TENDL-2025 conversion that is roughly a fifth of the
        // per-nuclide data.

        // One Arrow decode per nuclide, and they are independent: `to_load`'s
        // names are distinct, so no two tasks want the same file, and the
        // global cache's mutex is held only for the lookup and the insert,
        // never across the parse. Each `Nuclide` is a pure function of its
        // bytes and its scope, so the results do not depend on the order they
        // are produced in -- nor does the map they land in, which is keyed by
        // name.
        // A nuclide the material is MADE of is not optional. Most of what a
        // screening asks for is daughters and grand-daughters, and a library
        // may legitimately not publish one of those,
        // and dropping it understates a second-generation inventory. Dropping a
        // nuclide from the composition is different in kind, because the foil
        // then cannot activate at all and the solve returns a decay curve for
        // an unirradiated material with no indication that anything is wrong.
        //
        // Observed on fendl-3.2d, which publishes 61 elements: an osmium foil
        // solved in 0.4 s, reported C/E 0.000 at all 21 cooling points, and
        // said nothing. The precise error already exists one layer down
        // ("Nuclide 'Os190' is not available in 'fendl-3.2d'.") and was being
        // discarded by the `.ok()` this replaces.
        let composition: HashSet<&str> = material.nuclides.keys().map(|s| s.as_str()).collect();
        for (name, path, _) in &to_load {
            if composition.contains(name.as_str()) {
                yamc_nuclide::storage::library_contents::warn_known_gap(path, name);
            }
        }
        // The downloads behind the loads below go out together first, with a
        // count of nuclides as they arrive. Without threads (wasm32) the loads
        // are one at a time and so were the hundreds of downloads behind them.
        yamc_nuclide::url_cache::prefetch(
            &to_load
                .iter()
                .map(|(name, path, scope)| yamc_nuclide::url_cache::DataRequest {
                    source: path,
                    name,
                    kind: yamc_nuclide::url_cache::DataKind::Neutron,
                    scope,
                })
                .collect::<Vec<_>>(),
        );
        let decoded: Vec<LoadOutcome> = {
            let load_one = |(name, path, scope): (String, String, LoadScope)| {
                let sources = HashMap::from([(name.clone(), path)]);
                match get_or_load_nuclide(&name, &sources, &scope) {
                    Ok(nd) => Ok(Some((name, nd))),
                    Err(error) if composition.contains(name.as_str()) => {
                        // Just the first line. The underlying error appends the
                        // library's whole published index, which is useful once
                        // and unreadable seven times over, and a foil element
                        // has one entry per natural isotope.
                        let text = error.to_string();
                        Err(text.lines().next().unwrap_or(&text).to_string())
                    }
                    // A daughter the library does not publish. Tolerated, as
                    // before, so a partial network still runs.
                    Err(_) => Ok(None),
                }
            };
            #[cfg(not(target_arch = "wasm32"))]
            {
                use rayon::prelude::*;
                to_load.into_par_iter().map(load_one).collect()
            }
            #[cfg(target_arch = "wasm32")]
            {
                to_load.into_iter().map(load_one).collect()
            }
        };
        let mut refused: Vec<String> = Vec::new();
        let mut loaded = Vec::new();
        for outcome in decoded {
            match outcome {
                Ok(Some(pair)) => loaded.push(pair),
                Ok(None) => {}
                Err(message) => refused.push(message),
            }
        }
        if !refused.is_empty() {
            refused.sort();
            return Err(format!(
                "cross sections could not be loaded for {} nuclide(s) the \
                 material is made of, so it cannot activate:\n  {}",
                refused.len(),
                refused.join("\n  ")
            )
            .into());
        }
        for (name, nd) in loaded {
            material.nuclide_data.insert(name, nd);
        }
    }

    // The temperature every rate is read at, resolved by the rule transport
    // setup applies (`Material::try_resolve_temperature`) and adopted, as
    // transport adopts it: the material's own, else the only one its data
    // carries, else 294 K. Not each nuclide's lowest loaded temperature: that
    // is 250 K for ENDF/B-VIII.1 Fe56 and TENDL-2017 U235, so an unlabelled
    // material would activate at a different temperature from the one it is
    // documented at and transported at. Only when there is data to resolve it
    // against: a decay-only schedule loads none and reads no cross section.
    //
    // Then loaded into every nuclide. `to_load` skips nuclides already in
    // `nuclide_data`, so `temp_filter` never reaches them: a material whose
    // data was loaded at one temperature and then relabelled keeps the narrow
    // reaction set, and every rate lookup resolves the label through
    // `reactions_for_temp`, which answers `None` and is handled by
    // `return 0.0` / `continue`. That is a silent zero: an irradiation
    // reporting no activation, with no error anywhere. The same widening
    // builds a temperature the data only brackets by blending its two
    // neighbours, as transport does. It goes through the material rather than
    // the loop above because that loop resolves paths from CONFIG, which never
    // sees the explicit paths handed to `read_nuclear_data`;
    // `ensure_temperature_loaded` uses each nuclide's own `data_path`.
    //
    // A nuclide whose data cannot serve the temperature at all is left alone
    // by the widening, and would fall into the same silent zero, so it is
    // refused by name instead, as transport's grid builder refuses it.
    if !material.nuclide_data.is_empty() {
        let label = material.try_resolve_temperature(None)?;
        material.ensure_temperature_loaded(&label)?;
        material.check_temperature_servable(&label)?;
    }

    // And the same for covariance, for the same reason: a nuclide already
    // in `nuclide_data` never reaches the loop above, and one loaded
    // through an explicit path is invisible to the CONFIG lookup that loop
    // uses. Without this an uncertainty run on a material built by
    // `read_nuclear_data` would report every nuclide as having no
    // covariance, which reads exactly like an evaluation that has none.
    if want_covariance {
        material.ensure_covariance_loaded()?;
        ensure_resonance_parameters_loaded(material)?;
        ensure_derivations_loaded(material, chain)?;
    }

    Ok(())
}

/// Decide which products this schedule needs cross sections for, and load
/// them into `material`.
///
/// Solves the schedule with the composition's own cross sections, then loads
/// every product with neutron reactions whose atom fraction, or share of the
/// activity, decay heat or decay photon-line power, reached `threshold` at
/// any state, solves again, and repeats until a solve populates nothing new
/// above it (see [`crate::screening`] for what that bounds). Each round loads only its new products, with every download of the
/// round going out together, so a run asks the library for the few dozen
/// nuclides an irradiation populates rather than the hundreds its chain can
/// reach.
///
/// The screening solves are the nominal solve itself, collapsed against
/// `spectra` with `shielding`, so a product is judged on the rates it would
/// really be driven by. The material's composition must have cross sections;
/// a product the library lacks is reported in
/// [`ProductScreening::unavailable`] and still decays.
///
/// A schedule that irradiates nothing reacts nothing, so it loads nothing.
#[allow(clippy::too_many_arguments)]
pub fn screen_activation_products(
    material: &mut Material,
    spectra: &[MultigroupSpectrum],
    steps: &[TransmuteStep],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    branch: &BranchTable,
    parts: yani::ChainParts,
    uncertainty: Option<&DataUncertainty>,
    shielding: Option<&Shielding>,
    threshold: f64,
) -> Result<ProductScreening, Box<dyn std::error::Error>> {
    let lists = build_lists(chain, branch)?;
    screen_case(
        material,
        spectra,
        steps,
        chain,
        &lists,
        &activation_mts(chain, branch),
        parts,
        uncertainty,
        shielding,
        threshold,
    )
    .map(|(screening, _)| screening)
}

/// [`screen_activation_products`], also handing back each spectrum's
/// per-nuclide collapses, which the final collapse of the same composition
/// reuses rather than repeats.
#[allow(clippy::too_many_arguments)]
fn screen_case(
    material: &mut Material,
    spectra: &[MultigroupSpectrum],
    steps: &[TransmuteStep],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    lists: &Lists,
    activation: &HashSet<i32>,
    parts: yani::ChainParts,
    uncertainty: Option<&DataUncertainty>,
    shielding: Option<&Shielding>,
    threshold: f64,
) -> Result<(ProductScreening, Vec<CollapseMemo>), Box<dyn std::error::Error>> {
    crate::screening::check_threshold(threshold)?;
    let mut composition: Vec<String> = material.nuclides.keys().cloned().collect();
    composition.sort();
    if !composition.is_empty() && !composition.iter().any(|s| chain.contains_key(s)) {
        return Err(format!(
            "none of the material's nuclides ({}) appear in the transmutation chain; \
             check the chain covers this composition (metastables are spelled e.g. \
             Am241_m1, not Am241m)",
            composition.join(", ")
        )
        .into());
    }
    if !steps.iter().any(|st| st.irradiation.is_some()) {
        preload_activation_data(
            material,
            chain,
            activation,
            uncertainty,
            shielding,
            &BTreeSet::new(),
        )?;
        let screening = ProductScreening {
            threshold,
            ..Default::default()
        };
        return Ok((screening, Vec::new()));
    }

    let memos: Vec<CollapseMemo> = spectra.iter().map(|_| Default::default()).collect();
    let held: HashSet<&String> = composition.iter().collect();
    // The solve reads densities in sum mode, and converting needs only the
    // composition, so it is done once.
    let mut work = material.clone();
    if work.density_units != DensityUnits::Sum {
        work = work.to_sum_mode()?;
    }
    let screening =
        crate::screening::screen_products(chain, &composition, threshold, |to_load, loaded| {
            preload_activation_data(material, chain, activation, uncertainty, shielding, to_load)?;
            // The temperature the first load resolved, which the copy was
            // taken before.
            if work.temperature() != material.temperature() {
                work.set_temperature(material.temperature());
            }
            let found: BTreeSet<String> = to_load
                .iter()
                .filter(|n| material.nuclide_data.contains_key(*n))
                .cloned()
                .collect();
            // Only what the screening has loaded reacts, whatever else the
            // material happens to hold from an earlier call, so the answer does
            // not depend on what was run before.
            work.nuclide_data = material
                .nuclide_data
                .iter()
                .filter(|(name, _)| loaded.contains(*name) || held.contains(name))
                .map(|(name, nd)| (name.clone(), Arc::clone(nd)))
                .collect();
            let per_spectrum: Vec<PerSpectrum> = spectra
                .iter()
                .zip(&memos)
                .map(|(s, memo)| {
                    collapse_one(&work, s, chain, lists, activation, shielding, Some(memo))
                        .map(|c| c.0)
                })
                .collect::<Result<_, _>>()?;
            // The screening only decides which products to load, against a
            // threshold with a wide margin, so it steps on the starting
            // composition's collapse.
            let outcome = solve_case(&work, steps, &per_spectrum, chain, parts, None, None, false)?;
            let mut states = Vec::with_capacity(outcome.states.len() + 1);
            states.push(work.get_atoms_per_barn_cm()?);
            for state in &outcome.states {
                states.push(state.get_atoms_per_barn_cm()?);
            }
            Ok((found, states))
        })?;
    Ok((screening, memos))
}

/// Read the resonance parameters of each loaded nuclide whose folder has
/// `resonance_parameters.arrow` and that was loaded without it.
///
/// Only those, rather than every nuclide loaded without the axis as
/// `Material::ensure_resonance_parameters_loaded` would: re-reading a nuclide
/// replaces everything it holds, and a folder without the file has nothing to
/// add, so a material whose nuclides were loaded (or edited) in memory reads
/// exactly as it did before the section existed.
pub(crate) fn ensure_resonance_parameters_loaded(
    material: &mut Material,
) -> Result<(), Box<dyn std::error::Error>> {
    let lacking: Vec<(String, String, LoadScope)> = material
        .nuclide_data
        .iter()
        .filter(|(_, nd)| !nd.load_scope.resonance_parameters)
        .filter(|(_, nd)| {
            nd.data_path.as_deref().is_some_and(|dir| {
                yamc_nuclide::storage::exists(
                    &std::path::Path::new(dir).join("resonance_parameters.arrow"),
                )
            })
        })
        .filter_map(|(name, nd)| Some((name.clone(), nd.reload_source()?, nd.load_scope.clone())))
        .collect();
    for (name, source, scope) in lacking {
        let sources = HashMap::from([(name.clone(), source)]);
        let widened = get_or_load_nuclide(&name, &sources, &scope.with_resonance_parameters(true))?;
        material.nuclide_data.insert(name, widened);
    }
    Ok(())
}

/// Widen each loaded nuclide to the MTs its NC derivations name.
///
/// The load above asks for the chain's MTs, and an NC block derives a channel
/// from reactions the chain never names: ENDF/B-VIII.1 O16 `(n,p)` is
/// `600 + ... + 603` and B10 `(n,a)` is `800 + 801`. Only the covariance says
/// which, so this runs once it is read, and a nuclide whose derivations are
/// already held is left alone. Loaded at the union with what it holds, so
/// nothing already read is dropped.
fn ensure_derivations_loaded(
    material: &mut Material,
    chain: &HashMap<String, ChainNuclide>,
) -> Result<(), Box<dyn std::error::Error>> {
    let short: Vec<(String, LoadScope)> = material
        .nuclide_data
        .iter()
        .filter_map(|(name, nd)| {
            // `None` is every MT, which holds any derivation.
            let held = nd.load_scope.mts.as_ref()?;
            let blocks = nd.covariance.as_ref()?;
            let reach = reachable_mts(chain.get(name)?, blocks);
            if reach.iter().all(|mt| held.contains(mt)) {
                return None;
            }
            let mut scope = nd.load_scope.clone();
            scope.mts = Some(held.iter().copied().chain(reach).collect());
            Some((name.clone(), scope))
        })
        .collect();
    for (name, scope) in short {
        let source = material.nuclide_data[&name].reload_source().or_else(|| {
            let cfg = yamc_nuclide::config::CONFIG
                .lock()
                .unwrap_or_else(|p| p.into_inner());
            cfg.get_cross_section(&name)
        });
        let Some(source) = source else {
            continue;
        };
        let path_map = HashMap::from([(name.clone(), source)]);
        let widened = get_or_load_nuclide(&name, &path_map, &scope)?;
        material.nuclide_data.insert(name, widened);
    }
    Ok(())
}

/// One replica's inventories, one per schedule step.
///
/// The nominal loop above is left exactly as it was and this is a second,
/// lighter copy of it rather than a shared helper both call. That is deliberate:
/// the means have to stay bit-identical to the build before any of this existed,
/// and the surest way to keep them so is not to touch the loop that produces
/// them. This one also skips `per_edge_rates`, which a replica has no use for.
fn replica_steps(
    material: &Material,
    steps: &[TransmuteStep],
    per_spectrum: &[PerSpectrum],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    parts: yani::ChainParts,
    stepper: &ForwardEulerStepper,
) -> Result<Vec<Material>, Box<dyn std::error::Error>> {
    let no_fission: FissionYieldWeights = HashMap::new();
    // `None` until the first step has produced a state to carry. Starting from
    // `material.clone()` would clone the initial composition INCLUDING its
    // ~556 loaded `Arc<Nuclide>`, once per replica, only so that there is
    // something owned to reassign on the first iteration. The stepper takes a
    // reference, so borrowing the caller's material for step one costs
    // nothing.
    let mut current: Option<Material> = None;
    let mut out = Vec::with_capacity(steps.len());
    for st in steps {
        let (step_rates, step_weights, step_chain) = match st.irradiation {
            Some((idx, rate)) => (
                scale_rates(&per_spectrum[idx].0, rate),
                &per_spectrum[idx].1,
                &per_spectrum[idx].2,
            ),
            None => (HashMap::new(), &no_fission, chain),
        };
        let stepped = stepper.step(
            current.as_ref().unwrap_or(material),
            step_chain,
            &step_rates,
            step_weights,
            parts,
            st.dt,
        )?;
        out.push(stepped.clone());
        current = Some(stepped);
    }
    Ok(out)
}

/// A transport run's tallied rates with their statistical covariance, and
/// the unfolded chain their branching is refined from.
pub(crate) struct TransportStatistics<'a> {
    rates: crate::statistical::StatisticalRates,
    /// Keys the statistical draw, so different materials' tallies are drawn
    /// independently: [`TransportTallied::draw_key`].
    key: u32,
    base_chain: Arc<HashMap<String, ChainNuclide>>,
    branch: Arc<BranchTable>,
    /// Each replica's tally under the transport's replica weights, when the
    /// transport carried them.
    replicas: Option<&'a ReplicaTallied>,
}

/// One material's independent-mode transport result, per source particle.
///
/// What `Model::transmute` extracts from its single transport, and everything
/// [`transport_replicas`] needs to resample it.
pub struct TransportTallied {
    /// Reaction totals per atom per source particle, [1/s] at unit source rate.
    pub rates: ReactionRates,
    /// Isomeric partials at the same normalization.
    pub partials: PartialRates,
    /// Fission-yield spectrum weights.
    pub fy_weights: FissionYieldWeights,
    /// The tallied flux, for folding MF=33 covariance against, at the same
    /// normalization as `rates`: the fold divides partial rates taken from it
    /// by `rates`, so its magnitude matters. It states what the evaluation
    /// says about the tallied rates (the sigma report and first-order
    /// attribution); the replicas' rates are the transport's own.
    pub spectrum: MultigroupSpectrum,
    /// The statistical covariance of `rates` and `partials`, when the tally
    /// carried history statistics.
    pub statistics: Option<crate::history_statistics::RateCovariance>,
    /// The branching overlay the partials were scored from, which says what
    /// each of them means (see [`apply_coupled_branching`]).
    pub branch: Arc<BranchTable>,
    /// The clipped and held production and the MT=5 rates the tally measured
    /// beside the partials, at the same normalization.
    pub diagnostics: CoupledDiagnostics,
    /// Every replica's tally under the transport's nuclear-data replica
    /// weights: replica `k`'s rates, partials and fission-yield weights are
    /// those transport tallied under replica `k`'s cross sections, flux
    /// response and all. Required when the cross-section source is on; `None`
    /// otherwise.
    pub replicas: Option<ReplicaTallied>,
    /// Each MF=40 state's production on its covariance intervals, at the
    /// partials' normalization, when the tally scored them
    /// (`TransmutationTallies::with_isomer_intervals`). Without it the
    /// `isomer_branching` source holds every split.
    pub isomer: Option<IsomerIntervalProductions>,
    /// Keys the statistical draw of this tally's error, so the materials of
    /// one run draw theirs independently: any number distinct among them
    /// that a new build of the same model reproduces. `Model::transmute`
    /// gives the material's slot in the geometry. Not its id: an id the user
    /// did not choose depends on what else the process built, and the same
    /// seed must give the same answer.
    pub draw_key: u32,
}

/// A transport run's inputs to the MF=40 draw: what the nominal tally scored
/// per interval and every list folded from its partials, in the chain's
/// [`Lists`] order. They decide which parents are drawn and what the report
/// states; with replica weights each replica then folds its draw with its own
/// interval productions and partials ([`ReplicaTallied::isomer`]).
struct TransportIsomer<'a> {
    productions: &'a IsomerIntervalProductions,
    nominal: HashMap<String, Vec<Option<ListRates>>>,
}

/// Uncertainty on an independent-mode transport transmutation, by resampling and re-solving exactly as [`transmute_material`]
/// does, with the tally's spectrum standing in for the supplied one.
///
/// Every source in [`crate::uncertainty::Source::IMPLEMENTED`] applies except
/// `flux_spectrum`: there is no supplied spectrum, and the flux's error is the
/// statistical one.
///
/// The cross sections enter through the transport. Replica `k`'s rates,
/// isomeric partials and fission-yield weights are the ones the transport
/// tallied under replica `k`'s data ([`TransportTallied::replicas`]), so the
/// flux they come from answers that data, and nothing about the cross sections
/// is folded here; every replica the transport carried is solved, and the
/// convergence target is judged at that count. With the cross-section source
/// on, a tally without replicas is refused. The sources that do not move the
/// transport (half-lives, decay branchings, fission yields, decay energies and
/// photon lines) are drawn here per replica, keyed on the same replica index,
/// so a replica is one draw of every source.
///
/// `isomer_branching` reads each MF=40 state's tallied production on its
/// covariance intervals, [`TransportTallied::isomer`] (replica `k`'s from
/// [`TransportTallied::replicas`] where the transport carried them), and holds
/// every split without them.
///
/// The statistical draw is keyed on [`TransportTallied::draw_key`], so
/// materials with distinct keys draw their tallies' errors independently,
/// while the nuclear-data draws are shared across them.
///
/// `cross` is the run's cross-material covariance, from
/// [`transport_cross_material`] over every material the run resamples, so
/// the nuclides it links are drawn jointly and alike in each.
///
/// `source_rates` scale the per-source-particle rates per step, which is how
/// independent mode scales them. The coupled method re-runs transport per step
/// and is covered by [`crate::coupled_uncertainty`] instead.
#[allow(clippy::too_many_arguments)]
pub fn transport_replicas(
    initial: &Material,
    tallied: &TransportTallied,
    timesteps: &[f64],
    source_rates: &[f64],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    parts: yani::ChainParts,
    request: &DataUncertainty,
    cross: &CrossMaterial,
) -> Result<(Ensemble, Info), Box<dyn std::error::Error>> {
    let mut initial = initial.clone();
    load_replica_data(&mut initial, chain, request)?;
    // The nominal the replicas scatter around: the same branching fold the
    // step loop applies, at unit source rate, since fractions do not depend on
    // the magnitude.
    let mut rates = tallied.rates.clone();
    let folded = if tallied.partials.is_empty() {
        Arc::clone(chain)
    } else {
        apply_coupled_branching(
            chain,
            &tallied.branch,
            &tallied.partials,
            &mut rates,
            Some(&tallied.diagnostics),
        )?
        .0
    };
    let per_spectrum: Vec<PerSpectrum> = vec![(rates, tallied.fy_weights.clone(), folded)];
    // The MF=40 draw, where the tally scored the intervals: every list of
    // the chain, in the order the covariance was placed on, folded from the
    // tallied partials and the totals before the fold, exactly as the coupled
    // fold above folds them.
    let isomer = tallied
        .isomer
        .as_ref()
        .filter(|_| request.wants(crate::uncertainty::Source::IsomerBranching));
    let lists = match isomer {
        Some(_) => build_lists(chain, &tallied.branch)?,
        None => HashMap::new(),
    };
    let transport_isomer = isomer.map(|productions| TransportIsomer {
        productions,
        nominal: coupled_list_rates(
            &lists,
            &tallied.partials,
            &tallied.rates,
            Some(&tallied.diagnostics),
        ),
    });
    let steps: Vec<TransmuteStep> = timesteps
        .iter()
        .zip(source_rates)
        .map(|(&dt, &rate)| TransmuteStep {
            dt,
            irradiation: (rate > 0.0).then_some((0, rate)),
        })
        .collect();
    let statistics = tallied.statistics.as_ref().map(|c| TransportStatistics {
        rates: crate::statistical::StatisticalRates::new(c),
        key: tallied.draw_key,
        base_chain: Arc::clone(chain),
        branch: Arc::clone(&tallied.branch),
        replicas: tallied.replicas.as_ref(),
    });
    let no_statistics = TransportStatistics {
        rates: crate::statistical::StatisticalRates::new(
            &crate::history_statistics::RateCovariance::empty(),
        ),
        key: tallied.draw_key,
        base_chain: Arc::clone(chain),
        branch: Arc::clone(&tallied.branch),
        replicas: tallied.replicas.as_ref(),
    };
    ReplicaInputs {
        initial: &initial,
        spectra: std::slice::from_ref(&tallied.spectrum),
        steps: &steps,
        per_spectrum: &per_spectrum,
        draw_spectrum: &[0],
        composition: &[&initial],
        chain,
        parts,
        stepper: &ForwardEulerStepper,
        request,
        // Unshielded: the transport is the flux, shape and all.
        shielding: None,
        partials: &crate::covariance_fold::WholeNuclides::new(),
        ranged: None,
        // No supplied flux, so only the MF=40 draw re-folds these.
        lists: &lists,
        isomer: isomer.map(|p| &*p.covariance),
        // Always the transport path, even with no statistics to sample: that
        // is what keeps `flux_spectrum` out of it.
        statistical: Some(statistics.as_ref().unwrap_or(&no_statistics)),
        transport_isomer: transport_isomer.as_ref(),
        cross,
        damage: None,
    }
    .run()
}

/// Load into `material` what [`transport_replicas`] reads of it beyond its
/// cross sections: with the cross-section source on, its covariance, its
/// resonance parameters and the reactions its derivations name. Nothing is
/// re-read once loaded, so loading a material once and handing
/// `transport_replicas` copies of it saves each copy the reading.
pub fn load_replica_data(
    material: &mut Material,
    chain: &HashMap<String, ChainNuclide>,
    request: &DataUncertainty,
) -> Result<(), Box<dyn std::error::Error>> {
    if request.wants(crate::uncertainty::Source::CrossSections) {
        material.ensure_covariance_loaded()?;
        ensure_resonance_parameters_loaded(material)?;
        ensure_derivations_loaded(material, chain)?;
    }
    Ok(())
}

/// The cross-material covariance a set of [`transport_replicas`] runs shares,
/// one per material of `materials`.
///
/// Each material's covariance, and the reactions its derivations name, are
/// loaded into a copy as `transport_replicas` loads them, and the blocks
/// linking two nuclides of the run are read off them all
/// ([`CrossMaterial::new`]), so each material's replicas draw the nuclides
/// they link jointly and alike. Empty when `request` leaves cross sections
/// out.
pub fn transport_cross_material(
    materials: &[&Material],
    chain: &HashMap<String, ChainNuclide>,
    request: &DataUncertainty,
) -> Result<CrossMaterial, Box<dyn std::error::Error>> {
    if !request.wants(crate::uncertainty::Source::CrossSections) {
        return Ok(CrossMaterial::default());
    }
    let mut loaded = Vec::with_capacity(materials.len());
    for material in materials {
        let mut m = (*material).clone();
        m.ensure_covariance_loaded()?;
        ensure_derivations_loaded(&mut m, chain)?;
        loaded.push(m);
    }
    Ok(CrossMaterial::new(&loaded.iter().collect::<Vec<_>>()))
}

/// What the half-life source needs for a run: the nuclides to perturb and
/// those with no stated sigma.
struct HalfLifeSampling {
    /// `(name, half-life, sigma)` for the reachable nuclides with a sigma.
    candidates: Vec<(String, f64, f64)>,
    /// Reachable unstable nuclides whose evaluation states no sigma.
    without: std::collections::BTreeSet<String>,
    /// Reachable unstable nuclides whose stated sigma no draw can carry.
    not_carried: std::collections::BTreeSet<String>,
}

/// The chains a replica edits, pruned once to what the material can reach.
///
/// Only the nuclides this material can reach are carried: the stepper walks a
/// subset of that closure, so pruning to it changes nothing, and it keeps each
/// replica's copy to the part of a 3800-nuclide chain the solve uses.
struct ReplicaChains {
    /// The base chain, for cooldowns.
    base: Arc<HashMap<String, ChainNuclide>>,
    /// Each spectrum's folded chain, in `per_spectrum` order.
    folded: Vec<Arc<HashMap<String, ChainNuclide>>>,
}

/// What a material's reach starts from: its composition and every nuclide
/// it carries data for.
fn reach_seeds(initial: &Material) -> Vec<&str> {
    initial
        .nuclides
        .keys()
        .chain(initial.nuclide_data.keys())
        .map(|s| s.as_str())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect()
}

/// `chain` pruned to what `initial` reaches through it.
pub(crate) fn reachable_chain(
    initial: &Material,
    chain: &HashMap<String, ChainNuclide>,
) -> HashMap<String, ChainNuclide> {
    let reach = yani::reachable_nuclides(chain, &reach_seeds(initial));
    chain
        .iter()
        .filter(|(name, _)| reach.contains(*name))
        .map(|(name, cn)| (name.clone(), cn.clone()))
        .collect()
}

/// The nuclides with a non-zero fission rate in any of `per_spectrum`'s
/// rates: the parents whose fission yields a solve reads.
fn fissioning_parents(per_spectrum: &[PerSpectrum]) -> std::collections::HashSet<&str> {
    per_spectrum
        .iter()
        .flat_map(|(rates, _, _)| rates.iter())
        .filter(|(_, by_kind)| {
            by_kind
                .iter()
                .any(|(kind, rate)| kind.contains("fission") && *rate != 0.0)
        })
        .map(|(name, _)| name.as_str())
        .collect()
}

/// Prune the base chain and every spectrum's folded chain to the closure the
/// material reaches through either.
fn replica_chains(
    initial: &Material,
    chain: &Arc<HashMap<String, ChainNuclide>>,
    per_spectrum: &[PerSpectrum],
) -> ReplicaChains {
    let seeds = reach_seeds(initial);
    let mut reach = yani::reachable_nuclides(chain, &seeds);
    for (_, _, folded_chain) in per_spectrum {
        reach.extend(yani::reachable_nuclides(folded_chain, &seeds));
    }
    let prune = |c: &HashMap<String, ChainNuclide>| -> Arc<HashMap<String, ChainNuclide>> {
        Arc::new(
            c.iter()
                .filter(|(name, _)| reach.contains(*name))
                .map(|(name, cn)| (name.clone(), cn.clone()))
                .collect(),
        )
    };
    ReplicaChains {
        base: prune(chain),
        folded: per_spectrum.iter().map(|(_, _, c)| prune(c)).collect(),
    }
}

/// One replica's edits to the chain's nuclear data, applied to a copy.
#[derive(Default)]
pub(crate) struct ChainEdits {
    /// Perturbed half-lives \[s\].
    pub(crate) half_lives: HashMap<String, f64>,
    /// Perturbed decay branching ratios, one per row of the parent's `decays`.
    pub(crate) decay_branchings: HashMap<String, Vec<f64>>,
    /// Perturbed fission yields, a new set per parent drawn, shared between
    /// the parents of one evaluation and never written into the nominal one.
    pub(crate) fission_yields: HashMap<String, Arc<yani::FissionYieldSet>>,
}

impl ChainEdits {
    pub(crate) fn is_empty(&self) -> bool {
        self.half_lives.is_empty()
            && self.decay_branchings.is_empty()
            && self.fission_yields.is_empty()
    }

    /// `chain` with every edit made.
    pub(crate) fn apply(
        &self,
        chain: &HashMap<String, ChainNuclide>,
    ) -> HashMap<String, ChainNuclide> {
        let mut out = chain.clone();
        for (name, t) in &self.half_lives {
            if let Some(cn) = out.get_mut(name) {
                crate::uncertainty::set_half_life(cn, *t);
            }
        }
        for (name, ratios) in &self.decay_branchings {
            if let Some(cn) = out.get_mut(name) {
                crate::decay_branching_uncertainty::set_decay_branchings(cn, ratios);
            }
        }
        for (name, set) in &self.fission_yields {
            if let Some(cn) = out.get_mut(name) {
                cn.fission_yields = Some(Arc::clone(set));
            }
        }
        out
    }
}

/// The nuclides whose covariance repairs and wide sigmas the report names:
/// those `yani::populated_nuclides` bounds at or above [`crate::DENSITY_FLOOR`]
/// over the whole schedule.
///
/// The fold covers every chain nuclide with data, which from almost any
/// composition is the chain's whole closure, so without this a pure W182
/// material reports Xe135's repair as its own. The bound never
/// under-estimates the nominal solve, so there a nuclide left out cannot move
/// any density by as much as the floor the solver drops a nuclide at. It is
/// taken at nominal rates, and a replica's lognormal draw on a wide channel
/// can sit orders above nominal, so it is not a bound on every replica.
///
/// Each channel's rate is its time integral over the schedule, the unit-flux
/// rate times the spectrum's fluence summed over spectra, spread over the
/// schedule's length, which is what the bound's `rate * total_time` asks for.
/// With more than one spectrum the edges of every spectrum's folded chain are
/// all kept, which over-counts a transfer the branching splits differently
/// between them and so stays a bound.
fn sigma_report_nuclides(
    densities: &HashMap<String, f64>,
    steps: &[TransmuteStep],
    per_spectrum: &[PerSpectrum],
    fluence: &[f64],
) -> HashSet<String> {
    let total_time: f64 = steps.iter().map(|s| s.dt).sum();
    if per_spectrum.is_empty() || total_time <= 0.0 {
        return HashSet::new();
    }
    let mut integral: HashMap<&str, HashMap<&str, f64>> = HashMap::new();
    for ((rates, _, _), f) in per_spectrum.iter().zip(fluence) {
        for (nuclide, kinds) in rates {
            let slot = integral.entry(nuclide.as_str()).or_default();
            for (kind, rate) in kinds {
                *slot.entry(kind.as_str()).or_insert(0.0) += rate * f;
            }
        }
    }
    let merged;
    let chain = if per_spectrum.len() == 1 {
        per_spectrum[0].2.as_ref()
    } else {
        let mut all = per_spectrum[0].2.as_ref().clone();
        for (_, _, other) in &per_spectrum[1..] {
            for (name, cn) in other.iter() {
                if let Some(entry) = all.get_mut(name) {
                    Arc::make_mut(&mut entry.reactions).extend(cn.reactions.iter().cloned());
                }
            }
        }
        merged = all;
        &merged
    };
    // Each spectrum's chain already carries its own folded branching, the
    // splits the nominal solve uses, so there is no overlay left to bound.
    yani::populated_nuclides(
        chain,
        &yani::BranchTable::new(),
        densities,
        total_time,
        crate::DENSITY_FLOOR,
        |parent, kind| {
            integral
                .get(parent)
                .and_then(|k| k.get(kind))
                .map_or(0.0, |r| r / total_time)
        },
    )
}

/// Reachable nuclides by whether a draw can move them: those with a sigma,
/// those without, and those stating one no draw can carry.
pub(crate) type Candidates3 = (BTreeSet<String>, BTreeSet<String>, BTreeSet<String>);

/// The unstable nuclides `initial` reaches through `chain`.
pub(crate) fn reachable_unstable<'a>(
    initial: &Material,
    chain: &'a HashMap<String, ChainNuclide>,
) -> impl Iterator<Item = (String, &'a ChainNuclide)> {
    yani::reachable_nuclides(chain, &reach_seeds(initial))
        .into_iter()
        .filter_map(|name| {
            let cn = chain.get(&name)?;
            cn.half_life.is_some_and(|t| t > 0.0).then_some((name, cn))
        })
}

/// The reachable nuclides' decay energies, sorted as [`Candidates3`].
pub(crate) fn decay_energy_candidates(
    initial: &Material,
    chain: &HashMap<String, ChainNuclide>,
) -> Candidates3 {
    let mut out = Candidates3::default();
    for (name, cn) in reachable_unstable(initial, chain) {
        // Checked before the zero-energy skip: a sigma stated on a zero
        // energy is one the data gives and no draw carries, so it is
        // reported rather than dropped with the nuclides that have none.
        let lost = crate::uncertainty::has_decay_energy_sigma_not_carried(cn);
        if lost {
            out.2.insert(name.clone());
        }
        if crate::uncertainty::has_decay_energy_sigma(cn) {
            out.0.insert(name);
        } else if !lost && cn.decay_energy > 0.0 {
            out.1.insert(name);
        }
    }
    out
}

/// The reachable nuclides' decay photons, sorted as [`Candidates3`].
pub(crate) fn decay_photon_candidates(
    initial: &Material,
    chain: &HashMap<String, ChainNuclide>,
) -> Candidates3 {
    let mut out = Candidates3::default();
    for (name, cn) in reachable_unstable(initial, chain) {
        if !crate::uncertainty::has_decay_photons(cn) {
            continue;
        }
        if crate::uncertainty::has_decay_photon_sigma_not_carried(cn) {
            out.2.insert(name.clone());
        }
        if crate::uncertainty::has_decay_photon_sigma(cn) {
            out.0.insert(name);
        } else if !out.2.contains(&name) {
            out.1.insert(name);
        }
    }
    out
}

/// What a run prints about the covariances it repaired: each repair in full
/// with `verbose` `"data_gaps"`, else one line naming the nuclides with
/// `"summary"`, else nothing. Every repair is in the info either way.
fn repair_report(infos: &[&Info], verbose: yamc_nuclide::output::Verbose) -> Vec<String> {
    if verbose.data_gaps() {
        return repair_warnings(infos.iter().copied());
    }
    let names: std::collections::BTreeSet<&str> = infos
        .iter()
        .flat_map(|i| i.covariance_repaired_reactions.keys().map(String::as_str))
        .collect();
    if names.is_empty() || !verbose.summary() {
        return Vec::new();
    }
    vec![format!(
        "the cross-section covariance of {} nuclide(s) ({}) is not positive \
         semi-definite, so each was sampled at the nearest valid matrix. \
         get_data_uncertainty_info() lists every repair, and verbose \"data_gaps\" prints them.",
        names.len(),
        names.into_iter().collect::<Vec<_>>().join(", ")
    )]
}

/// One warning per nuclide whose covariance a run had to repair to sample it,
/// over every material's `infos`, naming its library and the reactions the
/// repair touched, so the evaluation's makers can see it. The run samples
/// the repaired matrix either way: the nearest one the evaluation allows.
fn repair_warnings<'a>(infos: impl Iterator<Item = &'a Info>) -> Vec<String> {
    type Reactions = BTreeMap<i32, crate::covariance_sample::ReactionRepair>;
    let mut seen: BTreeMap<&str, (Option<&str>, &Reactions)> = Default::default();
    for info in infos {
        for (name, reactions) in &info.covariance_repaired_reactions {
            seen.entry(name.as_str()).or_insert((
                info.covariance_source.get(name).map(String::as_str),
                reactions,
            ));
        }
    }
    seen.into_iter()
        .map(|(name, (source, reactions))| {
            let parts: Vec<String> = reactions
                .iter()
                .map(|(mt, r)| {
                    let mut part = format!(
                        "MT {mt}: {} cell(s) re-correlated, largest correlation change {:.3}",
                        r.cells, r.largest_correlation_change
                    );
                    if r.held_cells > 0 {
                        part.push_str(&format!(
                            ", {} cell(s) held at nominal (negative variance, or zero variance \
                             with a covariance)",
                            r.held_cells
                        ));
                    }
                    part
                })
                .collect();
            format!(
                "the cross-section covariance of {name} ({}: its MF=33, with any \
                 resonance-range rows derived from MF=32) is not positive semi-definite. It \
                 was sampled at the nearest valid matrix, every stated positive variance kept \
                 and its correlations moved: {}. This is a defect of the evaluated \
                 covariance; please report it to the evaluation's maintainers.",
                source.unwrap_or("library unknown"),
                parts.join("; ")
            )
        })
        .collect()
}

/// Each step's per-nuclide variance in an ensemble.
pub(crate) fn variances_of(ensemble: &Ensemble, n_steps: usize) -> Vec<HashMap<String, f64>> {
    (0..n_steps)
        .map(|step| {
            ensemble
                .standard_deviation_at(step)
                .into_iter()
                .filter(|(_, s)| *s > 0.0)
                .map(|(n, s)| (n, s * s))
                .collect()
        })
        .collect()
}

/// Relative step for the first-order sensitivities. Small enough that the
/// response is linear to well within what a variance share is read to, large
/// enough to stand clear of the solver's own rounding.
const SENSITIVITY_STEP: f64 = 1.0e-3;

/// First-order contributions to the inventory variance, one deterministic
/// solve per contributor.
///
/// Cross sections: each nuclide's evaluation (its channels with their
/// correlations, `w^T w` with `w = L^T s` over the factor its sampler uses)
/// and each channel alone. Half-lives: each nuclide the solve populates, as
/// `(s sigma_T / T)^2`. A half-life of a nuclide that never appears in the
/// inventory cannot move it, which keeps this to the nuclides that matter
/// even in a fission chain. Decay branchings: each populated sampled parent,
/// along each of its independent directions.
#[allow(clippy::too_many_arguments)]
fn first_order_contributors(
    initial: &Material,
    steps: &[TransmuteStep],
    per_spectrum: &[PerSpectrum],
    chain: &Arc<HashMap<String, ChainNuclide>>,
    parts: yani::ChainParts,
    stepper: &ForwardEulerStepper,
    sampler: Option<&Sampler>,
    chains: Option<&ReplicaChains>,
    half_life: Option<&HalfLifeSampling>,
    decay_branching: Option<&crate::decay_branching_uncertainty::Candidates>,
) -> Result<FirstOrder, Box<dyn std::error::Error>> {
    let mut run = FirstOrderRun {
        initial,
        steps,
        per_spectrum,
        chain,
        parts,
        stepper,
        nominal: Vec::new(),
        populated: HashSet::new(),
    };
    run.nominal = run.solve(per_spectrum, chain)?;
    run.populated = run
        .nominal
        .iter()
        .flat_map(|m| m.keys())
        .chain(initial.nuclides.keys())
        .cloned()
        .collect();
    let mut out = FirstOrder {
        contributors: Vec::new(),
        sensitivities: Vec::new(),
        nominal: Vec::new(),
    };
    if let Some(sampler) = sampler {
        run.cross_sections(sampler, &mut out)?;
    }
    if let (Some(half_life), Some(chains)) = (half_life, chains) {
        run.half_lives(half_life, chains, &mut out)?;
    }
    if let (Some(branchings), Some(chains)) = (decay_branching, chains) {
        run.decay_branchings(branchings, chains, &mut out)?;
    }
    out.contributors
        .retain(|c| c.variance.iter().any(|m| !m.is_empty()));
    rank_by_reach(&mut out.contributors);
    out.nominal = run.nominal;
    Ok(out)
}

/// A value per nuclide at each step.
type PerStep<T> = Vec<HashMap<String, T>>;

/// `run` on every job, in their order.
fn in_parallel<J: Sync, R: Send>(jobs: &[J], run: impl Fn(&J) -> R + Sync) -> Vec<R> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use rayon::prelude::*;
        jobs.par_iter().map(&run).collect()
    }
    #[cfg(target_arch = "wasm32")]
    {
        jobs.iter().map(run).collect()
    }
}

/// The solves [`first_order_contributors`] compares against the nominal one.
struct FirstOrderRun<'a> {
    initial: &'a Material,
    steps: &'a [TransmuteStep],
    per_spectrum: &'a [PerSpectrum],
    chain: &'a Arc<HashMap<String, ChainNuclide>>,
    parts: yani::ChainParts,
    stepper: &'a ForwardEulerStepper,
    /// The unperturbed inventory after each step.
    nominal: PerStep<f64>,
    /// Every nuclide that is in an inventory at some step.
    populated: HashSet<String>,
}

impl FirstOrderRun<'_> {
    fn solve(
        &self,
        ps: &[PerSpectrum],
        base: &Arc<HashMap<String, ChainNuclide>>,
    ) -> Result<PerStep<f64>, String> {
        replica_steps(self.initial, self.steps, ps, base, self.parts, self.stepper)
            .map(|m| densities_of(&m))
            .map_err(|e| e.to_string())
    }

    /// A solve with one replica's worth of chain edits, on the pruned chains.
    fn solve_edited(&self, edits: &ChainEdits, c: &ReplicaChains) -> Result<PerStep<f64>, String> {
        let base = Arc::new(edits.apply(&c.base));
        let ps: Vec<PerSpectrum> = self
            .per_spectrum
            .iter()
            .zip(&c.folded)
            .map(|((r, w, _), folded)| (r.clone(), w.clone(), Arc::new(edits.apply(folded))))
            .collect();
        self.solve(&ps, &base)
    }

    /// `(N' - N) / h`, per step and nuclide, over the union of both inventories.
    fn sensitivity(&self, perturbed: &[HashMap<String, f64>]) -> PerStep<f64> {
        self.nominal
            .iter()
            .zip(perturbed)
            .map(|(a, b)| {
                a.keys()
                    .chain(b.keys())
                    .map(|n| {
                        let d = b.get(n).copied().unwrap_or(0.0) - a.get(n).copied().unwrap_or(0.0);
                        (n.clone(), d / SENSITIVITY_STEP)
                    })
                    .collect()
            })
            .collect()
    }

    /// One solve per (spectrum, nuclide, channel).
    fn cross_sections(&self, sampler: &Sampler, out: &mut FirstOrder) -> Result<(), String> {
        type Job = (usize, String, usize, String);
        let factors: Vec<_> = (0..self.per_spectrum.len())
            .map(|a| sampler.factors(a))
            .collect();
        let mut jobs: Vec<Job> = Vec::new();
        for (a, spectrum_factors) in factors.iter().enumerate() {
            for (name, kinds, _, _) in spectrum_factors {
                for (i, kind) in kinds.iter().enumerate() {
                    let rate = self.per_spectrum[a].0.get(*name).and_then(|r| r.get(kind));
                    if rate.is_some_and(|r| *r > 0.0) {
                        jobs.push((a, (*name).clone(), i, kind.clone()));
                    }
                }
            }
        }
        let run = |(a, name, _, kind): &Job| -> Result<PerStep<f64>, String> {
            let mut ps: Vec<PerSpectrum> = self.per_spectrum.to_vec();
            if let Some(r) = ps[*a].0.get_mut(name).and_then(|r| r.get_mut(kind)) {
                *r *= 1.0 + SENSITIVITY_STEP;
            }
            Ok(self.sensitivity(&self.solve(&ps, self.chain)?))
        };
        let results = in_parallel(&jobs, run);
        // w[nuclide or (nuclide, kind)][step][output] -> vector over the
        // field's columns, accumulated over spectra (every spectrum reads the
        // same field, so the columns are the same independent deviates).
        let mut block: HashMap<String, PerStep<Vec<f64>>> = HashMap::new();
        let mut channel: HashMap<(String, String), PerStep<Vec<f64>>> = HashMap::new();
        for ((a, name, i, kind), sens) in jobs.iter().zip(results) {
            let sens = sens?;
            out.sensitivities.push(Sensitivity {
                source: "cross_sections",
                nuclide: name.clone(),
                input: Input::Rate {
                    spectrum: *a,
                    kind: kind.clone(),
                },
                s: sens.clone(),
            });
            let (_, _, l, n) = factors[*a]
                .iter()
                .find(|(n, _, _, _)| *n == name)
                .expect("the job came from this factor");
            let n = *n;
            let row = &l[i * n..(i + 1) * n];
            for target in [
                block
                    .entry(name.clone())
                    .or_insert_with(|| vec![HashMap::new(); self.steps.len()]),
                channel
                    .entry((name.clone(), kind.clone()))
                    .or_insert_with(|| vec![HashMap::new(); self.steps.len()]),
            ] {
                for (step, per) in sens.iter().enumerate() {
                    for (out_name, s) in per {
                        if *s == 0.0 {
                            continue;
                        }
                        let w = target[step]
                            .entry(out_name.clone())
                            .or_insert_with(|| vec![0.0; n]);
                        if w.len() < n {
                            w.resize(n, 0.0);
                        }
                        for (wj, lj) in w.iter_mut().zip(row) {
                            *wj += s * lj;
                        }
                    }
                }
            }
        }
        let collapse = |w: PerStep<Vec<f64>>| -> PerStep<f64> {
            w.into_iter()
                .map(|per| {
                    per.into_iter()
                        .map(|(k, v)| (k, v.iter().map(|x| x * x).sum::<f64>()))
                        .filter(|(_, v)| *v > 0.0)
                        .collect()
                })
                .collect()
        };
        for (name, w) in block {
            out.contributors.push(crate::uncertainty::Contributor {
                source: "cross_sections".to_string(),
                nuclide: name,
                reaction: None,
                variance: collapse(w),
            });
        }
        for ((name, kind), w) in channel {
            out.contributors.push(crate::uncertainty::Contributor {
                source: "cross_sections".to_string(),
                nuclide: name,
                reaction: Some(kind),
                variance: collapse(w),
            });
        }
        Ok(())
    }

    /// One solve per populated nuclide with a stated sigma.
    fn half_lives(
        &self,
        h: &HalfLifeSampling,
        c: &ReplicaChains,
        out: &mut FirstOrder,
    ) -> Result<(), String> {
        let jobs: Vec<&(String, f64, f64)> = h
            .candidates
            .iter()
            .filter(|(n, _, _)| self.populated.contains(n.as_str()))
            .collect();
        let run = |(name, t, _): &&(String, f64, f64)| -> Result<PerStep<f64>, String> {
            let edits = ChainEdits {
                half_lives: HashMap::from([(name.clone(), t * (1.0 + SENSITIVITY_STEP))]),
                ..Default::default()
            };
            Ok(self.sensitivity(&self.solve_edited(&edits, c)?))
        };
        let results = in_parallel(&jobs, run);
        for ((name, t, sigma), sens) in jobs.into_iter().zip(results) {
            let rel = sigma / t;
            let sens = sens?;
            out.sensitivities.push(Sensitivity {
                source: "half_life",
                nuclide: name.clone(),
                input: Input::HalfLife { nominal: *t },
                s: sens.clone(),
            });
            let variance = sens
                .into_iter()
                .map(|per| {
                    per.into_iter()
                        .map(|(k, s)| (k, (s * rel) * (s * rel)))
                        .filter(|(_, v)| *v > 0.0)
                        .collect()
                })
                .collect();
            out.contributors.push(crate::uncertainty::Contributor {
                source: "half_life".to_string(),
                nuclide: name.clone(),
                reaction: None,
                variance,
            });
        }
        Ok(())
    }

    /// One solve per populated parent and direction, moving
    /// the ratios along it by a step that changes none by more than the
    /// relative step, so every row stays well clear of zero. A parent absent
    /// from every inventory decays nowhere and cannot move one.
    fn decay_branchings(
        &self,
        b: &crate::decay_branching_uncertainty::Candidates,
        c: &ReplicaChains,
        out: &mut FirstOrder,
    ) -> Result<(), String> {
        use crate::decay_branching_uncertainty::Split;
        let jobs: Vec<(&Split, usize)> = b
            .splits
            .iter()
            .filter(|t| self.populated.contains(t.parent.as_str()))
            .flat_map(|t| (0..t.directions.len()).map(move |k| (t, k)))
            .collect();
        let run = |&(t, k): &(&Split, usize)| -> Result<PerStep<f64>, String> {
            let step = t.step(k, SENSITIVITY_STEP);
            let edits = ChainEdits {
                decay_branchings: HashMap::from([(t.parent.clone(), t.shifted(k, step))]),
                ..Default::default()
            };
            // `sensitivity` divides by the relative step; rescaled, `s` is dN
            // per unit along the direction.
            Ok(self
                .sensitivity(&self.solve_edited(&edits, c)?)
                .into_iter()
                .map(|per| {
                    per.into_iter()
                        .map(|(n, s)| (n, s * SENSITIVITY_STEP / step))
                        .collect()
                })
                .collect())
        };
        let results = in_parallel(&jobs, run);
        // The directions factor the ratios' covariance, so a parent's
        // first-order variance, `J C J^T`, is the sum of their squared
        // sensitivities, whatever the shape the ratios are drawn with.
        let mut by_parent: Vec<(String, PerStep<f64>)> = Vec::new();
        for ((t, k), sens) in jobs.into_iter().zip(results) {
            let sens = sens?;
            out.sensitivities.push(Sensitivity {
                source: "decay_branching",
                nuclide: t.parent.clone(),
                input: Input::Branching { direction: k },
                s: sens.clone(),
            });
            if k == 0 {
                by_parent.push((t.parent.clone(), vec![HashMap::new(); sens.len()]));
            }
            let (_, variance) = by_parent.last_mut().expect("direction 0 comes first");
            for (acc, per) in variance.iter_mut().zip(sens) {
                for (n, s) in per {
                    if s * s > 0.0 {
                        *acc.entry(n).or_insert(0.0) += s * s;
                    }
                }
            }
        }
        for (parent, variance) in by_parent {
            out.contributors.push(crate::uncertainty::Contributor {
                source: "decay_branching".to_string(),
                nuclide: parent,
                reaction: None,
                variance,
            });
        }
        Ok(())
    }
}

/// Order `contributors` by reach, largest first: the variance each gives,
/// summed over the last step's nuclides. Equal reaches go by source, nuclide
/// and reaction.
fn rank_by_reach(contributors: &mut [crate::uncertainty::Contributor]) {
    contributors.sort_by_cached_key(|c| {
        // Summed in name order, so that contributors that tie sum to the same
        // bits.
        let last: BTreeMap<_, _> = c.variance.last().into_iter().flatten().collect();
        let reach = last.into_values().fold(0.0, |sum, v| sum + v);
        // Never negative or NaN, so the bits order as the values do.
        (
            std::cmp::Reverse(reach.to_bits()),
            c.source.clone(),
            c.nuclide.clone(),
            c.reaction.clone(),
        )
    });
}

/// What [`first_order_contributors`] found: the contributions, the raw
/// sensitivities they were collapsed from, and the nominal inventory they are
/// sensitivities of.
struct FirstOrder {
    contributors: Vec<crate::uncertainty::Contributor>,
    sensitivities: Vec<Sensitivity>,
    nominal: Vec<HashMap<String, f64>>,
}

/// One input's first-order sensitivity: `[step][nuclide]` change in the
/// inventory per unit relative change of the input.
struct Sensitivity {
    source: &'static str,
    /// The nuclide whose data the input is.
    nuclide: String,
    input: Input,
    s: Vec<HashMap<String, f64>>,
}

/// Which input a sensitivity is to, and what its relative change is measured
/// against.
enum Input {
    /// One channel's rate on one spectrum, relative to its nominal rate.
    Rate { spectrum: usize, kind: String },
    /// A half-life, relative to its nominal.
    HalfLife { nominal: f64 },
    /// One of a sampled parent's directions, a factor of the covariance its
    /// ratios are drawn with: the sensitivity is per unit along it, so its
    /// change is the replica's drawn deviation in coordinates along the
    /// directions.
    Branching { direction: usize },
}

/// Everything needed to regenerate one replica's inputs exactly as the replica
/// drew them, without solving it again.
struct ReplicaDraws<'a> {
    seed: u64,
    per_spectrum: &'a [PerSpectrum],
    sampler: Option<&'a Sampler>,
    resonance: Option<&'a crate::resonance_rates::ResonanceRun>,
    half_life: Option<&'a HalfLifeSampling>,
    decay_branching: Option<&'a crate::decay_branching_uncertainty::Candidates>,
}

impl ReplicaDraws<'_> {
    /// Each sensitivity's input's relative change in `replica`, in order.
    fn relative_changes(&self, sensitivities: &[&Sensitivity], replica: u64) -> Vec<f64> {
        let needs = |f: fn(&Input) -> bool| sensitivities.iter().any(|s| f(&s.input));
        let rates: Vec<ReactionRates> = match self.sampler {
            Some(sampler) if needs(|i| matches!(i, Input::Rate { .. })) => {
                let draw = sampler.draw(self.seed, replica);
                // The replica that solved this draw computed its shifts
                // already, here or in an attribution sub-run on the same
                // seed, and they are a pure function of the replica.
                let shifts = self.resonance.map(|r| {
                    r.shifts(replica)
                        .expect("a replica's resonance shifts were computed when it was solved")
                });
                // At the rate level for every nuclide, a shielded one
                // included: the first-order image of the draw with each
                // collapse held at nominal, which is what the sensitivities
                // are taken against.
                (0..self.per_spectrum.len())
                    .map(|a| {
                        sampler
                            .perturb_with(
                                &draw,
                                a,
                                &self.per_spectrum[a].0,
                                shifts.as_ref().map(|s| &s[a]),
                                &BTreeSet::new(),
                            )
                            .0
                    })
                    .collect()
            }
            _ => Vec::new(),
        };
        let half_lives = match self.half_life {
            Some(h) if needs(|i| matches!(i, Input::HalfLife { .. })) => {
                crate::uncertainty::sample_half_lives(&h.candidates, self.seed, replica)
            }
            _ => HashMap::new(),
        };
        // A replica's drawn ratios, as coordinates along the directions the
        // sensitivities were taken on.
        let branchings: HashMap<&str, Vec<f64>> = match self.decay_branching {
            Some(b) if needs(|i| matches!(i, Input::Branching { .. })) => b
                .splits
                .iter()
                .map(|t| {
                    let z = crate::decay_branching_uncertainty::normals(t, self.seed, replica);
                    let (ratios, _) = t.ratios_for(&z);
                    (t.parent.as_str(), t.coordinates_of(&ratios))
                })
                .collect(),
            _ => HashMap::new(),
        };
        sensitivities
            .iter()
            .map(|s| match &s.input {
                Input::Rate { spectrum, kind } => {
                    let nominal = self.per_spectrum[*spectrum]
                        .0
                        .get(&s.nuclide)
                        .and_then(|r| r.get(kind))
                        .copied()
                        .unwrap_or(0.0);
                    let drawn = rates
                        .get(*spectrum)
                        .and_then(|r| r.get(&s.nuclide))
                        .and_then(|r| r.get(kind))
                        .copied()
                        .unwrap_or(nominal);
                    if nominal > 0.0 {
                        drawn / nominal - 1.0
                    } else {
                        0.0
                    }
                }
                Input::HalfLife { nominal } => half_lives
                    .get(&s.nuclide)
                    .map_or(0.0, |t| t / nominal - 1.0),
                Input::Branching { direction } => branchings
                    .get(s.nuclide.as_str())
                    .map_or(0.0, |z| z[*direction]),
            })
            .collect()
    }
}

/// How well `sensitivities` explain `ensemble`, `[step][nuclide]`, over every
/// nuclide with a spread at that step. A trace activation product is usually
/// what a reader asks about, so no density cut is applied.
///
/// Each replica's prediction is the nominal plus every sensitivity times its
/// input's relative change in that replica, regenerated by `draws` from the
/// replica's own seed, so it is the first-order image of exactly the draw the
/// replica was solved with.
fn linearity_of(
    ensemble: &Ensemble,
    first_order: &FirstOrder,
    sensitivities: &[&Sensitivity],
    draws: &ReplicaDraws<'_>,
) -> Vec<HashMap<String, crate::uncertainty::Linearity>> {
    use crate::uncertainty::{Linearity, LINEARITY_FLAG};
    let n_steps = first_order.nominal.len();
    let replicas = ensemble.replicas();
    // Contributors, keyed (source, nuclide), and which one each sensitivity
    // belongs to.
    let mut keys: Vec<(String, String)> = sensitivities
        .iter()
        .map(|s| (s.source.to_string(), s.nuclide.clone()))
        .collect();
    keys.sort();
    keys.dedup();
    let key_of: Vec<usize> = sensitivities
        .iter()
        .map(|s| {
            keys.binary_search(&(s.source.to_string(), s.nuclide.clone()))
                .expect("every sensitivity's key is listed")
        })
        .collect();

    // Outputs per step, and each one's replica values.
    let outputs: Vec<Vec<String>> = (0..n_steps)
        .map(|step| {
            let mut v: Vec<String> = ensemble
                .standard_deviation_at(step)
                .into_iter()
                .filter(|(_, s)| *s > 0.0)
                .map(|(n, _)| n)
                .collect();
            v.sort();
            v
        })
        .collect();
    let index: Vec<HashMap<&str, usize>> = outputs
        .iter()
        .map(|o| o.iter().enumerate().map(|(i, n)| (n.as_str(), i)).collect())
        .collect();
    let actual: Vec<Vec<Vec<f64>>> = outputs
        .iter()
        .enumerate()
        .map(|(step, o)| o.iter().map(|n| ensemble.samples_at(step, n)).collect())
        .collect();
    // Each sensitivity as sparse (step, output, value) over the tracked outputs.
    let sparse: Vec<Vec<(usize, usize, f64)>> = sensitivities
        .iter()
        .map(|s| {
            s.s.iter()
                .enumerate()
                .flat_map(|(step, per)| {
                    let index = &index[step];
                    per.iter()
                        .filter_map(move |(n, v)| index.get(n.as_str()).map(|&o| (step, o, *v)))
                })
                .collect()
        })
        .collect();
    // Each output's first replica, which the actual values are measured from.
    // The sums below are one-pass, and on raw densities `sum(a^2) - sum(a)^2/n`
    // cancels catastrophically once the spread is small against the density
    // (an exactly linear output read r2 0.004 at a relative spread of 2e-9).
    // Measured from a value inside the spread, every moment is of the spread's
    // own size. The prediction is measured from the nominal for the same
    // reason, which leaves only its first-order terms. Neither shift moves a
    // variance or a correlation.
    let reference: Vec<Vec<f64>> = actual
        .iter()
        .map(|o| {
            o.iter()
                .map(|samples| samples.first().copied().unwrap_or(0.0))
                .collect()
        })
        .collect();

    #[derive(Clone, Default)]
    struct Sums {
        a: f64,
        aa: f64,
        p: f64,
        pp: f64,
        ap: f64,
        r: f64,
        rr: f64,
    }
    #[derive(Clone, Default)]
    struct Term {
        c: f64,
        cc: f64,
        ac: f64,
    }
    let mut sums: Vec<Vec<Sums>> = outputs
        .iter()
        .map(|o| vec![Sums::default(); o.len()])
        .collect();
    let mut terms: Vec<Vec<HashMap<usize, Term>>> = outputs
        .iter()
        .map(|o| vec![HashMap::new(); o.len()])
        .collect();

    for replica in 0..replicas {
        let delta = draws.relative_changes(sensitivities, replica as u64);
        // Each output's prediction less the nominal: its first-order terms.
        let mut predicted: Vec<Vec<f64>> = outputs.iter().map(|o| vec![0.0; o.len()]).collect();
        let mut by_key: Vec<Vec<HashMap<usize, f64>>> = outputs
            .iter()
            .map(|o| vec![HashMap::new(); o.len()])
            .collect();
        for (k, entries) in sparse.iter().enumerate() {
            if delta[k] == 0.0 {
                continue;
            }
            for &(step, o, s) in entries {
                let term = s * delta[k];
                predicted[step][o] += term;
                *by_key[step][o].entry(key_of[k]).or_insert(0.0) += term;
            }
        }
        for (step, (actual_step, predicted_step)) in actual.iter().zip(&predicted).enumerate() {
            for (o, (samples, &p)) in actual_step.iter().zip(predicted_step).enumerate() {
                let a = samples[replica] - reference[step][o];
                let s = &mut sums[step][o];
                s.a += a;
                s.aa += a * a;
                s.p += p;
                s.pp += p * p;
                s.ap += a * p;
                s.r += a - p;
                s.rr += (a - p) * (a - p);
                for (&key, &c) in &by_key[step][o] {
                    let t = terms[step][o].entry(key).or_default();
                    t.c += c;
                    t.cc += c * c;
                    t.ac += a * c;
                }
            }
        }
    }

    let n = replicas as f64;
    let correlation_squared = |sa: f64, saa: f64, sb: f64, sbb: f64, sab: f64| -> f64 {
        let va = saa - sa * sa / n;
        let vb = sbb - sb * sb / n;
        let cab = sab - sa * sb / n;
        if va > 0.0 && vb > 0.0 {
            // At most 1 by Cauchy-Schwarz; the clamp only absorbs rounding.
            (cab * cab / (va * vb)).min(1.0)
        } else {
            0.0
        }
    };
    // The contributor ranked first by first-order variance at each output,
    // among the sources `sensitivities` cover. A per-source check is run on
    // that source's replicas alone, so another source's contributor ranking
    // first there says nothing about this source's linearity.
    let sources: std::collections::BTreeSet<&str> =
        sensitivities.iter().map(|s| s.source).collect();
    let first_ranked = |step: usize, nuclide: &str| -> Option<(String, String)> {
        first_order
            .contributors
            .iter()
            .filter(|c| c.reaction.is_none() && sources.contains(c.source.as_str()))
            .filter_map(|c| {
                let v = *c.variance.get(step)?.get(nuclide)?;
                Some(((c.source.clone(), c.nuclide.clone()), v))
            })
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(k, _)| k)
    };
    if replicas < 3 {
        return vec![HashMap::new(); n_steps];
    }
    (0..n_steps)
        .map(|step| {
            outputs[step]
                .iter()
                .enumerate()
                .filter_map(|(o, name)| {
                    let s = &sums[step][o];
                    let variance = s.aa - s.a * s.a / n;
                    if variance <= 0.0 || variance.is_nan() {
                        return None;
                    }
                    let residual_share = ((s.rr - s.r * s.r / n) / variance).max(0.0);
                    let r2 = correlation_squared(s.a, s.aa, s.p, s.pp, s.ap);
                    let by_contributor: BTreeMap<(String, String), f64> = terms[step][o]
                        .iter()
                        .map(|(&key, t)| {
                            (
                                keys[key].clone(),
                                correlation_squared(s.a, s.aa, t.c, t.cc, t.ac),
                            )
                        })
                        .collect();
                    let best = by_contributor
                        .iter()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|(k, _)| k.clone());
                    let ranking_agrees = match (first_ranked(step, name), best) {
                        (Some(a), Some(b)) => a == b,
                        _ => true,
                    };
                    Some((
                        name.clone(),
                        Linearity {
                            r2,
                            residual_share,
                            by_contributor,
                            ranking_agrees,
                            flagged: residual_share > LINEARITY_FLAG || !ranking_agrees,
                        },
                    ))
                })
                .collect()
        })
        .collect()
}

/// Merge one spectrum's coverage into the run's.
///
/// Merges the way [`Coverage::absorb`](crate::covariance_fold::Coverage::absorb)
/// does. Sets union; the per-nuclide counts (`skipped_cross_material`,
/// `skipped_other_file`, `skipped_nc`) and `mirrored_disagree` take the
/// larger, since a nuclide gives the same ones on every spectrum;
/// `unsupported_layouts` and `malformed` add, once per spectrum. A rate
/// fraction is kept at its SMALLEST over the spectra: a channel well covered
/// under one spectrum and barely covered under another is only as well covered
/// as the worse of the two, and reporting the better one would overstate what
/// the evaluation actually says.
fn merge_coverage(
    into: &mut crate::covariance_fold::Coverage,
    from: crate::covariance_fold::Coverage,
) {
    // Every field merges the way `absorb` merges it, and delegating is what
    // keeps that true: with two copies of the same rules, a field added to one
    // of them would be silently dropped by the other.
    into.absorb(from);
    // The one rule that is this function's own. `absorb` runs per nuclide
    // within one spectrum, where "no data" is final. Across spectra it is not:
    // a nuclide whose covariance was unusable against one spectrum and usable
    // against another has data, so the two sets are resolved here rather than
    // accumulated blindly.
    let covered = into.covered.clone();
    into.without_data.retain(|n| !covered.contains(n));
}

/// What one nuclide's cross-section load produced.
///
/// `Ok(Some(..))` loaded, `Ok(None)` absent and tolerable because it is a chain
/// daughter rather than something the material is made of, and `Err` refused.
type LoadOutcome = Result<Option<(String, std::sync::Arc<yamc_nuclide::Nuclide>)>, String>;

/// Collapse one material against one spectrum and fold its isomeric branching
/// into the chain: the rates, fission-yield weights and chain with this
/// spectrum's splits, what the shielding did, and what the branching rule did.
///
/// The rule is [`crate::branching_rule`]'s: each list is folded in the walk
/// that collapses its parent's transport total, so a state's production and
/// the total it comes out of are taken under the same weight and the same
/// shielded flux shape. A parent with no transport data has no rate to split,
/// and only its `(n,n')` lists, which carry their own rate, are folded, from
/// the partials alone.
///
/// Refuses the spectrum where the rule would rest more than
/// [`BRANCHING_RATE_TOLERANCE`](crate::branching_rule::BRANCHING_RATE_TOLERANCE) of a parent's removal rate on a clipped or
/// held value, reports MT=5's share of each parent's removal where the chain
/// does not model its residuals (see [`measure_unmodelled_mt5`]), and warns
/// where that is more than the tolerance of the material's own removal (see
/// [`unmodelled_mt5_warning`]).
pub(crate) fn collapse_and_fold(
    material: &Material,
    spectrum: &MultigroupSpectrum,
    chain: &Arc<HashMap<String, ChainNuclide>>,
    lists: &Lists,
    shielding: Option<&Shielding>,
    memo: Option<&CollapseMemo>,
) -> Result<(PerSpectrum, ShieldingInfo, BranchingReport), String> {
    let (collapse, info, mut report, mt5) =
        collapse_and_fold_unchecked(material, spectrum, chain, lists, shielding, memo)?;
    let rates = &collapse.0;
    crate::branching_rule::mark_mixing(&mut report, lists, &|n| library_of(material, n));
    report.unmodelled_mt5 = measure_unmodelled_mt5(chain, rates, &mt5);
    let densities = material.get_atoms_per_barn_cm().unwrap_or_default();
    refuse_clipped_or_held(&report.channels, rates, &densities, &|n| {
        library_of(material, n)
    })?;
    weigh_placeholders(&mut report.channels, rates, &densities);
    if let Some(warning) =
        unmodelled_mt5_warning(&report.unmodelled_mt5, rates, &mt5, &densities, &|n| {
            library_of(material, n)
        })
    {
        yamc_nuclide::output::warn(warning);
    }
    if shielding.is_some()
        && let Some(warning) = unshielded_warning(material, &info)
    {
        yamc_nuclide::output::warn(warning);
    }
    Ok((collapse, info, report))
}

/// A warning naming the nuclides the material is made of that a shielded run
/// could not shield, or `None` when every one of them was.
///
/// A run that asked for shielding and got none otherwise reads exactly like
/// one that got it, and the reason is only in `get_self_shielding_info`.
/// Daughters are left to that report: they are trace amounts, and a library
/// often has no elastic for them.
fn unshielded_warning(material: &Material, info: &ShieldingInfo) -> Option<String> {
    let mut missed: Vec<String> = info
        .not_shielded
        .iter()
        .filter(|(name, _)| material.nuclides.contains_key(*name))
        .map(|(name, why)| format!("{name} ({why})"))
        .collect();
    if missed.is_empty() {
        return None;
    }
    missed.sort();
    Some(format!(
        "self-shielding was requested but {} of the material's nuclides were \
         left unshielded, so their rates are the dilute ones: {}",
        missed.len(),
        missed.join(", ")
    ))
}

/// [`collapse_and_fold`] without what it checks and reports of the result,
/// with each parent's MT=5 rate beside it: the collapse and the fold alone.
///
/// What a self-shielded replica re-collapses with
/// ([`crate::shielded_replicas`]). Its rates are read as ratios to the
/// nominal collapse's, which was checked, and a replica's draw is not a
/// spectrum to refuse or warn about once per replica.
pub(crate) fn collapse_and_fold_unchecked(
    material: &Material,
    spectrum: &MultigroupSpectrum,
    chain: &Arc<HashMap<String, ChainNuclide>>,
    lists: &Lists,
    shielding: Option<&Shielding>,
    memo: Option<&CollapseMemo>,
) -> Result<
    (
        PerSpectrum,
        ShieldingInfo,
        BranchingReport,
        HashMap<String, f64>,
    ),
    String,
> {
    let Collapsed {
        mut rates,
        fy_weights,
        info,
        lists: walked,
        mt5,
    } = collapse_with_lists(
        material,
        chain,
        lists,
        &spectrum.masses,
        &spectrum.boundaries,
        1.0,
        shielding,
        memo,
    );
    let mut folded: HashMap<String, Vec<Option<ListRates>>> = walked
        .into_iter()
        .map(|(parent, per)| (parent, per.into_iter().map(Some).collect()))
        .collect();
    let groups: Vec<usize> = (0..spectrum.masses.len())
        .filter(|&g| spectrum.masses[g] != 0.0)
        .collect();
    for (parent, rules) in lists {
        if folded.contains_key(parent) {
            continue;
        }
        let per: Vec<Option<ListRates>> = rules
            .iter()
            .map(|rule| {
                (rule.kind == INELASTIC).then(|| {
                    fold_list(
                        &Bound {
                            rule,
                            total: None,
                            tail: &[],
                        },
                        &spectrum.masses,
                        &spectrum.boundaries,
                        groups.iter().copied(),
                        None,
                        1.0,
                    )
                })
            })
            .collect();
        folded.insert(parent.clone(), per);
    }
    let (folded_chain, report) = fold_branching_into_chain(chain, lists, &folded, &mut rates)?;
    Ok(((rates, fy_weights, folded_chain), info, report, mt5))
}

/// Which library a nuclide's cross sections came from, as a message should
/// name it: the keyword it was loaded by, else what its folder says.
fn library_of(material: &Material, nuclide: &str) -> Option<String> {
    let nd = material.nuclide_data.get(nuclide)?;
    nd.data_source
        .as_deref()
        .filter(|s| yamc_nuclide::storage::url_cache::is_keyword(s))
        .map(str::to_string)
        .or_else(|| nd.library.clone())
}

/// Apply folded branching lists to the chain and the rates.
///
/// Shared by the multigroup fold ([`collapse_and_fold`]) and the coupled path
/// ([`apply_coupled_branching`]), which differ only in where each list's
/// productions came from. Per list:
///
/// * `(n,n')`: the productions of the isomers are the rate, injected into
///   `rates` (there is no chain total for MT=4), and each grafted channel gets
///   its share of it;
/// * a complete list: each state's share is its production over the listed
///   states' productions, and re-partitions the mass those states carry in the
///   chain;
/// * a list of isomers only: each state's share is its production over the
///   transport total folded in the same walk, and the chain's other targets
///   for the reaction (the ground state) take the rest.
///
/// Each channel's clipped and held production is reported as a share of its
/// parent's removal; whether the run may go on is the caller's to decide
/// against the material (see [`refuse_clipped_or_held`]).
pub(crate) fn fold_branching_into_chain(
    chain: &Arc<HashMap<String, ChainNuclide>>,
    lists: &Lists,
    folded: &HashMap<String, Vec<Option<ListRates>>>,
    rates: &mut ReactionRates,
) -> Result<(Arc<HashMap<String, ChainNuclide>>, BranchingReport), String> {
    let mut refine: Fractions = HashMap::new();
    let mut channels: Vec<Resolved> = Vec::new();
    let mut dropped: Vec<(DroppedChannel, Option<f64>)> = Vec::new();
    let mut parents: Vec<&String> = lists.keys().collect();
    parents.sort();
    for parent in parents {
        let (Some(per), Some(nuc)) = (folded.get(parent), chain.get(parent)) else {
            continue;
        };
        for (rule, list_rates) in lists[parent].iter().zip(per) {
            // A parent with no transport data has no rate but `(n,n')` to
            // split, and its other lists were not folded.
            let Some(list_rates) = list_rates else {
                continue;
            };
            resolve_list(
                rule,
                list_rates,
                nuc,
                rates,
                &mut refine,
                &mut channels,
                &mut dropped,
            );
        }
    }

    // Measured against removal rates that include the `(n,n')` rates the
    // lists injected, so every list is judged against the same whole.
    let mut report = BranchingReport::default();
    for resolved in channels {
        let mut channel = resolved.channel;
        let removal = removal_rate(rates, &channel.parent);
        let share_of = |rate: f64| if removal > 0.0 { rate / removal } else { 0.0 };
        channel.removal_share = share_of(resolved.rate);
        channel.clipped_share = share_of(resolved.clipped);
        channel.extrapolated_share = share_of(resolved.extrapolated);
        report.channels.push(channel);
    }
    for (mut d, rate) in dropped {
        let removal = removal_rate(rates, &d.parent);
        d.removal_share = rate.map(|r| if removal > 0.0 { r / removal } else { 0.0 });
        report.dropped.push(d);
    }
    report.sources = crate::branching_rule::sources_used(&report.channels, lists);
    Ok((refine_chain(chain, &refine), report))
}

/// A channel's report, with the rates its shares are still to be taken of.
struct Resolved {
    channel: BranchingChannel,
    rate: f64,
    clipped: f64,
    extrapolated: f64,
}

/// Turn one folded list into its split, its report and whatever it drops.
fn resolve_list(
    rule: &ListRule,
    folded: &ListRates,
    nuc: &ChainNuclide,
    rates: &mut ReactionRates,
    refine: &mut Fractions,
    channels: &mut Vec<Resolved>,
    dropped: &mut Vec<(DroppedChannel, Option<f64>)>,
) {
    let (parent, kind) = (rule.parent.as_str(), rule.kind.as_str());
    let to_rate = folded.to_rate;
    let drop = |target: Option<&str>, reason: String, rate: Option<f64>| {
        (
            DroppedChannel {
                parent: parent.to_string(),
                reaction: kind.to_string(),
                target: target.map(str::to_string),
                reason,
                removal_share: None,
            },
            rate,
        )
    };
    for c in &rule.passed_over {
        dropped.push(drop(
            Some(&c.target),
            "an MF=9 yield passed over: the evaluation gives MF=10 partials for the same \
             reaction, which are used"
                .to_string(),
            None,
        ));
    }

    // Productions per target, duplicates summed (TENDL can book two levels to
    // one chain nuclide), in the order the list names them.
    let mut per_target: Vec<(String, f64)> = Vec::new();
    for (k, c) in rule.curves.iter().enumerate() {
        if !rule.produces[k] {
            continue;
        }
        let p = folded.production.get(k).copied().unwrap_or(0.0);
        match per_target.iter_mut().find(|(t, _)| *t == c.target) {
            Some((_, sum)) => *sum += p,
            None => per_target.push((c.target.clone(), p)),
        }
    }
    let produced: f64 = per_target.iter().map(|(_, p)| p).sum();

    let reaction_rate = if kind == INELASTIC {
        if produced <= 0.0 {
            return;
        }
        let rate = produced * to_rate;
        rates
            .entry(parent.to_string())
            .or_default()
            .insert(INELASTIC.to_string(), rate);
        rate
    } else {
        let rate = rates
            .get(parent)
            .and_then(|r| r.get(kind))
            .copied()
            .unwrap_or(0.0);
        if !nuc.reactions.iter().any(|r| r.kind == kind) {
            let size = (folded.has_total && folded.total > 0.0).then_some(folded.total * to_rate);
            dropped.push(drop(
                None,
                format!("the chain has no {kind} reaction for {parent}"),
                size,
            ));
            return;
        }
        if !folded.has_total {
            let why = match rule.mt {
                Some(mt) => format!("the cross-section library has no MT={mt} for {parent}"),
                None => format!("{kind} has no transport MT"),
            };
            dropped.push(drop(None, why, None));
            return;
        }
        if rate <= 0.0 {
            return;
        }
        rate
    };

    // The shares of the reaction this run drives.
    let whole = match rule.denominator {
        Denominator::ListedSum => produced,
        Denominator::TransportTotal if kind == INELASTIC => produced,
        Denominator::TransportTotal => folded.total,
    };
    if whole <= 0.0 {
        if kind != INELASTIC {
            dropped.push(drop(
                None,
                "the listed states produce nothing under this spectrum where the reaction \
                 does, so the chain's own split is kept"
                    .to_string(),
                Some(reaction_rate),
            ));
        }
        return;
    }
    // A light particle's is a multiplicity, which can exceed one; every
    // other list's is a share of its reaction.
    let shares: Vec<(String, f64)> = per_target
        .iter()
        .map(|(t, p)| {
            let f = p / whole;
            (t.clone(), if rule.emits { f } else { f.min(1.0) })
        })
        .collect();

    // What the chain can carry of it.
    let carried = |t: &str| {
        nuc.reactions
            .iter()
            .any(|r| r.kind == kind && r.target.as_deref() == Some(t))
    };
    for (t, f) in &shares {
        if !carried(t) {
            let went = match (kind, rule.has_remainder()) {
                (INELASTIC, _) => "it is not produced",
                (_, true) => "its share stays with the ground state",
                (_, false) => "its share goes to the other listed states",
            };
            dropped.push(drop(
                Some(t),
                format!("{t} is not in the chain, so {went}"),
                Some(f * reaction_rate),
            ));
        }
    }
    // `(n,X)` has no ground state to take a rest: its residuals are a
    // complete list and its particles are not shares.
    let remainder = rule.has_remainder() && kind != INELASTIC && kind != ANYTHING;
    if kind != INELASTIC && kind != ANYTHING {
        if remainder {
            let listed: f64 = shares
                .iter()
                .filter(|(t, _)| carried(t))
                .map(|(_, f)| f)
                .sum();
            let rest_carried = nuc.reactions.iter().any(|r| {
                r.kind == kind
                    && r.branching > 0.0
                    && r.target
                        .as_deref()
                        .is_some_and(|t| !shares.iter().any(|(s, _)| s == t))
            });
            if !rest_carried && listed < 1.0 {
                dropped.push(drop(
                    None,
                    "the rest of the reaction, the ground state's, has no target in the chain"
                        .to_string(),
                    Some((1.0 - listed) * reaction_rate),
                ));
            }
        } else if !nuc.reactions.iter().any(|r| {
            r.kind == kind
                && r.branching > 0.0
                && r.target.as_deref().is_some_and(carried_in(&shares))
        }) {
            dropped.push(drop(
                None,
                "the chain carries none of the listed states for this reaction, so its own \
                 split is kept"
                    .to_string(),
                Some(reaction_rate),
            ));
        }
    }

    let split = refine
        .entry(parent.to_string())
        .or_default()
        .entry(kind.to_string())
        .or_default();
    for (t, f) in &shares {
        *split.fractions.entry(t.clone()).or_insert(0.0) += f;
    }
    split.remainder = remainder;

    // The report: a share of the reaction, for `(n,n')` of the MT=4 total
    // where there is one.
    let report_whole = if kind == INELASTIC && folded.has_total && folded.total > 0.0 {
        folded.total
    } else {
        whole
    };
    let states: Vec<BranchingState> = per_target
        .iter()
        .map(|(t, p)| {
            let facts: Vec<&yani::BranchState> = rule
                .curves
                .iter()
                .filter(|c| c.target == *t)
                .flat_map(|c| c.states.iter())
                .collect();
            BranchingState {
                target: t.clone(),
                lfs: facts.iter().map(|s| s.lfs).collect(),
                level_route: facts.iter().map(|s| s.level_route.clone()).collect(),
                level_energy_difference: facts.iter().map(|s| s.level_energy_difference).collect(),
                share: p / report_whole,
            }
        })
        .collect();
    let denominator = match (rule.denominator, rule.yields) {
        (Denominator::ListedSum, false) => "sum of the listed partials",
        (Denominator::ListedSum, true) => "sum of the listed yields",
        (Denominator::TransportTotal, _) => "transport total",
    };
    let representation = if rule.emits {
        "multiplicity"
    } else if rule.is_absolute() {
        "absolute"
    } else {
        "share"
    };
    channels.push(Resolved {
        channel: BranchingChannel {
            parent: parent.to_string(),
            reaction: kind.to_string(),
            mt: rule
                .curves
                .iter()
                .flat_map(|c| c.states.iter())
                .map(|s| s.mt)
                .next(),
            file: if kind == ANYTHING {
                6
            } else if rule.yields {
                9
            } else {
                10
            },
            representation: representation.to_string(),
            complete: rule.complete,
            completeness_source: "converter (list_complete)".to_string(),
            denominator: denominator.to_string(),
            states,
            removal_share: 0.0,
            clipped_share: 0.0,
            extrapolated_share: 0.0,
            own_total_excess: rule.own_total_excess,
            normalisation: rule.curves.iter().find_map(|c| c.normalisation.clone()),
            source: rule.source.as_ref().map(|s| s.name.clone()),
            // Filled in by the caller, which knows where the totals came from.
            cross_section_library: None,
            placeholder: rule.placeholder.clone(),
        },
        rate: reaction_rate,
        clipped: folded.clipped * to_rate,
        extrapolated: folded.extrapolated * to_rate,
    });
}

/// Whether a chain target is one of the listed states.
fn carried_in(shares: &[(String, f64)]) -> impl Fn(&str) -> bool + '_ {
    move |t| shares.iter().any(|(s, _)| s == t)
}

/// `parent -> reaction kind -> folded split`.
type Fractions = HashMap<String, HashMap<String, Split>>;

/// One reaction's folded fractions, and what they are fractions of.
#[derive(Default)]
struct Split {
    /// `target -> fraction`.
    fractions: HashMap<String, f64>,
    /// Whether `fractions` are shares of the whole reaction, the chain's other
    /// targets for it (the ground state) taking the rest, rather than shares
    /// among the listed states, which re-partition only the mass those states
    /// already carry in the chain (see [`refine_chain`]): a complete list may
    /// cover only some of the chain's targets, as ENDF/B-VIII.1's La139
    /// (n,d3He) list of Xe135 and Xe135_m1 does on a chain that books the
    /// reaction to Xe134.
    remainder: bool,
}

/// Rewrite the chain's branching splits from per-target fractions; returns the
/// original chain untouched (no clone) when there is nothing to refine.
///
/// A split with a remainder sets each listed state to its share of the
/// reaction's mass and the chain's other targets to what is left, in the
/// proportions they carried. Every other split re-partitions the mass its
/// listed states already carry.
fn refine_chain(
    chain: &Arc<HashMap<String, ChainNuclide>>,
    refine: &Fractions,
) -> Arc<HashMap<String, ChainNuclide>> {
    if refine.is_empty() {
        return Arc::clone(chain);
    }

    let mut folded = (**chain).clone();
    for (parent, kinds) in refine {
        let nuc = match folded.get_mut(parent) {
            Some(n) => n,
            None => continue,
        };
        for (kind, split) in kinds {
            let tmap = &split.fractions;
            if kind.as_str() == INELASTIC {
                // Grafted self-inelastic channels: the folded fraction is the
                // share of the total (n,n') rate (the loaded branchings are
                // 0.0 placeholders), so assign it directly.
                for rx in Arc::make_mut(&mut nuc.reactions)
                    .iter_mut()
                    .filter(|r| &r.kind == kind)
                {
                    if let Some(t) = &rx.target
                        && let Some(&f) = tmap.get(t)
                    {
                        rx.branching = f;
                    }
                }
            } else if kind.as_str() == ANYTHING {
                // Every `(n,X)` row is assigned outright, from NaN: a residual
                // its share of the MT=5 rate, a light particle its
                // multiplicity, and a row the fold made nothing for (the one
                // saying no residual is given, or a product this spectrum
                // does not reach) zero.
                for rx in Arc::make_mut(&mut nuc.reactions)
                    .iter_mut()
                    .filter(|r| &r.kind == kind)
                {
                    rx.branching = rx
                        .target
                        .as_ref()
                        .and_then(|t| tmap.get(t))
                        .copied()
                        .unwrap_or(0.0);
                }
            } else if split.remainder {
                // Each fraction is a share of the whole reaction, and the
                // targets the list does not name take the rest in the
                // proportions they carried: the ground state, where the chain
                // books the reaction to it.
                let mut mass = 0.0;
                let mut rest_mass = 0.0;
                let mut listed = 0.0;
                for rx in nuc.reactions.iter().filter(|r| &r.kind == kind) {
                    mass += rx.branching;
                    match rx.target.as_deref().and_then(|t| tmap.get(t)) {
                        Some(&f) => listed += f,
                        None => rest_mass += rx.branching,
                    }
                }
                let left = mass * (1.0 - listed).max(0.0);
                for rx in Arc::make_mut(&mut nuc.reactions)
                    .iter_mut()
                    .filter(|r| &r.kind == kind)
                {
                    match rx.target.as_deref().and_then(|t| tmap.get(t)) {
                        Some(&f) => rx.branching = f * mass,
                        None if rest_mass > 0.0 => {
                            rx.branching = rx.branching / rest_mass * left;
                        }
                        None => {}
                    }
                }
            } else {
                // Nuclide-changing reactions already carry a fixed split. Only
                // re-partition the probability mass currently on the targets
                // that have folded fractions, preserving that mass (so the
                // reaction's total production still equals its rate even when
                // the branch data covers only a subset of the chain targets).
                let mut base_sum = 0.0;
                let mut f_sum = 0.0;
                for rx in nuc.reactions.iter().filter(|r| &r.kind == kind) {
                    if let Some(t) = &rx.target
                        && let Some(&f) = tmap.get(t)
                    {
                        base_sum += rx.branching;
                        f_sum += f;
                    }
                }
                if base_sum > 0.0 && f_sum > 0.0 {
                    for rx in Arc::make_mut(&mut nuc.reactions)
                        .iter_mut()
                        .filter(|r| &r.kind == kind)
                    {
                        if let Some(t) = &rx.target
                            && let Some(&f) = tmap.get(t)
                        {
                            rx.branching = (f / f_sum) * base_sum;
                        }
                    }
                }
            }
        }
    }

    Arc::new(folded)
}

/// What the coupled tally measured beside the partials, per list, for the
/// guards and the report (see [`TransmutationTallies::get_branching_diagnostics`]).
///
/// [`TransmutationTallies::get_branching_diagnostics`]: crate::TransmutationTallies::get_branching_diagnostics
#[derive(Clone, Debug, Default)]
pub struct CoupledDiagnostics {
    /// `parent -> kind -> (clipped, held)` production rates, on the footing of
    /// the partials.
    pub lists: HashMap<String, HashMap<String, (f64, f64)>>,
    /// `parent -> MT=4 total rate`, for reporting `(n,n')` shares of it.
    pub inelastic_totals: HashMap<String, f64>,
    /// `parent -> MT=5 rate`.
    pub mt5: HashMap<String, f64>,
    /// The tallied material's composition, atoms per barn-cm, which the
    /// unmodelled MT=5 warning weighs parents by (see
    /// `crate::branching_rule::unmodelled_mt5_warning`). Empty emits no
    /// warning; [`CoupledDiagnostics::with_material`] fills it.
    pub densities: HashMap<String, f64>,
    /// Where each of the material's nuclides' cross sections came from, for
    /// that guard's message.
    pub libraries: HashMap<String, String>,
}

impl CoupledDiagnostics {
    /// The same diagnostics, with the composition and libraries of the
    /// material the tally was scored in, which the MT=5 guard needs and the
    /// tally does not keep.
    pub fn with_material(mut self, material: &Material) -> Self {
        self.densities = material.get_atoms_per_barn_cm().unwrap_or_default();
        self.libraries = material
            .nuclide_data
            .keys()
            .filter_map(|n| library_of(material, n).map(|l| (n.clone(), l)))
            .collect();
        self
    }
}

/// One list folded from a tally's partials: each target's tallied production
/// on its first producing curve, so the per-target sum in `resolve_list`
/// counts it once, beside the tallied total it is a split of.
fn coupled_list(
    rule: &ListRule,
    per_target: &[(String, f64)],
    rates: &ReactionRates,
    diagnostics: Option<&CoupledDiagnostics>,
) -> ListRates {
    let (parent, kind) = (rule.parent.as_str(), rule.kind.as_str());
    let mut production = vec![0.0; rule.curves.len()];
    for (t, p) in per_target {
        if let Some(k) = rule
            .curves
            .iter()
            .zip(&rule.produces)
            .position(|(c, produces)| *produces && c.target == *t)
        {
            production[k] += p;
        }
    }
    let total = if kind == INELASTIC {
        diagnostics.and_then(|d| d.inelastic_totals.get(parent).copied())
    } else {
        rates.get(parent).and_then(|r| r.get(kind)).copied()
    };
    let (clipped, extrapolated) = diagnostics
        .and_then(|d| d.lists.get(parent))
        .and_then(|k| k.get(&rule.label()))
        .copied()
        .unwrap_or((0.0, 0.0));
    // The tally scores a list only where the parent has the transport
    // cross section, so every list but `(n,n')` has its total; a missing
    // rate is a zero one.
    let has_total = kind != INELASTIC || total.is_some();
    ListRates {
        production,
        to_rate: 1.0,
        total: total.unwrap_or(0.0),
        clipped,
        extrapolated,
        has_total,
    }
}

/// [`apply_coupled_branching`]'s folds on every list of `lists`, the
/// chain's own (see [`build_lists`]), in its order: a list the tally made no
/// partial for is `None`, which the re-fold passes over as the coupled fold
/// leaves it out. `rates` are the tallied totals before any fold.
fn coupled_list_rates(
    lists: &Lists,
    partial_rates: &PartialRates,
    rates: &ReactionRates,
    diagnostics: Option<&CoupledDiagnostics>,
) -> HashMap<String, Vec<Option<ListRates>>> {
    let mut out = HashMap::new();
    for (parent, tallied_kinds) in partial_rates {
        let Some(rules) = lists.get(parent) else {
            continue;
        };
        let per = rules
            .iter()
            .map(|rule| {
                tallied_kinds
                    .get(&rule.kind)
                    .map(|t| coupled_list(rule, t, rates, diagnostics))
            })
            .collect();
        out.insert(parent.clone(), per);
    }
    out
}

/// Apply the isomeric-branching overlay on the coupled path.
///
/// The tally scores each list the way [`crate::branching_rule`] defines it,
/// at the collision energies, so its partials are already the productions:
/// a state's share of its reaction's transport total for every list on one of
/// the material's own nuclides, and the `(n,n')` partials folded from the
/// union-grid flux moments for every other chain parent. What remains is what
/// the multigroup fold does with its folded lists (`fold_branching_into_chain`),
/// with the tallied totals in place of the collapsed ones.
///
/// `diagnostics` carries the clipped and held production, which the nominal
/// run is guarded with, and the MT=5 rates it reports; a statistical replica,
/// re-drawn from a nominal already guarded, passes `None`, and its report is
/// empty of them.
pub fn apply_coupled_branching(
    chain: &Arc<HashMap<String, ChainNuclide>>,
    branch: &BranchTable,
    partial_rates: &PartialRates,
    rates: &mut ReactionRates,
    diagnostics: Option<&CoupledDiagnostics>,
) -> Result<(Arc<HashMap<String, ChainNuclide>>, BranchingReport), String> {
    let mut lists: Lists = HashMap::new();
    let mut folded: HashMap<String, Vec<Option<ListRates>>> = HashMap::new();
    let mut parents: Vec<&String> = partial_rates.keys().collect();
    parents.sort();
    for parent in parents {
        let (Some(kinds), true) = (branch.curves().get(parent), chain.contains_key(parent)) else {
            continue;
        };
        let tallied_kinds = &partial_rates[parent];
        let mut names: Vec<&String> = tallied_kinds.keys().collect();
        names.sort();
        for kind in names {
            let Some(curves) = kinds.get(kind) else {
                continue;
            };
            for rule in ListRule::all(
                parent,
                kind,
                curves,
                crate::branching_rule::ListSource::of(branch, parent, kind),
            )? {
                folded
                    .entry(parent.clone())
                    .or_default()
                    .push(Some(coupled_list(
                        &rule,
                        &tallied_kinds[kind],
                        rates,
                        diagnostics,
                    )));
                lists.entry(parent.clone()).or_default().push(rule);
            }
        }
    }
    let (folded_chain, mut report) = fold_branching_into_chain(chain, &lists, &folded, rates)?;
    crate::branching_rule::mark_mixing(&mut report, &lists, &|n| {
        diagnostics.and_then(|d| d.libraries.get(n).cloned())
    });
    if let Some(d) = diagnostics {
        report.unmodelled_mt5 = measure_unmodelled_mt5(chain, rates, &d.mt5);
        refuse_clipped_or_held(&report.channels, rates, &d.densities, &|n| {
            d.libraries.get(n).cloned()
        })?;
        weigh_placeholders(&mut report.channels, rates, &d.densities);
        if let Some(warning) =
            unmodelled_mt5_warning(&report.unmodelled_mt5, rates, &d.mt5, &d.densities, &|n| {
                d.libraries.get(n).cloned()
            })
        {
            yamc_nuclide::output::warn(warning);
        }
    }
    Ok((folded_chain, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::branching_rule::curve_interp;
    use std::collections::HashMap;
    use yamc_materials::material::Material;
    use yamc_nuclide::nuclide::Nuclide;
    use yamc_nuclide::reaction::Reaction;
    use yani::{BranchCurve, BranchQuantity, BranchState, ChainNuclide, ChainReaction};

    /// A minimal material (no cross-section data); enough for the (n,n') path,
    /// which uses the branching partials directly rather than cross-section data.
    fn dummy_material() -> Material {
        Material::new(
            HashMap::from([("Pb204".to_string(), 1.0e-3)]),
            "atom",
            "sum",
            None,
        )
        .unwrap()
    }

    /// The converter's facts for one state: `complete` says whether its list
    /// names the ground state.
    fn facts(mt: i32, lfs: i32, complete: bool) -> Arc<[BranchState]> {
        Arc::from(vec![BranchState {
            mt,
            lfs,
            lmf: Some(10),
            list_complete: complete,
            level_route: if lfs == 0 { "ground" } else { "energy" }.to_string(),
            level_energy: 0.0,
            level_energy_difference: Some(0.0),
            match_energy: None,
            match_half_life: None,
            mf3_cross_section: None,
        }])
    }

    fn curve(
        target: &str,
        quantity: BranchQuantity,
        energy: &[f64],
        values: &[f64],
        complete: bool,
    ) -> Arc<BranchCurve> {
        let lfs = if target.contains("_m") { 1 } else { 0 };
        Arc::new(BranchCurve {
            target: target.to_string(),
            quantity,
            energy: energy.into(),
            values: values.to_vec(),
            states: facts(0, lfs, complete),
            normalisation: None,
        })
    }

    /// The rates, the folded chain and the report of one collapse.
    type Folded = (
        ReactionRates,
        Arc<HashMap<String, ChainNuclide>>,
        BranchingReport,
    );

    /// Collapse and fold one material against one spectrum, as a solve does.
    fn fold(
        material: &Material,
        chain: &Arc<HashMap<String, ChainNuclide>>,
        branch: &BranchTable,
        spectrum: &MultigroupSpectrum,
    ) -> Result<Folded, String> {
        let lists = build_lists(chain, branch)?;
        let ((rates, _, folded), _, report) =
            collapse_and_fold(material, spectrum, chain, &lists, None, None)?;
        Ok((rates, folded, report))
    }

    fn one_group(lo: f64, hi: f64) -> MultigroupSpectrum {
        MultigroupSpectrum {
            boundaries: vec![lo, hi],
            masses: vec![1.0],
            flux_error: None,
        }
    }

    fn nuclide_entry(name: &str, reactions: Vec<ChainReaction>) -> ChainNuclide {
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

    /// Lithium warns only when it is irradiated and the network gives Li6 no
    /// triton channel: ENDF/B-VIII.1's `(n,t)` keeps quiet, TENDL-2025's
    /// TALYS lithium (capture and (n,p) only) and a missing Li6 do not.
    #[test]
    fn lithium_without_a_triton_channel_is_caught() {
        let lithium = Material::new(
            HashMap::from([("Li6".to_string(), 1e-3), ("Li7".to_string(), 1e-2)]),
            "atom",
            "sum",
            None,
        )
        .unwrap();
        let irradiated = [TransmuteStep {
            dt: 1.0,
            irradiation: Some((0, 1e14)),
        }];
        let cooled = [TransmuteStep {
            dt: 1.0,
            irradiation: None,
        }];
        let chain =
            |reactions| HashMap::from([("Li6".to_string(), nuclide_entry("Li6", reactions))]);
        let endf = chain(vec![
            edge("(n,t)", "He4", 1.0),
            edge("(n,gamma)", "Li7", 1.0),
        ]);
        let tendl = chain(vec![
            edge("(n,p)", "He6", 1.0),
            edge("(n,gamma)", "Li7", 1.0),
        ]);
        assert!(!lithium_breeds_nothing(&lithium, &irradiated, &endf));
        assert!(lithium_breeds_nothing(&lithium, &irradiated, &tendl));
        assert!(lithium_breeds_nothing(
            &lithium,
            &irradiated,
            &HashMap::new()
        ));
        assert!(!lithium_breeds_nothing(&lithium, &cooled, &tendl));
        assert!(!lithium_breeds_nothing(
            &dummy_material(),
            &irradiated,
            &tendl
        ));
    }

    fn edge(kind: &str, target: &str, branching: f64) -> ChainReaction {
        ChainReaction {
            kind: kind.to_string(),
            target: Some(target.to_string()),
            branching,
            branching_uncertainty: None,
            evaluated_branching: None,
            multiplicity: None,
            q_value: None,
        }
    }

    /// A single-parent chain with a grafted `(n,n')` metastable channel and a
    /// flat 0.1 barn partial cross section folds to the expected rate, and the
    /// grafted channel's branching becomes 1.0 (single metastable target),
    /// from the partial alone where the parent has no cross sections.
    #[test]
    fn fold_nnprime_injects_rate_and_branching() {
        let chain = Arc::new(HashMap::from([(
            "Pb204".to_string(),
            nuclide_entry("Pb204", vec![edge("(n,n')", "Pb204_m1", 1.0)]),
        )]));
        let mut branch: BranchTable = BranchTable::new();
        branch
            .curves_mut()
            .entry("Pb204".to_string())
            .or_default()
            .insert(
                "(n,n')".to_string(),
                vec![curve(
                    "Pb204_m1",
                    BranchQuantity::CrossSection,
                    &[1.0, 1.0e8],
                    &[0.1, 0.1],
                    true,
                )],
            );
        let (rates, folded, report) =
            fold(&dummy_material(), &chain, &branch, &one_group(1.0, 1.0e8)).unwrap();
        let rate = rates["Pb204"]["(n,n')"];
        assert!((rate - 0.1 * 1.0e-24).abs() < 1e-40, "got {rate}");
        let br = folded["Pb204"].reactions[0].branching;
        assert!((br - 1.0).abs() < 1e-12, "got {br}");
        let channel = &report.channels[0];
        assert_eq!(channel.representation, "absolute");
        assert_eq!(channel.denominator, "transport total");
        assert_eq!(channel.states[0].level_route, vec!["energy".to_string()]);
    }

    /// With no branching overlay the original chain Arc is returned unchanged.
    #[test]
    fn fold_no_overlay_is_identity() {
        let chain = Arc::new(HashMap::new());
        let (rates, folded, report) = fold(
            &dummy_material(),
            &chain,
            &BranchTable::new(),
            &one_group(1.0, 1.0e8),
        )
        .unwrap();
        assert!(Arc::ptr_eq(&chain, &folded), "empty overlay must not clone");
        assert!(rates.is_empty());
        assert!(report.is_empty());
    }

    /// A branching file written before the converter stored its facts cannot
    /// say what a partial means, so it is refused rather than guessed at.
    #[test]
    fn a_list_without_facts_is_refused() {
        let chain = indium_chain();
        let mut branch = BranchTable::new();
        let mut legacy = curve(
            "In114_m1",
            BranchQuantity::CrossSection,
            &[1.0e7, 2.0e7],
            &[0.0, 1.5],
            false,
        );
        Arc::make_mut(&mut legacy).states = Arc::from(Vec::new());
        branch
            .curves_mut()
            .entry("In115".to_string())
            .or_default()
            .insert("(n,2n)".to_string(), vec![legacy]);
        let err = build_lists(&chain, &branch).err().expect("refused");
        assert!(err.contains("carries no list facts"), "{err}");
    }

    /// A chain with a two-target `(n,2n)` split for direct-rate tests:
    /// base branching 0.7 ground / 0.3 metastable.
    fn split_chain() -> Arc<HashMap<String, ChainNuclide>> {
        Arc::new(HashMap::from([(
            "X".to_string(),
            nuclide_entry(
                "X",
                vec![edge("(n,2n)", "X_g", 0.7), edge("(n,2n)", "X_m1", 0.3)],
            ),
        )]))
    }

    /// X's `(n,2n)` as a complete MF=10 list naming both states.
    fn split_branch() -> BranchTable {
        let mut branch = BranchTable::new();
        branch
            .curves_mut()
            .entry("X".to_string())
            .or_default()
            .insert(
                "(n,2n)".to_string(),
                vec![
                    curve(
                        "X_g",
                        BranchQuantity::CrossSection,
                        &[1.0, 1.0e8],
                        &[1.0, 1.0],
                        true,
                    ),
                    curve(
                        "X_m1",
                        BranchQuantity::CrossSection,
                        &[1.0, 1.0e8],
                        &[1.0, 1.0],
                        true,
                    ),
                ],
            );
        branch
    }

    fn coupled(
        chain: &Arc<HashMap<String, ChainNuclide>>,
        branch: &BranchTable,
        partials: &PartialRates,
        rates: &mut ReactionRates,
    ) -> Arc<HashMap<String, ChainNuclide>> {
        apply_coupled_branching(chain, branch, partials, rates, None)
            .unwrap()
            .0
    }

    /// Directly-scored `(n,n')` partial rates inject the summed rate and set
    /// the grafted branching, mirroring the fold's semantics.
    #[test]
    fn apply_partials_nnprime_injects_rate_and_branching() {
        let chain = Arc::new(HashMap::from([(
            "Pb204".to_string(),
            nuclide_entry("Pb204", vec![edge("(n,n')", "Pb204_m1", 1.0)]),
        )]));
        let mut branch = BranchTable::new();
        branch
            .curves_mut()
            .entry("Pb204".to_string())
            .or_default()
            .insert(
                "(n,n')".to_string(),
                vec![curve(
                    "Pb204_m1",
                    BranchQuantity::CrossSection,
                    &[1.0, 1.0e8],
                    &[0.1, 0.1],
                    true,
                )],
            );
        let mut partials: PartialRates = HashMap::new();
        partials.entry("Pb204".to_string()).or_default().insert(
            "(n,n')".to_string(),
            vec![("Pb204_m1".to_string(), 1.0e-25)],
        );
        let mut rates: ReactionRates = HashMap::new();
        let folded = coupled(&chain, &branch, &partials, &mut rates);
        let rate = rates["Pb204"]["(n,n')"];
        assert!((rate - 1.0e-25).abs() < 1e-40, "got {rate}");
        let br = folded["Pb204"].reactions[0].branching;
        assert!((br - 1.0).abs() < 1e-12, "got {br}");
    }

    fn branching_in(chain: &HashMap<String, ChainNuclide>, parent: &str, target: &str) -> f64 {
        chain[parent]
            .reactions
            .iter()
            .find(|r| r.target.as_deref() == Some(target))
            .unwrap()
            .branching
    }

    /// Productions of a complete list re-partition the base branching mass by
    /// their shares: 3:1 on a 0.7/0.3 base split become 0.75/0.25.
    #[test]
    fn apply_partials_repartitions_split() {
        let chain = split_chain();
        let mut partials: PartialRates = HashMap::new();
        partials.entry("X".to_string()).or_default().insert(
            "(n,2n)".to_string(),
            vec![("X_g".to_string(), 3.0e-24), ("X_m1".to_string(), 1.0e-24)],
        );
        let tallied = HashMap::from([(
            "X".to_string(),
            HashMap::from([("(n,2n)".to_string(), 4.0e-24)]),
        )]);
        let mut rates = tallied.clone();
        let folded = coupled(&chain, &split_branch(), &partials, &mut rates);
        assert_eq!(rates, tallied, "non-(n,n') kinds must not inject rates");
        assert!((branching_in(&folded, "X", "X_g") - 0.75).abs() < 1e-12);
        assert!((branching_in(&folded, "X", "X_m1") - 0.25).abs() < 1e-12);
    }

    /// The overlay re-partitions only the mass on the base chain's product,
    /// so it is live only when that product is one of the overlay's listed
    /// states. ENDF/B-VIII.1 lists La139 (n,d3He) Xe135 and Xe135_m1, and the
    /// reaction table must put the base edge on Xe135 (139 + 1 - 2 - 3) for
    /// the Xe135_m1 graft to receive anything.
    #[test]
    fn la139_n_d3he_overlay_moves_mass_onto_its_listed_states() {
        let (dz, da) = endf::chain::reaction_info("(n,d3He)")
            .unwrap()
            .particles()
            .delta();
        assert_eq!(57 + dz, 54, "(n,d3He) on La must land on Xe");
        let product = format!("Xe{}", 139 + da);

        let la139 = |product: &str| {
            Arc::new(HashMap::from([(
                "La139".to_string(),
                // The base edge, then the 0.0 graft chain_arrow adds.
                nuclide_entry(
                    "La139",
                    vec![
                        edge("(n,d3He)", product, 1.0),
                        edge("(n,d3He)", "Xe135_m1", 0.0),
                    ],
                ),
            )]))
        };
        // The list as ENDF/B-VIII.1 gives it: Xe135 and Xe135_m1, complete.
        let mut branch = BranchTable::new();
        branch
            .curves_mut()
            .entry("La139".to_string())
            .or_default()
            .insert(
                "(n,d3He)".to_string(),
                ["Xe135", "Xe135_m1"]
                    .iter()
                    .map(|t| {
                        curve(
                            t,
                            BranchQuantity::CrossSection,
                            &[1.0, 1.0e8],
                            &[1.0, 1.0],
                            true,
                        )
                    })
                    .collect(),
            );
        let mut partials: PartialRates = HashMap::new();
        partials.entry("La139".to_string()).or_default().insert(
            "(n,d3He)".to_string(),
            vec![
                ("Xe135".to_string(), 3.0e-30),
                ("Xe135_m1".to_string(), 1.0e-30),
            ],
        );
        let split = |product: &str| -> Vec<(String, f64)> {
            let mut rates: ReactionRates = HashMap::from([(
                "La139".to_string(),
                HashMap::from([("(n,d3He)".to_string(), 4.0e-30)]),
            )]);
            let folded = coupled(&la139(product), &branch, &partials, &mut rates);
            folded["La139"]
                .reactions
                .iter()
                .map(|r| (r.target.clone().unwrap(), r.branching))
                .collect()
        };

        // On the wrong product, Xe134, nothing the overlay lists holds any
        // mass.
        assert_eq!(
            split("Xe134"),
            [("Xe134".to_string(), 1.0), ("Xe135_m1".to_string(), 0.0)]
        );
        let fixed = split(&product);
        assert_eq!(fixed[0].0, "Xe135");
        assert!((fixed[0].1 - 0.75).abs() < 1e-12, "{fixed:?}");
        assert!((fixed[1].1 - 0.25).abs() < 1e-12, "{fixed:?}");
    }

    /// All-zero productions (flux never reached the thresholds) keep the base
    /// split; nothing is cloned.
    #[test]
    fn apply_partials_zero_total_keeps_base_split() {
        let chain = split_chain();
        let mut partials: PartialRates = HashMap::new();
        partials.entry("X".to_string()).or_default().insert(
            "(n,2n)".to_string(),
            vec![("X_g".to_string(), 0.0), ("X_m1".to_string(), 0.0)],
        );
        let mut rates: ReactionRates = HashMap::from([(
            "X".to_string(),
            HashMap::from([("(n,2n)".to_string(), 1.0e-24)]),
        )]);
        let folded = coupled(&chain, &split_branch(), &partials, &mut rates);
        assert!(Arc::ptr_eq(&chain, &folded), "zero rates must not refine");
    }

    /// Duplicate curves for the same (kind, target), which really occur in
    /// TENDL branching data (two LFS levels mapped to one chain nuclide), must
    /// have their rates summed into the fraction, not overwrite each other.
    #[test]
    fn apply_partials_sums_duplicate_targets() {
        let chain = split_chain();
        let mut branch = split_branch();
        let list = branch
            .curves_mut()
            .get_mut("X")
            .unwrap()
            .get_mut("(n,2n)")
            .unwrap();
        let duplicate = list[0].clone();
        list.insert(1, duplicate);
        let mut partials: PartialRates = HashMap::new();
        partials.entry("X".to_string()).or_default().insert(
            "(n,2n)".to_string(),
            vec![
                ("X_g".to_string(), 1.0e-24),
                ("X_g".to_string(), 2.0e-24), // duplicate target
                ("X_m1".to_string(), 1.0e-24),
            ],
        );
        let mut rates: ReactionRates = HashMap::from([(
            "X".to_string(),
            HashMap::from([("(n,2n)".to_string(), 4.0e-24)]),
        )]);
        let folded = coupled(&chain, &branch, &partials, &mut rates);
        // Ground share = (1 + 2) / 4 of the base mass 1.0.
        assert!((branching_in(&folded, "X", "X_g") - 0.75).abs() < 1e-12);
        assert!((branching_in(&folded, "X", "X_m1") - 0.25).abs() < 1e-12);
    }

    /// Empty partial rates return the original chain Arc untouched.
    #[test]
    fn apply_partials_empty_is_identity() {
        let chain = split_chain();
        let mut rates: ReactionRates = HashMap::new();
        let folded = coupled(&chain, &split_branch(), &HashMap::new(), &mut rates);
        assert!(Arc::ptr_eq(&chain, &folded));
        assert!(rates.is_empty());
    }

    /// A transport reaction on its own grid, for the folds that divide by one.
    fn reaction(mt: i32, energy: Vec<f64>, cross_section: Vec<f64>) -> Reaction {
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

    /// In115 with only the given transport reactions loaded, at 294 K.
    fn indium(reactions: Vec<Reaction>) -> Material {
        let temperature = "294".to_string();
        let by_mt: HashMap<i32, Arc<Reaction>> = reactions
            .into_iter()
            .map(|r| (r.mt_number, Arc::new(r)))
            .collect();
        let nuclide = Nuclide {
            name: Some("In115".to_string()),
            element: None,
            atomic_symbol: Some("In".to_string()),
            atomic_number: Some(49),
            neutron_number: Some(66),
            mass_number: Some(115),
            atomic_weight_ratio: Some(113.9),
            library: None,
            energy: None,
            reactions: vec![by_mt],
            fissionable: false,
            available_temperatures: vec![temperature.clone()],
            loaded_temperatures: vec![temperature.clone()],
            data_path: None,
            data_source: None,
            fission_nu: None,
            fast_xs: vec![],
            urr_data: vec![],
            urr_present: false,
            fission_photon_release: None,
            covariance: None,
            angular_covariance: None,
            nubar_covariance: None,
            spectrum_covariance: None,
            resonance_parameters: None,
            elastic_flat_cache: Default::default(),
            fission_chi_flat_cache: Default::default(),
            delayed_neutron_cache: Default::default(),
            inelastic_angle_flat_cache: Default::default(),
            load_scope: Default::default(),
        };
        let mut m = Material::new(
            HashMap::from([("In115".to_string(), 1.0e-3)]),
            "atom",
            "sum",
            None,
        )
        .unwrap();
        m.set_temperature(&temperature);
        m.nuclide_data
            .insert("In115".to_string(), Arc::new(nuclide));
        m
    }

    /// In115 as the ENDF/B-VIII.1 overlay leaves it: each reaction's ground
    /// state at 1.0 from the base chain and its isomer grafted at 0.0.
    fn indium_chain() -> Arc<HashMap<String, ChainNuclide>> {
        Arc::new(HashMap::from([(
            "In115".to_string(),
            nuclide_entry(
                "In115",
                vec![
                    edge("(n,gamma)", "In116", 1.0),
                    edge("(n,gamma)", "In116_m1", 0.0),
                    edge("(n,2n)", "In114", 1.0),
                    edge("(n,2n)", "In114_m1", 0.0),
                ],
            ),
        )]))
    }

    fn branching_of(chain: &HashMap<String, ChainNuclide>, kind: &str, target: &str) -> f64 {
        chain["In115"]
            .reactions
            .iter()
            .find(|r| r.kind == kind && r.target.as_deref() == Some(target))
            .unwrap()
            .branching
    }

    fn indium_branch(kind: &str, curves: Vec<Arc<BranchCurve>>) -> BranchTable {
        let mut branch = BranchTable::new();
        branch
            .curves_mut()
            .entry("In115".to_string())
            .or_default()
            .insert(kind.to_string(), curves);
        branch
    }

    /// ENDF/B-VIII.1 In115 (n,gamma): MF=9 lists In116_m1 alone, at a flat
    /// 0.79. The share is the weighted yield itself, whatever shape the capture
    /// cross section has, and In116 keeps the rest.
    #[test]
    fn an_isomer_only_yield_is_its_weighted_yield() {
        let material = indium(vec![reaction(102, vec![1.0e-5, 1.0e7], vec![100.0, 1.0])]);
        let branch = indium_branch(
            "(n,gamma)",
            vec![curve(
                "In116_m1",
                BranchQuantity::Yield,
                &[1.0e-5, 2.0e7],
                &[0.79, 0.79],
                false,
            )],
        );
        let spectrum = MultigroupSpectrum {
            boundaries: vec![1.0e-5, 1.0, 1.0e3, 1.0e7],
            masses: vec![0.5, 0.3, 0.2],
            flux_error: None,
        };
        let (rates, folded, report) = fold(&material, &indium_chain(), &branch, &spectrum).unwrap();
        let m = branching_of(&folded, "(n,gamma)", "In116_m1");
        let g = branching_of(&folded, "(n,gamma)", "In116");
        assert!((m - 0.79).abs() < 1e-12, "In116_m1 {m}");
        assert!((g - 0.21).abs() < 1e-12, "In116 {g}");
        assert_eq!(
            rates["In115"].len(),
            1,
            "only the split moves, never the rate"
        );
        let channel = &report.channels[0];
        assert_eq!(
            (
                channel.file,
                channel.representation.as_str(),
                channel.complete
            ),
            (9, "share", false)
        );
        assert_eq!(channel.denominator, "transport total");
    }

    /// An energy-dependent yield is weighted by the flux and the cross section
    /// and not renormalized: a linear 0.2 to 0.6 yield under a flat cross
    /// section averages 0.3 and 0.5 over two groups holding 1/4 and 3/4 of the
    /// flux, 0.45 in all.
    #[test]
    fn an_isomer_only_yield_is_weighted_not_renormalized() {
        let material = indium(vec![reaction(102, vec![0.0, 1.0e8], vec![2.0, 2.0])]);
        let branch = indium_branch(
            "(n,gamma)",
            vec![curve(
                "In116_m1",
                BranchQuantity::Yield,
                &[0.0, 1.0e8],
                &[0.2, 0.6],
                false,
            )],
        );
        let spectrum = MultigroupSpectrum {
            boundaries: vec![0.0, 5.0e7, 1.0e8],
            masses: vec![0.25, 0.75],
            flux_error: None,
        };
        let (_, folded, _) = fold(&material, &indium_chain(), &branch, &spectrum).unwrap();
        let m = branching_of(&folded, "(n,gamma)", "In116_m1");
        let g = branching_of(&folded, "(n,gamma)", "In116");
        assert!((m - 0.45).abs() < 1e-12, "In116_m1 {m}");
        assert!((g - 0.55).abs() < 1e-12, "In116 {g}");
    }

    /// ENDF/B-VIII.1 In115 (n,2n): MF=10 lists In114_m1 alone. Its share is
    /// its partial rate over the transport total's, here a partial at 3/4 of
    /// the (n,2n) cross section, and In114 keeps the other quarter.
    #[test]
    fn an_isomer_only_partial_is_a_share_of_the_transport_total() {
        let material = indium(vec![reaction(16, vec![1.0e7, 2.0e7], vec![0.0, 2.0])]);
        let branch = indium_branch(
            "(n,2n)",
            vec![curve(
                "In114_m1",
                BranchQuantity::CrossSection,
                &[1.0e7, 2.0e7],
                &[0.0, 1.5],
                false,
            )],
        );
        let spectrum = MultigroupSpectrum {
            boundaries: vec![1.0e6, 1.2e7, 2.0e7],
            masses: vec![0.5, 0.5],
            flux_error: None,
        };
        let (_, folded, report) = fold(&material, &indium_chain(), &branch, &spectrum).unwrap();
        let m = branching_of(&folded, "(n,2n)", "In114_m1");
        let g = branching_of(&folded, "(n,2n)", "In114");
        assert!((m - 0.75).abs() < 1e-12, "In114_m1 {m}");
        assert!((g - 0.25).abs() < 1e-12, "In114 {g}");
        assert_eq!(report.channels[0].representation, "absolute");

        // Without the transport total there is nothing to take a share of, so
        // the base split stands, and the report says why.
        let (_, folded, report) =
            fold(&indium(vec![]), &indium_chain(), &branch, &spectrum).unwrap();
        assert_eq!(branching_of(&folded, "(n,2n)", "In114_m1"), 0.0);
        assert_eq!(branching_of(&folded, "(n,2n)", "In114"), 1.0);
        assert!(
            report.dropped[0].reason.contains("no MT=16"),
            "{:?}",
            report.dropped
        );
    }

    /// In115 (n,2n) folded over `spectrum` from one isomer-only partial and
    /// the given transport total, as `(In114_m1, In114)`.
    fn n2n_split(
        total: (&[f64], &[f64]),
        partial: (&[f64], &[f64]),
        spectrum: MultigroupSpectrum,
    ) -> Result<(f64, f64, BranchingReport), String> {
        let material = indium(vec![reaction(16, total.0.to_vec(), total.1.to_vec())]);
        let branch = indium_branch(
            "(n,2n)",
            vec![curve(
                "In114_m1",
                BranchQuantity::CrossSection,
                partial.0,
                partial.1,
                false,
            )],
        );
        let (_, folded, report) = fold(&material, &indium_chain(), &branch, &spectrum)?;
        Ok((
            branching_of(&folded, "(n,2n)", "In114_m1"),
            branching_of(&folded, "(n,2n)", "In114"),
            report,
        ))
    }

    /// The share is a ratio of rate integrals, not an average of ratios. The
    /// partial runs 0.3 to 1.5 b under a total of 1 to 3 b, so its ratio to the
    /// total goes from 0.3 to 0.5, and two groups hold 1/4 and 3/4 of the flux.
    /// Group averages 0.6 and 1.2 b over 1.5 and 2.5 b give
    /// `(0.25 * 0.6 + 0.75 * 1.2) / (0.25 * 1.5 + 0.75 * 2.5) = 7/15`, where a
    /// flux-weighted average of the per-group ratios would give 0.46.
    #[test]
    fn an_isomer_only_partial_is_a_ratio_of_rate_integrals() {
        let (m, g, _) = n2n_split(
            (&[1.0e7, 2.0e7], &[1.0, 3.0]),
            (&[1.0e7, 2.0e7], &[0.3, 1.5]),
            MultigroupSpectrum {
                boundaries: vec![1.0e7, 1.5e7, 2.0e7],
                masses: vec![0.25, 0.75],
                flux_error: None,
            },
        )
        .unwrap();
        assert!((m - 7.0 / 15.0).abs() < 1e-12, "In114_m1 {m}");
        assert!((g - 8.0 / 15.0).abs() < 1e-12, "In114 {g}");
    }

    /// Past its last energy an isomer-only partial follows the transport total
    /// at the share it ends on, not its own last value, and that part of the
    /// production is the evaluation's fraction held, not its data: reported,
    /// and refused once it is more than the tolerance of the parent's removal.
    /// Here the partial ends at 20 MeV on 1.6 b, 0.8 of a 2 b total that then
    /// falls to nothing by 30 MeV, as ENDF/B-VIII.1's In115 (n,2n) partial
    /// against TENDL-2025's total does.
    #[test]
    fn an_isomer_only_partial_follows_the_total_past_its_last_energy() {
        let total: (&[f64], &[f64]) = (&[1.0e7, 2.0e7, 3.0e7], &[2.0, 2.0, 0.0]);
        let partial: (&[f64], &[f64]) = (&[1.0e7, 2.0e7], &[1.0, 1.6]);
        let spectrum = |boundaries: Vec<f64>, masses: Vec<f64>| MultigroupSpectrum {
            boundaries,
            masses,
            flux_error: None,
        };
        // Wholly above: every atom of it rests on the held fraction.
        let err = n2n_split(total, partial, spectrum(vec![2.0e7, 3.0e7], vec![1.0]))
            .expect_err("refused");
        assert!(err.contains("In115 (n,2n)"), "{err}");
        assert!(err.contains("tabulates no split"), "{err}");

        // A sliver above: 1e-5 of the flux in 20-30 MeV, where the partial is
        // `0.8 * sigma_MT`. The held production is reported, not refused, and
        // the share is the ratio of the two rate integrals,
        // `(w * 1.3 + v * 0.8 * 1.0) / (w * 2.0 + v * 1.0)`.
        let (w, v) = (1.0 - 1.0e-5, 1.0e-5);
        let (m, _, report) = n2n_split(
            total,
            partial,
            spectrum(vec![1.0e7, 2.0e7, 3.0e7], vec![w, v]),
        )
        .unwrap();
        let want = (w * 1.3 + v * 0.8) / (w * 2.0 + v);
        assert!((m - want).abs() < 1e-12, "In114_m1 {m} against {want}");
        let held = report.channels[0].extrapolated_share;
        let want_held = v * 0.8 / (w * 2.0 + v);
        assert!(
            (held - want_held).abs() < 1e-12 * want_held.max(1e-30),
            "{held}"
        );

        // A total that is zero where the partial ends leaves no share to hold,
        // and the partial ends there.
        let (m, g, _) = n2n_split(
            (&[1.0e7, 2.0e7, 2.5e7], &[2.0, 0.0, 1.0]),
            partial,
            spectrum(vec![2.0e7, 3.0e7], vec![1.0]),
        )
        .unwrap();
        assert!(m < 1e-12, "In114_m1 {m}");
        assert!((g - 1.0).abs() < 1e-12, "In114 {g}");
    }

    /// A partial above the transport total cannot all be made. The rule clips
    /// it at each energy and measures what it clipped against the parent's
    /// removal rate: a Pt-like list, a partial 5.4 times its total (as
    /// ENDF/B-VIII.1's Pt194 (n,d) is at 14 MeV), refuses the run when the
    /// reaction is the parent's removal, and is carried and reported when the
    /// reaction is a sliver of it.
    #[test]
    fn a_partial_above_its_total_refuses_only_when_it_matters() {
        let branch = indium_branch(
            "(n,2n)",
            vec![curve(
                "In114_m1",
                BranchQuantity::CrossSection,
                &[1.0e7, 2.0e7],
                &[5.4, 5.4],
                false,
            )],
        );
        let spectrum = one_group(1.35e7, 1.45e7);
        let alone = indium(vec![reaction(16, vec![1.0e7, 2.0e7], vec![1.0, 1.0])]);
        let err = fold(&alone, &indium_chain(), &branch, &spectrum).expect_err("refused");
        assert!(
            err.contains("above the reaction's transport total"),
            "{err}"
        );
        assert!(err.contains("In115 (n,2n)"), "{err}");

        // The same list beside a capture 1e5 times the (n,2n): the clipped
        // 4.4 b is 4.4e-5 of In115's removal, and is carried and reported.
        let beside = indium(vec![
            reaction(16, vec![1.0e7, 2.0e7], vec![1.0, 1.0]),
            reaction(102, vec![1.0e7, 2.0e7], vec![1.0e5, 1.0e5]),
        ]);
        let (_, folded, report) = fold(&beside, &indium_chain(), &branch, &spectrum).unwrap();
        assert_eq!(branching_of(&folded, "(n,2n)", "In114_m1"), 1.0);
        assert_eq!(branching_of(&folded, "(n,2n)", "In114"), 0.0);
        let channel = report
            .channels
            .iter()
            .find(|c| c.reaction == "(n,2n)")
            .unwrap();
        let want = 4.4 / (1.0 + 1.0e5);
        assert!(
            (channel.clipped_share - want).abs() < 1e-9 * want,
            "{}",
            channel.clipped_share
        );
    }

    /// In115 with an `(n,X)` reaction as the reactions subsection carries
    /// one: two residuals and two light particles, each row NaN until folded.
    fn anything_chain() -> Arc<HashMap<String, ChainNuclide>> {
        let row = |t: &str| ChainReaction {
            branching: f64::NAN,
            ..edge(ANYTHING, t, 0.0)
        };
        Arc::new(HashMap::from([(
            "In115".to_string(),
            nuclide_entry(
                "In115",
                vec![
                    edge("(n,2n)", "In114", 1.0),
                    row("Ag112"),
                    row("Ag111"),
                    row("He4"),
                    row("H1"),
                ],
            ),
        )]))
    }

    /// The `(n,X)` curves as the reader builds them: residuals as shares
    /// (MF=6 yields of a complete list), particles as multiplicities.
    fn anything_branch(ag111: f64) -> BranchTable {
        let e = [1.0e7, 2.0e7];
        let residual = |t: &str, v: f64| {
            let mut c = curve(t, BranchQuantity::Yield, &e, &[v, v], true);
            Arc::make_mut(&mut c).states = facts(5, 0, true);
            c
        };
        let particle = |t: &str, v: &[f64]| {
            let mut c = curve(t, BranchQuantity::Multiplicity, &e, v, true);
            Arc::make_mut(&mut c).states = facts(5, 0, true);
            c
        };
        indium_branch(
            ANYTHING,
            vec![
                residual("Ag112", 0.75),
                residual("Ag111", ag111),
                particle("He4", &[0.5, 1.5]),
                particle("H1", &[1.0, 1.0]),
            ],
        )
    }

    fn anything_of(chain: &HashMap<String, ChainNuclide>, target: &str) -> f64 {
        branching_of(chain, ANYTHING, target)
    }

    /// MT=5 rising from 1 to 3 b over one group: the residuals split it as
    /// their shares, 0.75 and 0.25, and each light particle takes its
    /// multiplicity folded against MT=5, `int m sigma / int sigma`: He4's
    /// rises from 0.5 to 1.5 with MT=5 and folds to 13/12, H1's is a flat 1.
    /// The parent is removed once, at the MT=5 rate, and nothing is left
    /// unmodelled.
    #[test]
    fn an_anything_reaction_folds_residuals_as_shares_and_particles_as_multiplicities() {
        let material = indium(vec![
            reaction(16, vec![1.0e7, 2.0e7], vec![1.0, 1.0]),
            reaction(5, vec![1.0e7, 2.0e7], vec![1.0, 3.0]),
        ]);
        let (rates, folded, report) = fold(
            &material,
            &anything_chain(),
            &anything_branch(0.25),
            &one_group(1.0e7, 2.0e7),
        )
        .unwrap();
        assert!((anything_of(&folded, "Ag112") - 0.75).abs() < 1e-12);
        assert!((anything_of(&folded, "Ag111") - 0.25).abs() < 1e-12);
        assert!((anything_of(&folded, "He4") - 13.0 / 12.0).abs() < 1e-12);
        assert!((anything_of(&folded, "H1") - 1.0).abs() < 1e-12);
        assert!((rates["In115"][ANYTHING] - 2.0e-24).abs() < 1e-36);
        assert!(report.unmodelled_mt5.is_empty(), "{report:?}");
        let channels: Vec<(&str, i32, &str)> = report
            .channels
            .iter()
            .filter(|c| c.reaction == ANYTHING)
            .map(|c| (c.representation.as_str(), c.file, c.denominator.as_str()))
            .collect();
        assert_eq!(
            channels,
            [
                ("share", 6, "sum of the listed yields"),
                ("multiplicity", 6, "transport total")
            ]
        );

        // Through the matrix: the gains are the shares and multiplicities of
        // one removal.
        let names: Vec<String> = ["Ag111", "Ag112", "H1", "He4", "In114", "In115"]
            .map(String::from)
            .to_vec();
        let (triplets, _) = yani::build_matrix_triplets(
            &folded,
            &names,
            &rates,
            &Default::default(),
            Default::default(),
        )
        .unwrap();
        let at = |row: &str| -> f64 {
            let r = names.iter().position(|n| n == row).unwrap();
            triplets
                .iter()
                .filter(|t| t.0 == r && t.1 == 5)
                .map(|t| t.2)
                .sum()
        };
        assert!((at("In115") + 3.0e-24).abs() < 1e-36);
        assert!((at("Ag112") - 1.5e-24).abs() < 1e-36);
        assert!((at("He4") - 2.0e-24 * 13.0 / 12.0).abs() < 1e-36);
    }

    /// A residual multiplicity above what the target's nucleons allow (one
    /// Ag111 per reaction on In115) is impossible, as ENDF/B-VIII.1's Cr
    /// isotopes' V and Ti "multiplicities" of 400 are: clipped to the bound
    /// and reported, and refused when MT=5 carries the parent's removal.
    #[test]
    fn an_impossible_multiplicity_is_clipped_and_refused_by_size() {
        let branch = anything_branch(400.0);
        let only = indium(vec![reaction(5, vec![1.0e7, 2.0e7], vec![1.0, 3.0])]);
        let err = fold(&only, &anything_chain(), &branch, &one_group(1.0e7, 2.0e7)).unwrap_err();
        assert!(err.contains("In115 (n,X)"), "{err}");
        assert!(err.contains("nucleons allow"), "{err}");

        let beside = indium(vec![
            reaction(16, vec![1.0e7, 2.0e7], vec![1.0e5, 1.0e5]),
            reaction(5, vec![1.0e7, 2.0e7], vec![1.0, 3.0]),
        ]);
        let (_, folded, report) = fold(
            &beside,
            &anything_chain(),
            &branch,
            &one_group(1.0e7, 2.0e7),
        )
        .unwrap();
        // Capped at one, the split is 1 : 0.75.
        assert!((anything_of(&folded, "Ag111") - 1.0 / 1.75).abs() < 1e-12);
        let channel = report
            .channels
            .iter()
            .find(|c| c.reaction == ANYTHING && c.representation == "share")
            .unwrap();
        // 399 of 400.75 moved at every energy, over a 2 b mean MT=5.
        let want = 399.0 / 400.75 * 2.0 / (1.0e5 + 2.0);
        assert!(
            (channel.clipped_share - want).abs() < 1e-9 * want,
            "{}",
            channel.clipped_share
        );
    }

    /// The coupled path takes the tallied productions and makes the same
    /// split the fold does, the particles' kept apart from the residuals'.
    #[test]
    fn coupled_anything_partials_set_shares_and_multiplicities() {
        let mut partials: PartialRates = HashMap::new();
        partials.entry("In115".to_string()).or_default().insert(
            ANYTHING.to_string(),
            vec![
                ("Ag112".to_string(), 1.5),
                ("Ag111".to_string(), 0.5),
                ("He4".to_string(), 13.0 / 6.0),
                ("H1".to_string(), 2.0),
            ],
        );
        let mut rates: ReactionRates = HashMap::from([(
            "In115".to_string(),
            HashMap::from([(ANYTHING.to_string(), 2.0)]),
        )]);
        let folded = coupled(
            &anything_chain(),
            &anything_branch(0.25),
            &partials,
            &mut rates,
        );
        assert!((anything_of(&folded, "Ag112") - 0.75).abs() < 1e-12);
        assert!((anything_of(&folded, "He4") - 13.0 / 12.0).abs() < 1e-12);
        assert!((anything_of(&folded, "H1") - 1.0).abs() < 1e-12);
    }

    /// MT=5 whose residuals the chain does not model is measured against the
    /// removal: at 30 MeV it is half of In115's here, all of the material. The
    /// run warns and reports it whether the reactions subsection has no MT=5
    /// products or carries MT=5 and says In115's residual is not given. A D-T spectrum below the 20 MeV threshold reports
    /// nothing and runs.
    #[test]
    fn unmodelled_mt5_warns_and_reports_a_material_made_of_it() {
        let material = indium(vec![
            reaction(16, vec![1.0e7, 4.0e7], vec![1.0, 1.0]),
            reaction(5, vec![2.0e7, 4.0e7], vec![0.0, 2.0]),
        ]);
        // A reactions subsection with no MT=5 products.
        let (_, _, report) = fold(
            &material,
            &indium_chain(),
            &BranchTable::new(),
            &one_group(2.9e7, 3.1e7),
        )
        .unwrap();
        let mt5 = &report.unmodelled_mt5[0];
        assert_eq!(mt5.nuclide, "In115");
        assert!((mt5.share - 0.5).abs() < 1e-3, "{mt5:?}");
        assert!(mt5.reason.contains("no MT=5 products"), "{mt5:?}");

        // One that carries MT=5 and says In115's residual is not given.
        let mut nuc = indium_chain()["In115"].clone();
        Arc::make_mut(&mut nuc.reactions).push(ChainReaction {
            target: None,
            ..edge(ANYTHING, "", 0.0)
        });
        let chain = Arc::new(HashMap::from([("In115".to_string(), nuc)]));
        let (_, _, report) = fold(
            &material,
            &chain,
            &BranchTable::new(),
            &one_group(2.9e7, 3.1e7),
        )
        .unwrap();
        let mt5 = &report.unmodelled_mt5[0];
        assert_eq!(mt5.nuclide, "In115");
        assert!((mt5.share - 0.5).abs() < 1e-3, "{mt5:?}");
        assert!(mt5.reason.contains("not its residuals"), "{mt5:?}");

        let (_, _, report) = fold(
            &material,
            &chain,
            &BranchTable::new(),
            &one_group(1.35e7, 1.45e7),
        )
        .unwrap();
        assert!(report.unmodelled_mt5.is_empty(), "{report:?}");
    }

    #[test]
    fn coupled_unmodelled_mt5_warns_without_changing_rates_or_targets() {
        let mut nuclide = indium_chain()["In115"].clone();
        Arc::make_mut(&mut nuclide.reactions).push(ChainReaction {
            target: None,
            ..edge(ANYTHING, "", 0.0)
        });
        let chain = Arc::new(HashMap::from([("In115".to_string(), nuclide)]));
        let mut rates = HashMap::from([(
            "In115".to_string(),
            HashMap::from([("(n,2n)".to_string(), 1.0), (ANYTHING.to_string(), 1.0)]),
        )]);
        let original_rates = rates.clone();
        let diagnostics = CoupledDiagnostics {
            mt5: HashMap::from([("In115".to_string(), 1.0)]),
            densities: HashMap::from([("In115".to_string(), 1.0)]),
            libraries: HashMap::from([("In115".to_string(), "endf-b8.1".to_string())]),
            ..Default::default()
        };
        let (folded, report) = apply_coupled_branching(
            &chain,
            &BranchTable::new(),
            &HashMap::new(),
            &mut rates,
            Some(&diagnostics),
        )
        .unwrap();
        assert_eq!(rates, original_rates);
        assert_eq!(
            folded["In115"]
                .reactions
                .iter()
                .map(|reaction| (&reaction.kind, &reaction.target))
                .collect::<Vec<_>>(),
            chain["In115"]
                .reactions
                .iter()
                .map(|reaction| (&reaction.kind, &reaction.target))
                .collect::<Vec<_>>()
        );
        assert_eq!(report.unmodelled_mt5.len(), 1);
        assert_eq!(report.unmodelled_mt5[0].nuclide, "In115");
        assert!((report.unmodelled_mt5[0].share - 0.5).abs() < 1e-12);
    }

    /// A complete list reproduces the evaluation's own partials where they
    /// add up to the transport total, as they do in a single-library run: each
    /// state's production is its partial folded as a cross section in its own
    /// right, under the same weight, group by group.
    #[test]
    fn a_consistent_complete_list_reproduces_its_partials() {
        let energy = vec![1.0e7, 1.2e7, 1.4e7, 1.7e7, 2.0e7];
        let ground = vec![0.0, 0.4, 0.3, 0.2, 0.1];
        let isomer = vec![0.0, 0.1, 0.5, 0.9, 1.1];
        let total: Vec<f64> = ground.iter().zip(&isomer).map(|(a, b)| a + b).collect();
        let material = indium(vec![reaction(16, energy.clone(), total)]);
        let branch = indium_branch(
            "(n,2n)",
            vec![
                curve(
                    "In114",
                    BranchQuantity::CrossSection,
                    &energy,
                    &ground,
                    true,
                ),
                curve(
                    "In114_m1",
                    BranchQuantity::CrossSection,
                    &energy,
                    &isomer,
                    true,
                ),
            ],
        );
        let spectrum = MultigroupSpectrum {
            boundaries: vec![1.0e7, 1.3e7, 1.5e7, 2.0e7],
            masses: vec![0.2, 0.5, 0.3],
            flux_error: None,
        };
        let (rates, folded, report) = fold(&material, &indium_chain(), &branch, &spectrum).unwrap();
        let own = |values: &[f64]| {
            let partial = reaction(16, energy.clone(), values.to_vec());
            (0..3)
                .map(|g| {
                    crate::multigroup::group_averaged_xs(
                        &partial,
                        spectrum.boundaries[g],
                        spectrum.boundaries[g + 1],
                    ) * spectrum.masses[g]
                })
                .sum::<f64>()
                * 1.0e-24
        };
        let r = rates["In115"]["(n,2n)"];
        for (target, values) in [("In114", &ground), ("In114_m1", &isomer)] {
            let got = branching_of(&folded, "(n,2n)", target) * r;
            let want = own(values);
            assert!(
                (got - want).abs() < 1e-12 * want,
                "{target}: {got} against its own partial's {want}"
            );
        }
        let channel = &report.channels[0];
        assert_eq!(channel.denominator, "sum of the listed partials");
        assert_eq!(channel.representation, "share");
    }

    /// A plain product-of-pieces fold and the rule agree on a complete MF=9
    /// list whose yields sum to one: each state's weight is `integral(y_s
    /// sigma_MT phi)` in both, integrated on the same points in the same order,
    /// and normalized over the listed states. So the split is the same to the
    /// bit, with the plain arithmetic spelled out here.
    #[test]
    fn a_complete_yield_list_splits_exactly_as_before() {
        let capture = reaction(
            102,
            vec![1.0e-5, 1.0, 1.0e3, 1.0e7],
            vec![300.0, 30.0, 3.0, 0.1],
        );
        let material = indium(vec![capture.clone()]);
        let spectrum = MultigroupSpectrum {
            boundaries: vec![1.0e-5, 0.5, 2.0e3, 1.0e7],
            masses: vec![0.3, 0.3, 0.4],
            flux_error: None,
        };
        let grid = [1.0e-5, 3.0, 5.0e4, 1.0e7];
        let yields = [
            curve("In116", BranchQuantity::Yield, &grid, &[0.25; 4], true),
            curve("In116_m1", BranchQuantity::Yield, &grid, &[0.75; 4], true),
        ];
        let branch = indium_branch("(n,gamma)", yields.to_vec());
        let (_, folded, _) = fold(&material, &indium_chain(), &branch, &spectrum).unwrap();

        // The plain integrator: the product of the two linear pieces over
        // the union of the yield and cross-section grids, per group.
        let old_weight = |c: &BranchCurve| {
            let mut num = 0.0;
            for g in 0..spectrum.masses.len() {
                let (e_lo, e_hi) = (spectrum.boundaries[g], spectrum.boundaries[g + 1]);
                let mut points: Vec<f64> = c
                    .energy
                    .iter()
                    .chain(capture.energy.iter())
                    .copied()
                    .filter(|&e| e > e_lo && e < e_hi)
                    .collect();
                points.sort_by(f64::total_cmp);
                points.push(e_hi);
                let sigma = |e: f64| capture.cross_section_at(e).unwrap_or(0.0);
                let mut integral = 0.0;
                let (mut prev_e, mut prev_y, mut prev_s) =
                    (e_lo, curve_interp(&c.energy, &c.values, e_lo), sigma(e_lo));
                for e in points {
                    let (y, s) = (curve_interp(&c.energy, &c.values, e), sigma(e));
                    integral += (e - prev_e)
                        * (2.0 * prev_y * prev_s + prev_y * s + y * prev_s + 2.0 * y * s)
                        / 6.0;
                    (prev_e, prev_y, prev_s) = (e, y, s);
                }
                num += integral / (e_hi - e_lo) * spectrum.masses[g];
            }
            num
        };
        let weights = [old_weight(&yields[0]), old_weight(&yields[1])];
        let total = weights[0] + weights[1];
        let f = [weights[0] / total, weights[1] / total];
        let f_sum = f[0] + f[1];
        let expected = [(f[0] / f_sum) * 1.0, (f[1] / f_sum) * 1.0];
        assert_eq!(
            branching_of(&folded, "(n,gamma)", "In116").to_bits(),
            expected[0].to_bits()
        );
        assert_eq!(
            branching_of(&folded, "(n,gamma)", "In116_m1").to_bits(),
            expected[1].to_bits()
        );
    }

    /// The coupled path: a tallied production for the isomer alone is a share
    /// of the reaction's tallied total, MF=9 and MF=10 alike, and the ground
    /// state keeps the rest.
    #[test]
    fn coupled_isomer_only_rates_are_shares_of_the_tallied_total() {
        let chain = indium_chain();
        let mut branch = indium_branch(
            "(n,gamma)",
            vec![curve(
                "In116_m1",
                BranchQuantity::Yield,
                &[1.0e-5, 2.0e7],
                &[0.79, 0.79],
                false,
            )],
        );
        branch.curves_mut().get_mut("In115").unwrap().insert(
            "(n,2n)".to_string(),
            vec![curve(
                "In114_m1",
                BranchQuantity::CrossSection,
                &[1.0e7, 2.0e7],
                &[0.0, 1.8],
                false,
            )],
        );
        let mut partials: PartialRates = HashMap::new();
        let kinds = partials.entry("In115".to_string()).or_default();
        kinds.insert(
            "(n,gamma)".to_string(),
            vec![("In116_m1".to_string(), 0.79 * 4.0e-22)],
        );
        kinds.insert(
            "(n,2n)".to_string(),
            vec![("In114_m1".to_string(), 0.9 * 2.0e-25)],
        );
        let totals = HashMap::from([(
            "In115".to_string(),
            HashMap::from([
                ("(n,gamma)".to_string(), 4.0e-22),
                ("(n,2n)".to_string(), 2.0e-25),
            ]),
        )]);
        let mut rates = totals.clone();
        let folded = coupled(&chain, &branch, &partials, &mut rates);
        assert_eq!(rates, totals, "only the split moves, never the rate");
        let near = |kind: &str, target: &str, want: f64| {
            let got = branching_of(&folded, kind, target);
            assert!((got - want).abs() < 1e-12, "{kind} {target}: {got}");
        };
        near("(n,gamma)", "In116_m1", 0.79);
        near("(n,gamma)", "In116", 0.21);
        near("(n,2n)", "In114_m1", 0.9);
        near("(n,2n)", "In114", 0.1);

        // No tallied total, no reaction to split: the chain is left alone.
        let mut rates: ReactionRates = HashMap::new();
        let folded = coupled(&chain, &branch, &partials, &mut rates);
        assert!(Arc::ptr_eq(&chain, &folded));
    }

    /// Isomer-only partials that are all zero under a live reaction, the flux
    /// lying between the total's threshold and the partial's, give the isomer
    /// nothing and the ground all of the reaction, on both paths and whatever
    /// split the base chain carried. A full list of zeros, and a reaction with
    /// no tallied total, keep it.
    #[test]
    fn zero_isomer_only_rates_give_the_ground_the_reaction() {
        let mut chain = (*indium_chain()).clone();
        for rx in Arc::make_mut(&mut chain.get_mut("In115").unwrap().reactions)
            .iter_mut()
            .filter(|r| r.kind == "(n,2n)")
        {
            rx.branching = 0.5;
        }
        let chain = Arc::new(chain);
        let ground_takes_all = |folded: &HashMap<String, ChainNuclide>| {
            assert_eq!(branching_of(folded, "(n,2n)", "In114_m1"), 0.0);
            assert_eq!(branching_of(folded, "(n,2n)", "In114"), 1.0);
        };

        // The spectrum path: one group at 11 to 13 MeV, above the total's
        // threshold and below the partial's.
        let material = indium(vec![reaction(16, vec![1.0e7, 3.0e7], vec![2.0, 2.0])]);
        let isomer_only = indium_branch(
            "(n,2n)",
            vec![curve(
                "In114_m1",
                BranchQuantity::CrossSection,
                &[1.5e7, 2.0e7],
                &[0.0, 1.6],
                false,
            )],
        );
        let (_, folded, _) =
            fold(&material, &chain, &isomer_only, &one_group(1.1e7, 1.3e7)).unwrap();
        ground_takes_all(&folded);

        // The coupled path, over the same reaction's tallied total.
        let only = |targets: &[&str]| -> PartialRates {
            let rates = targets.iter().map(|t| (t.to_string(), 0.0)).collect();
            HashMap::from([(
                "In115".to_string(),
                HashMap::from([("(n,2n)".to_string(), rates)]),
            )])
        };
        let tallied = || -> ReactionRates {
            HashMap::from([(
                "In115".to_string(),
                HashMap::from([("(n,2n)".to_string(), 2.0e-24)]),
            )])
        };
        ground_takes_all(&coupled(
            &chain,
            &isomer_only,
            &only(&["In114_m1"]),
            &mut tallied(),
        ));
        let complete = indium_branch(
            "(n,2n)",
            vec![
                curve(
                    "In114",
                    BranchQuantity::CrossSection,
                    &[1.5e7, 2.0e7],
                    &[0.0, 0.4],
                    true,
                ),
                curve(
                    "In114_m1",
                    BranchQuantity::CrossSection,
                    &[1.5e7, 2.0e7],
                    &[0.0, 1.6],
                    true,
                ),
            ],
        );
        let full = only(&["In114", "In114_m1"]);
        assert!(Arc::ptr_eq(
            &chain,
            &coupled(&chain, &complete, &full, &mut tallied())
        ));
        let mut untallied: ReactionRates = HashMap::new();
        assert!(Arc::ptr_eq(
            &chain,
            &coupled(&chain, &isomer_only, &only(&["In114_m1"]), &mut untallied)
        ));
    }

    /// A capture-only chain over A, B, Bm and C, one (n,gamma) per edge.
    fn capture_chain(edges: &[(&str, &str)]) -> Arc<HashMap<String, ChainNuclide>> {
        let mut map: HashMap<String, ChainNuclide> = HashMap::new();
        for name in ["A", "B", "Bm", "C"] {
            map.insert(
                name.to_string(),
                ChainNuclide {
                    name: name.to_string(),
                    half_life: None,
                    decay_energy: 0.0,
                    reactions: edges
                        .iter()
                        .filter(|(parent, _)| *parent == name)
                        .map(|(_, target)| ChainReaction {
                            kind: "(n,gamma)".to_string(),
                            target: Some(target.to_string()),
                            branching: 1.0,
                            branching_uncertainty: None,
                            evaluated_branching: None,
                            multiplicity: None,
                            q_value: None,
                        })
                        .collect::<Vec<_>>()
                        .into(),
                    decays: vec![],
                    fission_yields: None,
                    sources: Default::default(),
                    half_life_uncertainty: None,
                    decay_energy_uncertainty: None,
                    decay_evaluated: true,
                    excitation_energy: None,
                    level_index: None,
                    decay_energy_components: Default::default(),
                },
            );
        }
        Arc::new(map)
    }

    /// The report keeps a product the schedule can bring to the solver's
    /// floor and drops one two captures away that it cannot, and with two
    /// spectra it keeps what either spectrum's chain can reach.
    #[test]
    fn the_sigma_report_covers_what_the_schedule_can_populate() {
        let rates: ReactionRates = ["A", "B"]
            .iter()
            .map(|n| {
                (
                    n.to_string(),
                    HashMap::from([("(n,gamma)".to_string(), 1.0e-34)]),
                )
            })
            .collect();
        let densities = HashMap::from([("A".to_string(), 1.0)]);
        // A fluence of 1e14: each capture moves 1e-20 of its parent, so B
        // reaches 1e-20 and C 1e-40, under the 1e-30 floor.
        let steps = [TransmuteStep {
            dt: 1.0,
            irradiation: Some((0, 1.0e14)),
        }];
        let chain = capture_chain(&[("A", "B"), ("B", "C")]);
        let one: Vec<PerSpectrum> = vec![(rates.clone(), Default::default(), chain.clone())];
        assert_eq!(
            sigma_report_nuclides(&densities, &steps, &one, &[1.0e14]),
            HashSet::from(["A".to_string(), "B".to_string()])
        );

        let other = capture_chain(&[("A", "Bm"), ("B", "C")]);
        let two: Vec<PerSpectrum> = vec![
            (rates.clone(), Default::default(), chain),
            (rates, Default::default(), other),
        ];
        assert_eq!(
            sigma_report_nuclides(&densities, &steps, &two, &[1.0e14, 0.0]),
            HashSet::from(["A".to_string(), "B".to_string(), "Bm".to_string()])
        );
    }

    /// A transport replica that draws its own rates builds its own folded
    /// chain from the unpruned base, and the decay branching edits must land
    /// on that chain too: Bi212 decays under irradiation here, so its
    /// daughters come out of the folded chain, not the base one.
    #[test]
    fn transport_replicas_apply_decay_branching_to_a_drawn_chain() {
        use crate::history_statistics::{RateCovariance, RateLabel};
        use crate::uncertainty::Source;

        const N0: f64 = 1.0e-3;
        const HALF_LIFE: f64 = 3600.0;
        const SIGMA: f64 = 0.02;
        const SAMPLES: usize = 256;
        let reaction = |kind: &str, target: &str, b: f64, sigma: Option<f64>| ChainReaction {
            kind: kind.to_string(),
            target: Some(target.to_string()),
            branching: b,
            q_value: None,
            branching_uncertainty: sigma,
            evaluated_branching: None,
            multiplicity: None,
        };
        let nuclide = |name: &str,
                       half_life: Option<f64>,
                       reactions: Vec<ChainReaction>,
                       decays: Vec<ChainReaction>| ChainNuclide {
            name: name.to_string(),
            half_life,
            decay_energy: 0.0,
            reactions: reactions.into(),
            decays,
            fission_yields: None,
            sources: Default::default(),
            half_life_uncertainty: None,
            decay_energy_uncertainty: None,
            decay_evaluated: true,
            excitation_energy: None,
            level_index: None,
            decay_energy_components: Default::default(),
        };
        let mut map: HashMap<String, ChainNuclide> = HashMap::new();
        map.insert(
            "Fe56".to_string(),
            nuclide(
                "Fe56",
                None,
                vec![reaction("(n,p)", "Mn56", 1.0, None)],
                Vec::new(),
            ),
        );
        map.insert(
            "Bi212".to_string(),
            nuclide(
                "Bi212",
                Some(HALF_LIFE),
                Vec::new(),
                vec![
                    reaction("beta-", "Po212", 0.6406, Some(SIGMA)),
                    reaction("alpha", "Tl208", 0.3594, Some(SIGMA)),
                ],
            ),
        );
        for stable in ["Mn56", "Po212", "Tl208"] {
            map.insert(
                stable.to_string(),
                nuclide(stable, None, Vec::new(), Vec::new()),
            );
        }
        let chain = Arc::new(map);

        let mut material = Material::new(
            HashMap::from([("Fe56".to_string(), 1.0), ("Bi212".to_string(), 1.0)]),
            "atom",
            "sum",
            None,
        )
        .unwrap();
        material.nuclides.insert("Fe56".to_string(), 1.0e-2);
        material.nuclides.insert("Bi212".to_string(), N0);
        material.set_temperature("294");

        let rate = 1.0e-6;
        let tallied = TransportTallied {
            rates: HashMap::from([(
                "Fe56".to_string(),
                HashMap::from([("(n,p)".to_string(), rate)]),
            )]),
            partials: HashMap::new(),
            fy_weights: HashMap::new(),
            spectrum: MultigroupSpectrum {
                boundaries: vec![1.0e-5, 2.0e7],
                masses: vec![1.0],
                flux_error: None,
            },
            statistics: Some(RateCovariance::from_parts(
                vec![RateLabel {
                    nuclide: "Fe56".to_string(),
                    kind: "(n,p)".to_string(),
                    target: None,
                }],
                vec![rate],
                1000,
                vec![(0.1 * rate).powi(2)],
            )),
            branch: Arc::new(BranchTable::default()),
            diagnostics: CoupledDiagnostics::default(),
            isomer: None,
            replicas: None,
            draw_key: 0,
        };
        let request = DataUncertainty {
            seed: 5,
            samples: Some(SAMPLES),
            sources: vec![Source::Statistical, Source::DecayBranching],
            attribution: false,
            ..Default::default()
        };
        let (ensemble, info) = transport_replicas(
            &material,
            &tallied,
            &[HALF_LIFE],
            &[1.0],
            &chain,
            Default::default(),
            &request,
            &Default::default(),
        )
        .unwrap();

        assert!(info.decay_branchings_perturbed.contains("Bi212"));
        assert_eq!(info.decay_branchings_sampled, SAMPLES);
        // The statistical draw ran, so each replica solved its own chain.
        let mn = ensemble.samples_at(0, "Mn56");
        assert!(mn.iter().any(|v| v.to_bits() != mn[0].to_bits()));

        let po = ensemble.samples_at(0, "Po212");
        let tl = ensemble.samples_at(0, "Tl208");
        let standard_deviation = |x: &[f64]| {
            let m = x.iter().sum::<f64>() / x.len() as f64;
            (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt()
        };
        // One half-life: each daughter holds `r N0 / 2`. Sampling error on a
        // sigma from 256 replicas is about 4.5%.
        let want = SIGMA * N0 / 2.0;
        for (name, x) in [("Po212", &po), ("Tl208", &tl)] {
            let got = standard_deviation(x);
            assert!(
                (got / want - 1.0).abs() < 0.15,
                "{name} spreads by {got:e}, the stated sigma gives {want:e}"
            );
        }
        for (x, y) in po.iter().zip(&tl) {
            assert!(
                ((x + y) / (po[0] + tl[0]) - 1.0).abs() < 1e-12,
                "the pair's total moved: {}",
                x + y
            );
        }
    }

    /// A half-life-only `ChainEdits` makes exactly the chain
    /// `with_half_lives` (N1S's path) makes, so the two paths give a
    /// half-life draw the same replicas.
    #[test]
    fn half_life_only_edits_match_with_half_lives() {
        let nuclide = |name: &str, half_life: f64| ChainNuclide {
            name: name.to_string(),
            half_life: Some(half_life),
            decay_energy: 1.0e5,
            reactions: Vec::new().into(),
            decays: vec![ChainReaction {
                kind: "beta-".to_string(),
                target: Some("Ni60".to_string()),
                branching: 1.0,
                q_value: None,
                branching_uncertainty: None,
                evaluated_branching: None,
                multiplicity: None,
            }],
            fission_yields: None,
            sources: vec![yani::DecaySource {
                particle: "photon".to_string(),
                radiation: None,
                distribution: yani::DecaySourceDistribution::Discrete {
                    energies: vec![1.17e6, 1.33e6],
                    intensities: vec![0.9985 * std::f64::consts::LN_2 / half_life, 4.2e-9],
                },
                uncertainty: None,
            }]
            .into(),
            half_life_uncertainty: Some(0.01 * half_life),
            decay_energy_uncertainty: None,
            decay_evaluated: true,
            excitation_energy: None,
            level_index: None,
            decay_energy_components: Default::default(),
        };
        let chain: HashMap<String, ChainNuclide> = HashMap::from([
            ("Co60".to_string(), nuclide("Co60", 1.663e8)),
            ("Mn56".to_string(), nuclide("Mn56", 9.284e3)),
        ]);
        let sampled = HashMap::from([
            ("Co60".to_string(), 1.671e8),
            // A drawn nuclide the pruned chain does not carry is skipped.
            ("Fe59".to_string(), 3.84e6),
        ]);
        let edits = ChainEdits {
            half_lives: sampled.clone(),
            ..Default::default()
        };
        let got = edits.apply(&chain);
        let want = crate::uncertainty::with_half_lives(&chain, &sampled);
        assert_eq!(got.len(), want.len());
        for (name, cn) in &want {
            assert_eq!(
                format!("{cn:?}"),
                format!("{:?}", got[name]),
                "{name} differs"
            );
        }
        assert_ne!(format!("{:?}", got["Co60"]), format!("{:?}", chain["Co60"]));
    }

    /// A one-step ensemble whose output `X` is exactly linear in nuclide A's
    /// half-life, `X = 1 + s (T_A / 100 - 1)`, with T_A drawn at a 10%
    /// sigma, and the matching half-life sensitivity and draws.
    fn linear_half_life_ensemble(
        s: f64,
    ) -> (
        crate::uncertainty::Ensemble,
        Sensitivity,
        HalfLifeSampling,
        u64,
    ) {
        let h = HalfLifeSampling {
            candidates: vec![("A".to_string(), 100.0, 10.0)],
            without: Default::default(),
            not_carried: Default::default(),
        };
        let seed = 3;
        let mut ensemble = crate::uncertainty::Ensemble::new(1);
        for r in 0..256u64 {
            let t = crate::uncertainty::sample_half_lives(&h.candidates, seed, r)["A"];
            ensemble.push_with_half_lives(
                vec![HashMap::from([(
                    "X".to_string(),
                    1.0 + s * (t / 100.0 - 1.0),
                )])],
                HashMap::from([("A".to_string(), t)]),
            );
        }
        ensemble.fold_absences();
        let sensitivity = Sensitivity {
            source: "half_life",
            nuclide: "A".to_string(),
            input: Input::HalfLife { nominal: 100.0 },
            s: vec![HashMap::from([("X".to_string(), s)])],
        };
        (ensemble, sensitivity, h, seed)
    }

    /// Contributors that tie are ranked by name whatever order their maps hold
    /// the nuclides in, and one that gives the last step nothing comes last.
    #[test]
    fn equal_contributors_are_ranked_by_name() {
        use crate::uncertainty::Contributor;
        // Every map has its own order, and thirds do not sum exactly.
        let contributor = |reaction: &str, n: u32| Contributor {
            source: "cross_sections".to_string(),
            nuclide: "Fe56".to_string(),
            reaction: Some(reaction.to_string()),
            variance: vec![(1..=n)
                .map(|i| (format!("X{i}"), 1.0 / f64::from(3 * i)))
                .collect()],
        };
        for _ in 0..100 {
            let mut ranked = vec![
                contributor("(n,a)", 0),
                contributor("(n,p)", 40),
                contributor("(n,gamma)", 40),
                contributor("(n,2n)", 41),
            ];
            rank_by_reach(&mut ranked);
            let order: Vec<_> = ranked
                .iter()
                .filter_map(|c| c.reaction.as_deref())
                .collect();
            assert_eq!(order, ["(n,2n)", "(n,gamma)", "(n,p)", "(n,a)"]);
        }
    }

    /// A per-source linearity check ranks only that source's contributors: a
    /// cross-section contributor ranking first at the output must not flag an
    /// exactly linear half-life ensemble.
    #[test]
    fn per_source_linearity_ranks_within_its_own_source() {
        use crate::uncertainty::Contributor;
        let s = -2.0;
        let (ensemble, hl, h, seed) = linear_half_life_ensemble(s);
        let first_order = FirstOrder {
            contributors: vec![
                Contributor {
                    source: "cross_sections".to_string(),
                    nuclide: "B".to_string(),
                    reaction: None,
                    variance: vec![HashMap::from([("X".to_string(), 1.0)])],
                },
                Contributor {
                    source: "half_life".to_string(),
                    nuclide: "A".to_string(),
                    reaction: None,
                    variance: vec![HashMap::from([("X".to_string(), (s * 0.1) * (s * 0.1))])],
                },
            ],
            sensitivities: Vec::new(),
            nominal: vec![HashMap::from([("X".to_string(), 1.0)])],
        };
        let draws = ReplicaDraws {
            seed,
            per_spectrum: &[],
            sampler: None,
            resonance: None,
            half_life: Some(&h),
            decay_branching: None,
        };
        let lin = linearity_of(&ensemble, &first_order, &[&hl], &draws);
        let l = &lin[0]["X"];
        assert!(l.residual_share < 1e-12, "{l:?}");
        assert!(l.r2 > 1.0 - 1e-12, "{l:?}");
        assert!(l.ranking_agrees, "{l:?}");
        assert!(!l.flagged, "{l:?}");
    }

    /// An exactly linear output keeps r2 at 1 however small its spread is
    /// against its density: the sums must not cancel catastrophically.
    #[test]
    fn linearity_holds_at_small_relative_spread() {
        use crate::uncertainty::Contributor;
        // Relative spreads of 2e-1, 2e-7 and 2e-9.
        for s in [-2.0, -2.0e-6, -2.0e-8] {
            let (ensemble, hl, h, seed) = linear_half_life_ensemble(s);
            let first_order = FirstOrder {
                contributors: vec![Contributor {
                    source: "half_life".to_string(),
                    nuclide: "A".to_string(),
                    reaction: None,
                    variance: vec![HashMap::from([("X".to_string(), (s * 0.1) * (s * 0.1))])],
                }],
                sensitivities: Vec::new(),
                nominal: vec![HashMap::from([("X".to_string(), 1.0)])],
            };
            let draws = ReplicaDraws {
                seed,
                per_spectrum: &[],
                sampler: None,
                resonance: None,
                half_life: Some(&h),
                decay_branching: None,
            };
            let lin = linearity_of(&ensemble, &first_order, &[&hl], &draws);
            let l = &lin[0]["X"];
            let key = ("half_life".to_string(), "A".to_string());
            assert!(l.by_contributor[&key] > 1.0 - 1e-6, "s={s}: {l:?}");
            assert!(l.r2 > 1.0 - 1e-6, "s={s}: {l:?}");
            assert!(l.residual_share < 1e-6, "s={s}: {l:?}");
            assert!(!l.flagged, "s={s}: {l:?}");
        }
    }

    /// A repaired covariance is named once per run, however many materials
    /// hold the nuclide, with its library and each reaction the repair
    /// touched.
    #[test]
    fn a_repair_is_named_once_with_its_library_and_reactions() {
        use crate::covariance_sample::ReactionRepair;
        let info = Info {
            covariance_repaired_reactions: std::collections::BTreeMap::from([(
                "Th232".to_string(),
                std::collections::BTreeMap::from([
                    (
                        2,
                        ReactionRepair {
                            cells: 3,
                            held_cells: 0,
                            largest_correlation_change: 0.0612,
                        },
                    ),
                    (
                        102,
                        ReactionRepair {
                            cells: 0,
                            held_cells: 1,
                            largest_correlation_change: 0.0,
                        },
                    ),
                ]),
            )]),
            covariance_source: std::collections::BTreeMap::from([(
                "Th232".to_string(),
                "endf-b8.1, MAT 9040".to_string(),
            )]),
            ..Default::default()
        };
        let warnings = repair_warnings([&info, &info.clone()].into_iter());
        assert_eq!(warnings.len(), 1, "{warnings:?}");
        let w = &warnings[0];
        for part in [
            "Th232",
            "endf-b8.1, MAT 9040",
            "MT 2: 3 cell(s) re-correlated, largest correlation change 0.061",
            "MT 102: 0 cell(s)",
            "1 cell(s) held at nominal",
        ] {
            assert!(w.contains(part), "{part:?} missing from {w}");
        }
        assert!(repair_warnings([&Info::default()].into_iter()).is_empty());

        // By default, one line naming the nuclide; nothing without "summary";
        // every repair in full with "data_gaps".
        let flags = |f: &[&str]| yamc_nuclide::output::Verbose::from_flags(f).unwrap();
        let one = repair_report(&[&info], flags(&["summary"]));
        assert_eq!(one.len(), 1);
        assert!(
            one[0].contains("1 nuclide(s) (Th232)") && !one[0].contains("MT 2"),
            "{one:?}"
        );
        assert!(repair_report(&[&info], flags(&["progress"])).is_empty());
        assert_eq!(repair_report(&[&info], flags(&["data_gaps"])), warnings);
    }
}

/// [`resolve_list`] called on its own, one outcome at a time: which split it
/// sets, what it reports and what it says it dropped. The rules are built from
/// curves as a run builds them; the folded productions are given directly, so
/// every expected number is a ratio of two small integers.
#[cfg(test)]
mod resolve_list_tests {
    use super::*;
    use crate::branching_rule::{ListSource, MT_ANYTHING};
    use yani::{BranchCurve, BranchQuantity, BranchState, ChainReaction};

    /// The factor from folded productions to rates in every case here: not
    /// one, so a production reported as a rate, or the reverse, shows.
    const TO_RATE: f64 = 2.0;
    const N2N: &str = "(n,2n)";

    /// One listed state of an MT=16 list: level `lfs` of `target`. `complete`
    /// says whether the list names the ground state.
    fn state(target: &str, quantity: BranchQuantity, lfs: i32, complete: bool) -> Arc<BranchCurve> {
        Arc::new(BranchCurve {
            target: target.to_string(),
            quantity,
            energy: vec![1.0, 2.0].into(),
            values: vec![1.0, 1.0],
            states: vec![BranchState {
                mt: 16,
                lfs,
                lmf: Some(10),
                list_complete: complete,
                level_route: format!("route {lfs}"),
                level_energy: 0.0,
                level_energy_difference: Some(f64::from(lfs)),
                match_energy: None,
                match_half_life: None,
                mf3_cross_section: None,
            }]
            .into(),
            normalisation: None,
        })
    }

    fn partial(target: &str, lfs: i32, complete: bool) -> Arc<BranchCurve> {
        state(target, BranchQuantity::CrossSection, lfs, complete)
    }

    fn list(kind: &str, curves: &[Arc<BranchCurve>]) -> ListRule {
        ListRule::new("X", kind, curves)
            .expect("the curves state their facts")
            .expect("a usable curve")
    }

    /// What one spectrum folded `production` and the reaction's `total` to.
    fn folded(production: &[f64], total: Option<f64>) -> ListRates {
        ListRates {
            production: production.to_vec(),
            to_rate: TO_RATE,
            total: total.unwrap_or(0.0),
            has_total: total.is_some(),
            ..Default::default()
        }
    }

    /// What [`resolve_list`] made of one list.
    #[derive(Default)]
    struct Outcome {
        rates: ReactionRates,
        refine: Fractions,
        channels: Vec<Resolved>,
        dropped: Vec<(DroppedChannel, Option<f64>)>,
    }

    impl Outcome {
        /// Resolve another list of the same parent on top of this one.
        fn and(mut self, rule: &ListRule, folded: &ListRates, targets: &[(&str, f64)]) -> Self {
            let edge = |kind: &str, target: &str, branching: f64| ChainReaction {
                kind: kind.to_string(),
                target: Some(target.to_string()),
                branching,
                branching_uncertainty: None,
                evaluated_branching: None,
                multiplicity: None,
                q_value: None,
            };
            // Another reaction makes every nuclide the cases name, which says
            // nothing about this one.
            let elsewhere = ["Y", "Y_m1", "Y_m2", "X_m1", "He4"].map(|t| edge("(n,p)", t, 1.0));
            let reactions: Vec<ChainReaction> = targets
                .iter()
                .map(|&(target, branching)| edge(&rule.kind, target, branching))
                .chain(elsewhere)
                .collect();
            let nuc = ChainNuclide {
                name: "X".to_string(),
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
            };
            resolve_list(
                rule,
                folded,
                &nuc,
                &mut self.rates,
                &mut self.refine,
                &mut self.channels,
                &mut self.dropped,
            );
            self
        }

        fn split(&self, kind: &str) -> Option<&Split> {
            self.refine.get("X")?.get(kind)
        }

        /// The split's fraction for `target`, which must have one.
        fn fraction(&self, kind: &str, target: &str) -> f64 {
            self.split(kind).expect("a split").fractions[target]
        }

        /// Each state the one channel reports, with its share.
        fn shares(&self) -> Vec<(&str, f64)> {
            assert_eq!(self.channels.len(), 1);
            let states = &self.channels[0].channel.states;
            states.iter().map(|s| (&*s.target, s.share)).collect()
        }

        /// What was dropped, as `(target, reason, rate)`.
        fn drops(&self) -> Vec<(Option<&str>, &str, Option<f64>)> {
            for (d, _) in &self.dropped {
                assert_eq!(d.parent, "X");
                assert_eq!(d.removal_share, None, "the caller's to fill in");
            }
            self.dropped
                .iter()
                .map(|(d, rate)| (d.target.as_deref(), &*d.reason, *rate))
                .collect()
        }

        /// No split set, no channel reported and no rate changed.
        fn changed_nothing(&self, rates: &ReactionRates) -> bool {
            self.refine.is_empty() && self.channels.is_empty() && self.rates == *rates
        }
    }

    fn rates(kind: &str, rate: f64) -> ReactionRates {
        HashMap::from([("X".to_string(), HashMap::from([(kind.to_string(), rate)]))])
    }

    /// Resolve `rule` for a parent whose reaction the chain books to `targets`
    /// (with their branchings) and which runs at `rate`.
    fn resolve(rule: &ListRule, folded: &ListRates, targets: &[(&str, f64)], rate: f64) -> Outcome {
        Outcome {
            rates: rates(&rule.kind, rate),
            ..Default::default()
        }
        .and(rule, folded, targets)
    }

    /// A complete list's shares are of the sum of its own partials, whatever
    /// the transport total is, and the split leaves no remainder.
    #[test]
    fn a_complete_list_is_shared_over_its_own_sum() {
        let rule = list(N2N, &[partial("Y", 0, true), partial("Y_m1", 1, true)]);
        let chain = [("Y", 0.7), ("Y_m1", 0.3)];
        let o = resolve(&rule, &folded(&[3.0, 1.0], Some(8.0)), &chain, 10.0);

        assert_eq!(o.fraction(N2N, "Y"), 0.75);
        assert_eq!(o.fraction(N2N, "Y_m1"), 0.25);
        assert!(!o.split(N2N).unwrap().remainder);
        assert_eq!(o.shares(), [("Y", 0.75), ("Y_m1", 0.25)]);
        assert!(o.drops().is_empty());
        assert_eq!(o.rates, rates(N2N, 10.0), "the rate is the collapse's");

        let channel = &o.channels[0].channel;
        assert_eq!((&*channel.parent, &*channel.reaction), ("X", N2N));
        assert_eq!((channel.mt, channel.file), (Some(16), 10));
        assert_eq!(channel.representation, "share");
        assert_eq!(channel.denominator, "sum of the listed partials");
        assert!(channel.complete);
        assert_eq!(channel.completeness_source, "converter (list_complete)");
        assert_eq!(o.channels[0].rate, 10.0);

        let yields = [("Y", 0), ("Y_m1", 1)].map(|(t, l)| state(t, BranchQuantity::Yield, l, true));
        let o = resolve(
            &list(N2N, &yields),
            &folded(&[3.0, 1.0], Some(8.0)),
            &chain,
            10.0,
        );
        assert_eq!(o.fraction(N2N, "Y"), 0.75);
        assert_eq!(o.channels[0].channel.file, 9);
        assert_eq!(
            o.channels[0].channel.denominator,
            "sum of the listed yields"
        );
    }

    /// A list of isomers alone is shared over the transport total, and leaves
    /// the rest to the ground state.
    #[test]
    fn an_isomer_only_list_is_shared_over_the_transport_total() {
        let chain = [("Y", 1.0), ("Y_m1", 0.0)];
        for (quantity, file, representation) in [
            (BranchQuantity::CrossSection, 10, "absolute"),
            (BranchQuantity::Yield, 9, "share"),
        ] {
            let rule = list(N2N, &[state("Y_m1", quantity, 1, false)]);
            let o = resolve(&rule, &folded(&[2.0], Some(8.0)), &chain, 10.0);
            assert_eq!(o.fraction(N2N, "Y_m1"), 0.25);
            assert!(o.split(N2N).unwrap().remainder);
            assert_eq!(o.shares(), [("Y_m1", 0.25)]);
            assert!(o.drops().is_empty(), "the ground state takes the rest");
            let channel = &o.channels[0].channel;
            assert_eq!(channel.file, file);
            assert_eq!(channel.representation, representation);
            assert_eq!(channel.denominator, "transport total");
            assert!(!channel.complete);
        }
    }

    /// A partial above the reaction's total takes the whole reaction and no
    /// more, but a light particle's multiplicity may exceed one.
    #[test]
    fn a_share_stops_at_one_and_a_multiplicity_does_not() {
        let rule = list(N2N, &[partial("Y_m1", 1, false)]);
        let chain = [("Y", 1.0), ("Y_m1", 0.0)];
        let o = resolve(&rule, &folded(&[12.0], Some(8.0)), &chain, 10.0);
        assert_eq!(o.fraction(N2N, "Y_m1"), 1.0);

        let alphas = state("He4", BranchQuantity::Multiplicity, 0, false);
        let rule = ListRule::particles("X", ANYTHING, &[alphas]).expect("a particle");
        let o = resolve(
            &rule,
            &folded(&[12.0], Some(8.0)),
            &[("He4", f64::NAN)],
            10.0,
        );
        assert_eq!(o.fraction(ANYTHING, "He4"), 1.5);
        assert!(!o.split(ANYTHING).unwrap().remainder);
        assert!(o.drops().is_empty(), "a multiplicity leaves no rest");
        let channel = &o.channels[0].channel;
        assert_eq!(channel.file, 6);
        assert_eq!(channel.representation, "multiplicity");
    }

    /// The two lists of an `(n,X)` reaction, its residuals and its light
    /// particles, set one split between them.
    #[test]
    fn residuals_and_particles_of_one_reaction_add_to_one_split() {
        let residuals = list(ANYTHING, &[partial("Y", 0, true), partial("He4", 0, true)]);
        assert_eq!(residuals.mt, Some(MT_ANYTHING));
        let alphas = state("He4", BranchQuantity::Multiplicity, 0, false);
        let particles = ListRule::particles("X", ANYTHING, &[alphas]).expect("a particle");
        let chain = [("Y", f64::NAN), ("He4", f64::NAN)];
        let o = resolve(&residuals, &folded(&[3.0, 1.0], Some(4.0)), &chain, 10.0).and(
            &particles,
            &folded(&[2.0], Some(4.0)),
            &chain,
        );
        assert_eq!(o.fraction(ANYTHING, "Y"), 0.75);
        assert_eq!(o.fraction(ANYTHING, "He4"), 0.25 + 0.5);
        assert_eq!(o.channels.len(), 2);
        assert!(o.drops().is_empty());
    }

    /// Levels booked to one nuclide are one state with their productions
    /// summed and every level named, and a curve with no folded production
    /// counts as none.
    #[test]
    fn levels_of_one_nuclide_are_summed() {
        let rule = list(
            N2N,
            &[
                partial("Y_m1", 1, true),
                partial("Y", 0, true),
                partial("Y_m1", 2, true),
                partial("Y_m2", 3, true),
            ],
        );
        let chain = [("Y", 0.5), ("Y_m1", 0.25), ("Y_m2", 0.25)];
        let o = resolve(&rule, &folded(&[1.0, 2.0, 5.0], Some(8.0)), &chain, 10.0);
        assert_eq!(o.shares(), [("Y_m1", 0.75), ("Y", 0.25), ("Y_m2", 0.0)]);
        assert_eq!(o.fraction(N2N, "Y_m1"), 0.75);
        let state = &o.channels[0].channel.states[0];
        assert_eq!(state.lfs, [1, 2]);
        assert_eq!(state.level_route, ["route 1", "route 2"]);
        assert_eq!(state.level_energy_difference, [Some(1.0), Some(2.0)]);
    }

    /// `(n,n')` has no rate of its own: the isomers' productions are the rate,
    /// the ground state's row (the parent, left as it was) not among them. The
    /// split is of that rate, and the report's shares are of the MT=4 total
    /// where there is one.
    #[test]
    fn inelastic_isomers_set_the_reaction_rate() {
        let rule = list(
            INELASTIC,
            &[
                partial("X", 0, true),
                partial("X_m1", 1, true),
                partial("X_m2", 2, true),
            ],
        );
        let chain = [("X_m1", 0.0), ("X_m2", 0.0)];
        let production = [5.0, 1.0, 3.0];
        let unset = Outcome::default().and(&rule, &folded(&production, Some(16.0)), &chain);
        assert_eq!(unset.rates, rates(INELASTIC, 4.0 * TO_RATE));
        assert_eq!(unset.fraction(INELASTIC, "X_m1"), 0.25);
        assert_eq!(unset.fraction(INELASTIC, "X_m2"), 0.75);
        assert!(!unset.split(INELASTIC).unwrap().remainder);
        assert_eq!(unset.shares(), [("X_m1", 1.0 / 16.0), ("X_m2", 3.0 / 16.0)]);
        assert_eq!(unset.channels[0].rate, 4.0 * TO_RATE);
        assert_eq!(unset.channels[0].channel.representation, "absolute");
        assert!(unset.drops().is_empty());

        // A rate already there is replaced, not added to.
        let set = resolve(&rule, &folded(&production, Some(16.0)), &chain, 100.0);
        assert_eq!(set.rates, unset.rates);

        // With no MT=4 total, or a zero one, the shares are of the isomers.
        for total in [None, Some(0.0)] {
            let o = Outcome::default().and(&rule, &folded(&production, total), &chain);
            assert_eq!(o.shares(), [("X_m1", 0.25), ("X_m2", 0.75)]);
            assert_eq!(o.rates, unset.rates);
        }
    }

    /// Isomers the spectrum does not reach leave no `(n,n')` rate, and nothing
    /// to say about it.
    #[test]
    fn inelastic_isomers_below_threshold_change_nothing() {
        let rule = list(
            INELASTIC,
            &[partial("X", 0, true), partial("X_m1", 1, true)],
        );
        let o = Outcome::default().and(&rule, &folded(&[5.0, 0.0], Some(16.0)), &[("X_m1", 0.0)]);
        assert!(o.changed_nothing(&ReactionRates::new()));
        assert!(o.drops().is_empty());
    }

    /// A reaction the chain does not have is dropped whole, with its rate
    /// where the transport total gives one.
    #[test]
    fn a_reaction_the_chain_lacks_is_dropped() {
        let rule = list(N2N, &[partial("Y_m1", 1, false)]);
        for (total, rate) in [(Some(8.0), Some(16.0)), (Some(0.0), None), (None, None)] {
            let o = resolve(&rule, &folded(&[2.0], total), &[], 10.0);
            let reason = "the chain has no (n,2n) reaction for X";
            assert_eq!(o.drops(), [(None, reason, rate)]);
            assert_eq!(o.dropped[0].0.reaction, N2N);
            assert!(o.changed_nothing(&rates(N2N, 10.0)));
        }
    }

    /// Without a transport cross section there is no total to split: dropped,
    /// with no rate to give, and naming the MT where the reaction has one.
    #[test]
    fn a_reaction_without_a_cross_section_is_dropped() {
        for (kind, reason) in [
            (N2N, "the cross-section library has no MT=16 for X"),
            ("(n,unheard-of)", "(n,unheard-of) has no transport MT"),
        ] {
            let rule = list(kind, &[partial("Y_m1", 1, false)]);
            let o = resolve(&rule, &folded(&[2.0], None), &[("Y_m1", 1.0)], 10.0);
            assert_eq!(o.drops(), [(None, reason, None)]);
            assert!(o.changed_nothing(&rates(kind, 10.0)));
        }
    }

    /// A reaction the spectrum does not drive has nothing to split or drop,
    /// whether its rate is zero or absent.
    #[test]
    fn a_reaction_with_no_rate_changes_nothing() {
        let rule = list(N2N, &[partial("Y_m1", 1, false)]);
        let sums = folded(&[2.0], Some(8.0));
        let zero = resolve(&rule, &sums, &[("Y", 1.0)], 0.0);
        assert!(zero.changed_nothing(&rates(N2N, 0.0)));
        assert!(zero.drops().is_empty());
        let absent = Outcome::default().and(&rule, &sums, &[("Y", 1.0)]);
        assert!(absent.changed_nothing(&ReactionRates::new()));
        assert!(absent.drops().is_empty());
    }

    /// Listed states that produce nothing where the reaction does say nothing
    /// about its split, so the chain's own is kept and the whole rate named.
    #[test]
    fn a_list_that_produces_nothing_keeps_the_chains_split() {
        let rule = list(N2N, &[partial("Y", 0, true), partial("Y_m1", 1, true)]);
        let chain = [("Y", 0.7), ("Y_m1", 0.3)];
        let o = resolve(&rule, &folded(&[0.0, 0.0], Some(8.0)), &chain, 10.0);
        let reason = "the listed states produce nothing under this spectrum where the reaction \
                      does, so the chain's own split is kept";
        assert_eq!(o.drops(), [(None, reason, Some(10.0))]);
        assert!(o.changed_nothing(&rates(N2N, 10.0)));

        // An isomer-only list that produces nothing does say something: the
        // ground state takes it all.
        let rule = list(N2N, &[partial("Y_m1", 1, false)]);
        let o = resolve(&rule, &folded(&[0.0], Some(8.0)), &chain, 10.0);
        assert_eq!(o.fraction(N2N, "Y_m1"), 0.0);
        assert!(o.drops().is_empty());
    }

    /// A listed state the chain does not have is dropped with its share of the
    /// rate, saying where that share goes: to the ground state from an
    /// isomer-only list, to the other states from a complete one.
    #[test]
    fn a_state_the_chain_lacks_is_dropped_with_its_share() {
        let isomers = [partial("Y_m1", 1, false), partial("Y_m2", 2, false)];
        let chain = [("Y", 1.0), ("Y_m1", 0.0)];
        let o = resolve(
            &list(N2N, &isomers),
            &folded(&[1.0, 2.0], Some(8.0)),
            &chain,
            10.0,
        );
        let reason = "Y_m2 is not in the chain, so its share stays with the ground state";
        assert_eq!(o.drops(), [(Some("Y_m2"), reason, Some(2.5))]);
        assert_eq!(o.fraction(N2N, "Y_m1"), 0.125);

        let complete = [
            partial("Y", 0, true),
            partial("Y_m1", 1, true),
            partial("Y_m2", 2, true),
        ];
        let o = resolve(
            &list(N2N, &complete),
            &folded(&[1.0, 1.0, 2.0], Some(8.0)),
            &chain,
            10.0,
        );
        let reason = "Y_m2 is not in the chain, so its share goes to the other listed states";
        assert_eq!(o.drops(), [(Some("Y_m2"), reason, Some(5.0))]);

        // An `(n,n')` isomer has no other state to leave its share to.
        let o = Outcome::default().and(
            &list(INELASTIC, &[partial("X_m1", 1, true)]),
            &folded(&[1.0], None),
            &[("X_m2", 0.0)],
        );
        let reason = "X_m1 is not in the chain, so it is not produced";
        assert_eq!(o.drops(), [(Some("X_m1"), reason, Some(TO_RATE))]);
    }

    /// The rest of an isomer-only list needs a ground state to go to: one the
    /// chain books the reaction to, with some branching. Without one the rest
    /// is dropped, over the states the chain does carry.
    #[test]
    fn a_rest_with_nowhere_to_go_is_dropped() {
        let rule = list(N2N, &[partial("Y_m1", 1, false), partial("Y_m2", 2, false)]);
        let sums = folded(&[2.0, 1.0], Some(8.0));
        let reason = "the rest of the reaction, the ground state's, has no target in the chain";

        let both = [("Y_m1", 1.0), ("Y_m2", 0.0)];
        let o = resolve(&rule, &sums, &both, 10.0);
        assert_eq!(o.drops(), [(None, reason, Some(0.625 * 10.0))]);
        assert_eq!(o.fraction(N2N, "Y_m1"), 0.25, "the listed share stands");

        // A ground state with no branching takes nothing.
        let o = resolve(
            &rule,
            &sums,
            &[("Y", 0.0), ("Y_m1", 1.0), ("Y_m2", 0.0)],
            10.0,
        );
        assert_eq!(o.drops(), [(None, reason, Some(6.25))]);

        // A listed state the chain lacks is not part of what is carried.
        let o = resolve(&rule, &sums, &[("Y_m1", 1.0)], 10.0);
        assert_eq!(o.dropped.len(), 2);
        assert_eq!(o.drops()[1], (None, reason, Some(7.5)));

        // Isomers that are the whole reaction leave no rest.
        let o = resolve(&rule, &folded(&[6.0, 2.0], Some(8.0)), &both, 10.0);
        assert!(o.drops().is_empty());
    }

    /// A complete list re-partitions the branching its states carry in the
    /// chain, so where they carry none the chain's own split is kept, and the
    /// whole rate is named.
    #[test]
    fn a_complete_list_the_chain_carries_none_of_is_dropped() {
        let rule = list(N2N, &[partial("Y", 0, true), partial("Y_m1", 1, true)]);
        let sums = folded(&[3.0, 1.0], Some(8.0));
        let reason = "the chain carries none of the listed states for this reaction, so its own \
                      split is kept";
        // The listed states there with no branching.
        let o = resolve(&rule, &sums, &[("Z", 1.0), ("Y", 0.0), ("Y_m1", 0.0)], 10.0);
        assert_eq!(o.drops(), [(None, reason, Some(10.0))]);
        // The listed states not there at all: each is named as well.
        let o = resolve(&rule, &sums, &[("Z", 1.0)], 10.0);
        assert_eq!(o.dropped.len(), 3);
        assert_eq!(o.drops()[2], (None, reason, Some(10.0)));
        // One of them with some branching is enough.
        let o = resolve(&rule, &sums, &[("Z", 0.9), ("Y", 0.1), ("Y_m1", 0.0)], 10.0);
        assert!(o.drops().is_empty());
    }

    /// Yields the evaluation gives beside partials for the same reaction are
    /// passed over, and each is named.
    #[test]
    fn yields_beside_partials_are_named_as_passed_over() {
        let rule = list(
            N2N,
            &[
                state("Y", BranchQuantity::Yield, 0, true),
                partial("Y_m1", 1, false),
                state("Y_m1", BranchQuantity::Yield, 1, true),
            ],
        );
        let chain = [("Y", 1.0), ("Y_m1", 0.0)];
        let o = resolve(&rule, &folded(&[2.0], Some(8.0)), &chain, 10.0);
        let reason = "an MF=9 yield passed over: the evaluation gives MF=10 partials for the \
                      same reaction, which are used";
        assert_eq!(
            o.drops(),
            [(Some("Y"), reason, None), (Some("Y_m1"), reason, None)]
        );
        assert_eq!(o.shares(), [("Y_m1", 0.25)]);
        assert_eq!(o.channels[0].channel.file, 10);
    }

    /// What the fold and the converter say about a list reaches its report:
    /// the clipped and held productions as rates, and the evaluation's own
    /// notes as they are.
    #[test]
    fn the_report_carries_the_folds_diagnostics_and_the_lists_notes() {
        let mut noted = partial("Y_m1", 1, false);
        Arc::make_mut(&mut noted).normalisation = Some("normalised to MF=3".to_string());
        let mut rule = list(N2N, &[partial("Y_m2", 2, false), noted]);
        rule.own_total_excess = Some((1.0e6, 1.5));
        rule.source = Some(ListSource {
            index: 0,
            name: "a-keyword".to_string(),
            library: "A Library".to_string(),
        });
        let placeholder = crate::branching_rule::Placeholder {
            library: "A Library".to_string(),
            mt: 16,
            even_from: 1.0,
            even_to: 2.0,
            held_from: 3.0,
            held: vec![("Y_m1".to_string(), 1.0)],
            material_share: 0.0,
        };
        rule.placeholder = Some(placeholder.clone());
        let sums = ListRates {
            clipped: 0.5,
            extrapolated: 0.25,
            ..folded(&[1.0, 1.0], Some(8.0))
        };
        let chain = [("Y", 1.0), ("Y_m1", 0.0), ("Y_m2", 0.0)];
        let o = resolve(&rule, &sums, &chain, 10.0);
        let resolved = &o.channels[0];
        assert_eq!(resolved.clipped, 0.5 * TO_RATE);
        assert_eq!(resolved.extrapolated, 0.25 * TO_RATE);
        let channel = &resolved.channel;
        assert_eq!(channel.normalisation.as_deref(), Some("normalised to MF=3"));
        assert_eq!(channel.own_total_excess, Some((1.0e6, 1.5)));
        assert_eq!(channel.source.as_deref(), Some("a-keyword"));
        assert_eq!(channel.placeholder, Some(placeholder));
        // The caller fills these in, against the parent's whole removal.
        assert_eq!(channel.cross_section_library, None);
        assert_eq!(
            [
                channel.removal_share,
                channel.clipped_share,
                channel.extrapolated_share
            ],
            [0.0; 3]
        );
    }
}
