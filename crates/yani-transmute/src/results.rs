/// Transmutation results storage.
///
/// Stores material compositions at each timestep for all transmuted materials.
use std::collections::HashMap;
use yamc_materials::material::Material;
use yani::EdgeRates;

use crate::production_routes::{trace, ProductionRoutes, Step};

/// The share of a decay quantity [`TransmutationResults::get_dominant_nuclides`]
/// lists nuclides until.
const DOMINANT: f64 = 0.99;

/// A nuclide that dominates a decay quantity, and where it came from.
#[derive(Debug, Clone, PartialEq)]
pub struct DominantNuclide {
    pub nuclide: String,
    /// The nuclide's value, in the units asked for.
    pub value: f64,
    /// `value` as a share of the material's total.
    pub share: f64,
    /// The routes that made it.
    pub routes: ProductionRoutes,
}

/// Results from a transmutation calculation.
///
/// Contains the evolution of all transmutable materials over the timesteps.
/// Index 0 is the initial composition, index i is after timestep[i-1].
#[derive(Debug, Clone)]
pub struct TransmutationResults {
    /// Material ID -> Vec of materials at each timestep.
    /// Index 0 is initial composition, index i is after timestep[i-1].
    pub materials: HashMap<u32, Vec<Material>>,

    /// Cumulative times \[s\] (index 0 = 0.0, index i = sum of first i timesteps)
    pub times: Vec<f64>,

    /// Timesteps used \[s\]
    pub timesteps: Vec<f64>,

    /// Material ID -> its own timeline, for a material a batch solved on
    /// another timeline than the first material's (see
    /// [`Self::times_of`]). Empty when every material shares `times`, which
    /// is every result but a batch of differing schedules. Shared by the
    /// materials of one timeline, so a mesh costs one copy per timeline.
    pub own_timelines: HashMap<u32, std::sync::Arc<Timeline>>,

    /// Material ID -> the rate each step was driven at, indexed as
    /// `timesteps`, zero for a decay-only step. A transport-coupled solve
    /// stores its source strength [n/s], the same series for every material;
    /// a spectrum solve stores each material's own flux magnitude
    /// [n/cm^2/s], which differs between materials when each is given its own
    /// schedule.
    pub source_rates: HashMap<u32, Vec<f64>>,

    /// Material ID -> per-step per-edge reaction rates, indexed as
    /// `timesteps`: entry i is the rates the solve drove step i with, so it is
    /// one shorter than that material's `materials` vector, whose index 0 is
    /// the initial composition. A decay-only step holds an empty map.
    ///
    /// The solve computes the rate of every production edge to build the
    /// burnup matrix, whose entries are sums over the edges into each product.
    /// The edges themselves are kept here: they are the share of a product
    /// arriving down each route, which is the column a pathway analysis is
    /// written around.
    pub reaction_rates: HashMap<u32, Vec<EdgeRates>>,

    /// Material ID -> per step, the rate at which neutron reactions removed
    /// each nuclide, per atom [1/s], indexed as `reaction_rates`: the reaction
    /// part of the burnup matrix's diagonal (see [`yani::reaction_loss_rates`]).
    ///
    /// `reaction_rates` does not sum to it wherever an `(n,X)` channel's rows
    /// are multiplicities or a row went undriven, and a route needs it: what
    /// reaches a product is what its parents had left after every way out.
    pub reaction_losses: HashMap<u32, Vec<HashMap<String, f64>>>,

    /// Material ID -> the ensemble of perturbed inventories, when
    /// nuclear-data uncertainty was asked for.
    ///
    /// Empty on the default path, where nothing is sampled and nothing is
    /// allocated. Indexed by step the way `timesteps` is, so entry `i` is the
    /// inventory after step `i` and there is no entry for the initial
    /// composition, which carries no uncertainty.
    pub uncertainty: HashMap<u32, crate::uncertainty::Ensemble>,

    /// Material ID -> what was perturbed and what was not, when uncertainty
    /// was asked for.
    ///
    /// Empty on the default path. Present and possibly full of gaps
    /// otherwise: a nuclide with no covariance data must be reportable rather
    /// than showing up as a confidently small sigma.
    pub uncertainty_info: HashMap<u32, crate::uncertainty::Info>,

    /// Material ID -> what the self-shielding did, or would have done.
    ///
    /// A spectrum solve records one for every material whether or not it was
    /// shielded, since "not shielded" and "shielded, but nothing moved" are
    /// different claims and only this tells them apart. Empty for a
    /// transport-coupled solve, which does no multigroup collapse.
    pub shielding_info: HashMap<u32, crate::self_shielding::ShieldingInfo>,

    /// The chain the solve was driven with, for deriving routes afterwards.
    ///
    /// An `Arc` clone of the one already held, so keeping it costs a refcount
    /// rather than a copy. It is here because a route is a statement about the
    /// topology AND about the rates, and without it every caller that wants
    /// [`Self::get_production_routes`] has to load the chain a second time and
    /// hope it is the same one the solve used. That is not a hypothetical: a
    /// chain is loaded from a path in a global, and the path can have been
    /// repointed between the solve and the question.
    ///
    /// `None` on results built by hand, which is what the tests do.
    pub chain: Option<std::sync::Arc<HashMap<String, yani::ChainNuclide>>>,

    /// Material ID -> what its multigroup collapse was driven with, for
    /// re-deriving an energy-resolved view of a rate afterwards.
    ///
    /// Empty when there was no multigroup collapse: a transport-coupled solve
    /// scores its rates at the collision energy and keeps no group structure to
    /// resolve them onto, and results built by hand have no spectrum at all.
    pub collapse: HashMap<u32, CollapseInputs>,

    /// How many multigroup collapses a spectrum solve performed against how
    /// many its materials asked for. `None` for a transport-coupled solve.
    pub collapse_reuse: Option<CollapseReuse>,

    /// Material ID -> the statistical covariance of its transport-tallied
    /// rates, per source particle (unit source rate), when a transport run was
    /// asked for statistical uncertainty. Scale by a step's source rate for
    /// that step's rates, and by its square for their covariance.
    pub rate_covariance: HashMap<u32, crate::history_statistics::RateCovariance>,

    /// Material ID -> per step, what the isomeric-branching rule did over that
    /// step's spectrum (see [`crate::branching_rule`]): each channel's
    /// representation, denominator, level routes and shares, the clipped and
    /// held production, the channels dropped (MT=5's `(n,X)` among them), and
    /// MT=5's share of the removal of each parent whose MT=5 residuals the
    /// chain does not model. Indexed as `timesteps`; a decay-only step holds an
    /// empty report. Steps sharing a spectrum share its report.
    pub branching_report: HashMap<u32, Vec<std::sync::Arc<crate::branching_rule::BranchingReport>>>,

    /// Material ID -> per step, how far a transport-coupled step's corrector
    /// moved from its predictor and how much of that the transports'
    /// statistical noise accounts for (see [`crate::step_estimate`]). Indexed
    /// as `timesteps`; `None` for a decay-only step, which has no
    /// predictor-corrector pair. Empty for a solve that is not
    /// transport-coupled, whose rates do not change over a step.
    pub step_estimates: HashMap<u32, Vec<Option<crate::step_estimate::StepErrorEstimate>>>,

    /// Per library the solve read, the release its nuclear data came from,
    /// keyed by keyword or by a local folder's absolute path: release
    /// identifier, manifest sha256 (which pins every file of the release),
    /// format version, and whether the origin was unreachable so the newest
    /// complete cached release was used. Only the libraries the chain was
    /// built from and the materials' cross sections were loaded from (see
    /// [`crate::data_releases_read`]), not every one the process has read.
    /// Empty on results built by hand.
    pub data_releases:
        std::collections::BTreeMap<String, yamc_nuclide::storage::release::DataRelease>,
    /// Material ID -> its displacement damage over the schedule, when a
    /// spectrum solve was asked for it with a [`crate::damage::DamageRequest`].
    ///
    /// Empty otherwise, and always for a transport-coupled solve, whose
    /// damage-energy tally is not converted here.
    pub displacement_damage: HashMap<u32, crate::damage::DisplacementDamage>,
    /// Material ID -> which products had their cross sections loaded and
    /// their neutron reactions solved, and which were left out below the
    /// atom-fraction threshold (see [`crate::screening`]).
    ///
    /// Recorded by every solve that screens: a spectrum solve for every
    /// material, and a transport-coupled solve for every transmutable
    /// material it irradiates. Empty on results built by hand.
    pub product_screening: HashMap<u32, crate::screening::ProductScreening>,
    /// Material ID -> what its answer rests on that the nuclear data does not
    /// give: products whose decay the decay library has no record for, kept
    /// out of `materials` and recorded with a bound on their activity, and
    /// fission whose products the library gives no yields for (see
    /// [`crate::data_gaps`]). Empty when the chain was not set before the
    /// steps, which is what results built by hand are.
    pub data_gaps: HashMap<u32, crate::data_gaps::DataGaps>,
    /// The chain's gaps, worked out once by [`Self::set_chain`].
    chain_gaps: Option<std::sync::Arc<crate::data_gaps::ChainGaps>>,
    /// The decay data the run read, as configured, for the gap record.
    decay_library: Option<String>,
    /// The isomeric branching sources the run named, in order, as configured:
    /// what a reaction with no split lacks it from (see
    /// [`crate::missing_splits`]). Empty when the run named none.
    branching_sources: Vec<String>,
    /// The materials continuous processing fed, extracted from or
    /// transferred into or out of. No route follows a feed, an extraction or
    /// a transfer, so [`Self::get_production_routes`] refuses them.
    pub processed: std::collections::BTreeSet<u32>,
    /// On a result read back from a file, what its run held that the file
    /// does not carry; `None` on a result a run returned.
    pub(crate) detached: Option<crate::results_arrow::Detached>,
}

/// One series of steps: cumulative `times` from 0, one longer than the
/// durations `timesteps`.
#[derive(Debug, Clone, PartialEq)]
pub struct Timeline {
    pub times: Vec<f64>,
    pub timesteps: Vec<f64>,
}

impl Timeline {
    pub fn new(timesteps: Vec<f64>) -> Self {
        let times = std::iter::once(0.0)
            .chain(timesteps.iter().scan(0.0, |t, dt| {
                *t += dt;
                Some(*t)
            }))
            .collect();
        Self { times, timesteps }
    }
}

/// How much of a spectrum solve's collapse work was shared.
///
/// Materials with the same spectrum, composition, temperature and shielding
/// collapse to the same rates, so a solve over many of them collapses each
/// distinct combination once. `performed` below `requested` is that saving.
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollapseReuse {
    /// Collapses actually run.
    pub performed: usize,
    /// Collapses the materials' schedules named, one per distinct spectrum per
    /// material.
    pub requested: usize,
}

/// The spectra a solve collapsed against, and how its steps used them.
///
/// Small on purpose. Two vectors per distinct spectrum is a few KB against the
/// tens of MB the full per-group rate breakdown would be, and it is enough to
/// re-derive any single channel's breakdown on demand
/// (see [`crate::multigroup::reaction_rate_spectrum`]).
#[derive(serde::Serialize, serde::Deserialize, Debug, Clone)]
pub struct CollapseInputs {
    /// One entry per distinct spectrum: group boundaries \[eV\], ascending and
    /// one longer than the flux, and the flux shape the collapse weighted with.
    ///
    /// The shape is normalized, so the magnitude of a step's flux is the
    /// material's entry in [`TransmutationResults::source_rates`], exactly as
    /// the solve applies it.
    pub spectra: Vec<(Vec<f64>, Vec<f64>)>,

    /// Which spectrum each schedule step used, indexed as
    /// [`TransmutationResults::timesteps`]. `None` for a decay-only step, which
    /// drives no reactions.
    pub step_spectrum: Vec<Option<usize>>,

    /// The self-shielding request the collapse ran under, when there was one,
    /// so a re-derived breakdown is weighted the way the solve weighted it.
    pub shielding: Option<crate::self_shielding::Shielding>,
}

/// Where one nuclide's variance at one step comes from.
///
/// `variance` is the resampled total. `by_source` is each source alone, also
/// resampled, and `unattributed` what their sum leaves: interaction between
/// sources and sampling noise, small when the attribution is sound.
/// `contributors` is first order, `(source, nuclide, reaction, variance)`,
/// the largest for this nuclide first; see [`crate::uncertainty::Attribution`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct UncertaintyBreakdown {
    pub variance: f64,
    pub by_source: std::collections::BTreeMap<String, f64>,
    pub unattributed: f64,
    pub contributors: Vec<(String, String, Option<String>, f64)>,
    /// How well first order explains this nuclide's replicas, per source and
    /// `"all"`; `None` for a source first order has no terms for, and absent
    /// where the nuclide had no spread.
    pub linearity: std::collections::BTreeMap<String, Option<crate::uncertainty::Linearity>>,
}

/// One channel's reaction rate, resolved onto the spectrum's own groups.
#[derive(Debug, Clone, PartialEq)]
pub struct RateSpectrum {
    /// Group boundaries \[eV\], ascending, one longer than `rates`.
    pub boundaries: Vec<f64>,
    /// Each group's contribution to the rate [1/s], summing to the rate
    /// [`TransmutationResults::get_reaction_rates`] reports for the channel.
    pub rates: Vec<f64>,
}

/// One channel that lands in more than one final state, and how much of it the
/// material made.
#[derive(Debug, Clone, PartialEq)]
pub struct IsomericChannel {
    /// The nuclide the reaction happened on.
    pub parent: String,
    /// The reaction kind, `"(n,2n)"` and the like.
    pub reaction: String,
    /// `(target, fraction)`, summing to one, largest share first.
    pub split: Vec<(String, f64)>,
    /// The channel's rate times the parent's atom density at the start of the
    /// step: what this channel actually made, in the material's own units.
    ///
    /// The rate alone is per atom of the parent, so it says nothing about how
    /// much of the parent there is. Ranking on it promotes whatever sits on a
    /// trace isotope.
    pub production: f64,
}

/// Flux-weighted isomeric branching for one material over one step, ordered by
/// production.
///
/// Named for the same reason [`yani::EdgeRates`] is: it appears in a signature,
/// a return and a binding, and spelling it out three times is three chances to
/// spell it differently.
pub type IsomericBranching = Vec<IsomericChannel>;

impl TransmutationResults {
    /// Create a new empty results structure over one timeline.
    pub fn new(timesteps: Vec<f64>) -> Self {
        let Timeline { times, timesteps } = Timeline::new(timesteps);
        Self {
            materials: HashMap::new(),
            times,
            timesteps,
            own_timelines: HashMap::new(),
            source_rates: HashMap::new(),
            reaction_rates: HashMap::new(),
            reaction_losses: HashMap::new(),
            uncertainty: HashMap::new(),
            uncertainty_info: HashMap::new(),
            shielding_info: HashMap::new(),
            chain: None,
            collapse: HashMap::new(),
            collapse_reuse: None,
            rate_covariance: HashMap::new(),
            branching_report: HashMap::new(),
            step_estimates: HashMap::new(),
            data_releases: Default::default(),
            displacement_damage: HashMap::new(),
            product_screening: HashMap::new(),
            data_gaps: HashMap::new(),
            chain_gaps: None,
            decay_library: None,
            branching_sources: Vec::new(),
            processed: Default::default(),
            detached: None,
        }
    }

    /// The cumulative times of `material_id`'s states: its own timeline's
    /// when a batch solved it on one, else the shared `times`.
    pub fn times_of(&self, material_id: u32) -> &[f64] {
        self.own_timelines
            .get(&material_id)
            .map_or(&self.times, |t| &t.times)
    }

    /// The step durations of `material_id`, as [`Self::times_of`].
    pub fn timesteps_of(&self, material_id: u32) -> &[f64] {
        self.own_timelines
            .get(&material_id)
            .map_or(&self.timesteps, |t| &t.timesteps)
    }

    /// Move in the materials of `other`, a solve of other materials, keeping
    /// each on its own timeline where it is not this one's. The chain and
    /// its record are this result's, which `other` shares.
    pub(crate) fn absorb(&mut self, other: Self) {
        if other.timesteps != self.timesteps {
            let timeline = std::sync::Arc::new(Timeline {
                times: other.times,
                timesteps: other.timesteps,
            });
            for &id in other.materials.keys() {
                self.own_timelines
                    .insert(id, std::sync::Arc::clone(&timeline));
            }
        }
        self.own_timelines.extend(other.own_timelines);
        self.materials.extend(other.materials);
        self.source_rates.extend(other.source_rates);
        self.reaction_rates.extend(other.reaction_rates);
        self.reaction_losses.extend(other.reaction_losses);
        self.uncertainty.extend(other.uncertainty);
        self.uncertainty_info.extend(other.uncertainty_info);
        self.shielding_info.extend(other.shielding_info);
        self.collapse.extend(other.collapse);
        self.collapse_reuse = match (self.collapse_reuse, other.collapse_reuse) {
            (Some(a), Some(b)) => Some(CollapseReuse {
                performed: a.performed + b.performed,
                requested: a.requested + b.requested,
            }),
            (a, b) => a.or(b),
        };
        self.rate_covariance.extend(other.rate_covariance);
        self.branching_report.extend(other.branching_report);
        self.step_estimates.extend(other.step_estimates);
        self.data_releases.extend(other.data_releases);
        self.displacement_damage.extend(other.displacement_damage);
        self.product_screening.extend(other.product_screening);
        self.data_gaps.extend(other.data_gaps);
        self.processed.extend(other.processed);
    }

    /// The chain's gaps, when the chain was set.
    pub(crate) fn chain_gaps(&self) -> Option<&std::sync::Arc<crate::data_gaps::ChainGaps>> {
        self.chain_gaps.as_ref()
    }

    /// The decay data the run read, as configured.
    pub fn decay_library(&self) -> Option<&str> {
        self.decay_library.as_deref()
    }

    /// The isomeric branching sources the run named, in order, as configured.
    pub fn branching_sources(&self) -> &[String] {
        &self.branching_sources
    }

    /// Restore, on a result read back from a file, the record
    /// [`Self::set_chain`] kept, without the chain the file does not carry.
    pub(crate) fn restore_chain_record(
        &mut self,
        chain_gaps: Option<std::sync::Arc<crate::data_gaps::ChainGaps>>,
        decay_library: Option<String>,
        branching_sources: Vec<String>,
    ) {
        self.chain_gaps = chain_gaps;
        self.decay_library = decay_library;
        self.branching_sources = branching_sources;
    }

    /// Add a material's initial state and the rate each step drives it at,
    /// one per timestep.
    pub fn add_initial(&mut self, material_id: u32, material: Material, source_rates: Vec<f64>) {
        debug_assert_eq!(
            source_rates.len(),
            self.timesteps.len(),
            "one source rate per timestep"
        );
        let material = self.record_gaps(material_id, material, 0.0);
        self.materials
            .entry(material_id)
            .or_default()
            .push(material);
        self.source_rates.insert(material_id, source_rates);
    }

    /// Set the chain the solve is driven with, before its first state is
    /// added, and the decay data it was configured with. Works out the
    /// chain's gaps once, so every state added after is taken apart into the
    /// inventory and what the data does not give (see [`Self::data_gaps`]).
    pub fn set_chain(
        &mut self,
        chain: std::sync::Arc<HashMap<String, yani::ChainNuclide>>,
        decay_library: Option<String>,
        branching_sources: Vec<String>,
    ) {
        self.chain_gaps = Some(std::sync::Arc::new(crate::data_gaps::ChainGaps::of(&chain)));
        self.chain = Some(chain);
        self.decay_library = decay_library;
        self.branching_sources = branching_sources;
    }

    /// [`Self::set_chain`] with the decay data and branching sources the
    /// settings in force name.
    pub fn set_configured_chain(
        &mut self,
        chain: &std::sync::Arc<HashMap<String, yani::ChainNuclide>>,
    ) {
        // One lock for both: a guard held over a call's arguments would make a
        // second Config::global() in them wait on itself.
        let (decay_library, branching_sources) = {
            let config = yamc_nuclide::config::Config::global();
            (
                config.transmutation_decay_data.clone(),
                config.get_transmutation_branch_ratios(),
            )
        };
        self.set_chain(
            std::sync::Arc::clone(chain),
            decay_library,
            branching_sources,
        );
    }

    /// Take the products of unknown fate out of a state and record them, after
    /// a step of length `dt` (0.0 for the initial composition).
    fn record_gaps(&mut self, material_id: u32, material: Material, dt: f64) -> Material {
        let Some(chain) = self.chain_gaps.clone() else {
            return material;
        };
        let gaps =
            self.data_gaps
                .entry(material_id)
                .or_insert_with(|| crate::data_gaps::DataGaps {
                    decay_library: self.decay_library.clone(),
                    volume: material.volume,
                    ..Default::default()
                });
        let holds_one = chain
            .fate_unknown
            .keys()
            .any(|n| material.nuclides.contains_key(n));
        let Ok(mut densities) = material.get_atoms_per_barn_cm() else {
            return material;
        };
        gaps.record_state(&chain, &mut densities, dt);
        if !holds_one {
            return material;
        }
        match material.to_sum_mode() {
            Ok(mut summed) => {
                summed
                    .nuclides
                    .retain(|n, _| !chain.fate_unknown.contains_key(n));
                if let Some(order) = summed.nuclide_input_order.as_mut() {
                    order.retain(|n| !chain.fate_unknown.contains_key(n));
                }
                summed
            }
            Err(_) => material,
        }
    }

    /// The rate each step drove `material_id` at, indexed as `timesteps`.
    pub fn get_source_rates(&self, material_id: u32) -> Option<&[f64]> {
        self.source_rates.get(&material_id).map(|r| r.as_slice())
    }

    /// `material_id`'s displacement damage, when it was asked for.
    pub fn get_displacement_damage(
        &self,
        material_id: u32,
    ) -> Option<&crate::damage::DisplacementDamage> {
        self.displacement_damage.get(&material_id)
    }

    /// Add material state after a timestep.
    pub fn add_step(&mut self, material_id: u32, material: Material) {
        let step = self
            .materials
            .get(&material_id)
            .map_or(0, |m| m.len().saturating_sub(1));
        let dt = self.timesteps.get(step).copied().unwrap_or(0.0);
        let material = self.record_gaps(material_id, material, dt);
        self.materials
            .entry(material_id)
            .or_default()
            .push(material);
    }

    /// What the isomeric-branching rule did over one step, or `None` when the
    /// material or the step is unknown. `step` indexes [`Self::timesteps`].
    pub fn get_branching_report(
        &self,
        material_id: u32,
        step: usize,
    ) -> Option<&crate::branching_rule::BranchingReport> {
        self.branching_report
            .get(&material_id)?
            .get(step)
            .map(|r| r.as_ref())
    }

    /// Record the per-edge reaction rates a step was solved with, and the rate
    /// reactions removed each nuclide at (see [`Self::reaction_losses`]).
    ///
    /// Called once per material per step, in step order, alongside
    /// [`Self::add_step`].
    pub fn add_step_rates(
        &mut self,
        material_id: u32,
        rates: EdgeRates,
        losses: HashMap<String, f64>,
    ) {
        if let Some(chain) = self.chain_gaps.clone()
            && let Some(start) = self
                .materials
                .get(&material_id)
                .and_then(|m| m.last())
                .and_then(|m| m.get_atoms_per_barn_cm().ok())
            && let Some(gaps) = self.data_gaps.get_mut(&material_id)
        {
            gaps.record_fission(&chain, &rates, &start);
        }
        self.reaction_rates
            .entry(material_id)
            .or_default()
            .push(rates);
        self.reaction_losses
            .entry(material_id)
            .or_default()
            .push(losses);
    }

    /// Where one nuclide's uncertainty at `step` comes from, when the run
    /// asked for attribution.
    ///
    /// `step` is indexed like [`Self::get_material`]: 0 is the initial
    /// composition, which carries none. `None` when the run did not ask, or
    /// the material or nuclide is not in it.
    pub fn uncertainty_breakdown(
        &self,
        material_id: u32,
        nuclide: &str,
        step: usize,
    ) -> Option<UncertaintyBreakdown> {
        let ensemble = self.uncertainty.get(&material_id)?;
        let attribution = ensemble.attribution.as_ref()?;
        if step == 0 {
            return Some(UncertaintyBreakdown::default());
        }
        let i = step - 1;
        let sigma = ensemble
            .standard_deviation_at(i)
            .get(nuclide)
            .copied()
            .unwrap_or(0.0);
        let variance = sigma * sigma;
        let by_source: std::collections::BTreeMap<String, f64> = attribution
            .by_source
            .iter()
            .map(|(name, per_step)| {
                let v = per_step
                    .get(i)
                    .and_then(|m| m.get(nuclide))
                    .copied()
                    .unwrap_or(0.0);
                (name.clone(), v)
            })
            .collect();
        let unattributed = variance - by_source.values().sum::<f64>();
        // The run keeps its contributors in order of their reach over every
        // nuclide; a breakdown ranks them by what they give this one.
        let mut contributors: Vec<_> = attribution
            .contributors
            .iter()
            .filter_map(|c| {
                let v = *c.variance.get(i)?.get(nuclide)?;
                Some((c.source.clone(), c.nuclide.clone(), c.reaction.clone(), v))
            })
            .collect();
        contributors.sort_by(|a, b| b.3.total_cmp(&a.3));
        let linearity = attribution
            .linearity
            .iter()
            .filter_map(|(source, per_step)| match per_step {
                None => Some((source.clone(), None)),
                Some(per_step) => per_step
                    .get(i)
                    .and_then(|m| m.get(nuclide))
                    .map(|l| (source.clone(), Some(l.clone()))),
            })
            .collect();
        Some(UncertaintyBreakdown {
            variance,
            by_source,
            unattributed,
            contributors,
            linearity,
        })
    }

    /// Per-edge reaction rates for one material over one step.
    ///
    /// `step` indexes [`Self::timesteps`], so step 0 is the first schedule
    /// step. That is one less than the material index used by
    /// [`Self::get_material`], where 0 is the initial composition.
    ///
    /// Returns `None` when the material or the step is unknown, and
    /// `Some(&empty)` for a decay-only step.
    pub fn get_reaction_rates(&self, material_id: u32, step: usize) -> Option<&EdgeRates> {
        self.reaction_rates.get(&material_id)?.get(step)
    }

    /// One channel's reaction rate over one step, resolved onto the groups of
    /// the spectrum that drove it.
    ///
    /// [`Self::get_reaction_rates`] answers with one number per edge, already
    /// collapsed. That number cannot say which part of the spectrum made it,
    /// and on a channel whose cross section spans decades the two readings are
    /// different physics: an effective `W186(n,gamma)` of 57 mb against a
    /// spectrum 89% of which sits in 12-16 MeV and 0.7% below 100 keV is
    /// either a fast-capture rate or a resonance-region rate, and only the
    /// breakdown says which. A disagreement can then be attributed
    /// to resonance processing rather than guessed at, and a covariance grid
    /// that stops short of the spectrum can be checked against where the rate
    /// actually is.
    ///
    /// The entries sum to the collapsed rate for the same `(nuclide, kind)`,
    /// up to floating-point rounding, because both come from the same walk of
    /// the same cross sections, self-shielding included.
    ///
    /// Nothing is stored for this: the breakdown is re-derived from the
    /// spectrum and the step's initial composition when asked for, which is one
    /// reaction over the group structure. Keeping it for every channel would be
    /// tens of MB on a 709-group structure, and the default path should not pay
    /// that.
    ///
    /// `step` indexes [`Self::timesteps`], as [`Self::get_reaction_rates`]
    /// does.
    ///
    /// `None` when the material, the step, the nuclide or the channel is
    /// unknown; when the step drove no flux, whether by being decay-only or by
    /// carrying a zero rate; and on a transport-coupled solve, which scores its
    /// rates at the collision energy and keeps no group structure to resolve
    /// them onto.
    pub fn get_reaction_rate_spectrum(
        &self,
        material_id: u32,
        nuclide: &str,
        kind: &str,
        step: usize,
    ) -> Option<RateSpectrum> {
        let inputs = self.collapse.get(&material_id)?;
        let spectrum = (*inputs.step_spectrum.get(step)?)?;
        let (boundaries, flux) = inputs.spectra.get(spectrum)?;
        let source_rate = self.get_source_rates(material_id)?.get(step).copied()?;
        // A dilute collapse is done once from the initial composition and
        // scaled per step, so that is the material it read. A shielded step
        // after the first collapsed at the composition it started from, which
        // is the state before it, read with the material's data.
        let initial = self.get_material(material_id, 0)?;
        let at_step;
        let material = match (&inputs.shielding, step) {
            (Some(_), k) if k > 0 => {
                let mut m = self.get_material(material_id, k)?.clone();
                m.nuclide_data = initial.nuclide_data.clone();
                at_step = m;
                &at_step
            }
            _ => initial,
        };
        let rates = crate::multigroup::reaction_rate_spectrum(
            material,
            flux,
            boundaries,
            source_rate,
            inputs.shielding.as_ref(),
            nuclide,
            kind,
        )?;
        Some(RateSpectrum {
            boundaries: boundaries.clone(),
            rates,
        })
    }

    /// Flux-weighted isomeric branching for one material over one step:
    /// `parent -> kind -> [(target, fraction)]`, fractions summing to one.
    ///
    /// Which state a reaction leaves its product in is energy dependent, so the
    /// one number describing a given spectrum is the branching collapsed
    /// against it, and that number exists only inside a solve. The chain file
    /// carries the unweighted ratios, and where the overlay supplies the split
    /// it carries a placeholder: on TENDL-2025 the dominant tungsten channel is
    /// `W186 (n,2n) -> W185 1.000000` and `W186 (n,2n) -> W185_m1 0.000000` in
    /// the file, and the overlay replaces both at solve time with roughly the
    /// 54/46 that spectrum actually gives. Reading the file answers a different
    /// question from reading this, and on a foil whose decay heat comes from an
    /// isomer the difference is the whole answer.
    ///
    /// Only channels landing in more than one final state are returned: a
    /// channel with a single product has no branching to report, and listing it
    /// at 1.0 buries the ones that do. [`Self::get_reaction_rates`] has the
    /// unnormalised edges if the rest is wanted.
    ///
    /// Ordered by production, the channel's rate times its parent's atom
    /// density at the start of the step, largest first. Rate alone is per atom
    /// of the parent and ranking on it promotes whatever sits on a trace
    /// isotope: on an FNS tungsten foil `W180(n,2n)` has the highest per-atom
    /// rate of any channel in the foil and W180 is 0.12% of it, so weighted by
    /// what it made the channel falls to fifth, two orders of magnitude below
    /// the `W186(n,2n)` that carries most of that foil's decay heat. This is
    /// the same trap `rate_fraction_covered_total` was fixed for.
    ///
    /// A parent absent from the step's starting composition has production
    /// zero, so it sorts last rather than being dropped: its split is still
    /// the honest answer for the reactions that did happen on it.
    ///
    /// This is what says whether a disagreement belongs to a cross section or
    /// to a branching ratio, which are different data and different fixes.
    ///
    /// `step` indexes [`Self::timesteps`], exactly as
    /// [`Self::get_reaction_rates`] does. `None` when the material or the step
    /// is unknown, and empty for a decay-only step, which splits nothing.
    pub fn get_isomeric_branching(
        &self,
        material_id: u32,
        step: usize,
    ) -> Option<IsomericBranching> {
        let edges = self.get_reaction_rates(material_id, step)?;
        // The composition the rates were driven against: step `s` of the
        // schedule runs from composition `s`, which is why this is not
        // `step + 1`.
        let densities = self
            .get_material(material_id, step)
            .map(|m| m.get_atoms_per_barn_cm().unwrap_or_default())
            .unwrap_or_default();
        let mut out: IsomericBranching = Vec::new();
        for (parent, kinds) in edges {
            for (kind, targets) in kinds {
                // A channel naming no single product (fission) has no split to
                // report: its products come from the yields, not from an edge.
                let named: Vec<(&String, f64)> = targets
                    .iter()
                    .filter_map(|(t, r)| t.as_ref().map(|t| (t, *r)))
                    .collect();
                if named.len() < 2 {
                    continue;
                }
                let total: f64 = named.iter().map(|(_, r)| r).sum();
                if total <= 0.0 {
                    continue;
                }
                let mut split: Vec<(String, f64)> = named
                    .into_iter()
                    .map(|(t, r)| (t.clone(), r / total))
                    .collect();
                // Largest share first, so the state the channel mostly makes is
                // read first; ties by name, so the order is stable run to run.
                split.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then_with(|| a.0.cmp(&b.0))
                });
                out.push(IsomericChannel {
                    parent: parent.clone(),
                    reaction: kind.clone(),
                    split,
                    production: total * densities.get(parent).copied().unwrap_or(0.0),
                });
            }
        }
        // Most produced first; ties by parent then reaction, so the order is
        // stable run to run and does not depend on the edge map's walk.
        out.sort_by(|a, b| {
            b.production
                .partial_cmp(&a.production)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.parent.cmp(&b.parent))
                .then_with(|| a.reaction.cmp(&b.reaction))
        });
        Some(out)
    }

    /// The routes by which `product` reached its inventory at the end of
    /// `step`, from what the material started with, each with exactly what it
    /// contributed (see `crate::production_routes`).
    ///
    /// `step` indexes [`Self::timesteps`], as [`Self::get_reaction_rates`]
    /// does, and the routes run through every step up to it. `Ok(None)` when
    /// the material, the step, its rates or the chain are unknown, and an
    /// error for a material continuous processing touched.
    pub fn get_production_routes(
        &self,
        material_id: u32,
        product: &str,
        step: usize,
    ) -> Result<Option<ProductionRoutes>, String> {
        if self.processed.contains(&material_id) {
            return Err(format!(
                "material {material_id} was solved with continuous processing, and no \
                 route follows a feed, an extraction or a transfer, so its routes would not \
                 add up to its inventory"
            ));
        }
        let (Some(chain), Some(rates), Some(losses), Some(dt), Some(first), Some(last)) = (
            self.chain.as_ref(),
            self.reaction_rates
                .get(&material_id)
                .and_then(|r| r.get(..=step)),
            self.reaction_losses
                .get(&material_id)
                .and_then(|r| r.get(..=step)),
            self.timesteps_of(material_id).get(..=step),
            self.get_material(material_id, 0),
            self.get_material(material_id, step + 1),
        ) else {
            return Ok(None);
        };
        let initial = first.get_atoms_per_barn_cm()?;
        let inventory = last
            .get_atoms_per_barn_cm()?
            .get(product)
            .copied()
            .unwrap_or(0.0);
        let steps: Vec<Step<'_>> = dt
            .iter()
            .zip(rates)
            .zip(losses)
            .map(|((&dt, edges), losses)| Step { dt, edges, losses })
            .collect();
        Ok(Some(trace(chain, &initial, &steps, product, inventory)?))
    }

    /// The nuclides that make up 99% of the decay quantity `units` measures
    /// at the end of `step`, largest first, each with where it came from.
    ///
    /// `units` picks the quantity as [`crate::quantity::Quantity`] reads it:
    /// an activity, a decay heat or a contact dose rate. `decay_chain` gives
    /// the decay data it is evaluated with; the routes come from the chain the
    /// solve used. `step` indexes [`Self::timesteps`], as
    /// [`Self::get_production_routes`] does. `Ok(None)` when the material, the
    /// step, its rates or the chain are unknown.
    pub fn get_dominant_nuclides(
        &self,
        material_id: u32,
        step: usize,
        units: &str,
        decay_chain: &HashMap<String, yani::ChainNuclide>,
    ) -> Result<Option<Vec<DominantNuclide>>, String> {
        let Some(state) = self.get_material(material_id, step + 1) else {
            return Ok(None);
        };
        let values = crate::quantity::Quantity::new(state, units)?
            .by_nuclide(&state.get_atoms_per_barn_cm()?, decay_chain)?;
        let mut ranked: Vec<(String, f64)> = values.into_iter().filter(|&(_, v)| v > 0.0).collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let total: f64 = ranked.iter().map(|(_, v)| v).sum();
        let mut out = Vec::new();
        let mut covered = 0.0;
        for (nuclide, value) in ranked {
            if covered >= DOMINANT * total {
                break;
            }
            covered += value;
            let Some(routes) = self.get_production_routes(material_id, &nuclide, step)? else {
                return Ok(None);
            };
            out.push(DominantNuclide {
                nuclide,
                value,
                share: value / total,
                routes,
            });
        }
        Ok(Some(out))
    }

    /// Get material composition at a specific timestep.
    ///
    /// # Arguments
    /// * `material_id` - Material ID
    /// * `step` - Timestep index (0 = initial, 1 = after first step, etc.)
    pub fn get_material(&self, material_id: u32, step: usize) -> Option<&Material> {
        self.materials.get(&material_id)?.get(step)
    }

    /// Get the final composition for a material.
    pub fn get_final_material(&self, material_id: u32) -> Option<&Material> {
        let mats = self.materials.get(&material_id)?;
        mats.last()
    }

    /// One material per schedule step, without the initial composition.
    ///
    /// Indexed as [`Self::timesteps`], so entry `i` is the state at the end of
    /// step `i`. It pairs with [`Self::get_reaction_rates`], which takes the
    /// same index.
    ///
    /// Empty when the material is unknown or was never stepped.
    pub fn step_materials(&self, material_id: u32) -> &[Material] {
        match self.materials.get(&material_id) {
            // Index 0 is the initial composition, which is not a step.
            Some(mats) if !mats.is_empty() => &mats[1..],
            _ => &[],
        }
    }

    /// Every state of one material, the initial composition first, so entry
    /// `i` is the state at `times[i]`: the one step `i` ends in. Empty when
    /// the material is unknown.
    pub fn materials(&self, material_id: u32) -> &[Material] {
        self.materials
            .get(&material_id)
            .map_or(&[], |m| m.as_slice())
    }

    /// The schedule index of the step that ends in state `step`, for the
    /// per-step records (rates, routes, spectra), which are stored by schedule
    /// entry. State 0 is the initial composition, which no step led to.
    /// Use `None` for transport tallies, which share one schedule.
    pub fn schedule_step(&self, material_id: Option<u32>, step: usize) -> Result<usize, String> {
        let last = material_id.map_or(self.num_steps(), |id| self.timesteps_of(id).len());
        match step {
            0 => Err(format!(
                "step 0 is the initial composition, which no step led to: a rate \
                 or route belongs to a step, 1 to {last}, the step that ends at times[step]"
            )),
            s if s > last => Err(format!("step {s} is past the last step, {last}")),
            s => Ok(s - 1),
        }
    }

    /// For each state of `material_id`, the time since the end of its last
    /// irradiating step (one with a non-zero source rate), in seconds:
    /// negative for a state before it. A schedule that never irradiates cools
    /// from the start. Empty when the material is unknown, as `step_materials`.
    pub fn cooling_times(&self, material_id: u32) -> Vec<f64> {
        let Some(rates) = self.get_source_rates(material_id) else {
            return Vec::new();
        };
        let shutdown = rates.iter().rposition(|&r| r > 0.0).map_or(0, |s| s + 1);
        let times = self.times_of(material_id);
        times.iter().map(|t| t - times[shutdown]).collect()
    }

    /// Get number of timesteps (not counting initial state).
    pub fn num_steps(&self) -> usize {
        self.timesteps.len()
    }

    /// Get the nuclide density at a specific time for a specific material.
    ///
    /// # Arguments
    /// * `material_id` - Material ID
    /// * `nuclide` - Nuclide name (e.g., "U235")
    /// * `step` - Timestep index (0 = initial)
    pub fn get_nuclide_density(&self, material_id: u32, nuclide: &str, step: usize) -> Option<f64> {
        let mat = self.get_material(material_id, step)?;
        mat.nuclides.get(nuclide).copied()
    }

    /// Get the evolution of a specific nuclide over all timesteps.
    ///
    /// Returns a vector of densities, one per timestep (including initial).
    pub fn get_nuclide_evolution(&self, material_id: u32, nuclide: &str) -> Option<Vec<f64>> {
        let mats = self.materials.get(&material_id)?;
        Some(
            mats.iter()
                .map(|m| *m.nuclides.get(nuclide).unwrap_or(&0.0))
                .collect(),
        )
    }

    /// The nuclear-data standard deviation on a nuclide's density at `step`,
    /// with the Monte Carlo noise of the transport's replica tallies removed
    /// where it was measured (see [`Self::get_nuclide_uncertainty_noise`]).
    ///
    /// `None` when uncertainty was not asked for. Indexed exactly like
    /// [`Self::get_nuclide_density`], so step 0 is the initial composition,
    /// which has a spread only from the ranges it was given with.
    pub fn get_nuclide_uncertainty(
        &self,
        material_id: u32,
        nuclide: &str,
        step: usize,
    ) -> Option<f64> {
        let ensemble = self.uncertainty.get(&material_id)?;
        if step == 0 {
            return Some(ensemble.start_standard_deviation(nuclide));
        }
        Some(
            ensemble
                .standard_deviation_evolution(nuclide)
                .get(step - 1)
                .copied()
                .unwrap_or(0.0),
        )
    }

    /// The standard error of [`Self::get_nuclide_uncertainty`]: how far
    /// another ensemble of the same size could put that sigma. `None` when
    /// uncertainty was not asked for or the ensemble holds fewer than four
    /// replicas; zero at step 0 when every replica starts from the nominal
    /// composition.
    pub fn get_nuclide_uncertainty_standard_error(
        &self,
        material_id: u32,
        nuclide: &str,
        step: usize,
    ) -> Option<f64> {
        let ensemble = self.uncertainty.get(&material_id)?;
        if step == 0 {
            let starts = ensemble.start_samples(nuclide);
            return match starts.is_empty() {
                true => Some(0.0),
                false => crate::uncertainty::standard_deviation_standard_error(&starts),
            };
        }
        ensemble.standard_deviation_standard_error_at(step - 1, nuclide)
    }

    /// The parts of [`Self::get_nuclide_uncertainty`]: the replicas' spread
    /// as they were solved, and the Monte Carlo noise removed from it, both
    /// standard deviations, with `sigma^2 = spread^2 - noise^2` floored at
    /// zero. The noise is zero where it was not measured (see
    /// [`crate::uncertainty::Info::noise_removed`]). `None` when uncertainty
    /// was not asked for; no noise at step 0.
    pub fn get_nuclide_uncertainty_noise(
        &self,
        material_id: u32,
        nuclide: &str,
        step: usize,
    ) -> Option<(f64, f64)> {
        let ensemble = self.uncertainty.get(&material_id)?;
        if step == 0 {
            return Some((ensemble.start_standard_deviation(nuclide), 0.0));
        }
        let at = |v: Vec<f64>| v.get(step - 1).copied().unwrap_or(0.0);
        Some((
            at(ensemble.replica_spread_evolution(nuclide)),
            at(ensemble.noise_evolution(nuclide)),
        ))
    }

    /// The standard deviation of a nuclide's density at every step.
    ///
    /// Parallel to [`Self::get_nuclide_evolution`], step 0 included, so the
    /// two can be zipped without an index correction.
    pub fn get_nuclide_uncertainty_evolution(
        &self,
        material_id: u32,
        nuclide: &str,
    ) -> Option<Vec<f64>> {
        let ensemble = self.uncertainty.get(&material_id)?;
        let mut out = vec![ensemble.start_standard_deviation(nuclide)];
        out.extend(ensemble.standard_deviation_evolution(nuclide));
        Some(out)
    }

    /// Every replica's inventory at `step`, for a derived quantity that must be
    /// evaluated per sample.
    ///
    /// Activity, decay heat and the decay-photon spectrum are all functions of
    /// a whole inventory. Evaluating one of them once per entry here and taking
    /// the spread of the results keeps the inter-nuclide correlations; taking
    /// the mean inventory and evaluating once throws them away, and summing
    /// per-nuclide sigmas in quadrature assumes an independence the resampling
    /// exists to avoid assuming.
    ///
    /// Empty at step 0 when every replica starts from the nominal composition.
    ///
    /// The ensemble holds the replicas compactly, so each inventory is built
    /// here, on asking.
    pub fn uncertainty_inventories(
        &self,
        material_id: u32,
        step: usize,
    ) -> Option<Vec<HashMap<String, f64>>> {
        let ensemble = self.uncertainty.get(&material_id)?;
        if step == 0 {
            return Some(ensemble.starts().to_vec());
        }
        Some(ensemble.inventories_at(step - 1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A material distinguishable only by its name: these tests are about
    /// where an entry lands in the results, not what is in it.
    fn material(name: &str) -> Material {
        let mut m = Material::new(
            HashMap::from([("Fe56".to_string(), 1.0)]),
            "atom",
            "g/cm3",
            Some(7.87),
        )
        .expect("build a material");
        m.name = Some(name.to_string());
        m
    }

    /// The routes run from the initial composition through every step up to
    /// the one asked, and explain the inventory the results hold at its end.
    #[test]
    fn production_routes_explain_the_inventory_at_the_end_of_the_step() {
        use std::sync::Arc;
        use yani::{ChainNuclide, ChainReaction};
        let rx = |kind: &str, target: &str, branching: f64| ChainReaction {
            kind: kind.to_string(),
            target: Some(target.to_string()),
            branching,
            q_value: Some(0.0),
            branching_uncertainty: None,
            evaluated_branching: None,
            multiplicity: None,
        };
        let nuclide = |name: &str, half_life, reactions, decays| {
            let nuclide = ChainNuclide {
                name: name.to_string(),
                half_life,
                half_life_uncertainty: None,
                decay_energy: 0.0,
                decay_energy_uncertainty: None,
                decay_evaluated: true,
                excitation_energy: None,
                level_index: None,
                decay_energy_components: Default::default(),
                reactions: Arc::new(reactions),
                decays,
                fission_yields: None,
                sources: Default::default(),
            };
            (name.to_string(), nuclide)
        };
        let chain: HashMap<String, ChainNuclide> = [
            nuclide(
                "W186",
                None,
                vec![rx("(n,2n)", "W185", 0.25), rx("(n,2n)", "W185_m1", 0.75)],
                vec![],
            ),
            nuclide("W185_m1", Some(100.2), vec![], vec![rx("it", "W185", 1.0)]),
            nuclide(
                "W185",
                Some(6.49e6),
                vec![],
                vec![rx("beta-", "Re185", 1.0)],
            ),
            nuclide("Re185", None, vec![], vec![]),
        ]
        .into();
        let foil = Material::new(
            HashMap::from([("W186".to_string(), 1.0)]),
            "atom",
            "g/cm3",
            Some(19.3),
        )
        .expect("tungsten");
        let schedule: [(f64, yani::ReactionRates); 2] = [
            (
                3.0e5,
                HashMap::from([(
                    "W186".to_string(),
                    HashMap::from([("(n,2n)".to_string(), 4.0e-9)]),
                )]),
            ),
            (8.6e4, HashMap::new()),
        ];
        let mut results = TransmutationResults::new(schedule.iter().map(|s| s.0).collect());
        results.add_initial(7, foil.clone(), vec![1.0e10, 0.0]);
        let names: Vec<String> = ["Re185", "W185", "W185_m1", "W186"]
            .map(String::from)
            .into();
        let atoms = foil.get_atoms_per_barn_cm().expect("densities");
        let mut n: Vec<f64> = names
            .iter()
            .map(|x| atoms.get(x).copied().unwrap_or(0.0))
            .collect();
        for (dt, rates) in &schedule {
            let none = yani::FissionYieldWeights::new();
            let a = yani::build_matrix(&chain, &names, rates, &none, Default::default())
                .expect("matrix");
            n = yani::cram48(&a, names.len(), &n, *dt).expect("solve");
            results.add_step_rates(
                7,
                yani::per_edge_rates(&chain, rates),
                yani::reaction_loss_rates(&chain, rates),
            );
            // As the stepper keeps them: a solve's rounding below zero is not
            // a density.
            let densities = names
                .iter()
                .cloned()
                .zip(n.iter().copied())
                .filter(|&(_, d)| d > 0.0)
                .collect();
            results.add_step(
                7,
                Material::from_nuclide_densities_without_data(densities, &foil),
            );
        }
        results.chain = Some(Arc::new(chain));

        let w185 = |step| n_at(&results, step, "W185");
        for step in 0..2 {
            let routes = results
                .get_production_routes(7, "W185", step)
                .expect("densities")
                .expect("routes");
            let text: Vec<String> = routes.routes.iter().map(|r| r.text()).collect();
            assert_eq!(text, ["W186(n,2n)W185_m1(IT)W185", "W186(n,2n)W185"]);
            assert_eq!(
                routes.produced,
                w185(step + 1),
                "none of it was there at the start"
            );
            assert!(
                (routes.explained - 1.0).abs() < 1e-12,
                "{}",
                routes.explained
            );
        }
        assert_eq!(
            results.get_production_routes(7, "W185", 2),
            Ok(None),
            "past the last step"
        );
        assert_eq!(
            results.get_production_routes(8, "W185", 0),
            Ok(None),
            "unknown material"
        );
    }

    fn n_at(results: &TransmutationResults, state: usize, nuclide: &str) -> f64 {
        results
            .get_material(7, state)
            .expect("state")
            .get_atoms_per_barn_cm()
            .expect("atoms")[nuclide]
    }

    /// A product nothing in this material makes has no routes, which is an
    /// answer rather than a failure.
    #[test]
    fn production_routes_are_empty_for_an_unreachable_product() {
        let mut results = TransmutationResults::new(vec![300.0]);
        results.add_initial(7, material("initial"), vec![1.0e10]);
        results.add_step_rates(7, EdgeRates::new(), HashMap::new());
        results.add_step(7, material("after"));
        results.chain = Some(std::sync::Arc::new(HashMap::new()));
        let routes = results
            .get_production_routes(7, "Pu239", 0)
            .expect("densities")
            .expect("a known material and step");
        assert!(routes.routes.is_empty());
        assert_eq!((routes.produced, routes.explained), (0.0, 1.0));

        // Processing moves atoms no route follows, so the routes refuse.
        results.processed.insert(7);
        let refused = results.get_production_routes(7, "Pu239", 0).unwrap_err();
        assert!(refused.contains("continuous processing"), "{refused}");
    }

    /// The initial composition sits at index 0 and is not a step, so the
    /// per-step view has to skip it or every step is off by one.
    #[test]
    fn step_materials_skips_the_initial_composition() {
        let mut results = TransmutationResults::new(vec![1.0, 2.0]);
        results.add_initial(7, material("initial"), vec![0.0, 0.0]);
        results.add_step(7, material("after-one"));
        results.add_step(7, material("after-two"));

        let steps = results.step_materials(7);
        assert_eq!(steps.len(), results.timesteps.len());
        assert_eq!(steps[0].name.as_deref(), Some("after-one"));
        assert_eq!(steps[1].name.as_deref(), Some("after-two"));
    }

    #[test]
    fn materials_and_times_share_one_index() {
        let mut results = TransmutationResults::new(vec![1.0, 2.0]);
        results.add_initial(7, material("initial"), vec![1.0, 0.0]);
        results.add_step(7, material("after-one"));
        results.add_step(7, material("after-two"));
        let all = results.materials(7);
        assert_eq!(all.len(), results.times.len());
        assert_eq!(all[2].name.as_deref(), Some("after-two"));
        assert!(results.materials(8).is_empty());
        assert_eq!(results.schedule_step(None, 2), Ok(1));
        assert!(results
            .schedule_step(None, 0)
            .unwrap_err()
            .contains("initial"));
        assert!(results.schedule_step(None, 3).is_err());
    }

    #[test]
    fn cooling_times_count_from_the_last_irradiating_step() {
        let mut results = TransmutationResults::new(vec![1.0, 2.0, 4.0, 8.0]);
        results.add_initial(7, material("initial"), vec![1.0, 0.0, 1.0, 0.0]);
        assert_eq!(results.cooling_times(7), vec![-7.0, -6.0, -4.0, 0.0, 8.0]);
        results.add_initial(8, material("initial"), vec![0.0; 4]);
        assert_eq!(results.cooling_times(8), vec![0.0, 1.0, 3.0, 7.0, 15.0]);
        assert!(results.cooling_times(9).is_empty());
    }

    #[test]
    fn step_materials_is_empty_for_an_unknown_material() {
        let results = TransmutationResults::new(vec![1.0]);
        assert!(results.step_materials(7).is_empty());
    }

    /// A material that was recorded but never stepped has only its initial
    /// composition, which the slice must not report as a step.
    #[test]
    fn step_materials_is_empty_when_nothing_was_stepped() {
        let mut results = TransmutationResults::new(Vec::new());
        results.add_initial(7, material("initial"), Vec::new());
        assert!(results.step_materials(7).is_empty());
    }

    /// A channel that splits is reported as fractions; one that does not is
    /// left out entirely rather than reported at 1.0.
    #[test]
    fn isomeric_branching_normalises_splits_and_omits_single_product_channels() {
        let mut results = TransmutationResults::new(vec![1.0]);
        results.add_initial(7, material("initial"), vec![1.0e14]);

        let mut irradiation = EdgeRates::new();
        irradiation.insert(
            "W186".to_string(),
            HashMap::from([
                // Splits: 3 to the ground state and 1 to the isomer.
                (
                    "(n,2n)".to_string(),
                    vec![
                        (Some("W185".to_string()), 3.0e-12),
                        (Some("W185_m1".to_string()), 1.0e-12),
                    ],
                ),
                // Does not split, so it has no branching to report.
                (
                    "(n,gamma)".to_string(),
                    vec![(Some("W187".to_string()), 5.0e-13)],
                ),
            ]),
        );
        results.add_step_rates(7, irradiation, HashMap::new());
        results.add_step(7, material("after"));

        let split = results.get_isomeric_branching(7, 0).expect("step 0");
        assert!(
            !split.iter().any(|c| c.reaction == "(n,gamma)"),
            "a channel with one product has no branching to report"
        );
        let w186 = split
            .iter()
            .find(|c| c.parent == "W186" && c.reaction == "(n,2n)")
            .expect("the channel that splits");
        // Largest share first, so the state the channel mostly makes leads.
        assert_eq!(w186.split[0].0, "W185");
        assert!((w186.split[0].1 - 0.75).abs() < 1e-12);
        assert_eq!(w186.split[1].0, "W185_m1");
        assert!((w186.split[1].1 - 0.25).abs() < 1e-12);
    }

    /// A foil that is almost all W186 with a trace of W180, the abundances that
    /// make the ordering below mean something.
    fn tungsten_foil() -> Material {
        let mut m = Material::new(
            HashMap::from([("W186".to_string(), 0.9988), ("W180".to_string(), 0.0012)]),
            "atom",
            "g/cm3",
            Some(19.3),
        )
        .expect("build a material");
        m.name = Some("foil".to_string());
        m
    }

    /// Channels come back ordered by what they made, not by their rate.
    ///
    /// A rate is per atom of its parent, so ranking on it promotes whatever
    /// sits on a trace isotope: on the FNS tungsten foil `W180(n,2n)` has the
    /// highest per-atom rate in the foil and W180 is 0.12% of it.
    #[test]
    fn isomeric_branching_orders_by_production_not_by_rate() {
        let mut results = TransmutationResults::new(vec![1.0]);
        results.add_initial(7, tungsten_foil(), vec![1.0e14]);

        let mut irradiation = EdgeRates::new();
        // The higher rate, on the isotope there is almost none of.
        irradiation.insert(
            "W180".to_string(),
            HashMap::from([(
                "(n,2n)".to_string(),
                vec![
                    (Some("W179".to_string()), 4.0e-12),
                    (Some("W179_m1".to_string()), 2.0e-12),
                ],
            )]),
        );
        // The lower rate, on almost all of the foil.
        irradiation.insert(
            "W186".to_string(),
            HashMap::from([(
                "(n,2n)".to_string(),
                vec![
                    (Some("W185".to_string()), 3.0e-12),
                    (Some("W185_m1".to_string()), 1.0e-12),
                ],
            )]),
        );
        results.add_step_rates(7, irradiation, HashMap::new());
        results.add_step(7, tungsten_foil());

        let split = results.get_isomeric_branching(7, 0).expect("step 0");
        let order: Vec<&str> = split.iter().map(|c| c.parent.as_str()).collect();
        assert_eq!(
            order,
            vec!["W186", "W180"],
            "ordered on rate alone this comes back W180 first, on 0.12% of the foil"
        );
        assert!(
            split[0].production > 100.0 * split[1].production,
            "W186 made {} against W180's {}",
            split[0].production,
            split[1].production
        );
    }

    /// A decay-only step splits nothing, and says so rather than being absent.
    #[test]
    fn isomeric_branching_is_empty_for_a_decay_only_step() {
        let mut results = TransmutationResults::new(vec![1.0]);
        results.add_initial(7, material("initial"), vec![0.0]);
        results.add_step_rates(7, EdgeRates::new(), HashMap::new());
        results.add_step(7, material("after"));
        assert!(results
            .get_isomeric_branching(7, 0)
            .expect("step 0")
            .is_empty());
        assert!(results.get_isomeric_branching(7, 9).is_none());
    }

    /// `get_reaction_rates` indexes the schedule steps, one less than the
    /// material index, so the two must stay in step with each other.
    #[test]
    fn rates_and_step_materials_share_an_index() {
        let mut results = TransmutationResults::new(vec![1.0, 2.0]);
        results.add_initial(7, material("initial"), vec![1.0e14, 0.0]);

        let mut irradiation = EdgeRates::new();
        irradiation.insert(
            "Fe56".to_string(),
            HashMap::from([(
                "(n,gamma)".to_string(),
                vec![(Some("Fe57".to_string()), 1.7e-9)],
            )]),
        );
        results.add_step_rates(7, irradiation, HashMap::new());
        results.add_step(7, material("after-irradiation"));

        // A decay-only step drove no reactions, and records that rather than
        // shifting the indexing of the steps after it.
        results.add_step_rates(7, EdgeRates::new(), HashMap::new());
        results.add_step(7, material("after-cooling"));

        assert_eq!(
            results.step_materials(7)[0].name.as_deref(),
            Some("after-irradiation")
        );
        assert_eq!(
            results.get_reaction_rates(7, 0).expect("step 0")["Fe56"]["(n,gamma)"],
            vec![(Some("Fe57".to_string()), 1.7e-9)]
        );
        assert!(results.get_reaction_rates(7, 1).expect("step 1").is_empty());
        assert!(results.get_reaction_rates(7, 2).is_none());
    }

    /// A rate that came from somewhere other than a multigroup collapse has no
    /// group structure to resolve onto, and must say so rather than answer with
    /// a spectrum it invented.
    #[test]
    fn a_rate_from_no_spectrum_has_no_spectrum() {
        let mut results = TransmutationResults::new(vec![1.0]);
        results.add_initial(7, material("initial"), vec![1.0e14]);
        results.add_step_rates(7, EdgeRates::new(), HashMap::new());
        results.add_step(7, material("after"));

        // This is the transport-coupled case: the rates are scored at the
        // collision energy and no spectrum is kept.
        assert!(results.collapse.is_empty());
        assert!(results
            .get_reaction_rate_spectrum(7, "Fe56", "(n,gamma)", 0)
            .is_none());
    }

    /// A decay-only step drives no reactions, so there is nothing to resolve,
    /// and the step after it must still be answerable.
    #[test]
    fn a_decay_only_step_has_no_rate_spectrum() {
        let mut results = TransmutationResults::new(vec![1.0, 2.0]);
        results.add_initial(7, material("initial"), vec![0.0, 1.0e14]);
        results.collapse.insert(
            7,
            CollapseInputs {
                spectra: vec![(vec![1.0e-5, 1.0e5, 2.0e7], vec![1.0, 1.0])],
                step_spectrum: vec![None, Some(0)],
                shielding: None,
            },
        );

        assert!(results
            .get_reaction_rate_spectrum(7, "Fe56", "(n,gamma)", 0)
            .is_none());
        // The irradiation step is reachable, and stops on the material's data
        // rather than on the indexing: this one was built by hand and carries
        // no cross sections.
        assert!(results
            .get_reaction_rate_spectrum(7, "Fe56", "(n,gamma)", 1)
            .is_none());
        assert!(results
            .get_reaction_rate_spectrum(7, "Fe56", "(n,gamma)", 2)
            .is_none());
    }
}
