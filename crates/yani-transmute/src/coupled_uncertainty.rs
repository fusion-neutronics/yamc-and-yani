//! Uncertainty on a coupled transport-transmutation, by replicas of the whole
//! coupled run.
//!
//! The coupled method transports every irradiation step on the compositions
//! the previous steps produced, so step k's rates carry the noise and the data
//! draws of steps 0 to k-1 through the compositions they were tallied in.
//! Resampling one step's rates on its own would leave that feedback out. Here
//! each replica is the coupled calculation again, start to finish: its own
//! transport seed when the statistical source is on, its own decay data when
//! those sources are on, its own cross sections in every transport when the
//! cross-section source is on, and every step's transport run on that
//! replica's own compositions. The spread of the replicas' inventories is then
//! the uncertainty of the coupled run, exactly and to all orders: nothing is
//! linearised and no step is treated as independent of another. The cost is
//! the transport of every irradiation step once per replica.
//!
//! The draws are those [`crate::transport_replicas`] makes for independent
//! mode, keyed on `(seed, replica, nuclide)`, so a nuclide's half-life, a
//! parent's branching, an evaluation's fission yields and a nuclide's cross
//! sections are the same in replica `k` of either method, and shared by every
//! material of the run. The transport applies the cross sections (see
//! `yamc::coupled_xs`); this module only says which replicas to run.
//!
//! The cross sections are carried only beside the statistical source. A
//! replica's transport on its own cross sections follows different histories
//! from the nominal one whatever its seed, so its spread holds that
//! transport's Monte Carlo noise as well as the data's, and no seed removes
//! it. With both sources on, that noise is the statistical source's
//! uncertainty and the spread is the sum of the two, as asked; with the cross
//! sections alone, it would be reported as the data's.
//!
//! The MF=40 isomer production covariance moves the branching table: every
//! transport of replica `k` tallies its isomeric partials, and every step
//! splits them, on production curves carrying replica `k`'s draw, the one an
//! independent replica of the same index makes (see
//! `crate::isomer_branching_uncertainty`). A curve only moves what is
//! tallied, not what is transported, so this source needs no seed of its
//! own, as the decay data need none.
//!
//! A composition the user gave as ranges is drawn in every material of the
//! geometry, transmutable or not, and the replica is transported on it from
//! the first step, so what a component does to the flux is in the spread
//! however large its range. It moves the histories as the cross sections do,
//! and is carried only beside the statistical source for the same reason.
//!
//! Attribution reruns the ensemble once per source, each drawing that source
//! alone on the same streams, so a source's share is measured as the total
//! is, at the cost of one more coupled ensemble per source.

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use yamc_materials::Material;
use yani::ChainNuclide;

use crate::material_transmute::{decay_energy_candidates, decay_photon_candidates};
use crate::uncertainty::{
    check_convergence, sample_composition, Attribution, CompositionEnds, DataUncertainty, Ensemble,
    FluxResponseReport, Info, Linearity, Source, BLOCK, MAX_SAMPLES,
};

/// Keeps the replicas' transport seeds clear of every per-nuclide stream.
const TRANSPORT_STREAM: u32 = 0x7A45_C0DE;

/// The sources that move the transport's histories, and so are drawn only
/// beside the statistical source.
const MOVES_HISTORIES: [Source; 2] = [Source::CrossSections, Source::Composition];

/// One material's per-step inventories in one replica, entry `i` after step
/// `i`.
pub type Inventories = Vec<HashMap<String, f64>>;

/// What one replica drew of the decay data.
#[derive(Debug, Default, Clone)]
pub struct Drawn {
    /// Every perturbed half-life \[s\], by nuclide.
    pub half_lives: HashMap<String, f64>,
    /// Every parent whose decay branching was drawn.
    pub decay_branchings: BTreeSet<String>,
    /// The parents among them whose draw was pulled back onto the simplex.
    pub floored: BTreeSet<String>,
}

/// What a coupled run's replicas draw, and how many of them to run.
#[derive(Clone)]
pub struct CoupledReplicas {
    request: DataUncertainty,
    statistical: bool,
    cross_sections: bool,
    half_lives: Vec<crate::uncertainty::HalfLifeSigma>,
    decay_branchings: Option<crate::decay_branching_uncertainty::Candidates>,
    fission_yields: Option<crate::fission_yield_uncertainty::Candidates>,
    isomer: Option<Arc<crate::isomer_branching_uncertainty::CoupledIsomer>>,
    /// The geometry's materials given with ranges, when those are drawn.
    ranged: Vec<Material>,
    /// One range held at a fraction, `(material id, range, fraction)`, and
    /// every other at its middle, in place of the draw.
    held: Option<(u32, usize, f64)>,
}

impl CoupledReplicas {
    /// The draws `request` asks of a coupled run over `chain`, whose
    /// isomeric splits `branch` gives and whose geometry holds `materials`,
    /// or an error naming what a coupled replica does not yet carry.
    pub fn new<'a>(
        request: &DataUncertainty,
        chain: &HashMap<String, ChainNuclide>,
        branch: &yani::BranchTable,
        materials: impl IntoIterator<Item = &'a Material>,
    ) -> Result<Self, String> {
        check_convergence(request.convergence)?;
        let cross_sections = request.wants(Source::CrossSections);
        let statistical = request.wants(Source::Statistical);
        let ranged: Vec<Material> = materials
            .into_iter()
            .filter(|m| request.wants(Source::Composition) && !m.composition_ranges().is_empty())
            .cloned()
            .collect();
        let refuse = |source: Source, own: &str, instead: &str| {
            Err(format!(
                "data_uncertainty with method=\"coupled\" carries \"{}\" only with \
                 \"statistical\": a replica transported on its own {own} follows different \
                 histories from the nominal run whatever its seed, so its spread holds the \
                 transport's Monte Carlo noise as well, and without the statistical source \
                 that noise would be reported as the source's own. Name both{instead}",
                source.name()
            ))
        };
        if cross_sections && !statistical {
            return refuse(
                Source::CrossSections,
                "cross sections",
                ", or use method=\"independent\", whose replica weights remove the noise",
            );
        }
        if !ranged.is_empty() && !statistical {
            return refuse(Source::Composition, "composition", "");
        }
        let half_lives = if request.wants(Source::HalfLife) {
            crate::uncertainty::half_life_candidates(chain).0
        } else {
            Vec::new()
        };
        Ok(Self {
            request: request.clone(),
            statistical,
            cross_sections,
            half_lives,
            decay_branchings: request
                .wants(Source::DecayBranching)
                .then(|| crate::decay_branching_uncertainty::candidates(chain)),
            fission_yields: request
                .wants(Source::FissionYield)
                .then(|| crate::fission_yield_uncertainty::candidates(chain)),
            isomer: if request.wants(Source::IsomerBranching) {
                Some(Arc::new(
                    crate::isomer_branching_uncertainty::CoupledIsomer::new(branch, chain)?,
                ))
            } else {
                None
            },
            ranged,
            held: None,
        })
    }

    /// The atom densities `material` starts replica `replica` with, `None`
    /// where they are its own.
    fn start(
        &self,
        material: &Material,
        replica: u64,
    ) -> Result<Option<HashMap<String, f64>>, String> {
        let ranges = material.composition_ranges();
        if self.ranged.is_empty() || ranges.is_empty() {
            return Ok(None);
        }
        let fractions = match self.held {
            None => sample_composition(ranges, self.request.seed, replica),
            Some((id, i, fraction)) if material.get_material_id() == Some(id) => {
                let mut at: Vec<f64> = ranges.iter().map(|r| r.nominal()).collect();
                at[i] = fraction;
                at
            }
            Some(_) => return Ok(None),
        };
        material.atoms_per_barn_cm_at(&fractions).map(Some)
    }

    /// `geometry`'s materials and the transmutable ones' starting
    /// compositions `initial`, as replica `replica` starts from them.
    #[allow(clippy::type_complexity)]
    pub fn starting<'s>(
        &self,
        geometry: &'s [Arc<Material>],
        initial: &'s HashMap<u32, Material>,
        replica: u64,
    ) -> Result<(Cow<'s, [Arc<Material>]>, Cow<'s, HashMap<u32, Material>>), String> {
        let (mut geometry, mut initial) = (Cow::Borrowed(geometry), Cow::Borrowed(initial));
        if self.ranged.is_empty() {
            return Ok((geometry, initial));
        }
        // A material several slots share is made once and shared.
        let mut made: HashMap<usize, Arc<Material>> = HashMap::new();
        for slot in geometry.to_mut() {
            let at = Arc::as_ptr(slot) as usize;
            if let Some(m) = made.get(&at) {
                *slot = Arc::clone(m);
                continue;
            }
            let Some(densities) = self.start(slot, replica)? else {
                continue;
            };
            let id = slot.get_material_id();
            if let Some(id) = id.filter(|id| initial.contains_key(id)) {
                let own = initial.to_mut().get_mut(&id).expect("held above");
                own.nuclides.clone_from(&densities);
            }
            // A copy, so what else the user set (thermal scattering, say) stays.
            let mut material = (**slot).clone();
            material.set_atoms_per_barn_cm(densities);
            *slot = Arc::new(material);
            made.insert(at, Arc::clone(slot));
        }
        Ok((geometry, initial))
    }

    /// `material_id`'s ranges, where it has any and they are drawn.
    fn ranged(&self, material_id: u32) -> Option<&Material> {
        self.ranged
            .iter()
            .find(|m| m.get_material_id() == Some(material_id))
    }

    /// `branch` with replica `replica`'s MF=40 draw on its stated
    /// production curves, or `branch` itself when nothing is drawn.
    pub fn branch(&self, branch: &Arc<yani::BranchTable>, replica: u64) -> Arc<yani::BranchTable> {
        match self.isomer.as_ref().filter(|i| !i.is_empty()) {
            Some(i) => Arc::new(i.branch(branch, self.request.seed, replica)),
            None => Arc::clone(branch),
        }
    }

    /// Whether each replica's transports read its own cross sections.
    pub fn cross_sections(&self) -> bool {
        self.cross_sections
    }

    /// Whether a replica's inventory can differ from the nominal one: a
    /// fresh transport seed, its own cross sections or composition, or decay
    /// data that enters the solve. Without any every replica would repeat the nominal
    /// run.
    pub fn moves_inventory(&self) -> bool {
        self.statistical
            || self.cross_sections
            || !self.ranged.is_empty()
            || !self.half_lives.is_empty()
            || self
                .decay_branchings
                .as_ref()
                .is_some_and(|b| !b.splits.is_empty())
            || self.fission_yields.as_ref().is_some_and(|f| !f.is_empty())
            || self.isomer.as_ref().is_some_and(|i| !i.is_empty())
    }

    /// The transport seed replica `replica` runs every step with.
    ///
    /// With the statistical source on, a seed of its own, distinct from
    /// `base` and from every other replica's, so its transports are an
    /// independent realisation. Off, `base` itself: every replica follows the
    /// nominal run's random numbers, so its spread is the decay data's, with
    /// only the Monte Carlo noise of each step's difference from the nominal
    /// transport left in it.
    pub fn transport_seed(&self, base: u64, replica: u64) -> u64 {
        if !self.statistical {
            return base;
        }
        let key = yamc_rng::secondary_seed(
            yamc_rng::history_seed(self.request.seed, replica),
            TRANSPORT_STREAM,
        );
        yamc_rng::expand_seed(key) ^ base
    }

    /// `chain` with replica `replica`'s decay data, and what it drew.
    pub fn chain(
        &self,
        chain: &Arc<HashMap<String, ChainNuclide>>,
        replica: u64,
    ) -> (Arc<HashMap<String, ChainNuclide>>, Drawn) {
        let seed = self.request.seed;
        let mut floored = BTreeSet::new();
        let mut decay_branchings = HashMap::new();
        for split in self.decay_branchings.iter().flat_map(|b| &b.splits) {
            let mut n = 0;
            decay_branchings.extend(crate::decay_branching_uncertainty::sample(
                std::slice::from_ref(split),
                seed,
                replica,
                &mut n,
            ));
            if n > 0 {
                floored.insert(split.parent.clone());
            }
        }
        let edits = crate::material_transmute::ChainEdits {
            half_lives: crate::uncertainty::sample_half_lives(&self.half_lives, seed, replica),
            decay_branchings,
            fission_yields: self
                .fission_yields
                .as_ref()
                .filter(|f| !f.is_empty())
                .map_or_else(HashMap::new, |f| {
                    crate::fission_yield_uncertainty::sample(f, seed, replica)
                }),
        };
        let drawn = Drawn {
            half_lives: edits.half_lives.clone(),
            decay_branchings: edits.decay_branchings.keys().cloned().collect(),
            floored,
        };
        if edits.is_empty() {
            return (Arc::clone(chain), drawn);
        }
        (Arc::new(edits.apply(chain)), drawn)
    }

    /// Run replicas through `solve` until every material's tracked sigmas
    /// meet the request's convergence, or `samples` of them when it is set,
    /// and report each material's ensemble.
    ///
    /// `solve(replicas, replica, chain)` is replica `replica` of `replicas`'
    /// coupled run with that decay data, returning each material's per-step
    /// inventories; `replicas` is these or, for an attribution, these with
    /// one source alone, and says the transport seed, the cross sections and
    /// the branching table to run with. With `attribution`, each material's
    /// ensemble carries where its uncertainty comes from (see
    /// `attribute`).
    /// `initial` is each material's starting composition with its nuclear
    /// data, which says what the material reaches. `nominal` is each
    /// material's nominal per-step inventories: when nothing a replica draws
    /// moves an inventory, they stand in for every replica, no transport is
    /// run, and the decay energies and photon lines still move what is
    /// evaluated from them.
    ///
    /// Each range of a transmutable material costs two more coupled runs, one
    /// at each of its ends, on the nominal data and transport seed.
    pub fn run<E: From<String>>(
        &self,
        chain: &Arc<HashMap<String, ChainNuclide>>,
        initial: &HashMap<u32, Material>,
        nominal: &HashMap<u32, Inventories>,
        mut solve: impl FnMut(
            &CoupledReplicas,
            u64,
            &Arc<HashMap<String, ChainNuclide>>,
        ) -> Result<HashMap<u32, Inventories>, E>,
    ) -> Result<HashMap<u32, (Ensemble, Info)>, E> {
        let mut reports = self.ensembles(chain, initial, nominal, &mut solve)?;
        for (id, (ensemble, _)) in reports.iter_mut() {
            let Some(material) = self.ranged(*id) else {
                continue;
            };
            for (i, range) in material.composition_ranges().iter().enumerate() {
                let mut end = |fraction: f64| -> Result<Inventories, E> {
                    let at = self.at((*id, i, fraction));
                    let mut states = Vec::from_iter(at.start(material, 0)?);
                    states.extend(solve(&at, 0, chain)?.remove(id).unwrap_or_default());
                    Ok(states)
                };
                ensemble.composition_ends.push(CompositionEnds {
                    key: range.key.clone(),
                    low: end(range.low)?,
                    high: end(range.high)?,
                });
            }
        }
        if self.request.attribution {
            self.attribute(chain, initial, nominal, &mut solve, &mut reports)?;
        }
        Ok(reports.into_iter().collect())
    }

    /// The nominal run with one range held at a fraction.
    fn at(&self, held: (u32, usize, f64)) -> Self {
        Self {
            statistical: false,
            cross_sections: false,
            isomer: None,
            held: Some(held),
            ..self.clone()
        }
    }

    /// Whether `source` is drawn here: asked for, and not the flux spectrum,
    /// which a transport tallies rather than draws, nor the composition of a
    /// geometry without ranges.
    fn applies(&self, source: Source) -> bool {
        self.request.wants(source)
            && match source {
                Source::FluxSpectrum => false,
                Source::Composition => !self.ranged.is_empty(),
                _ => true,
            }
    }

    /// The sources drawn, in [`Source::IMPLEMENTED`] order.
    fn applied(&self) -> Vec<Source> {
        let all = Source::IMPLEMENTED.iter().copied();
        all.filter(|s| self.applies(*s)).collect()
    }

    /// These replicas with `source` alone drawn, `samples` of them, on the
    /// same streams: replica `k` of each draws what replica `k` of the whole
    /// request draws of that source. What moves the transport's histories
    /// ([`MOVES_HISTORIES`]) keeps the statistical source beside it, as a
    /// replica cannot carry it without.
    fn alone(&self, source: Source, samples: usize) -> Self {
        let mut sources = vec![source];
        if MOVES_HISTORIES.contains(&source) {
            sources.insert(0, Source::Statistical);
        }
        let mut out = self.clone();
        out.request = DataUncertainty {
            sources,
            samples: Some(samples),
            attribution: false,
            ..self.request.clone()
        };
        out.statistical = out.request.wants(Source::Statistical);
        out.cross_sections = out.request.wants(Source::CrossSections);
        if !out.request.wants(Source::HalfLife) {
            out.half_lives.clear();
        }
        if !out.request.wants(Source::DecayBranching) {
            out.decay_branchings = None;
        }
        if !out.request.wants(Source::FissionYield) {
            out.fission_yields = None;
        }
        if !out.request.wants(Source::IsomerBranching) {
            out.isomer = None;
        }
        if !out.request.wants(Source::Composition) {
            out.ranged.clear();
        }
        out
    }

    /// Where each material's uncertainty comes from: each applied source's
    /// variance from an ensemble of coupled runs drawing that source alone,
    /// as many replicas as the whole request ran and on the same streams.
    ///
    /// The cross sections and the composition are each measured beside the
    /// statistical source, so their entry is the variance with both less the
    /// variance with the statistical source alone. The two ensembles share
    /// their transport seeds replica by replica, which keeps the difference's
    /// noise down; it is still the difference of two estimates, and where the
    /// source moves a nuclide by less than the transport's noise it can come
    /// out negative, and is reported so rather than hidden. A single applied
    /// source is the whole ensemble. There are no first-order contributors:
    /// a coupled replica's sensitivity is a coupled run of its own, and
    /// `linearity` is `None` throughout.
    fn attribute<E: From<String>>(
        &self,
        chain: &Arc<HashMap<String, ChainNuclide>>,
        initial: &HashMap<u32, Material>,
        nominal: &HashMap<u32, Inventories>,
        solve: &mut impl FnMut(
            &CoupledReplicas,
            u64,
            &Arc<HashMap<String, ChainNuclide>>,
        ) -> Result<HashMap<u32, Inventories>, E>,
        reports: &mut BTreeMap<u32, (Ensemble, Info)>,
    ) -> Result<(), E> {
        type Variances = Vec<HashMap<String, f64>>;
        let variances = |r: &BTreeMap<u32, (Ensemble, Info)>| -> BTreeMap<u32, Variances> {
            r.iter()
                .map(|(id, (e, _))| {
                    let steps = nominal.get(id).map_or(0, Vec::len);
                    (*id, crate::material_transmute::variances_of(e, steps))
                })
                .collect()
        };
        let applied = self.applied();
        let samples = reports
            .values()
            .map(|(e, _)| e.replicas())
            .max()
            .unwrap_or(0);
        let mut by_source: BTreeMap<String, BTreeMap<u32, Variances>> = BTreeMap::new();
        if applied.len() == 1 {
            by_source.insert(applied[0].name().to_string(), variances(reports));
        } else {
            let mut statistical: Option<BTreeMap<u32, Variances>> = None;
            for &source in &applied {
                let v = variances(
                    &self
                        .alone(source, samples)
                        .ensembles(chain, initial, nominal, solve)?,
                );
                if source == Source::Statistical {
                    statistical = Some(v.clone());
                }
                by_source.insert(source.name().to_string(), v);
            }
            // On whenever a source that moves the histories is.
            let stat = statistical.unwrap_or_default();
            for source in MOVES_HISTORIES {
                let Some(both) = by_source.get_mut(source.name()) else {
                    continue;
                };
                for (id, steps) in both.iter_mut() {
                    for (step, per) in steps.iter_mut().enumerate() {
                        let alone = stat.get(id).and_then(|s| s.get(step));
                        let names: BTreeSet<String> = per
                            .keys()
                            .chain(alone.into_iter().flat_map(|a| a.keys()))
                            .cloned()
                            .collect();
                        for name in names {
                            let s = alone.and_then(|a| a.get(&name)).copied().unwrap_or(0.0);
                            *per.entry(name).or_insert(0.0) -= s;
                        }
                    }
                }
            }
        }
        let mut linearity: BTreeMap<String, Option<Vec<HashMap<String, Linearity>>>> = applied
            .iter()
            .map(|s| (s.name().to_string(), None))
            .collect();
        linearity.insert("all".to_string(), None);
        for (id, (ensemble, _)) in reports.iter_mut() {
            ensemble.attribution = Some(Attribution {
                by_source: by_source
                    .iter()
                    .map(|(s, v)| (s.clone(), v.get(id).cloned().unwrap_or_default()))
                    .collect(),
                contributors: Vec::new(),
                linearity: linearity.clone(),
            });
        }
        Ok(())
    }

    /// One ensemble per material of these replicas, run through `solve`.
    fn ensembles<E: From<String>>(
        &self,
        chain: &Arc<HashMap<String, ChainNuclide>>,
        initial: &HashMap<u32, Material>,
        nominal: &HashMap<u32, Inventories>,
        solve: &mut impl FnMut(
            &CoupledReplicas,
            u64,
            &Arc<HashMap<String, ChainNuclide>>,
        ) -> Result<HashMap<u32, Inventories>, E>,
    ) -> Result<BTreeMap<u32, (Ensemble, Info)>, E> {
        let request = &self.request;
        let moves = self.moves_inventory();
        let mut reports: BTreeMap<u32, (Ensemble, Info)> = initial
            .iter()
            .map(|(&id, material)| {
                let steps = nominal.get(&id).map_or(0, Vec::len);
                (id, self.report(material, chain, Ensemble::new(steps)))
            })
            .collect();
        let decay_only = reports
            .values()
            .any(|(e, _)| e.decay_energy_seed.is_some() || e.decay_photon_seed.is_some());
        if !moves && !decay_only {
            for (_, info) in reports.values_mut() {
                info.converged = true;
                info.convergence = request.convergence;
            }
            return Ok(reports);
        }
        let cap = request.samples.unwrap_or(MAX_SAMPLES);
        let mut replica: u64 = 0;
        let progress = yamc_nuclide::output::Progress::start("DataUncertainty replicas");
        while (replica as usize) < cap {
            let end = (replica as usize + BLOCK).min(cap) as u64;
            while replica < end {
                let (inventories, drawn) = if moves {
                    let (edited, drawn) = self.chain(chain, replica);
                    (solve(self, replica, &edited)?, drawn)
                } else {
                    (nominal.clone(), Drawn::default())
                };
                for (id, (ensemble, info)) in reports.iter_mut() {
                    // Counted over what this material reaches, as independent
                    // mode counts them; the draw covers the whole chain.
                    let half_lives: HashMap<String, f64> = drawn
                        .half_lives
                        .iter()
                        .filter(|(n, _)| info.half_lives_perturbed.contains(*n))
                        .map(|(n, t)| (n.clone(), *t))
                        .collect();
                    let mine = |set: &BTreeSet<String>| {
                        set.intersection(&info.decay_branchings_perturbed).count()
                    };
                    info.half_lives_sampled += half_lives.len();
                    info.decay_branchings_sampled += mine(&drawn.decay_branchings);
                    info.decay_branchings_floored += mine(&drawn.floored);
                    let per_step = inventories.get(id).cloned().unwrap_or_default();
                    ensemble.push_with_half_lives(per_step, half_lives);
                    if let Some(m) = self.ranged(*id)
                        && let Some(start) = self.start(m, replica)?
                    {
                        ensemble.push_start(start);
                    }
                }
                replica += 1;
            }
            if request.samples.is_some() {
                progress.line(replica as usize, Some(cap), "");
            } else {
                // Every material holds the same replica count, so either all
                // judge or none do.
                let left: Option<usize> = reports
                    .values_mut()
                    .map(|(e, _)| e.unconverged_left(chain, request.convergence))
                    .sum();
                let detail = left.map_or(String::new(), |n| {
                    format!(
                        "{n} sigma(s) above the {}% target",
                        100.0 * request.convergence
                    )
                });
                progress.line(replica as usize, None, &detail);
                if left == Some(0) {
                    break;
                }
            }
            if (replica as usize) < cap && crate::uncertainty::interrupted(replica as usize) {
                reports
                    .values_mut()
                    .for_each(|(_, info)| info.stopped_early = true);
                break;
            }
        }
        for (ensemble, info) in reports.values_mut() {
            ensemble.fold_absences();
            info.conclude(ensemble, chain, request);
        }
        Ok(reports)
    }

    /// What a replica of `initial` perturbs and what it holds, before any
    /// replica is run, and the empty ensemble with the decay seeds set.
    fn report(
        &self,
        initial: &Material,
        chain: &HashMap<String, ChainNuclide>,
        mut ensemble: Ensemble,
    ) -> (Ensemble, Info) {
        let request = &self.request;
        let mut info = Info::from_fold(&Default::default(), &Default::default(), false)
            .expect("an empty fold has no rate fraction to disagree with");
        info.flux_response = FluxResponseReport::CoupledReplicas;
        // Restricted to what this material reaches, as independent mode
        // reports it; the draws themselves cover the whole chain.
        let reach = crate::material_transmute::reachable_chain(initial, chain);
        if request.wants(Source::HalfLife) {
            let (with, without, not_carried) = crate::uncertainty::half_life_candidates(&reach);
            info.half_lives_perturbed = with.into_iter().map(|(n, _, _)| n).collect();
            info.no_half_life_uncertainty = without;
            info.half_life_uncertainty_not_carried = not_carried;
        } else {
            info.not_perturbed.insert(0, "half-life".to_string());
        }
        if request.wants(Source::DecayBranching) {
            let b = crate::decay_branching_uncertainty::candidates(&reach);
            if !b.splits.is_empty() {
                info.not_perturbed.insert(
                    0,
                    "decay emission per branch (line intensities and decay energy \
                     follow the nominal branching)"
                        .to_string(),
                );
            }
            info.decay_branchings_perturbed = b.splits.iter().map(|t| t.parent.clone()).collect();
            info.no_decay_branching_uncertainty = b.without;
            info.decay_branchings_too_wide = b.too_wide;
            info.decay_branchings_partly_held = b.partly_held;
            info.decay_branchings_sigma_adjusted = b.sigma_adjusted;
        } else {
            info.not_perturbed
                .insert(0, "decay branching ratio".to_string());
        }
        if request.wants(Source::DecayEnergy) {
            let (with, without, not_carried) = decay_energy_candidates(initial, chain);
            if !with.is_empty() {
                ensemble.decay_energy_seed = Some(request.seed);
            }
            info.decay_energies_perturbed = with;
            info.no_decay_energy_uncertainty = without;
            info.decay_energy_uncertainty_not_carried = not_carried;
        } else {
            info.not_perturbed.insert(0, "decay energy".to_string());
        }
        if request.wants(Source::FissionYield) {
            let f = crate::fission_yield_uncertainty::candidates(&reach);
            info.fission_yields_perturbed = f.perturbed;
            info.no_fission_yield_uncertainty = f.without;
            info.fission_yield_uncertainty_not_carried = f.not_carried;
            info.fission_yields_mapping_mismatch = f.mapping_mismatch;
        } else {
            info.not_perturbed.insert(0, "fission yield".to_string());
        }
        if request.wants(Source::DecayPhotonLines) {
            let (with, without, not_carried) = decay_photon_candidates(initial, chain);
            if !with.is_empty() {
                ensemble.decay_photon_seed = Some(request.seed);
            }
            info.decay_photon_spectra_folded = with
                .iter()
                .filter_map(|name| {
                    let folded = crate::uncertainty::folded_photon_spectra(chain.get(name)?);
                    (!folded.is_empty()).then(|| (name.clone(), folded))
                })
                .collect();
            info.decay_photon_lines_perturbed = with;
            info.no_decay_photon_line_uncertainty = without;
            info.decay_photon_line_uncertainty_not_carried = not_carried;
        } else {
            info.not_perturbed.insert(
                0,
                "decay photon line energy and intensity, and continuum normalisation".to_string(),
            );
        }
        if self.cross_sections {
            // Its transports rerun on perturbed cross sections, and the
            // perturbed nuclides keep the nominal nubar. Independent mode's
            // replica weights move it.
            info.not_perturbed.push(
                "fission multiplicity (MF=31), which each replica's own transports hold at \
                 nominal"
                    .to_string(),
            );
        } else {
            info.not_perturbed
                .insert(0, "activation cross section (MF=33)".to_string());
        }
        match &self.isomer {
            Some(isomer) => {
                let reachable = reach.keys().cloned().collect();
                let r = isomer.report(&reachable);
                info.isomer_branchings_perturbed = r.perturbed;
                info.isomer_branching_blocks_not_used = r.not_used;
                info.isomer_branching_covariance_repaired = r.repaired;
                info.isomer_branching_lognormal_not_carried = r.lognormal_not_carried;
            }
            None => info.not_perturbed.insert(
                0,
                "isomeric branching covariance (MF=40), every split held".to_string(),
            ),
        }
        if !self.statistical {
            info.not_perturbed
                .insert(0, "tallied-rate statistics".to_string());
        }
        // The screening that picks which products' reactions are tallied runs
        // once, on the nominal scouting transport, and every replica tallies
        // that same set.
        info.not_perturbed.push(
            "transmutation product screening (made once, from the nominal scouting \
             transport)"
                .to_string(),
        );
        let requested: &[Source] = if request.sources.is_empty() {
            Source::IMPLEMENTED
        } else {
            &request.sources
        };
        info.sources = requested
            .iter()
            .filter(|s| self.applies(**s))
            .map(|s| s.name().to_string())
            .collect();
        if let Some(m) = initial.get_material_id().and_then(|id| self.ranged(id)) {
            info.drew_composition(m.composition_ranges());
        }
        (ensemble, info)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(sources: Vec<Source>) -> DataUncertainty {
        DataUncertainty {
            sources,
            ..Default::default()
        }
    }

    /// Every source is carried, the default request and attribution
    /// included; the cross sections only beside the statistical source.
    #[test]
    fn what_a_replica_carries() {
        let chain = HashMap::new();
        let branch = yani::BranchTable::new();
        let new = |r: &DataUncertainty| CoupledReplicas::new(r, &chain, &branch, []);
        for sources in [
            vec![],
            vec![Source::Statistical],
            vec![Source::Statistical, Source::CrossSections],
            vec![Source::IsomerBranching],
        ] {
            assert!(new(&request(sources.clone())).is_ok(), "{sources:?}");
        }
        let both = new(&request(vec![Source::Statistical, Source::CrossSections])).unwrap();
        assert!(both.cross_sections() && both.moves_inventory());
        let err = new(&request(vec![Source::CrossSections]))
            .err()
            .expect("refused");
        assert!(err.contains("\"statistical\""), "{err}");
        let attribution = DataUncertainty {
            attribution: true,
            ..request(vec![Source::Statistical, Source::CrossSections])
        };
        assert!(new(&attribution).is_ok());
        let isomer = new(&request(vec![Source::IsomerBranching])).unwrap();
        assert!(
            !isomer.moves_inventory(),
            "no MF=40 to draw in an empty table"
        );
    }

    /// A source alone keeps the streams of the whole request and draws
    /// nothing else; the cross sections and the composition keep the
    /// statistical source, and the composition is a source only where a
    /// material has ranges.
    #[test]
    fn a_source_alone() {
        let chain = HashMap::new();
        let branch = yani::BranchTable::new();
        let ranged = {
            use yamc_materials::material::{CompositionEntry, CompositionRange};
            let entry = |key: &str, range| CompositionEntry {
                key: key.to_string(),
                fraction: 0.5,
                range,
                nuclides: HashMap::from([(key.to_string(), 0.5)]),
            };
            let entries = [entry("Fe56", None), entry("Co59", Some((0.4, 0.6)))];
            let nuclides = entries.iter().map(|e| (e.key.clone(), 0.5)).collect();
            let mut m = Material::new(nuclides, "atom", "g/cm3", Some(7.8)).unwrap();
            m.set_composition_ranges(CompositionRange::of(&entries).unwrap());
            m
        };
        let all = CoupledReplicas::new(&request(vec![]), &chain, &branch, [&ranged]).unwrap();
        let composition = all.alone(Source::Composition, 8);
        assert!(composition.statistical && !composition.cross_sections);
        assert_eq!(
            composition.start(&ranged, 5),
            all.start(&ranged, 5),
            "the draw is the whole request's"
        );
        let xs = all.alone(Source::CrossSections, 8);
        assert!(xs.statistical && xs.cross_sections);
        assert_eq!(xs.request.samples, Some(8));
        assert!(!xs.request.attribution);
        let stat = all.alone(Source::Statistical, 8);
        assert!(stat.statistical && !stat.cross_sections);
        for k in 0..8 {
            assert_eq!(xs.transport_seed(3, k), stat.transport_seed(3, k));
            assert_eq!(xs.transport_seed(3, k), all.transport_seed(3, k));
        }
        let half = all.alone(Source::HalfLife, 8);
        assert!(!half.statistical && !half.cross_sections && half.isomer.is_none());
        assert!(half.ranged.is_empty());
        let but = |held: &[Source]| -> Vec<Source> {
            let every = Source::IMPLEMENTED.iter().copied();
            every.filter(|s| !held.contains(s)).collect()
        };
        assert_eq!(all.applied(), but(&[Source::FluxSpectrum]));
        let plain = CoupledReplicas::new(&request(vec![]), &chain, &branch, []).unwrap();
        assert_eq!(
            plain.applied(),
            but(&[Source::FluxSpectrum, Source::Composition])
        );
    }

    /// With the statistical source on every replica's transport seed is its
    /// own and none is the nominal's; off, every replica keeps the nominal
    /// random numbers.
    #[test]
    fn transport_seeds() {
        let chain = HashMap::new();
        let branch = yani::BranchTable::new();
        let on =
            CoupledReplicas::new(&request(vec![Source::Statistical]), &chain, &branch, []).unwrap();
        let seeds: std::collections::HashSet<u64> =
            (0..4096).map(|k| on.transport_seed(7, k)).collect();
        assert_eq!(seeds.len(), 4096);
        assert!(!seeds.contains(&7));
        assert!(on.moves_inventory());
        let off =
            CoupledReplicas::new(&request(vec![Source::HalfLife]), &chain, &branch, []).unwrap();
        assert!((0..8).all(|k| off.transport_seed(7, k) == 7));
        assert!(
            !off.moves_inventory(),
            "no half-life to draw in an empty chain"
        );
    }
}
