//! The nuclear-data uncertainty replicas of one material's schedule.
//!
//! [`ReplicaInputs`] is what a run is asked, [`ReplicaPlan`] everything its
//! replicas share, built once: the covariance factorized, the per-group terms,
//! the pruned chains. [`ReplicaPlan::solve`] is then one replica, start to
//! finish, a function of its index alone, and [`ReplicaPlan::sample`] adds
//! them to an [`Ensemble`] until every tracked sigma is known.

use super::*;
use crate::covariance_fold::{CellField, Coverage, DamageInputs, WholeNuclides};
use crate::covariance_sample::{Draw, SigmaReport};
use crate::flux_uncertainty::{FluxCoverage, FluxError, PerGroupLists, PerGroupRates};
use crate::isomer_branching_uncertainty::{Clipped, IsomerDraw, IsomerReport, StatedCurves};
use crate::resonance_rates::{ReplicaShifts, ResonanceRun, WeightSpectrum};
use crate::shielded_replicas::{Moved, ShieldedReplicas};
use crate::uncertainty::{Attribution, CompositionEnds, FluxResponseReport, Source};
use std::borrow::Cow;
use std::collections::BTreeMap;
use yamc_materials::material::CompositionRange;

/// Every list of a chain folded, in [`Lists`] order.
type ListFolds = HashMap<String, Vec<Option<ListRates>>>;

/// What one material's replicas are drawn and solved from.
///
/// `spectra`, `per_spectrum` and the steps' indices are per collapse, and
/// `draw_spectrum` names the spectrum each collapse belongs to. A spectrum's
/// own random draws (its flux error) are keyed on that spectrum, so collapses
/// of one spectrum at different compositions draw it alike, and what the run
/// reports per spectrum is reported under it. `composition` is the material
/// each collapse was shielded at: everything shaped by the shielded flux (the
/// covariance folds and fields, the resonance weights, the flux terms) is
/// shaped at it, and everything else reads `initial`.
///
/// On a shielded spectrum run with the cross-section source, every replica
/// re-solves each collapse's flux shapes from its own perturbed cross
/// sections, the nuclides of `partials` perturbed point by point
/// ([`crate::shielded_replicas`]). Their fields are widened to every partial
/// their total sums on any material of a run that shields one, so a nuclide
/// is drawn alike in each.
#[derive(Clone, Copy)]
pub(super) struct ReplicaInputs<'a> {
    pub(super) initial: &'a Material,
    pub(super) spectra: &'a [MultigroupSpectrum],
    pub(super) steps: &'a [TransmuteStep],
    pub(super) per_spectrum: &'a [PerSpectrum],
    pub(super) draw_spectrum: &'a [usize],
    pub(super) composition: &'a [&'a Material],
    pub(super) chain: &'a Arc<HashMap<String, ChainNuclide>>,
    pub(super) parts: yani::ChainParts,
    pub(super) stepper: &'a ForwardEulerStepper,
    pub(super) request: &'a DataUncertainty,
    pub(super) shielding: Option<&'a Shielding>,
    pub(super) lists: &'a Lists,
    pub(super) isomer: Option<&'a IsomerCovariance>,
    /// The tally's statistics on a transport run, `None` on a spectrum run.
    pub(super) statistical: Option<&'a TransportStatistics<'a>>,
    pub(super) transport_isomer: Option<&'a TransportIsomer<'a>>,
    pub(super) cross: &'a CrossMaterial,
    pub(super) damage: Option<&'a crate::damage::ReplicaDamage<'a>>,
    pub(super) partials: &'a WholeNuclides,
    /// The material as the user specified it, when they gave any of its
    /// composition as a range. `initial` holds the middle of each.
    pub(super) ranged: Option<&'a Material>,
}

impl<'a> ReplicaInputs<'a> {
    /// Fold the covariance, factorize it, and re-solve until every tracked
    /// sigma is known to the request's `convergence`.
    ///
    /// Replicas are added in blocks and convergence is judged between blocks
    /// on the worst tracked sigma's standard error
    /// ([`Ensemble::unconverged`]), so a problem dominated by one well-behaved
    /// channel stops early and a heavy-tailed one keeps going. The knob is the
    /// precision of the sigmas, not a sample count, so turning it says what it
    /// buys.
    pub(super) fn run(self) -> Result<(Ensemble, Info), Box<dyn std::error::Error>> {
        self.check()?;
        let plan = ReplicaPlan::new(self)?;
        let mut info = plan.info()?;
        let mut ensemble = plan.ensemble();
        if plan.moves_no_inventory() {
            plan.repeat_nominal(&mut ensemble, &mut info)?;
            return Ok((ensemble, info));
        }
        ensemble.composition_ends = plan.composition_ends()?;
        plan.sample(&mut ensemble, &mut info)?;
        if self.request.attribution {
            ensemble.attribution = Some(plan.attribute(&ensemble, &info)?);
        }
        Ok((ensemble, info))
    }

    /// Refuse a request these inputs cannot answer.
    fn check(&self) -> Result<(), Box<dyn std::error::Error>> {
        check_convergence(self.request.convergence)?;
        debug_assert_eq!(self.draw_spectrum.len(), self.per_spectrum.len());
        debug_assert_eq!(self.composition.len(), self.per_spectrum.len());
        // A transport-coupled run takes its cross-section replicas from the
        // transport, flux response and all. A fold of perturbed cross sections
        // against the one nominal flux would miss that response, so a tally
        // without them is refused rather than folded.
        let tallies = self.replica_tallies();
        if self.transport() && self.wants(Source::CrossSections) && tallies.is_none() {
            return Err(
                "a transport-coupled run perturbs the cross sections through the \
                 transport's replica weights, and this tally carried none \
                 (TransportTallied::replicas is None); run the transport with \
                 TransmutationTallies::with_replicas"
                    .into(),
            );
        }
        if let (Some(t), Some(n)) = (tallies, self.request.samples)
            && n != t.replicas()
        {
            return Err(format!(
                "the transport carried {} replica weights and the request asks for {n} \
                 replicas; a transport-coupled run with replica weights solves exactly the \
                 replicas its transport carried",
                t.replicas()
            )
            .into());
        }
        Ok(())
    }

    /// Whether the rates were tallied by a transport.
    fn transport(&self) -> bool {
        self.statistical.is_some()
    }

    /// Whether `source` exists on this path. A transport run has tallied rates
    /// with a statistical covariance and no caller-supplied flux error (its
    /// flux error IS the statistical one); a spectrum run has the reverse.
    /// Each ignores the other's, and the report lists only what applied.
    fn applies(&self, source: Source) -> bool {
        match source {
            Source::Statistical => self.transport(),
            Source::FluxSpectrum => !self.transport(),
            Source::IsomerBranching => !self.transport() || self.transport_isomer.is_some(),
            Source::Composition => self.ranged.is_some(),
            _ => true,
        }
    }

    /// Whether `source` is asked for and exists on this path.
    fn wants(&self, source: Source) -> bool {
        self.applies(source) && self.request.wants(source)
    }

    /// The tally's statistics, when that source is on and there are any.
    fn sampled_statistics(&self) -> Option<&'a TransportStatistics<'a>> {
        self.statistical
            .filter(|s| self.wants(Source::Statistical) && !s.rates.is_empty())
    }

    /// The transport's own replicas, when it carried replica weights and the
    /// cross sections are perturbed: each replica's rates are then its tally,
    /// flux response and all, and nothing about the cross sections is folded
    /// on this side. Without the cross-section source (one source alone, for
    /// attribution) the nominal tally is the one to solve with.
    fn replica_tallies(&self) -> Option<&'a ReplicaTallied> {
        self.statistical
            .and_then(|s| s.replicas)
            .filter(|_| self.wants(Source::CrossSections))
    }

    /// Whether collapse `a` is its spectrum's first, which speaks for it in
    /// what is counted per spectrum; its later collapses read the same
    /// nuclides and channels.
    fn first_of_spectrum(&self, a: usize) -> bool {
        !self.draw_spectrum[..a].contains(&self.draw_spectrum[a])
    }

    /// The material collapse `a` was shielded at, where not the material
    /// itself.
    fn shaped_at(&self, a: usize) -> Option<&'a Material> {
        let at = self.composition[a];
        (!std::ptr::eq(at, self.initial)).then_some(at)
    }

    /// Each spectrum's fluence over the schedule.
    fn fluence(&self) -> Vec<f64> {
        let mut fluence = vec![0.0; self.per_spectrum.len()];
        for step in self.steps {
            if let Some((idx, rate)) = step.irradiation {
                fluence[idx] += rate * step.dt;
            }
        }
        fluence
    }

    /// The user's material when its composition ranges are drawn.
    fn sampled_ranges(&self) -> Option<&'a Material> {
        self.ranged.filter(|_| self.wants(Source::Composition))
    }

    /// The schedule solved from `start` with `per_spectrum` and `chain`: the
    /// inventory at each step.
    ///
    /// `Box<dyn Error>` is not `Send`, so it cannot come back out of a
    /// parallel map; the driver puts the message back into one.
    fn solve(
        &self,
        start: &Material,
        per_spectrum: &[PerSpectrum],
        chain: &Arc<HashMap<String, ChainNuclide>>,
    ) -> Result<Vec<HashMap<String, f64>>, String> {
        replica_steps(
            start,
            self.steps,
            per_spectrum,
            chain,
            self.parts,
            self.stepper,
        )
        .map(|materials| densities_of(&materials))
        .map_err(|e| e.to_string())
    }

    /// Each spectrum's covariance fold and what it covers, against the
    /// cross-material blocks a draw from `fields` and `partners` applies.
    ///
    /// One fold per spectrum whether or not cross sections are on, so the
    /// index stays the spectrum's own. Switched off, each is an empty
    /// covariance map and perturbs nothing, which is cheaper than folding and
    /// keeps every other source indexable by the same `idx`.
    fn folds(
        &self,
        fields: &BTreeMap<String, CellField>,
        partners: &BTreeMap<String, CellField>,
    ) -> (
        Vec<BTreeMap<String, crate::covariance_fold::RateCovariance>>,
        Coverage,
    ) {
        let mut coverage = Coverage::default();
        if !self.wants(Source::CrossSections) {
            return (vec![BTreeMap::new(); self.per_spectrum.len()], coverage);
        }
        let mut all: BTreeMap<String, &CellField> =
            partners.iter().map(|(n, f)| (n.clone(), f)).collect();
        all.extend(fields.iter().map(|(n, f)| (n.clone(), f)));
        let applied = self.cross.applied(&all);
        let mut folds = Vec::with_capacity(self.per_spectrum.len());
        for (idx, (rates, _, folded_chain)) in self.per_spectrum.iter().enumerate() {
            let (folded, spectrum_coverage) = fold_rate_covariance(
                self.composition[idx],
                folded_chain,
                rates,
                &self.spectra[idx].masses,
                &self.spectra[idx].boundaries,
                self.shielding,
                &applied,
            );
            if self.first_of_spectrum(idx) {
                merge_coverage(&mut coverage, spectrum_coverage);
            }
            folds.push(folded);
        }
        (folds, coverage)
    }

    /// `sampler`'s sigmas and repairs under each spectrum, the rate-weighted
    /// headline weighing a spectrum by how much it was irradiated with.
    fn sigma_report(
        &self,
        sampler: &Sampler,
        fluence: &[f64],
        densities: &HashMap<String, f64>,
    ) -> SigmaReport {
        // With nothing folded the report has nothing to restrict, so the bound
        // over the whole chain is only worth solving when cross sections are
        // on.
        let populated = if self.wants(Source::CrossSections) {
            sigma_report_nuclides(densities, self.steps, self.per_spectrum, fluence)
        } else {
            HashSet::new()
        };
        let mut sigmas = SigmaReport::default();
        for (idx, (rates, _, _)) in self.per_spectrum.iter().enumerate() {
            sigmas.add(idx, sampler, rates, fluence[idx], densities, &populated);
        }
        // A repair is named under the spectrum the schedule names, once: a
        // spectrum's later collapses fold the same matrix.
        if self.draw_spectrum.iter().enumerate().any(|(a, &d)| a != d) {
            let mut seen = HashSet::new();
            sigmas.repairs.retain_mut(|r| {
                r.spectrum = self.draw_spectrum[r.spectrum];
                seen.insert((r.nuclide.clone(), r.spectrum))
            });
        }
        sigmas
    }

    /// Resonance parameters, where a nuclide's folder carries them: drawn per
    /// replica and its cross sections rebuilt, exact in the parameters. A
    /// transport run's replicas are the transport's, which applied each
    /// replica's drawn parameters itself along every history.
    fn resonance(&self) -> Option<ResonanceRun> {
        if !self.wants(Source::CrossSections) || self.transport() {
            return None;
        }
        let spectra: Vec<WeightSpectrum> = self
            .per_spectrum
            .iter()
            .zip(self.spectra)
            .enumerate()
            .map(|(a, (p, s))| WeightSpectrum {
                rates: &p.0,
                masses: &s.masses,
                boundaries: &s.boundaries,
                composition: self.shaped_at(a),
            })
            .collect();
        Some(ResonanceRun::new(
            self.initial,
            &spectra,
            self.shielding,
            self.request.seed,
        ))
    }

    /// Each collapse's stated flux error with the per-group terms it
    /// perturbs, and what it covers.
    ///
    /// The flux is the caller's own input, so it needs no nuclear data: only a
    /// per-bin sigma, which a spectrum lifted from a published reference set
    /// does not have. Where it is absent the spectrum contributes nothing and
    /// the report says so.
    fn flux_terms(&self) -> (Vec<Option<FluxTerms>>, FluxCoverage) {
        let wanted = self.wants(Source::FluxSpectrum);
        let mut coverage = FluxCoverage::default();
        let terms = self
            .spectra
            .iter()
            .enumerate()
            .map(|(idx, spectrum)| {
                let first = usize::from(self.first_of_spectrum(idx));
                let Some(error) = spectrum.flux_error.as_ref().filter(|_| wanted) else {
                    if wanted {
                        coverage.spectra_without_sigma += first;
                    }
                    return None;
                };
                coverage.spectra_with_sigma += first;
                let rates = crate::multigroup::per_group_reaction_rates(
                    self.composition[idx],
                    &self.per_spectrum[idx].2,
                    &spectrum.masses,
                    &spectrum.boundaries,
                    self.shielding,
                );
                // The overlay's rates and splits are folds of the branching
                // lists, not group averages, so they get terms of their own
                // and each replica re-folds them.
                let lists = self.list_terms(idx, &|_| true);
                coverage
                    .rates_without_terms
                    .extend(crate::flux_uncertainty::rates_without_terms(
                        &self.per_spectrum[idx].0,
                        &rates,
                        self.lists,
                        &lists,
                    ));
                Some(FluxTerms {
                    error: error.clone(),
                    rates,
                    lists,
                })
            })
            .collect();
        (terms, coverage)
    }

    /// The per-group terms of collapse `idx`'s list folds, of the parents
    /// `keep` takes.
    fn list_terms(&self, idx: usize, keep: &(dyn Fn(&str) -> bool + Sync)) -> PerGroupLists {
        crate::multigroup::per_group_list_rates(
            self.composition[idx],
            self.chain,
            self.lists,
            &self.spectra[idx].masses,
            &self.spectra[idx].boundaries,
            self.shielding,
            keep,
        )
    }
}

/// One spectrum's stated flux error and the per-group terms it perturbs: the
/// transport channels' group averages and the branching lists' folds.
struct FluxTerms {
    error: FluxError,
    rates: PerGroupRates,
    lists: PerGroupLists,
}

/// What the cross-section source draws from.
struct CrossSections<'a> {
    fluence: Vec<f64>,
    coverage: Coverage,
    sigmas: SigmaReport,
    /// The evaluation's whole statement, which the sigma report and
    /// first-order attribution read.
    sampler: Sampler,
    resonance: Option<ResonanceRun>,
    /// The nuclides whose resonance parameters are sampled.
    sampled: BTreeSet<String>,
    /// `sampler` less the first-order MF=32 rows of every nuclide of
    /// `sampled`, so the resonance range is counted once. `None` when nothing
    /// is sampled, and `sampler` is drawn from.
    without_sampled_rows: Option<Sampler>,
    /// A shielded collapse's replicas re-solve its flux shapes from their own
    /// cross sections ([`crate::shielded_replicas`]). Off the spectrum path
    /// the transport is the flux, shape and all, and with the cross sections
    /// off nothing moves a shape.
    shielded: Option<ShieldedReplicas<'a>>,
    /// The nuclides `shielded` draws in full, which no rate-level draw may
    /// move again.
    carried: BTreeSet<String>,
}

impl<'a> CrossSections<'a> {
    /// One fold per distinct spectrum and one factorization per nuclide, not
    /// per replica. The fold is relativized, so the per-step `scale_rates`
    /// leaves it correct: a relative covariance does not move when the flux
    /// magnitude does.
    ///
    /// Switched off, this folds nothing and every sampler is empty, so the run
    /// reports zero uncertainty with `sources` saying why. That is what makes
    /// "add a source and watch sigma grow" measurable from one baseline.
    fn new(inputs: &ReplicaInputs<'a>) -> Result<Self, Box<dyn std::error::Error>> {
        let ReplicaInputs {
            initial,
            chain,
            shielding,
            cross,
            partials,
            ..
        } = *inputs;
        let on = inputs.wants(Source::CrossSections);
        let no_damage = DamageInputs::new();
        let damage = inputs.damage.map_or(&no_damage, |d| d.inputs);
        let densities = initial.get_atoms_per_barn_cm()?;
        let fluence = inputs.fluence();

        // One evaluation is one uncertainty, so a replica draws each nuclide's
        // cross sections once, as a field over its covariance cells, and every
        // spectrum's rates are read off that one draw. The folds stay the
        // statement of what the evaluation says per spectrum, and the
        // sampler's own rate covariance under each spectrum is checked against
        // it in the sigma report.
        let fields_of = |rates: &[&ReactionRates], sampled: &BTreeSet<String>| {
            let spectra: Vec<FoldSpectrum> = rates
                .iter()
                .enumerate()
                .map(|(a, rates)| FoldSpectrum {
                    chain: &inputs.per_spectrum[a].2,
                    rates,
                    multigroup_flux: &inputs.spectra[a].masses,
                    group_boundaries: &inputs.spectra[a].boundaries,
                    composition: inputs.shaped_at(a),
                })
                .collect();
            crate::covariance_fold::cell_fields_widened(
                initial, chain, &spectra, shielding, sampled, damage, partials,
            )
        };
        let partners_of =
            |sampled: &BTreeSet<String>| cross.activation_fields(chain, sampled, damage, partials);
        let (fields, partners) = if on {
            let rates: Vec<&ReactionRates> = inputs.per_spectrum.iter().map(|p| &p.0).collect();
            let none = BTreeSet::new();
            (fields_of(&rates, &none), partners_of(&none))
        } else {
            Default::default()
        };
        let (folds, coverage) = inputs.folds(&fields, &partners);
        let sampler = Sampler::coupled(&fields, &folds, cross, &partners);
        let sigmas = inputs.sigma_report(&sampler, &fluence, &densities);

        // Only the sampled nuclides are fielded again, without their MF=32
        // rows; every other nuclide's field, and so its draw, is the one in
        // `sampler`.
        let resonance = inputs.resonance();
        let sampled = resonance.as_ref().map(|r| r.sampled()).unwrap_or_default();
        let mut draw_fields = fields;
        let without_sampled_rows = (!sampled.is_empty()).then(|| {
            let restricted: Vec<ReactionRates> = inputs
                .per_spectrum
                .iter()
                .map(|p| {
                    p.0.iter()
                        .filter(|(name, _)| sampled.contains(*name))
                        .map(|(name, kinds)| (name.clone(), kinds.clone()))
                        .collect()
                })
                .collect();
            draw_fields.retain(|name, _| !sampled.contains(name));
            draw_fields.extend(fields_of(&restricted.iter().collect::<Vec<_>>(), &sampled));
            Sampler::coupled(&draw_fields, &folds, cross, &partners_of(&sampled))
        });

        let shielded = match shielding {
            Some(s) if on && !inputs.transport() => Some(ShieldedReplicas::new(
                initial,
                inputs.composition,
                inputs.spectra,
                chain,
                inputs.lists,
                s,
                partials,
                &|name| draw_fields.get(name),
                &sampled,
                inputs.request.seed,
            )?),
            _ => None,
        };
        let carried = shielded.as_ref().map(|s| s.carried()).unwrap_or_default();
        Ok(Self {
            fluence,
            coverage,
            sigmas,
            sampler,
            resonance,
            sampled,
            without_sampled_rows,
            shielded,
            carried,
        })
    }

    /// What a replica draws MF=33 from.
    fn draw_sampler(&self) -> &Sampler {
        self.without_sampled_rows.as_ref().unwrap_or(&self.sampler)
    }

    /// The resonance parameters' draw, when there are any to draw.
    fn drawn_resonance(&self) -> Option<&ResonanceRun> {
        self.resonance.as_ref().filter(|r| !r.is_empty())
    }
}

/// The isomeric split's MF=40 draw.
#[derive(Default)]
struct Isomer {
    /// `None` where no parent the material reaches states anything its lists
    /// make: there is nothing to draw, and the replicas take exactly the path
    /// they take without this source.
    run: Option<IsomerRun>,
    /// `None` with the source off.
    report: Option<IsomerReport>,
    reachable: BTreeSet<String>,
}

impl Isomer {
    /// On the spectrum path each spectrum's list folds, with the per-group
    /// terms of the parents whose MF=40 it draws, are read once into the
    /// weights a replica's draw is folded with; on a transport run the tally
    /// scored each state's production on its intervals beside the partials,
    /// which are those weights.
    fn new(inputs: &ReplicaInputs<'_>) -> Self {
        if !inputs.wants(Source::IsomerBranching) {
            return Self::default();
        }
        let none = IsomerCovariance::default();
        let covariance = inputs.isomer.unwrap_or(&none);
        let seeds = reach_seeds(inputs.initial);
        let mut reachable = yani::reachable_nuclides(inputs.chain, &seeds);
        for (_, _, folded_chain) in inputs.per_spectrum {
            reachable.extend(yani::reachable_nuclides(folded_chain, &seeds));
        }
        let reachable: BTreeSet<String> = reachable.into_iter().collect();
        let keep = |p: &str| covariance.has(p) && reachable.contains(p);
        let terms: Vec<PerGroupLists> = match inputs.transport_isomer {
            Some(_) => Vec::new(),
            None => (0..inputs.spectra.len())
                .map(|a| inputs.list_terms(a, &keep))
                .collect(),
        };
        let views: Vec<IsomerSpectrum> = match inputs.transport_isomer {
            Some(t) => vec![IsomerSpectrum::Tallied {
                nominal: &t.nominal,
                productions: t.productions,
            }],
            None => terms
                .iter()
                .zip(inputs.spectra)
                .map(|(t, s)| IsomerSpectrum::Groups {
                    lists: t,
                    boundaries: &s.boundaries,
                })
                .collect(),
        };
        let (run, report) = IsomerRun::new(covariance, inputs.lists, &views, &reachable);
        Self {
            run,
            report: Some(report),
            reachable,
        }
    }
}

/// Everything one material's replicas share, built once and only read by
/// them.
struct ReplicaPlan<'a> {
    inputs: ReplicaInputs<'a>,
    cross_sections: CrossSections<'a>,
    /// Per collapse, `None` where its flux is used as given.
    flux: Vec<Option<FluxTerms>>,
    flux_coverage: FluxCoverage,
    isomer: Isomer,
    /// The chains the sources that edit or re-fold one work on; `None` when
    /// none does.
    chains: Option<ReplicaChains>,
    half_life: Option<HalfLifeSampling>,
    decay_branching: Option<crate::decay_branching_uncertainty::Candidates>,
    fission_yield: Option<crate::fission_yield_uncertainty::Candidates>,
    /// Decay energies and photons: no solve reads them, so they are drawn
    /// where decay heat, the photon spectrum and the contact dose are
    /// evaluated from each replica. Here only who has a sigma to draw from.
    decay_energy: Candidates3,
    decay_photons: Candidates3,
}

impl<'a> ReplicaPlan<'a> {
    fn new(inputs: ReplicaInputs<'a>) -> Result<Self, Box<dyn std::error::Error>> {
        let ReplicaInputs {
            initial,
            chain,
            per_spectrum,
            ..
        } = inputs;
        let cross_sections = CrossSections::new(&inputs)?;
        let (flux, flux_coverage) = inputs.flux_terms();
        let isomer = Isomer::new(&inputs);

        // The sources that edit the chain rather than the rates work on copies
        // pruned once to what the material can reach, so each replica copies
        // only the part of the chain its solve walks. A flux replica re-folds
        // the branching into the base chain, so it wants the pruned base too,
        // and so does an MF=40 replica, which re-folds every list from its
        // draw.
        let edits = [
            Source::HalfLife,
            Source::DecayBranching,
            Source::FissionYield,
        ];
        let chains = (edits.into_iter().any(|s| inputs.wants(s))
            || flux.iter().flatten().any(|terms| !terms.lists.is_empty())
            || isomer.run.is_some())
        .then(|| replica_chains(initial, chain, per_spectrum));
        let edited = |source| chains.as_ref().filter(|_| inputs.wants(source));

        // Half-lives: sampled per replica from the evaluation's stated sigma,
        // and substituted into every chain the replica is solved with, the
        // base one for cooldowns and each spectrum's folded one for
        // irradiations, so one replica has one set of decay constants
        // throughout.
        let half_life = edited(Source::HalfLife).map(|c| {
            let (candidates, without, not_carried) =
                crate::uncertainty::half_life_candidates(&c.base);
            HalfLifeSampling {
                candidates,
                without,
                not_carried,
            }
        });
        // Decay branchings: every parent with a split to sample, substituted
        // into the same chains as the half-lives. Folding rewrites reactions
        // and never decays, so a parent's rows are the same in every chain.
        let decay_branching = edited(Source::DecayBranching)
            .map(|c| crate::decay_branching_uncertainty::candidates(&c.base));
        // Fission yields: the reachable parents some spectrum gives a fission
        // rate, their tape products named by the converter's rule over the
        // whole chain. Folding rewrites reactions and never yields, so a
        // parent's set is the same in every chain and one draw serves them
        // all. A parent with no fission rate reads its yields in no solve:
        // capture and decay reach the actinides from most materials, so
        // without this an activation run would plan and redraw a whole
        // fission-yield library every replica.
        let fission_yield = edited(Source::FissionYield).map(|c| {
            let fissioning = fissioning_parents(per_spectrum);
            crate::fission_yield_uncertainty::candidates_where(&c.base, |name| {
                fissioning.contains(name)
            })
        });
        let decay_energy = if inputs.wants(Source::DecayEnergy) {
            decay_energy_candidates(initial, chain)
        } else {
            Default::default()
        };
        let decay_photons = if inputs.wants(Source::DecayPhotonLines) {
            decay_photon_candidates(initial, chain)
        } else {
            Default::default()
        };
        Ok(Self {
            inputs,
            cross_sections,
            flux,
            flux_coverage,
            isomer,
            chains,
            half_life,
            decay_branching,
            fission_yield,
            decay_energy,
            decay_photons,
        })
    }

    /// Whether no replica's inventory can differ from the nominal one.
    fn moves_no_inventory(&self) -> bool {
        self.cross_sections.sampler.is_empty()
            && self.cross_sections.drawn_resonance().is_none()
            && self.flux.iter().all(Option::is_none)
            && self
                .half_life
                .as_ref()
                .is_none_or(|h| h.candidates.is_empty())
            && self
                .decay_branching
                .as_ref()
                .is_none_or(|b| b.splits.is_empty())
            && self.fission_yield.as_ref().is_none_or(|f| f.is_empty())
            && self.isomer.run.is_none()
            && self.inputs.sampled_statistics().is_none()
            && self.inputs.replica_tallies().is_none()
            && self.inputs.sampled_ranges().is_none()
    }

    /// Each range's two ends solved, every other input at nominal.
    fn composition_ends(&self) -> Result<Vec<CompositionEnds>, String> {
        let inputs = self.inputs;
        let Some(material) = inputs.sampled_ranges() else {
            return Ok(Vec::new());
        };
        let ranges = material.composition_ranges();
        let nominal: Vec<f64> = ranges.iter().map(CompositionRange::nominal).collect();
        let end = |i: usize, fraction: f64| -> Result<Vec<HashMap<String, f64>>, String> {
            let mut fractions = nominal.clone();
            fractions[i] = fraction;
            let start = material.atoms_per_barn_cm_at(&fractions)?;
            let from = Material::from_nuclide_densities_without_data(start.clone(), inputs.initial);
            let mut states = vec![start];
            states.extend(inputs.solve(&from, inputs.per_spectrum, inputs.chain)?);
            Ok(states)
        };
        ranges
            .iter()
            .enumerate()
            .map(|(i, r)| {
                Ok(CompositionEnds {
                    key: r.key.clone(),
                    low: end(i, r.low)?,
                    high: end(i, r.high)?,
                })
            })
            .collect()
    }

    /// An ensemble with no replicas yet.
    fn ensemble(&self) -> Ensemble {
        let seed = self.inputs.request.seed;
        let mut ensemble = Ensemble::new(self.inputs.steps.len());
        ensemble.decay_energy_seed = (!self.decay_energy.0.is_empty()).then_some(seed);
        ensemble.decay_photon_seed = (!self.decay_photons.0.is_empty()).then_some(seed);
        ensemble
    }

    /// Fill `ensemble` when [`Self::moves_no_inventory`].
    ///
    /// Nothing to perturb means nothing to sample. The ensemble stays empty
    /// and every sigma reads zero, with `info` saying why: no covariance data,
    /// not a confident zero. Decay energies and photons alone leave every
    /// inventory at nominal, but the decay heat, photon spectrum and dose of
    /// each still move, so the replicas are the nominal inventory repeated: no
    /// solve beyond the one. Added in blocks and stopped on the same rule as a
    /// solve.
    fn repeat_nominal(
        &self,
        ensemble: &mut Ensemble,
        info: &mut Info,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ReplicaInputs {
            request,
            chain,
            per_spectrum,
            ..
        } = self.inputs;
        info.converged = true;
        info.convergence = request.convergence;
        if !self.decay_energy.0.is_empty() || !self.decay_photons.0.is_empty() {
            let nominal = self
                .inputs
                .solve(self.inputs.initial, per_spectrum, chain)?;
            let cap = request.samples.unwrap_or(MAX_SAMPLES);
            while ensemble.replicas() < cap {
                let end = (ensemble.replicas() + BLOCK).min(cap);
                while ensemble.replicas() < end {
                    ensemble.push_with_half_lives(nominal.clone(), HashMap::new());
                }
                if request.samples.is_none() && ensemble.may_stop(chain, request.convergence) {
                    break;
                }
            }
            ensemble.fold_absences();
            info.conclude(ensemble, chain, request);
        }
        if request.attribution {
            ensemble.attribution = Some(Default::default());
        }
        Ok(())
    }

    /// Solve replicas into `ensemble` until every tracked sigma is known, or
    /// the count the request or the transport fixed is reached.
    fn sample(
        &self,
        ensemble: &mut Ensemble,
        info: &mut Info,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let ReplicaInputs { request, chain, .. } = self.inputs;
        let tallies = self.inputs.replica_tallies();
        // With replica weights the transport fixed how many replicas there
        // are, and every one of them is solved: the transport is the expensive
        // part, and stopping early would only discard replicas already paid
        // for. Whether the sigmas reached the target at that count is judged
        // and reported all the same.
        let target = request.samples.or(tallies.map(ReplicaTallied::replicas));
        let cap = target.unwrap_or(MAX_SAMPLES);
        let progress = yamc_nuclide::output::Progress::start("DataUncertainty replicas");
        // The even half of the transport's replica tallies, when it has one:
        // each replica is then solved from it too, and the spread of the
        // difference measures the Monte Carlo noise in the replicas' spread.
        let even = tallies.and_then(|t| Some((t.even.as_deref()?, t.noise_scale()?)));
        if let Some((_, scale)) = even {
            ensemble.set_noise_scale(scale);
        }

        type Solved = (
            Result<ReplicaOutcome, String>,
            Option<Result<ReplicaOutcome, String>>,
        );
        let both = |r: u64| -> Solved {
            let whole = || self.solve(r, tallies);
            let half = || even.map(|(e, _)| self.solve(r, Some(e)));
            #[cfg(not(target_arch = "wasm32"))]
            {
                rayon::join(whole, half)
            }
            #[cfg(target_arch = "wasm32")]
            {
                (whole(), half())
            }
        };
        let mut replica = 0;
        while replica < cap {
            let end = (replica + BLOCK).min(cap);
            // Collected into an indexed `Vec`, so the merge below sees the
            // replicas in replica order however they finished. That is
            // required, not cosmetic: `Ensemble::push` is a Welford
            // recurrence, and the index it pushes at IS the replica index
            // `inventories_at` exposes.
            let block = replica as u64..end as u64;
            #[cfg(not(target_arch = "wasm32"))]
            let solved: Vec<Solved> = {
                use rayon::prelude::*;
                block.into_par_iter().map(both).collect()
            };
            #[cfg(target_arch = "wasm32")]
            let solved: Vec<Solved> = block.map(both).collect();
            for (whole, half) in solved {
                let whole = whole?;
                if let Some(half) = half {
                    ensemble.push_even(half?.densities);
                }
                self.merge(whole, ensemble, info);
            }
            replica = end;

            // A fixed sample count was asked for, so convergence is not this
            // driver's decision to make.
            if target.is_some() {
                progress.line(ensemble.replicas(), target, "");
            } else {
                let left = ensemble.unconverged_left(chain, request.convergence);
                let detail = left.map_or(String::new(), |n| {
                    format!(
                        "{n} sigma(s) above the {}% target",
                        100.0 * request.convergence
                    )
                });
                progress.line(ensemble.replicas(), None, &detail);
                if left == Some(0) {
                    break;
                }
            }
            if replica < cap && crate::uncertainty::interrupted(ensemble.replicas()) {
                info.stopped_early = true;
                break;
            }
        }

        // A nuclide the stepper dropped below its density floor in one replica
        // is a zero there, not a missing sample; without this its variance
        // would be taken over a different number of replicas than its
        // neighbours'.
        ensemble.fold_absences();
        info.conclude(ensemble, chain, request);
        if let Some(s) = &self.cross_sections.shielded {
            (
                info.shielding_recollapses,
                info.shielding_recollapse_seconds,
            ) = s.effort();
        }
        Ok(())
    }

    /// Add one replica to `ensemble` and what it drew to `info`'s counts.
    fn merge(&self, outcome: ReplicaOutcome, ensemble: &mut Ensemble, info: &mut Info) {
        info.rates_sampled += outcome.rates_sampled;
        info.rates_floored += outcome.rates_floored;
        info.cross_section_points_floored += outcome.cross_section_points_floored;
        info.flux_bins_sampled += outcome.flux.bins_sampled;
        info.flux_lognormal_not_carried
            .extend(outcome.flux.lognormal_not_carried);
        info.half_lives_sampled += outcome.half_lives.len();
        info.decay_branchings_sampled += outcome.decay_branchings_sampled;
        info.decay_branchings_floored += outcome.decay_branchings_floored;
        info.statistical_floored += outcome.statistical_floored;
        info.statistical_sampled += info.statistical_rates;
        info.isomer_branchings_sampled += self.isomer.run.as_ref().map_or(0, IsomerRun::parents);
        for (key, n) in outcome.isomer_branchings_clipped {
            *info.isomer_branchings_clipped.entry(key).or_insert(0) += n;
        }
        ensemble.push_with_half_lives(outcome.densities, outcome.half_lives);
        if let Some(start) = outcome.start {
            ensemble.push_start(start);
        }
        if self.inputs.damage.is_some() {
            ensemble.damage_factors.push(outcome.damage);
        }
    }

    /// One replica, start to finish, reading nothing that is not shared
    /// read-only and writing nothing outside its own return value. That is
    /// what lets a block of them run at once.
    ///
    /// `tallies` is the transport's replica tallies to solve from: the full
    /// ones, or with replica weights a second time their even half, which
    /// differs only in the Monte Carlo noise of the replicas' shifts (see
    /// [`ReplicaTallied::even`]). Every other draw is keyed on `replica`
    /// alone, so it is the same in both.
    fn solve(
        &self,
        replica: u64,
        tallies: Option<&ReplicaTallied>,
    ) -> Result<ReplicaOutcome, String> {
        let mut out = ReplicaOutcome::default();
        let draws = self.draw(replica, tallies, &mut out)?;
        // Every spectrum's rates are perturbed by the SAME replica index, and
        // each spectrum's sampler holds its own rows of one factor per nuclide
        // over all the spectra, so a nuclide irradiated under two spectra in
        // one schedule moves in both as the folded cross covariance says.
        // Perturbing them independently would treat one evaluation as two.
        let perturbed = (0..self.inputs.per_spectrum.len())
            .map(|idx| self.perturb(idx, &draws, &mut out))
            .collect::<Result<Vec<PerSpectrum>, String>>()?;
        let base_chain = match &self.chains {
            Some(c) if !draws.edits.is_empty() => Arc::new(draws.edits.apply(&c.base)),
            _ => Arc::clone(self.inputs.chain),
        };
        let initial = self.inputs.initial;
        let start = match self.inputs.sampled_ranges() {
            Some(material) => {
                let fractions = crate::uncertainty::sample_composition(
                    material.composition_ranges(),
                    self.inputs.request.seed,
                    replica,
                );
                let start = material.atoms_per_barn_cm_at(&fractions)?;
                out.start = Some(start.clone());
                Cow::Owned(Material::from_nuclide_densities_without_data(
                    start, initial,
                ))
            }
            None => Cow::Borrowed(initial),
        };
        out.densities = self.inputs.solve(&start, &perturbed, &base_chain)?;
        out.decay_branchings_sampled = draws.edits.decay_branchings.len();
        out.half_lives = draws.edits.half_lives;
        Ok(out)
    }

    /// One draw of every source that is not drawn per spectrum.
    fn draw<'p>(
        &self,
        replica: u64,
        tallies: Option<&'p ReplicaTallied>,
        out: &mut ReplicaOutcome,
    ) -> Result<Draws<'p>, String> {
        let seed = self.inputs.request.seed;
        let xs = &self.cross_sections;
        // One draw of every nuclide's cross sections, read by every spectrum,
        // and of every sampled nuclide's resonance parameters, rebuilt into a
        // shift of each rate they move.
        let cross_sections = match tallies {
            Some(_) => Default::default(),
            None => xs.draw_sampler().draw(seed, replica),
        };
        let resonance = xs
            .drawn_resonance()
            .map(|r| r.shifts(replica))
            .transpose()?;
        // On a shielded run, the same draw applied to the cross sections
        // themselves, once for every collapse of this replica.
        let moved = xs
            .shielded
            .as_ref()
            .map(|s| s.perturb(&cross_sections, replica))
            .transpose()?;
        out.cross_section_points_floored = moved.as_ref().map_or(0, |m| m.floored);
        Ok(Draws {
            replica,
            tallies,
            cross_sections,
            resonance,
            moved,
            // One draw of every MF=40 parent's productions, read by every
            // spectrum, as the cross sections are.
            isomer: self.isomer.run.as_ref().map(|r| r.draw(seed, replica)),
            tallied: self.draw_tallied(replica, tallies, out)?,
            edits: self.chain_edits(replica, out),
        })
    }

    /// The tallied rates a transport run's replica is solved from, the
    /// partials re-folded into the branching the way the nominal was, so an
    /// isomeric split moves with the rates it is made of. `None` when the
    /// nominal rates are.
    fn draw_tallied(
        &self,
        replica: u64,
        tallies: Option<&ReplicaTallied>,
        out: &mut ReplicaOutcome,
    ) -> Result<Option<TalliedDraw>, String> {
        let ReplicaInputs { request, lists, .. } = self.inputs;
        let sampled = self.inputs.sampled_statistics();
        let (mut rates, partials) = match (tallies, sampled) {
            // The transport's replica: its rates and partials, with the
            // nominal tally's statistical error added on top when that source
            // is on (see `StatisticalRates::add_to`).
            (Some(t), _) => {
                let mut rates = t.rates[replica as usize].clone();
                let mut partials = t.partials[replica as usize].clone();
                if let Some(st) = sampled {
                    out.statistical_floored =
                        st.rates
                            .add_to(request.seed, st.key, replica, &mut rates, &mut partials);
                }
                out.rates_sampled += rates.values().map(HashMap::len).sum::<usize>();
                (rates, partials)
            }
            // A statistical draw of the whole tallied rate vector.
            (None, Some(st)) => {
                let (rates, partials, floored) = st.rates.sample(request.seed, st.key, replica);
                out.statistical_floored = floored;
                (rates, partials)
            }
            (None, None) => return Ok(None),
        };
        // The MF=40 draw re-splits this replica's own partials, so its lists
        // are folded from them, before the fold below moves the totals. With
        // the replica's own interval productions, when the transport carried
        // them, the weights `w_j / P` answer that replica's flux, as its
        // partials do.
        let intervals = tallies.filter(|t| !t.isomer.is_empty());
        let folds = (self.isomer.run.is_some() && (tallies.is_none() || intervals.is_some()))
            .then(|| coupled_list_rates(lists, &partials, &rates, None));
        let curves = match (&folds, intervals, self.inputs.isomer) {
            (Some(folds), Some(t), Some(covariance)) => {
                Some(crate::isomer_branching_uncertainty::tallied_curves(
                    covariance,
                    lists,
                    folds,
                    &t.isomer[replica as usize],
                    &self.isomer.reachable,
                ))
            }
            _ => None,
        };
        let base = self
            .inputs
            .statistical
            .expect("tallied rates come with the transport");
        // The nominal was guarded; a draw around it only moves the productions
        // it is made of.
        let chain = if partials.is_empty() {
            Arc::clone(&base.base_chain)
        } else {
            apply_coupled_branching(&base.base_chain, &base.branch, &partials, &mut rates, None)?.0
        };
        Ok(Some(TalliedDraw {
            rates,
            chain,
            folds,
            curves,
        }))
    }

    /// The replica's half-lives, decay branchings and fission yields.
    fn chain_edits(&self, replica: u64, out: &mut ReplicaOutcome) -> ChainEdits {
        let seed = self.inputs.request.seed;
        ChainEdits {
            half_lives: match &self.half_life {
                Some(h) if !h.candidates.is_empty() => {
                    crate::uncertainty::sample_half_lives(&h.candidates, seed, replica)
                }
                _ => HashMap::new(),
            },
            decay_branchings: match &self.decay_branching {
                Some(b) if !b.splits.is_empty() => crate::decay_branching_uncertainty::sample(
                    &b.splits,
                    seed,
                    replica,
                    &mut out.decay_branchings_floored,
                ),
                _ => HashMap::new(),
            },
            fission_yields: match &self.fission_yield {
                Some(f) if !f.is_empty() => {
                    crate::fission_yield_uncertainty::sample(f, seed, replica)
                }
                _ => HashMap::new(),
            },
        }
    }

    /// Collapse `idx` under one replica's draws: its rates, fission-yield
    /// weights and folded chain.
    ///
    /// The flux moves first, because its perturbation is defined against the
    /// nominal per-group terms; the cross-section one is multiplicative on the
    /// resulting rate, and the two sources are independent so the order does
    /// not change the distribution.
    fn perturb(
        &self,
        idx: usize,
        draws: &Draws<'_>,
        out: &mut ReplicaOutcome,
    ) -> Result<PerSpectrum, String> {
        let ReplicaInputs {
            per_spectrum,
            lists,
            ..
        } = self.inputs;
        let (rates, weights, folded_chain) = &per_spectrum[idx];
        // A transport run has one spectrum, the tally's own, whose rates and
        // branching this replica drew.
        let tallied = draws.tallied.as_ref().filter(|_| idx == 0);
        let (rates, folded_chain) = tallied.map_or((rates, folded_chain), |t| (&t.rates, &t.chain));
        let delta = self.flux_deviates(idx, draws.replica, out);
        if let Some(d) = self.inputs.damage {
            out.damage
                .push(self.damage_factors(&d.per_group[idx], idx, delta.as_deref(), draws));
        }

        let (rates, flux_folds, refolded) = match (&self.flux[idx], &delta) {
            (Some(terms), Some(delta)) => {
                let mut rates = crate::flux_uncertainty::perturb_rates(rates, &terms.rates, delta);
                let folds = (!terms.lists.is_empty())
                    .then(|| crate::flux_uncertainty::perturb_lists(&terms.lists, delta));
                // The branching re-folded from this replica's productions,
                // into the unfolded chain the nominal was folded into: the
                // `(n,n')` isomer rates are re-made and every split moves with
                // the bins its states are produced in. Pruned, which leaves
                // every parent the material reaches as it is. With an MF=40
                // draw the re-fold waits for the cross-section draw, which it
                // reads, and is made below.
                let refolded = match (&self.chains, &folds) {
                    (Some(c), Some(folds)) if draws.isomer.is_none() => {
                        Some(fold_branching_into_chain(&c.base, lists, folds, &mut rates)?.0)
                    }
                    _ => None,
                };
                (rates, folds, refolded)
            }
            _ => (rates.clone(), None, None),
        };
        let mut drawn = self.draw_cross_sections(idx, &rates, draws, out)?;
        let folds = flux_folds
            .as_ref()
            .or(tallied.and_then(|t| t.folds.as_ref()));
        let curves = tallied.and_then(|t| t.curves.as_ref());
        let refolded = match self.draw_isomer(idx, folds, curves, &rates, &mut drawn, draws, out)? {
            Some(chain) => Some(chain),
            None => refolded,
        };

        let weights = match draws.tallies {
            Some(t) => &t.fy_weights[draws.replica as usize],
            None => weights,
        };
        let edits = &draws.edits;
        let folded_chain = match (&self.chains, refolded) {
            // A chain re-folded for this replica carries the edits itself.
            (_, Some(k)) if !edits.is_empty() => Arc::new(edits.apply(&k)),
            (_, Some(k)) => k,
            // The pruned nominal chain, unless the tallied draw re-folded this
            // replica's own chain, which then carries the edits instead.
            (Some(c), None) if !edits.is_empty() => Arc::new(match tallied {
                Some(_) => edits.apply(folded_chain),
                None => edits.apply(&c.folded[idx]),
            }),
            _ => Arc::clone(folded_chain),
        };
        Ok((drawn, weights.clone(), folded_chain))
    }

    /// Collapse `idx`'s relative flux deviate per bin, where its spectrum
    /// states an error.
    fn flux_deviates(
        &self,
        idx: usize,
        replica: u64,
        out: &mut ReplicaOutcome,
    ) -> Option<Vec<f64>> {
        let terms = self.flux[idx].as_ref()?;
        // A later collapse makes the same draw as the spectrum's first,
        // counted once.
        let mut repeat = FluxCoverage::default();
        Some(crate::flux_uncertainty::flux_deviates(
            &terms.error,
            self.inputs.request.seed,
            replica,
            self.inputs.draw_spectrum[idx],
            if self.inputs.first_of_spectrum(idx) {
                &mut out.flux
            } else {
                &mut repeat
            },
        ))
    }

    /// The damage-energy rate of each nuclide of `per_group`, over the
    /// nominal one. It moves as the rates do: the flux first, on its own
    /// per-group terms, then the cross sections, by the deposits' share of the
    /// same draw.
    fn damage_factors(
        &self,
        per_group: &HashMap<String, Vec<f64>>,
        idx: usize,
        delta: Option<&[f64]>,
        draws: &Draws<'_>,
    ) -> HashMap<String, f64> {
        let sampler = self.cross_sections.draw_sampler();
        per_group
            .iter()
            .map(|(name, groups)| {
                let flux = delta.map_or(1.0, |delta| {
                    let nominal: f64 = groups.iter().sum();
                    let moved: f64 = groups.iter().zip(delta).map(|(g, d)| g * (1.0 + d)).sum();
                    if nominal > 0.0 {
                        moved / nominal
                    } else {
                        1.0
                    }
                });
                let xs = match draws.tallies {
                    None => sampler
                        .damage_ratio(&draws.cross_sections, idx, name)
                        .unwrap_or(1.0),
                    Some(_) => 1.0,
                };
                (name.clone(), flux * xs.max(0.0))
            })
            .collect()
    }

    /// `rates` under the replica's cross sections, which a transport
    /// replica's already carry.
    fn draw_cross_sections(
        &self,
        idx: usize,
        rates: &ReactionRates,
        draws: &Draws<'_>,
        out: &mut ReplicaOutcome,
    ) -> Result<ReactionRates, String> {
        if draws.tallies.is_some() {
            return Ok(rates.clone());
        }
        let xs = &self.cross_sections;
        let shifts = draws.resonance.as_ref().map(|r| &r[idx]);
        // On a shielded run the collapse is re-solved from the perturbed cross
        // sections, every flux shape with it, and each rate moves by the
        // re-collapse's ratio on top of the flux draw. The nuclides perturbed
        // point by point carry their cells and resonance parameters in it;
        // what remains (their short-range noise, and every other nuclide's
        // whole draw) is applied at the rate level below, as everywhere.
        let exact = match (&xs.shielded, &draws.moved) {
            (Some(s), Some(m)) => Some((
                s.apply(idx, m, rates)?,
                shifts.map(|r| s.remaining_shifts(r)),
            )),
            _ => None,
        };
        let (rates, shifts) = match &exact {
            Some((rates, shifts)) => (rates, shifts.as_ref()),
            None => (rates, shifts),
        };
        let (drawn, sampled, floored) =
            xs.draw_sampler()
                .perturb_with(&draws.cross_sections, idx, rates, shifts, &xs.carried);
        out.rates_sampled += sampled;
        out.rates_floored += floored;
        Ok(drawn)
    }

    /// The MF=40 draw: the chain with every list re-folded, from `folds` (the
    /// flux or tallied draw's) or else the nominal ones, with the stated
    /// productions drawn, and `drawn` with the isomer rates re-made. `None`
    /// without the source.
    ///
    /// An isomer listed alone is made at its drawn production, so the
    /// cross-section draw of its reaction, the ratio of `drawn` to `rates`, is
    /// divided back out of it, and only of it.
    #[allow(clippy::too_many_arguments)]
    fn draw_isomer(
        &self,
        idx: usize,
        folds: Option<&ListFolds>,
        curves: Option<&StatedCurves>,
        rates: &ReactionRates,
        drawn: &mut ReactionRates,
        draws: &Draws<'_>,
        out: &mut ReplicaOutcome,
    ) -> Result<Option<Arc<HashMap<String, ChainNuclide>>>, String> {
        let (Some(chains), Some(run), Some(draw)) = (&self.chains, &self.isomer.run, &draws.isomer)
        else {
            return Ok(None);
        };
        let lists = self.inputs.lists;
        let rate = |r: &ReactionRates, p: &str, k: &str| {
            r.get(p)
                .and_then(|kinds| kinds.get(k))
                .copied()
                .unwrap_or(0.0)
        };
        let ratio = |p: &str, k: &str| {
            let before = rate(rates, p, k);
            if before > 0.0 {
                rate(drawn, p, k) / before
            } else {
                1.0
            }
        };
        let base = folds.unwrap_or_else(|| run.nominal(idx));
        let (folds, clipped) = run.perturb(idx, draw, lists, base, curves, &ratio);
        for (key, n) in clipped {
            *out.isomer_branchings_clipped.entry(key).or_insert(0) += n;
        }
        Ok(Some(
            fold_branching_into_chain(&chains.base, lists, &folds, drawn)?.0,
        ))
    }

    /// Where the variance comes from: each source alone, resampled, and each
    /// contributor to first order.
    fn attribute(
        &self,
        ensemble: &Ensemble,
        info: &Info,
    ) -> Result<Attribution, Box<dyn std::error::Error>> {
        let inputs = self.inputs;
        let (request, n_steps) = (inputs.request, inputs.steps.len());
        let xs = &self.cross_sections;
        let applied: Vec<Source> = info
            .sources
            .iter()
            .filter_map(|n| Source::parse(n).ok())
            .collect();
        let first_order = first_order_contributors(
            inputs.initial,
            inputs.steps,
            inputs.per_spectrum,
            inputs.chain,
            inputs.parts,
            inputs.stepper,
            applied
                .contains(&Source::CrossSections)
                .then_some(&xs.sampler),
            self.chains.as_ref(),
            self.half_life.as_ref(),
            self.decay_branching.as_ref(),
        )?;
        // The draws each replica was solved with: MF=33 less the rows of the
        // sampled nuclides, and their parameters' shifts.
        let draws = ReplicaDraws {
            seed: request.seed,
            per_spectrum: inputs.per_spectrum,
            sampler: Some(xs.draw_sampler()),
            resonance: xs.drawn_resonance(),
            half_life: self.half_life.as_ref(),
            decay_branching: self.decay_branching.as_ref(),
        };
        // The sources first order has terms for. The flux, the tallies'
        // statistics, the decay energies, the decay photon lines and the
        // fission yields have none, so their linearity (and the "all" one
        // whenever any of them is applied, as in the default set) is None.
        // Nor do the cross sections under replica weights: the first-order
        // terms fold them against the nominal flux, so they leave out the
        // flux response the replicas carry, and comparing the two would read
        // that response as nonlinearity.
        let covered = |s: &Source| match s {
            Source::CrossSections => inputs.replica_tallies().is_none(),
            Source::HalfLife | Source::DecayBranching => true,
            _ => false,
        };
        let linearity_in = |ensemble: &Ensemble, source: Option<&str>| {
            let terms: Vec<&Sensitivity> = first_order
                .sensitivities
                .iter()
                .filter(|s| source.is_none_or(|name| s.source == name))
                .collect();
            linearity_of(ensemble, &first_order, &terms, &draws)
        };
        let mut by_source = BTreeMap::new();
        let mut linearity = BTreeMap::new();
        if let [source] = applied[..] {
            by_source.insert(info.sources[0].clone(), variances_of(ensemble, n_steps));
            linearity.insert(
                info.sources[0].clone(),
                covered(&source).then(|| linearity_in(ensemble, None)),
            );
        } else {
            for &source in &applied {
                let alone = DataUncertainty {
                    seed: request.seed,
                    samples: request.samples,
                    sources: vec![source],
                    attribution: false,
                    convergence: request.convergence,
                };
                let (sub, _) = ReplicaInputs {
                    request: &alone,
                    ..inputs
                }
                .run()?;
                let name = source.name();
                by_source.insert(name.to_string(), variances_of(&sub, n_steps));
                // Judged on the source's own replicas, which the other
                // sources' draws do not move.
                linearity.insert(
                    name.to_string(),
                    covered(&source).then(|| linearity_in(&sub, Some(name))),
                );
            }
        }
        linearity.insert(
            "all".to_string(),
            applied
                .iter()
                .all(covered)
                .then(|| linearity_in(ensemble, None)),
        );
        Ok(Attribution {
            by_source,
            contributors: first_order.contributors,
            linearity,
        })
    }

    /// The report as it stands before any replica: what will be drawn, what
    /// has no uncertainty to draw, and what is held at nominal.
    fn info(&self) -> Result<Info, Box<dyn std::error::Error>> {
        // The shares are exact where the fold's partials are the collapse's
        // own split of each rate: on a dilute or self-shielded collapse, not a
        // tallied rate, and under the flat within-group weight, since under
        // 1/E a nuclide the collapse took dilute has a group a covariance edge
        // cuts split by energy width rather than lethargy.
        let collapsed_flat = !self.inputs.transport()
            && crate::multigroup::within_group_weight()
                == crate::multigroup::Weighting::FlatInEnergy;
        let xs = &self.cross_sections;
        let mut info = Info::from_fold(&xs.coverage, &xs.sigmas, collapsed_flat)?;
        self.report_covariance(&mut info);
        // What is held is listed latest first, so the order of these is the
        // report's own.
        self.report_chain_data(&mut info);
        self.report_splits(&mut info);
        self.report_rates(&mut info);
        self.report_decay_emission(&mut info);
        self.report_composition(&mut info);
        info.add_flux_coverage(&self.flux_coverage);
        let request = self.inputs.request;
        let requested: &[Source] = if request.sources.is_empty() {
            Source::IMPLEMENTED
        } else {
            &request.sources
        };
        info.sources = requested
            .iter()
            .filter(|s| self.inputs.applies(**s))
            .map(|s| s.name().to_string())
            .collect();
        Ok(info)
    }

    /// What the cross-section covariance needed to be drawn from, and whose
    /// it is.
    fn report_covariance(&self, info: &mut Info) {
        let xs = &self.cross_sections;
        let sampler = xs.draw_sampler();
        info.lognormal_not_carried = xs.sampler.lognormal_limits();
        info.cross_material_adjusted = sampler.joint_adjustments();
        // A nuclide perturbed point by point draws every cell of its widened
        // field into the cross sections its flux shapes are solved from, so a
        // repair anywhere in it can move the result, whichever channel the
        // chain reads.
        let repaired = sampler.field_repairs();
        info.covariance_repaired.extend(
            xs.carried
                .iter()
                .filter(|n| repaired.contains_key(*n))
                .cloned(),
        );
        info.covariance_repaired_reactions = sampler
            .reaction_repairs()
            .into_iter()
            .filter(|(name, _)| {
                info.covariance_repaired.contains(name)
                    || info.covariance_repaired_outside_bound.contains(name)
            })
            .collect();
        if let Some(s) = &xs.shielded {
            info.shielding_pointwise = s.pointwise();
            info.shielding_rate_level = s.rate_level().clone();
        }
        (info.covariance_source, info.covariance_warnings) =
            crate::covariance_provenance::provenance(&info.perturbed, |name| {
                let Some(nd) = self.inputs.initial.nuclide_data.get(name) else {
                    return (None, None);
                };
                // A keyword names the library outright; a folder says in its
                // version.json what the converter stamped.
                let library = nd
                    .data_source
                    .as_deref()
                    .filter(|s| yamc_nuclide::storage::url_cache::is_keyword(s))
                    .map(str::to_string)
                    .or_else(|| nd.library.clone());
                let mat = nd
                    .covariance
                    .as_ref()
                    .and_then(|blocks| blocks.iter().map(|b| b.mat).find(|m| *m > 0));
                (library, mat)
            });
    }

    /// The half-lives, decay branchings, decay emission and fission yields:
    /// drawn, without a sigma, or held.
    fn report_chain_data(&self, info: &mut Info) {
        match &self.half_life {
            None => hold(info, "half-life"),
            Some(h) => {
                info.half_lives_perturbed =
                    h.candidates.iter().map(|(n, _, _)| n.clone()).collect();
                info.no_half_life_uncertainty = h.without.clone();
                info.half_life_uncertainty_not_carried = h.not_carried.clone();
            }
        }
        match &self.decay_branching {
            None => hold(info, "decay branching ratio"),
            Some(b) => {
                // A drawn ratio moves the inventory only. The parent's own
                // lines and decay energy per decay stay those of the nominal
                // scheme, so a photon source or dose spread does not cover
                // this coupling.
                if !b.splits.is_empty() {
                    hold(
                        info,
                        "decay emission per branch (line intensities and decay energy \
                         follow the nominal branching)",
                    );
                }
                info.decay_branchings_perturbed =
                    b.splits.iter().map(|t| t.parent.clone()).collect();
                info.no_decay_branching_uncertainty = b.without.clone();
                info.decay_branchings_too_wide = b.too_wide.clone();
                info.decay_branchings_partly_held = b.partly_held.clone();
                info.decay_branchings_sigma_adjusted = b.sigma_adjusted.clone();
            }
        }
        if !self.inputs.wants(Source::DecayEnergy) {
            hold(info, "decay energy");
        }
        match &self.fission_yield {
            None => hold(info, "fission yield"),
            Some(f) => {
                info.fission_yields_perturbed = f.perturbed.clone();
                info.no_fission_yield_uncertainty = f.without.clone();
                info.fission_yield_uncertainty_not_carried = f.not_carried.clone();
                info.fission_yields_mapping_mismatch = f.mapping_mismatch.clone();
            }
        }
        if !self.inputs.wants(Source::DecayPhotonLines) {
            hold(
                info,
                "decay photon line energy and intensity, and continuum normalisation",
            );
        }
    }

    /// The cross sections and the isomeric splits.
    fn report_splits(&self, info: &mut Info) {
        if !self.inputs.wants(Source::CrossSections) {
            hold(info, "activation cross section (MF=33)");
        }
        match self.isomer.report.clone() {
            // Off, or a transport run whose tally scored no intervals: every
            // split is held, stated covariance or not.
            None => hold(
                info,
                "isomeric branching covariance (MF=40), every split held",
            ),
            Some(r) => {
                info.isomer_branchings_perturbed = r.perturbed;
                info.no_isomer_branching_uncertainty = r.without;
                info.isomer_branching_blocks_not_used = r.not_used;
                info.isomer_branching_covariance_repaired = r.repaired;
                info.isomer_branching_lognormal_not_carried = r.lognormal_not_carried;
                info.isomer_production_sigma = r.production_sigma;
            }
        }
    }

    /// The flux, its statistics, and what follows the rates: the damage energy
    /// and the self-shielding.
    fn report_rates(&self, info: &mut Info) {
        let inputs = &self.inputs;
        let xs = &self.cross_sections;
        let tallies = inputs.replica_tallies();
        if let Some(r) = &xs.resonance {
            info.resonance_parameters = r.methods().clone();
        }
        if let Some(t) = tallies {
            info.resonance_parameters = t.resonance_parameters.clone();
        }
        info.flux_response = match (inputs.transport(), tallies) {
            (false, _) => FluxResponseReport::Supplied,
            (true, Some(t)) => FluxResponseReport::ReplicaWeights {
                replicas: t.replicas(),
            },
            (true, None) => FluxResponseReport::Unperturbed,
        };
        if inputs.damage.is_some() {
            self.report_damage(info);
        }
        // On the spectrum path a spectrum without a per-bin sigma, or any
        // spectrum with the source off, is used as given. When only some are,
        // the entry says so, so it never reads as held for a flux that was
        // partly sampled.
        if !inputs.transport() {
            let held = self.flux.iter().filter(|g| g.is_none()).count();
            if held > 0 && held == self.flux.len() {
                hold(info, "flux spectrum");
            } else if held > 0 {
                hold(info, "flux spectrum (spectra without a sigma only)");
            }
        }
        // With the statistical source off, or nothing tallied to draw, the
        // tallied rates are used as they came out of the one transport.
        match inputs.sampled_statistics() {
            Some(st) => info.statistical_rates = st.rates.len(),
            None if inputs.transport() => hold(info, "tallied-rate statistics"),
            None => {}
        }
        // A shielded run's replicas re-solve every flux shape from their own
        // cross sections, so the shielding correction moves with them. What of
        // it stays at nominal is said here.
        if let Some(s) = &xs.shielded {
            if !s.rate_level().is_empty() {
                info.not_perturbed.push(
                    "the cross sections, in the self-shielding mixture total, of nuclides not \
                     perturbed point by point (in shielding_rate_level)"
                        .to_string(),
                );
            }
            if inputs.damage.is_some() {
                info.not_perturbed.push(
                    "self-shielding's response to the cross-section draw in the damage energy, \
                     which reads its draw at the nominal flux shape"
                        .to_string(),
                );
            }
        }
    }

    /// What the replicas do and do not move of the damage energy: per widened
    /// nuclide its [`crate::uncertainty::DamageEnergyCoverage`], weighted over
    /// the spectra by fluence, and what is held in [`Info::not_perturbed`].
    fn report_damage(&self, info: &mut Info) {
        let xs = &self.cross_sections;
        let mut sums: BTreeMap<String, [f64; 3]> = Default::default();
        for (idx, &w) in xs.fluence.iter().enumerate() {
            if w <= 0.0 {
                continue;
            }
            for (name, _, explained, sigma) in xs.draw_sampler().damage_report(idx) {
                let s = sums.entry(name.to_string()).or_default();
                s[0] += w;
                s[1] += w * explained;
                s[2] += w * sigma;
            }
        }
        info.damage_energy = sums
            .into_iter()
            .map(|(name, [w, explained, sigma])| {
                (
                    name,
                    crate::uncertainty::DamageEnergyCoverage {
                        explained: explained / w,
                        sigma: sigma / w,
                    },
                )
            })
            .collect();
        if !self.inputs.wants(Source::CrossSections) {
            info.not_perturbed
                .push("damage energy (MT=444) through the cross sections".to_string());
            return;
        }
        info.not_perturbed.extend([
            "damage energy of transmutation products".to_string(),
            "damage energy's short-range (LB=8) covariance".to_string(),
            "damage energy's share no reaction's deposit reproduces (damage_energy)".to_string(),
        ]);
        let held: Vec<&str> = xs
            .sampled
            .iter()
            .filter(|n| info.damage_energy.contains_key(*n))
            .map(String::as_str)
            .collect();
        if !held.is_empty() {
            info.not_perturbed.push(format!(
                "damage energy over the resonance range of nuclides whose resonance \
                 parameters are sampled ({})",
                held.join(", ")
            ));
        }
    }

    /// The decay energies and photon lines.
    fn report_composition(&self, info: &mut Info) {
        let Some(material) = self.inputs.sampled_ranges() else {
            return;
        };
        let ranges = material.composition_ranges();
        info.composition_ranges = ranges
            .iter()
            .map(|r| (r.key.clone(), (r.low, r.high)))
            .collect();
        info.composition_balance = ranges.first().map(|r| r.balance.clone());
        if let Some(held) = info
            .not_perturbed
            .iter_mut()
            .find(|held| *held == "material composition")
        {
            *held = "material composition not given as a range".to_string();
        }
    }

    fn report_decay_emission(&self, info: &mut Info) {
        let (perturbed, without, not_carried) = self.decay_energy.clone();
        info.decay_energies_perturbed = perturbed;
        info.no_decay_energy_uncertainty = without;
        info.decay_energy_uncertainty_not_carried = not_carried;
        let (perturbed, without, not_carried) = self.decay_photons.clone();
        info.decay_photon_spectra_folded = perturbed
            .iter()
            .filter_map(|name| {
                let nuclide = self.inputs.chain.get(name)?;
                let folded = crate::uncertainty::folded_photon_spectra(nuclide);
                (!folded.is_empty()).then(|| (name.clone(), folded))
            })
            .collect();
        info.decay_photon_lines_perturbed = perturbed;
        info.no_decay_photon_line_uncertainty = without;
        info.decay_photon_line_uncertainty_not_carried = not_carried;
    }
}

/// Name `what` first among what the run holds at nominal.
fn hold(info: &mut Info, what: &str) {
    info.not_perturbed.insert(0, what.to_string());
}

/// What one replica drew that every spectrum reads.
struct Draws<'p> {
    replica: u64,
    /// The transport's replica tallies this replica is solved from.
    tallies: Option<&'p ReplicaTallied>,
    cross_sections: Draw,
    resonance: Option<Arc<ReplicaShifts>>,
    moved: Option<Moved>,
    isomer: Option<IsomerDraw>,
    tallied: Option<TalliedDraw>,
    edits: ChainEdits,
}

/// A transport run's rates as one replica drew them.
struct TalliedDraw {
    rates: ReactionRates,
    /// The chain with the branching of this replica's partials.
    chain: Arc<HashMap<String, ChainNuclide>>,
    /// For the MF=40 draw, every list folded from this replica's partials,
    /// and the stated productions under its own flux.
    folds: Option<ListFolds>,
    curves: Option<StatedCurves>,
}

/// What one replica produces, and nothing else.
///
/// Held rather than written into the driver's counters as it goes, so a
/// replica reads only shared read-only state and the merge order is the
/// driver's to fix.
#[derive(Default)]
struct ReplicaOutcome {
    /// This replica's inventory at each schedule step.
    densities: Vec<HashMap<String, f64>>,
    /// Cross-section rate draws this replica made, and those floored at zero.
    rates_sampled: usize,
    rates_floored: usize,
    /// Cross-section grid values a shielded replica's draw took below zero
    /// and floored ([`crate::shielded_replicas`]).
    cross_section_points_floored: usize,
    /// What this replica's flux draws add to the plan's own coverage: the bins
    /// sampled and the lognormals not carried. The spectrum counts are the
    /// plan's, and stay zero here.
    flux: FluxCoverage,
    /// The half-lives this replica was solved with, for the nuclides whose
    /// half-life was perturbed; empty when none were.
    half_lives: HashMap<String, f64>,
    /// The composition this replica started from, when it was perturbed.
    start: Option<HashMap<String, f64>>,
    /// Decay-branching draws made, and those clamped to `[0, T]`.
    decay_branchings_sampled: usize,
    decay_branchings_floored: usize,
    /// Statistically drawn rates that came out negative and were floored.
    statistical_floored: usize,
    /// The stated productions scaled back to the drawn total.
    isomer_branchings_clipped: Clipped,
    /// Per spectrum, the damage-energy rate over the nominal one of each
    /// nuclide of the starting composition, when damage was asked for.
    damage: Vec<HashMap<String, f64>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    const HOUR: f64 = 3600.0;
    const ATOMS: f64 = 1.0e-3;

    /// A nuclide that decays with `half_life` hours and a 10% sigma on it,
    /// or a stable one.
    fn nuclide(name: &str, half_life: Option<f64>) -> (String, ChainNuclide) {
        let seconds = half_life.map(|t| t * HOUR);
        let nuclide = ChainNuclide {
            name: name.to_string(),
            half_life: seconds,
            half_life_uncertainty: seconds.map(|t| 0.1 * t),
            decay_energy: 0.0,
            decay_energy_uncertainty: None,
            decay_energy_components: Default::default(),
            decay_evaluated: true,
            decays: seconds
                .map(|_| yani::ChainReaction {
                    kind: "beta-".to_string(),
                    target: Some("Fe56".to_string()),
                    branching: 1.0,
                    q_value: None,
                    branching_uncertainty: None,
                    evaluated_branching: None,
                    multiplicity: None,
                })
                .into_iter()
                .collect(),
            reactions: Vec::new().into(),
            fission_yields: None,
            sources: Default::default(),
            excitation_energy: None,
            level_index: None,
        };
        (name.to_string(), nuclide)
    }

    /// Mn56 cooled for five hours, planned under `request`, and handed to
    /// `check`.
    fn with_plan(request: DataUncertainty, check: impl Fn(&ReplicaPlan<'_>)) {
        let mut initial = Material::new(
            HashMap::from([("Mn56".to_string(), ATOMS)]),
            "atom",
            "sum",
            None,
        )
        .unwrap();
        initial.volume = Some(1.0);
        let chain = Arc::new(HashMap::from([
            nuclide("Mn56", Some(2.5789)),
            nuclide("Fe56", None),
        ]));
        let (lists, cross, partials) = Default::default();
        let plan = ReplicaPlan::new(ReplicaInputs {
            initial: &initial,
            spectra: &[],
            steps: &[TransmuteStep {
                dt: 5.0 * HOUR,
                irradiation: None,
            }],
            per_spectrum: &[],
            draw_spectrum: &[],
            composition: &[],
            chain: &chain,
            parts: Default::default(),
            stepper: &ForwardEulerStepper,
            request: &request,
            shielding: None,
            lists: &lists,
            isomer: None,
            statistical: None,
            transport_isomer: None,
            cross: &cross,
            damage: None,
            partials: &partials,
            ranged: None,
        })
        .expect("plan");
        check(&plan);
    }

    fn request(source: Source) -> DataUncertainty {
        DataUncertainty {
            seed: 4,
            samples: Some(8),
            sources: vec![source],
            ..Default::default()
        }
    }

    /// One replica on its own is the decay law at the half-life it drew, and
    /// the ensemble holds the same replica at its index.
    #[test]
    fn a_replica_is_its_own_draw_solved() {
        with_plan(request(Source::HalfLife), |plan| {
            let mut info = plan.info().unwrap();
            let mut ensemble = plan.ensemble();
            assert!(!plan.moves_no_inventory());
            plan.sample(&mut ensemble, &mut info).unwrap();
            let rows = ensemble.inventories_at(0);
            assert_eq!(rows.len(), 8);
            for (replica, row) in rows.iter().enumerate() {
                let one = plan.solve(replica as u64, None).unwrap();
                let half_life = one.half_lives["Mn56"];
                let left = one.densities[0]["Mn56"];
                let expected = ATOMS * (-(2f64.ln()) * 5.0 * HOUR / half_life).exp();
                assert!((left / expected - 1.0).abs() < 1.0e-9, "{left} {expected}");
                assert_eq!(left.to_bits(), row["Mn56"].to_bits());
            }
            assert_ne!(rows[0]["Mn56"], rows[1]["Mn56"]);
        });
    }

    /// The report is complete before any replica is solved, and a plan with
    /// nothing to draw says that it moves nothing.
    #[test]
    fn a_plan_reports_what_it_holds() {
        with_plan(request(Source::HalfLife), |plan| {
            let info = plan.info().unwrap();
            assert_eq!(info.sources, ["half_life"]);
            assert!(info.half_lives_perturbed.contains("Mn56"));
            assert!(!info.not_perturbed.iter().any(|h| h == "half-life"));
            assert!(info.not_perturbed.iter().any(|h| h == "fission yield"));
        });
        with_plan(request(Source::FissionYield), |plan| {
            assert!(plan.moves_no_inventory());
            let info = plan.info().unwrap();
            assert!(info.not_perturbed.iter().any(|h| h == "half-life"));
        });
    }
}
