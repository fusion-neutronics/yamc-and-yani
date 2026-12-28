//! Windows from forward importances: the pass that credits scores to window
//! bins, and the windows its importances give.
//!
//! [`Model::importance_windows`] runs the pass in stages: what each tally
//! bin's score counts for ([`Credits`]), then one or more transports pooled
//! ([`Stages`]). [`Model::windows_from_importance`] reads the pooled tally
//! ([`ImportanceField`]) and builds the windows.

use super::*;
use crate::forward_importance::{ImportanceBins, ImportanceRequest};
use crate::variance_reduction::{
    DirectionLobe, VarianceReduction, WeightWindowBounds, WeightWindowGeneratorDeGVR,
};
use crate::ww_diagnose::TallyEstimate;
use std::ops::Range;
use yamc_tallies::importance::{ImportanceTally, DIRECTION_SUMS, SLOTS};
use yamc_tallies::{ConvergenceMetric, ConvergenceTarget, Tally};

/// The flux-based windows an importance pass starts from and is matched to.
#[derive(Clone, Copy)]
pub(super) struct FluxWindows<'a> {
    pub(super) generator: &'a WeightWindowGeneratorDeGVR,
    /// Each particle's windows of one group.
    pub(super) single: &'a [WeightWindowBounds],
    /// Each particle's windows in the groups the importance is estimated in.
    pub(super) grouped: &'a [WeightWindowBounds],
    /// The source particles the windows are scaled to.
    pub(super) births: &'a [yamc_particle::particle::Particle],
}

/// What [`Model::importance_windows`] made.
pub(super) struct ImportanceWindows {
    /// The windows, or the flux-based ones when no importance was resolved.
    pub(super) built: FromImportance,
    pub(super) pass: DeGVRPass,
    /// The names of the tallies the pass credited; empty when it credited the
    /// flux.
    pub(super) credited: Vec<String>,
    /// The model's tallies the pass never scored, so did not credit.
    pub(super) unreached: Vec<String>,
    /// The model's tallies as the pass estimated them, pooled over its
    /// sub-passes; empty when it ran none of them.
    pub(super) estimates: Vec<TallyEstimate>,
    /// Whether the plan's tally means (the probe's) weighed the scores, in
    /// place of a first sub-pass measuring them.
    pub(super) means_from_plan: bool,
}

/// The windows [`Model::windows_from_importance`] builds from an importance
/// tally, with what it did to them.
pub(super) struct FromImportance {
    pub(super) windows: Vec<WeightWindowBounds>,
    /// The factor they were scaled to the source by.
    pub(super) scale: Option<f64>,
    /// Per particle, the share of its window bins whose window came from an
    /// importance rather than from the weight that entered it.
    pub(super) known_share: Vec<f64>,
    /// Per particle, the windows lowered as isolated peaks and raised as
    /// isolated troughs (see `WeightWindowBounds::clamp_isolated_windows`).
    pub(super) peaks_lowered: Vec<usize>,
    pub(super) troughs_raised: Vec<usize>,
    /// Per particle, the flux-based windows raised to the lowest window an
    /// importance set in their group (see `raise_unresolved_windows`).
    pub(super) unresolved_raised: Vec<usize>,
    /// Per particle, what the pass credited to each window bin. Empty when
    /// no importance was resolved.
    pub(super) credit: Vec<BinCredit>,
}

impl FromImportance {
    /// `grouped` as they are, for a pass that resolved no importance (a short
    /// generation, or targets no particle reached): `known_share` 0 says so,
    /// and `windows.diagnose()` notes it.
    fn unresolved(grouped: &[WeightWindowBounds]) -> Self {
        let n = grouped.len();
        Self {
            windows: grouped.to_vec(),
            scale: None,
            known_share: vec![0.0; n],
            peaks_lowered: vec![0; n],
            troughs_raised: vec![0; n],
            unresolved_raised: vec![0; n],
            credit: Vec::new(),
        }
    }

    /// Whether any window came from an importance.
    pub(super) fn resolved(&self) -> bool {
        self.known_share.iter().any(|&s| s != 0.0)
    }
}

/// How a generation's importance pass runs (see `Model::importance_windows`).
/// The default is one stage under the flux windows for the pass's budget.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct ImportancePlan<'a> {
    /// Windows the pass refines under from the start (an adapted mesh's
    /// probe's), in place of exploring under the flux windows.
    pub(super) guide: Option<&'a [crate::variance_reduction::WeightWindowBounds]>,
    /// With a guide: the guide's windows stand in for the flux passes on
    /// this mesh, which are then not run.
    pub(super) guide_only: bool,
    /// Without a guide: explore under the flux windows for this share of the
    /// pass's time, then refine under windows from the importance found.
    pub(super) explore: Option<f64>,
    /// A refining stage stops once every credited tally's bins reach this
    /// relative error.
    pub(super) target: Option<f64>,
    /// The first refining stage runs this long (seconds) whatever the
    /// tallies' error; the windows are then rebuilt from what it found and a
    /// second stage stops on `target`.
    pub(super) floor_secs: Option<f64>,
    /// With `guide_only`: the pass's time limit (seconds), within the
    /// generation's.
    pub(super) cap_secs: Option<f64>,
    /// The model's tallies as an earlier pass estimated them (an adapted
    /// mesh's probe's importance pass): when they cover every tally, their
    /// means weigh the scores, and no first sub-pass measures them.
    pub(super) tally_means: Option<&'a [crate::ww_diagnose::TallyEstimate]>,
    /// Blend every window the pass runs under between voxel centres (see
    /// [`crate::variance_reduction::WeightWindowBounds::interpolated`]): a
    /// density ramp's, whose windows fall by decades across a shield's voxel.
    pub(super) blend: bool,
    /// Keep the guide's window in every bin the pass leaves without an
    /// importance, rather than one from the weight that entered it raised
    /// to the lowest an importance set: a density ramp's guide is the
    /// windows of the density before, the best there is where this one
    /// resolves nothing.
    pub(super) keep_guide: bool,
}

/// What an importance pass credited to each bin of one particle's windows,
/// summed over the bin's fine bins.
pub(super) struct BinCredit {
    /// The score that passed through the bin: flux times importance there,
    /// so where the response flows.
    pub(super) score: Vec<f64>,
    /// The bin's entries that went on to score: its importance is good to
    /// about one over the square root of this.
    pub(super) scored: Vec<u64>,
}

/// The importance pass's time limit when a guide stands in for the flux
/// passes and neither the generation nor the plan sets one (the pass
/// otherwise stops on its tallies' target).
pub(super) const GUIDE_ONLY_CAP_SECS: f64 = 600.0;

/// The share of an importance pass's budget spent first measuring the mean of
/// each bin of the model's tallies, whose inverse weighs the bin's scores in
/// the rest (see `Model::importance_windows`).
const IMPORTANCE_TALLY_MEAN_SHARE: f64 = 0.25;

/// The relative error a tally bin's mean must be measured to, before an
/// importance pass, for one over it to weigh the bin's scores (see
/// `Model::importance_windows`). A bin measured worse counts as the least
/// mean measured that well: on a 5 m aluminium rod the far bins' means came
/// out up to 1e15 too low, at relative errors near 1, and the windows aimed
/// almost all the importance at them.
const IMPORTANCE_CREDIT_MAX_RELATIVE_ERROR: f64 = 0.5;

/// The relative error at which measuring the tally bins' means stops, within
/// [`IMPORTANCE_TALLY_MEAN_SHARE`] of the budget (95% of the scored bins, as
/// [`yamc_tallies::ConvergenceMetric::BinRelativeError`] counts them). Behind
/// the steel and water layers of the benchmark suite, stopping there cut an
/// adapted mesh's probe's measuring from 9.7 s to 2.7 s and the generation's
/// CPU time by a quarter, for the same figure of merit; a tally whose bins
/// never get there (a 3,204-bin flux map of a labyrinth) is measured for the
/// whole share.
const IMPORTANCE_TALLY_MEAN_RELATIVE_ERROR: f64 = 0.2;

/// A pass's budget: `cap` seconds, or `settings`' particles alone.
struct Budget<'a> {
    settings: &'a TransportSettings,
    cap: f64,
}

impl Budget<'_> {
    /// A generation bounded by particles alone runs every stage to its share
    /// of them, and no stage on time: then a fixed seed gives the same
    /// windows on any machine at any load. Otherwise the stages run within
    /// `cap`.
    fn by_particles(&self) -> bool {
        self.settings.total_particles.is_some() && self.settings.max_runtime.is_none()
    }

    fn share(&self, share: f64) -> TransportSettings {
        let mut s = self.settings.clone();
        if self.by_particles() {
            s.total_particles = share_of(s.total_particles, share);
        } else {
            let t = share * self.cap;
            s.max_runtime = Some(s.max_runtime.map_or(t, |m| m.min(t)));
        }
        s
    }
}

/// `share` of `particles`, at least one.
fn share_of(particles: Option<usize>, share: f64) -> Option<usize> {
    particles.map(|n| ((n as f64 * share).ceil() as usize).max(1))
}

/// A tally's bin means and their standard deviations.
type BinMeans = (Vec<f64>, Vec<f64>);

/// What each score of an importance pass counts for.
struct Credits {
    /// Per tally the pass runs, its importance slot and each bin's weight.
    weights: Vec<Option<(usize, Vec<f64>)>>,
    /// The model's tallies credited, by index; empty when the pass credits
    /// the flux in the window mesh.
    tallies: Vec<usize>,
    /// The names of the credited tallies, and of those never scored.
    credited: Vec<String>,
    unreached: Vec<String>,
    /// The share of the budget left for the pass itself.
    share: f64,
    /// The sub-pass that measured the tallies' means, if one ran.
    means_pass: Option<DeGVRPass>,
    means_from_plan: bool,
    estimates: Vec<TallyEstimate>,
}

impl Credits {
    /// Each particle's flux weighed by its inverse, as `single` estimates it.
    fn of_flux(single: &[WeightWindowBounds]) -> Self {
        let weights = single
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let weights = w
                    .lower_bounds
                    .iter()
                    .map(|&l| if l > 0.0 { 1.0 / l } else { 0.0 })
                    .collect();
                Some((i.min(SLOTS - 1), weights))
            })
            .collect();
        Self {
            weights,
            tallies: Vec::new(),
            credited: Vec::new(),
            unreached: Vec::new(),
            share: 1.0,
            means_pass: None,
            means_from_plan: false,
            estimates: Vec::new(),
        }
    }
}

/// The weight of each of a tally's bins: one over its mean, as measured to
/// standard deviations `sd`.
///
/// The least mean measured to [`IMPORTANCE_CREDIT_MAX_RELATIVE_ERROR`] (else
/// the least scored at all) is a floor. A bin measured worse, or left
/// unscored, counts as that: its mean is mostly a few lucky histories and
/// often far too low, and one over it would outweigh every measured bin's
/// credit. All zero for a tally that never scored.
fn credit_weights(tally: &Tally, mean: Vec<f64>, sd: Vec<f64>) -> Vec<f64> {
    let mean = summed_over_emitters(tally, mean);
    let var = summed_over_emitters(tally, sd.iter().map(|s| s * s).collect());
    inverse_means(&mean, &var)
}

/// [`credit_weights`] from each bin's mean and its variance.
fn inverse_means(mean: &[f64], var: &[f64]) -> Vec<f64> {
    let scored = |m: f64| m > 0.0 && m.is_finite();
    let least = |measured: bool| {
        mean.iter()
            .zip(var)
            .filter(|&(&m, &v)| {
                scored(m) && (!measured || v.sqrt() <= IMPORTANCE_CREDIT_MAX_RELATIVE_ERROR * m)
            })
            .map(|(&m, _)| m)
            .fold(f64::INFINITY, f64::min)
    };
    let floor = Some(least(true))
        .filter(|f| f.is_finite())
        .unwrap_or_else(|| least(false));
    mean.iter()
        .map(|&m| {
            if !floor.is_finite() {
                0.0
            } else if scored(m) {
                1.0 / m.max(floor)
            } else {
                1.0 / floor
            }
        })
        .collect()
}

/// The transports of an importance pass so far, pooled.
#[derive(Default)]
struct Stages {
    histories: u64,
    seconds: f64,
    last: Option<DeGVRPass>,
    tally: Option<ImportanceTally>,
}

/// `windows` for a pass to run under, on the grid (see
/// `Model::scaled_for_a_pass`), blended between voxel centres if `blend`.
fn pass_windows(windows: Vec<WeightWindowBounds>, blend: bool) -> Vec<VarianceReduction> {
    windows
        .into_iter()
        .map(|mut w| {
            w.interpolated |= blend;
            VarianceReduction::WeightWindowBounds(Box::new(Model::snapped_for_a_pass(w)))
        })
        .collect()
}

/// `grouped` scaled to the source together, by the first's factor.
fn scaled_together(flux: &FluxWindows<'_>) -> Vec<WeightWindowBounds> {
    let mut windows = flux.grouped.to_vec();
    if let Some(f) = windows[0].normalise_at_births(flux.births) {
        for w in &mut windows[1..] {
            w.scale(f);
        }
    }
    windows
}

/// The bins the importance is estimated in, one field per particle, checked
/// against the windows the pass runs under.
fn importance_bins(
    flux: &FluxWindows<'_>,
    groups: &[Option<Vec<f64>>],
) -> Result<ImportanceBins, String> {
    let nv = flux.generator.mesh.num_voxels();
    let mut templates = Vec::with_capacity(groups.len());
    for ((single, grouped), bins) in flux.single.iter().zip(flux.grouped).zip(groups) {
        let nb = bins
            .as_ref()
            .map_or(1, |b| b.len().saturating_sub(1).max(1))
            * nv;
        if grouped.lower_bounds.len() != nb {
            return Err(format!(
                "importance windows: the {:?} flux windows have {} bins, the importance {nb}",
                grouped.particle,
                grouped.lower_bounds.len(),
            ));
        }
        templates.push(WeightWindowBounds {
            energy_bins: bins.clone(),
            lower_bounds: vec![0.0; nb],
            upper_bounds: vec![1.0; nb],
            ..single.clone()
        });
    }
    ImportanceBins::new(templates)
}

impl Model {
    /// The groups `particle`'s importance is estimated in with an automatic
    /// grouping: a coarse set with the tallies' energy edges.
    pub(super) fn importance_energy_groups(
        &self,
        particle: yamc_particle::ParticleType,
    ) -> Vec<f64> {
        WeightWindowGeneratorDeGVR::with_kept_edges(
            WeightWindowGeneratorDeGVR::importance_energy_bins(particle),
            &self.tally_energy_edges(particle),
        )
    }

    /// Windows from forward importances (`generator.importance`).
    ///
    /// One pass at full density, under `grouped`, each particle's flux-based
    /// windows in the groups the importance is estimated in, credits scores
    /// to the window bins the scoring track and its ancestors entered:
    ///
    /// - With tallies, the model's own: every score, weighted by the inverse
    ///   of its bin's mean from a first, shorter pass under the same windows.
    ///   Every bin of every tally then counts for the same relative error,
    ///   the objective FW-CADIS sets for a set of tallies, with their cells or
    ///   mesh, energy bins and responses.
    /// - Without, each particle's flux in the window mesh, weighted by the
    ///   inverse of the voxel's flux as `single` (its windows of one group)
    ///   estimates it: every voxel to the same relative error.
    ///
    /// A bin's importance is the credited score over the weight that entered
    /// it, and its window the inverse; a coupled run's photons count toward
    /// the neutrons that made them. The groups are the generator's
    /// `energy_bins`, or with an automatic grouping a coarse set with the
    /// tallies' energy edges, merged from the lowest energy up while the
    /// windows of the merged groups agree within `ratio` wherever their
    /// importance is known. Bins entered fewer than
    /// [`IMPORTANCE_MIN_ENTRIES`] times keep their `grouped` window, but no
    /// lower than the lowest window an importance set in their group. All
    /// particles' windows share one scale, matched to `grouped` where the
    /// importance is known and then to the source. The passes run at most
    /// `cap` seconds in all. Returns the windows, their source scale, the
    /// pass and the names of the tallies credited (empty for the flux).
    ///
    /// The pass runs under windows in the importance's groups, not of one
    /// group, so that each group reaches as deep as its own flux: in iron,
    /// windows of one group follow the total flux, never send neutrons above
    /// 1 MeV deep, and leave their importance there unknown.
    pub(super) fn importance_windows(
        &self,
        flux: &FluxWindows<'_>,
        settings: &TransportSettings,
        targets: &[ConvergenceTarget],
        cap: f64,
        plan: &ImportancePlan<'_>,
    ) -> Result<ImportanceWindows, String> {
        let generator = flux.generator;
        let groups: Vec<Option<Vec<f64>>> = generator
            .particles
            .iter()
            .map(|&p| {
                if generator.auto_energy_groups {
                    Some(self.importance_energy_groups(p))
                } else {
                    generator.energy_bins.clone()
                }
            })
            .collect();
        let bins = importance_bins(flux, &groups)?;
        let start = pass_windows(scaled_together(flux), plan.blend);
        let budget = Budget {
            settings,
            cap: cap.max(1.0),
        };
        let mut credits = self.importance_credits(flux, &budget, &start, plan)?;
        let made = |built, pass, credits: Credits| ImportanceWindows {
            built,
            pass,
            credited: credits.credited,
            unreached: credits.unreached,
            estimates: credits.estimates,
            means_from_plan: credits.means_from_plan,
        };
        if plan.guide_only && credits.tallies.is_empty() && !credits.unreached.is_empty() {
            // No tally scored at all, under a guide that stands in for the
            // flux passes: `single` then holds no flux (one window
            // everywhere), so crediting the flux would weigh every voxel
            // alike and flatten the windows. Keep the guide's, as a
            // generation that resolved nothing keeps its flux-based ones.
            let pass = credits.means_pass.take().unwrap_or_else(DeGVRPass::not_run);
            return Ok(made(
                FromImportance::unresolved(flux.grouped),
                pass,
                credits,
            ));
        }
        let (mut pass, tally) =
            self.run_importance_stages(flux, &bins, &budget, start, targets, plan, &mut credits)?;
        // The run that measured the tally means is part of the pass: its
        // histories and time count in the report (17% of a density ramp
        // step's budget on the full-density tokamak benchmark).
        if let Some(m) = &credits.means_pass {
            pass.n_histories += m.n_histories;
            pass.transport_secs += m.transport_secs;
        }
        let built = self
            .windows_from_importance(flux, &bins, &tally, plan.keep_guide)?
            .unwrap_or_else(|| FromImportance::unresolved(flux.grouped));
        Ok(made(built, pass, credits))
    }

    /// What each score of the pass counts for: the model's tallies', each by
    /// the inverse of its bin's mean, or the flux's without tallies or when
    /// none of them scores.
    fn importance_credits(
        &self,
        flux: &FluxWindows<'_>,
        budget: &Budget<'_>,
        start: &[VarianceReduction],
        plan: &ImportancePlan<'_>,
    ) -> Result<Credits, String> {
        let mut credits = Credits::of_flux(flux.single);
        let Some(fresh) = self.fresh_tallies() else {
            return Ok(credits);
        };
        let name = |i: usize| {
            let name = self.tallies[i].name.clone();
            name.unwrap_or_else(|| format!("tally {i}"))
        };
        // One tally of one bin (its emitters aside, whose bins share their
        // summed mean): every score would be weighed by the same constant,
        // which the windows' scaling removes, so no budget goes on measuring
        // it.
        if let [t] = self.tallies.as_slice()
            && t.num_bins() == t.num_parent_nuclide_bins().max(1)
        {
            credits.weights = vec![Some((0, vec![1.0; t.num_bins()]))];
            credits.credited.push(name(0));
            credits.tallies.push(0);
            return Ok(credits);
        }
        let means = match self.planned_tally_means(plan) {
            Some(means) => {
                credits.means_from_plan = true;
                Self::pool_estimates(
                    &mut credits.estimates,
                    plan.tally_means.unwrap_or_default().to_vec(),
                );
                means
            }
            None => self.measure_tally_means(fresh, budget, start, &mut credits)?,
        };
        let weights: Vec<Vec<f64>> = self
            .tallies
            .iter()
            .zip(means)
            .map(|(t, (mean, sd))| credit_weights(t, mean, sd))
            .collect();
        // A tally never scored has no weights, so nothing it would score is
        // credited: the windows do not aim at it.
        let (reached, unreached): (Vec<usize>, Vec<usize>) =
            (0..weights.len()).partition(|&i| weights[i].iter().any(|&x| x > 0.0));
        credits.unreached = unreached.into_iter().map(name).collect();
        if !reached.is_empty() {
            credits.weights = weights.into_iter().map(|w| Some((0, w))).collect();
            credits.credited = reached.iter().map(|&i| name(i)).collect();
            credits.tallies = reached;
            credits.share = 1.0 - IMPORTANCE_TALLY_MEAN_SHARE;
        }
        Ok(credits)
    }

    /// The mean and standard deviation of each tally's bins as an earlier
    /// pass measured them, when that covers every tally.
    fn planned_tally_means(&self, plan: &ImportancePlan<'_>) -> Option<Vec<BinMeans>> {
        let estimates = plan.tally_means?;
        self.tallies
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let label = Self::tally_label(i, t);
                estimates
                    .iter()
                    .find(|e| e.tally == label && e.mean.len() == t.num_bins())
                    .map(|e| (e.mean.clone(), e.standard_deviation.clone()))
            })
            .collect()
    }

    /// Up to a quarter of the budget measures each bin of `tallies` under the
    /// windows the pass `start`s with; the rest credits the scores by the
    /// inverse. The means only weigh the scores, so the measuring stops once
    /// they are good to a fifth.
    fn measure_tally_means(
        &self,
        tallies: Vec<Arc<Tally>>,
        budget: &Budget<'_>,
        start: &[VarianceReduction],
        credits: &mut Credits,
    ) -> Result<Vec<BinMeans>, String> {
        let mut pass = self.scaled_density_copy(1.0)?;
        pass.tallies = tallies;
        pass.convergence_targets = vec![ConvergenceTarget::new(
            ConvergenceMetric::BinRelativeError,
            IMPORTANCE_TALLY_MEAN_RELATIVE_ERROR,
        )];
        pass.variance_reduction = start.to_vec();
        pass.simulate_transport(&budget.share(IMPORTANCE_TALLY_MEAN_SHARE))?;
        credits.means_pass = Some(DeGVRPass::of(&pass)?);
        Self::pool_estimates(&mut credits.estimates, Self::tally_estimates(&pass.tallies));
        Ok(pass
            .tallies
            .iter()
            .map(|t| (t.get_mean(), t.get_standard_deviation()))
            .collect())
    }

    /// The credited tallies' convergence to `target`, which a refining stage
    /// stops on: one target over every tally when all are credited, else one
    /// per credited tally, by its name or id (one with neither is not
    /// watched).
    fn credited_targets(&self, credited: &[usize], target: f64) -> Vec<ConvergenceTarget> {
        let target = || ConvergenceTarget::new(ConvergenceMetric::BinRelativeError, target);
        if credited.len() == self.tallies.len() {
            return vec![target()];
        }
        credited
            .iter()
            .filter_map(|&i| {
                let t = &self.tallies[i];
                match (&t.name, t.tally_id) {
                    (Some(name), _) => Some(target().for_name(name.clone())),
                    (None, Some(id)) => Some(target().for_id(id)),
                    (None, None) => None,
                }
            })
            .collect()
    }

    /// The pass's transports, pooled: one under the windows it `start`s with,
    /// or with a plan to refine, a stage exploring under those (or none, with
    /// a guide) and then one or two under windows from the importance found
    /// so far (or the guide's).
    #[allow(clippy::too_many_arguments)]
    fn run_importance_stages(
        &self,
        flux: &FluxWindows<'_>,
        bins: &ImportanceBins,
        budget: &Budget<'_>,
        start: Vec<VarianceReduction>,
        targets: &[ConvergenceTarget],
        plan: &ImportancePlan<'_>,
        credits: &mut Credits,
    ) -> Result<(DeGVRPass, ImportanceTally), String> {
        let request = ImportanceRequest {
            direction_bins: bins.n_bins(),
            bins: bins.clone(),
            credit: std::mem::take(&mut credits.weights),
        };
        // A pass that credits the flux stops on its relative error; one that
        // credits tallies runs out its budget unless it refines to a target.
        let flux_targets = if credits.tallies.is_empty() {
            targets.to_vec()
        } else {
            Vec::new()
        };
        let settings = budget.share(credits.share);
        let credited = credits.tallies.clone();
        let mut stages = Stages::default();
        let mut run = |stages: &mut Stages,
                       windows: &[VarianceReduction],
                       targets,
                       settings: &TransportSettings| {
            self.run_importance_stage(flux, &request, windows, targets, settings, credits, stages)
        };
        if plan.guide.is_none() && plan.explore.is_none() {
            run(&mut stages, &start, flux_targets, &settings)?;
            return stages.pooled();
        }
        let refined = |stages: &Stages| -> Result<Option<Vec<VarianceReduction>>, String> {
            let tally = stages.tally.as_ref().expect("pooled after a stage");
            let built = self.windows_from_importance(flux, bins, tally, plan.keep_guide)?;
            Ok(built.map(|b| pass_windows(b.windows, plan.blend)))
        };
        let total = settings.max_runtime.unwrap_or(budget.cap);
        let started = std::time::Instant::now();
        let mut windows = match plan.guide {
            Some(g) => pass_windows(g.to_vec(), plan.blend),
            None => start,
        };
        let stop_targets = match plan.target {
            Some(r) if !credited.is_empty() => self.credited_targets(&credited, r),
            _ => flux_targets.clone(),
        };
        if let (None, Some(share)) = (plan.guide, plan.explore) {
            let mut s = settings.clone();
            if !budget.by_particles() {
                s.max_runtime = Some(total * share);
            }
            // A particle budget is the whole pass's: the stages share it.
            s.total_particles = share_of(s.total_particles, share);
            run(&mut stages, &windows, flux_targets, &s)?;
            if let Some(w) = refined(&stages)? {
                windows = w;
            }
        }
        // With a floor, the first refining stage runs that long whatever the
        // tallies' error, then the windows are rebuilt and a second stage
        // stops on the targets.
        let floor = plan.floor_secs.filter(|_| !stop_targets.is_empty());
        let refinements = if floor.is_some() { 2 } else { 1 };
        for r in 0..refinements {
            let left = (total - started.elapsed().as_secs_f64()).max(1.0);
            let floor = floor.filter(|_| r == 0);
            let mut s = settings.clone();
            if !budget.by_particles() {
                s.max_runtime = Some(match floor {
                    Some(f) => f.min(left),
                    None => left / (refinements - r) as f64,
                });
            }
            s.total_particles = s.total_particles.map(|n| {
                ((n as u64).saturating_sub(stages.histories) as usize / (refinements - r)).max(1)
            });
            let targets = if floor.is_some() {
                Vec::new()
            } else {
                stop_targets.clone()
            };
            run(&mut stages, &windows, targets, &s)?;
            if r + 1 < refinements
                && let Some(w) = refined(&stages)?
            {
                windows = w;
            }
        }
        stages.pooled()
    }

    /// One transport of an importance pass at full density under `windows`,
    /// of the model's tallies when the pass credits them and else of the
    /// flux, pooled into `stages`.
    #[allow(clippy::too_many_arguments)]
    fn run_importance_stage(
        &self,
        flux: &FluxWindows<'_>,
        request: &ImportanceRequest,
        windows: &[VarianceReduction],
        targets: Vec<ConvergenceTarget>,
        settings: &TransportSettings,
        credits: &mut Credits,
        stages: &mut Stages,
    ) -> Result<(), String> {
        let mut pass = self.scaled_density_copy(1.0)?;
        pass.tallies = if credits.tallies.is_empty() {
            let one = flux.generator.with_energy_bins(None);
            Self::degvr_flux_tallies(flux.generator, &vec![one; flux.generator.particles.len()])?
        } else {
            self.fresh_tallies().ok_or("tallies could not be copied")?
        };
        pass.convergence_targets = targets;
        pass.variance_reduction = windows.to_vec();
        pass.importance_estimation = Some(request.clone());
        pass.simulate_transport(settings)?;
        if !credits.tallies.is_empty() {
            Self::pool_estimates(&mut credits.estimates, Self::tally_estimates(&pass.tallies));
        }
        let report = DeGVRPass::of(&pass)?;
        let tally = pass
            .last_importance
            .take()
            .ok_or("the importance pass kept no importances")?;
        stages.histories += report.n_histories;
        stages.seconds += report.transport_secs;
        stages.last = Some(report);
        match stages.tally.as_mut() {
            Some(t) => t.merge(&tally),
            None => stages.tally = Some(tally),
        }
        Ok(())
    }

    /// The windows an importance tally gives (see [`Self::importance_windows`]),
    /// or `None` when it resolved no importance. With `keep_guide`, the bins
    /// it leaves without an importance keep their `grouped` window (see
    /// [`ImportancePlan::keep_guide`]).
    fn windows_from_importance(
        &self,
        flux: &FluxWindows<'_>,
        bins: &ImportanceBins,
        tally: &ImportanceTally,
        keep_guide: bool,
    ) -> Result<Option<FromImportance>, String> {
        let generator = flux.generator;
        let mut fields = Vec::with_capacity(generator.particles.len());
        for (&particle, grouped) in generator.particles.iter().zip(flux.grouped) {
            let (field, offset) = bins
                .field(particle)
                .ok_or("the importance bins lost a particle")?;
            fields.push(ImportanceField {
                tally,
                grouped,
                energy_bins: field.energy_bins.as_deref(),
                groups: field.n_groups(),
                offset,
                shape: generator.mesh.shape(),
                nv: generator.mesh.num_voxels(),
            });
        }
        // One scale for every particle, from the first's bins where the
        // importance is known: matched there to its flux-based windows.
        let Some(k) = fields[0].scale() else {
            return Ok(None);
        };
        let mut out = FromImportance::unresolved(&[]);
        for ((field, single), &particle) in fields.iter().zip(flux.single).zip(&generator.particles)
        {
            let groups: Vec<Range<usize>> = if generator.auto_energy_groups {
                field.merged_groups(k, generator.ratio, &self.tally_energy_edges(particle))
            } else {
                (0..field.groups).map(|g| g..g + 1).collect()
            };
            let mut bins = field.merged_bins(&groups, k);
            out.unresolved_raised
                .push(bins.fill_unresolved(field, keep_guide));
            out.known_share.push(bins.known_share);
            out.windows.push(WeightWindowBounds {
                energy_bins: field.energy_bins.filter(|_| groups.len() > 1).map(|edges| {
                    let starts = groups.iter().map(|g| edges[g.start]);
                    starts.chain([edges[field.groups]]).collect()
                }),
                upper_bounds: bins
                    .lower
                    .iter()
                    .map(|&l| if l >= 0.0 { generator.ratio * l } else { -1.0 })
                    .collect(),
                lower_bounds: bins.lower,
                particle,
                direction_lobes: field.direction_lobes(&groups, &bins.resolved),
                ..single.clone()
            });
            out.credit.push(bins.credit);
        }
        // Windows far above all their neighbours, from bins credited a few
        // small scores by chance, lowered to one maximal split above them,
        // and windows orders of magnitude below them, where a light particle
        // crossed an unresolved bin, raised.
        (out.peaks_lowered, out.troughs_raised) = out
            .windows
            .iter_mut()
            .map(|w| w.clamp_isolated_windows(w.max_split as f64, flux.births))
            .unzip();
        // Every particle scaled to the source together.
        out.scale = out.windows[0].normalise_at_births(flux.births);
        if let Some(f) = out.scale {
            for w in &mut out.windows[1..] {
                w.scale(f);
            }
        }
        for w in &out.windows {
            w.validate()?;
        }
        Ok(Some(out))
    }
}

impl Stages {
    /// The last transport's report with every one's histories and time, and
    /// their importances.
    fn pooled(self) -> Result<(DeGVRPass, ImportanceTally), String> {
        let (Some(last), Some(tally)) = (self.last, self.tally) else {
            return Err("the importance pass ran no stage".to_string());
        };
        let report = DeGVRPass {
            n_histories: self.histories,
            transport_secs: self.seconds,
            ..last
        };
        Ok((report, tally))
    }
}

/// One particle's bins of an importance tally: `groups` energy groups of `nv`
/// voxels each, from bin `offset`.
struct ImportanceField<'a> {
    tally: &'a ImportanceTally,
    /// The particle's flux-based windows, in the same bins.
    grouped: &'a WeightWindowBounds,
    energy_bins: Option<&'a [f64]>,
    groups: usize,
    offset: usize,
    shape: [usize; 3],
    nv: usize,
}

/// An importance tally summed over the groups merged into one window bin.
#[derive(Default, Clone, Copy)]
struct BinSums {
    score: f64,
    weight: f64,
    entries: u64,
    scored: u64,
}

impl BinSums {
    /// The score expected per unit weight, where enough entries say it.
    fn importance(&self) -> Option<f64> {
        let i = if self.weight > 0.0 && self.score > 0.0 {
            self.score / self.weight
        } else {
            0.0
        };
        (i > 0.0 && self.entries >= IMPORTANCE_MIN_ENTRIES).then_some(i)
    }

    /// The weight that entered, where enough entries brought it.
    fn entered(&self) -> Option<f64> {
        (self.entries >= IMPORTANCE_MIN_ENTRIES && self.weight > 0.0).then_some(self.weight)
    }
}

/// One particle's window bins, its groups merged.
struct MergedBins {
    lower: Vec<f64>,
    /// The flux-based window of each bin.
    reference: Vec<f64>,
    /// Whether the bin's window came from an importance.
    resolved: Vec<bool>,
    /// The weight that entered each bin (see [`BinSums::entered`]).
    entered: Vec<Option<f64>>,
    credit: BinCredit,
    known_share: f64,
}

impl ImportanceField<'_> {
    fn sums(&self, groups: Range<usize>, voxel: usize) -> BinSums {
        let mut out = BinSums::default();
        for g in groups {
            let b = self.offset + g * self.nv + voxel;
            out.score += self.tally.score.iter().map(|slot| slot[b]).sum::<f64>();
            out.weight += self.tally.weight[b];
            out.entries += self.tally.entries[b];
            out.scored += self.tally.scored[b];
        }
        out
    }

    /// The flux-based window over `groups`: the geometric mean of theirs, or
    /// the largest, where some have none.
    fn reference(&self, groups: Range<usize>, voxel: usize) -> f64 {
        let n = groups.len();
        let refs = groups.map(|g| self.grouped.lower_bounds[g * self.nv + voxel]);
        if refs.clone().all(|r| r > 0.0) {
            (refs.map(f64::ln).sum::<f64>() / n as f64).exp()
        } else {
            refs.fold(f64::NEG_INFINITY, f64::max)
        }
    }

    /// What an importance is divided into to give a window: the geometric
    /// mean of the two's product with the flux-based windows, over the bins
    /// where both are known. `None` where none is.
    fn scale(&self) -> Option<f64> {
        let (mut sum, mut count) = (0.0, 0usize);
        for (b, &l) in self.grouped.lower_bounds.iter().enumerate() {
            let g = b / self.nv;
            if let Some(i) = self.sums(g..g + 1, b % self.nv).importance()
                && l > 0.0
            {
                sum += (l * i).ln();
                count += 1;
            }
        }
        (count > 0).then(|| (sum / count as f64).exp())
    }

    /// The groups merged from the lowest energy up while the windows of the
    /// merged ones agree within `ratio` in every voxel. An edge of `kept` (a
    /// tally's) always starts a group.
    ///
    /// Only the bins whose importance rests on enough scores take part: one
    /// credited a few times is noisier than the ratio groups are merged
    /// within.
    fn merged_groups(&self, k: f64, ratio: f64, kept: &[f64]) -> Vec<Range<usize>> {
        let mut starts = vec![0usize];
        let mut lo = vec![f64::INFINITY; self.nv];
        let mut hi = vec![0.0_f64; self.nv];
        for g in 0..self.groups {
            let settled: Vec<Option<f64>> = (0..self.nv)
                .map(|v| {
                    let sums = self.sums(g..g + 1, v);
                    sums.importance()
                        .filter(|_| sums.scored >= IMPORTANCE_MERGE_MIN_SCORED)
                        .map(|i| k / i)
                })
                .collect();
            let edge = self.energy_bins.and_then(|b| b.get(g).copied());
            let forced = g > 0 && WeightWindowGeneratorDeGVR::is_kept(edge.unwrap_or(0.0), kept);
            let fits = settled.iter().enumerate().all(|(v, w)| {
                w.is_none_or(|w| hi[v] == 0.0 || hi[v].max(w) <= ratio * lo[v].min(w))
            });
            if forced || !fits {
                starts.push(g);
                lo.fill(f64::INFINITY);
                hi.fill(0.0);
            }
            for (v, w) in settled.into_iter().enumerate() {
                if let Some(w) = w {
                    lo[v] = lo[v].min(w);
                    hi[v] = hi[v].max(w);
                }
            }
        }
        starts.push(self.groups);
        starts.windows(2).map(|e| e[0]..e[1]).collect()
    }

    /// Each window bin over the merged `groups`: `k` over its importance
    /// where that is known, and else the flux-based window.
    fn merged_bins(&self, groups: &[Range<usize>], k: f64) -> MergedBins {
        let n = groups.len() * self.nv;
        let mut out = MergedBins {
            lower: Vec::with_capacity(n),
            reference: Vec::with_capacity(n),
            resolved: Vec::with_capacity(n),
            entered: Vec::with_capacity(n),
            credit: BinCredit {
                score: Vec::with_capacity(n),
                scored: Vec::with_capacity(n),
            },
            known_share: 0.0,
        };
        for g in groups {
            for v in 0..self.nv {
                let sums = self.sums(g.clone(), v);
                let reference = self.reference(g.clone(), v);
                let window = sums.importance().map(|i| k / i);
                out.lower.push(window.unwrap_or(reference));
                out.reference.push(reference);
                out.resolved.push(window.is_some_and(|w| w > 0.0));
                out.entered.push(sums.entered());
                out.credit.score.push(sums.score);
                out.credit.scored.push(sums.scored);
            }
        }
        out
    }

    /// Each resolved bin's direction lobe, where its sums by direction rest
    /// on enough scores; `None` when no bin got one, so the windows ignore
    /// direction.
    fn direction_lobes(
        &self,
        groups: &[Range<usize>],
        resolved: &[bool],
    ) -> Option<Vec<Option<DirectionLobe>>> {
        let by_direction = self.tally.by_direction.as_deref()?;
        let enough = |entries: u64, scored: u64| {
            entries >= IMPORTANCE_MIN_ENTRIES && scored >= IMPORTANCE_LOBE_MIN_SCORED
        };
        let sums_of = |b: usize| -> Option<[f64; DIRECTION_SUMS]> {
            let (groups, voxel) = (&groups[b / self.nv], b % self.nv);
            let mut sums = [0.0; DIRECTION_SUMS];
            let (mut entries, mut scored) = (0u64, 0u64);
            let mut add = |voxel: usize| {
                for g in groups.clone() {
                    let b = self.offset + g * self.nv + voxel;
                    for (s, x) in sums.iter_mut().zip(&by_direction.sums[b]) {
                        *s += x;
                    }
                    entries += by_direction.entries[b];
                    scored += by_direction.scored[b];
                }
                enough(entries, scored)
            };
            // Too few scores for a lobe of its own: pool its face neighbours'
            // in the same group. The importance by direction changes little
            // from one voxel to the next, and a bin left without a lobe
            // beside ones that have them roulettes the particles heading the
            // way that matters against the window for all directions.
            let mut fits = add(voxel);
            if !fits {
                for w in face_neighbours(self.shape, voxel) {
                    fits = add(w);
                }
            }
            fits.then_some(sums)
        };
        // Each fit is a simplex search, tens of microseconds.
        let lobes: Vec<Option<DirectionLobe>> = resolved
            .par_iter()
            .enumerate()
            .map(|(b, &resolved)| {
                resolved
                    .then(|| sums_of(b))
                    .flatten()
                    .and_then(|sums| DirectionLobe::fit(&sums))
            })
            .collect();
        lobes.iter().any(Option::is_some).then_some(lobes)
    }
}

impl MergedBins {
    /// Windows for the bins the pass left without an importance. Returns how
    /// many were raised to the lowest one an importance set in their group.
    ///
    /// Their flux-based windows are not on the importance windows' scale
    /// (see `windows_from_entered_weight`). Nor is a guide kept there, though
    /// the pass ran under it: the importance windows are matched to the
    /// guide only on average over the known bins, so near a source, where
    /// they fall far below it, a kept guide would sit orders of magnitude
    /// above its resolved neighbours (see `rescale_kept_windows`).
    fn fill_unresolved(&mut self, field: &ImportanceField<'_>, keep_guide: bool) -> usize {
        let (lower, resolved) = (&mut self.lower, &self.resolved);
        if keep_guide {
            rescale_kept_windows(lower, &self.reference, resolved, field.shape);
        } else {
            windows_from_entered_weight(lower, resolved, &self.entered);
        }
        let windowed = lower.iter().filter(|&&l| l > 0.0).count();
        if windowed > 0 {
            self.known_share = resolved.iter().filter(|&&r| r).count() as f64 / windowed as f64;
        }
        if keep_guide {
            0
        } else {
            raise_unresolved_windows(lower, resolved, field.nv)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_badly_measured_bin_counts_as_the_least_well_measured_mean() {
        // 4 +- 1 is measured, 1e-9 is not, and 0 never scored.
        let w = inverse_means(&[4.0, 1e-9, 0.0, 8.0], &[1.0, 1e-18, 0.0, 1.0]);
        assert_eq!(w, [0.25, 0.25, 0.25, 0.125]);
        // With none measured well, the least that scored is the floor.
        assert_eq!(inverse_means(&[2.0, 0.0], &[9.0, 0.0]), [0.5, 0.5]);
        assert_eq!(inverse_means(&[0.0, 0.0], &[0.0, 0.0]), [0.0, 0.0]);
    }

    /// An importance tally of bins that each took unit weight in `entries`
    /// entries, all of which scored, and were credited `score`.
    fn tally(score: &[f64], entries: u64) -> ImportanceTally {
        let n = score.len();
        let mut slots: [Vec<f64>; SLOTS] = std::array::from_fn(|_| vec![0.0; n]);
        slots[0] = score.to_vec();
        ImportanceTally {
            weight: vec![1.0; n],
            score: slots,
            entries: vec![entries; n],
            scored: vec![entries; n],
            by_direction: None,
        }
    }

    fn flux_windows(lower: Vec<f64>, edges: Vec<f64>) -> WeightWindowBounds {
        WeightWindowBounds {
            energy_bins: Some(edges),
            upper_bounds: lower.iter().map(|l| 5.0 * l).collect(),
            lower_bounds: lower,
            ..WeightWindowGeneratorDeGVR {
                mesh: yamc_tallies::RegularRectangularMesh::new(
                    [0.0; 3],
                    [2.0, 1.0, 1.0],
                    [2, 1, 1],
                ),
                energy_bins: None,
                particles: vec![yamc_particle::ParticleType::Neutron],
                photon_energy: None,
                density_reduction: None,
                ratio: 5.0,
                survival_factor: 3.0,
                max_split: 10,
                weight_floor: 1e-38,
                auto_energy_groups: false,
                targets: Vec::new(),
                importance: true,
            }
            .build_bounds(&[1.0, 1.0], yamc_particle::ParticleType::Neutron)
        }
    }

    fn field<'a>(
        tally: &'a ImportanceTally,
        grouped: &'a WeightWindowBounds,
    ) -> ImportanceField<'a> {
        ImportanceField {
            tally,
            grouped,
            energy_bins: grouped.energy_bins.as_deref(),
            groups: grouped.n_groups(),
            offset: 0,
            shape: [2, 1, 1],
            nv: 2,
        }
    }

    #[test]
    fn groups_merge_while_their_windows_agree_and_break_at_a_tallys_edge() {
        let grouped = flux_windows(vec![1.0; 8], vec![1.0, 10.0, 100.0, 1e3, 1e4]);
        // The third group matters 100 times more than the first two.
        let scores = tally(&[1.0, 1.0, 2.0, 2.0, 100.0, 100.0, 150.0, 150.0], 100);
        let f = field(&scores, &grouped);
        assert_eq!(f.merged_groups(1.0, 5.0, &[]), [0..2, 2..4]);
        assert_eq!(f.merged_groups(1.0, 5.0, &[10.0]), [0..1, 1..2, 2..4]);
        // Importances from a few scores are too noisy to keep groups apart.
        let few = tally(&scores.score[0], IMPORTANCE_MERGE_MIN_SCORED - 1);
        let merged = field(&few, &grouped).merged_groups(1.0, 5.0, &[]);
        assert_eq!(merged, std::slice::from_ref(&(0..4)));
    }

    #[test]
    fn a_bin_without_an_importance_takes_the_flux_based_window() {
        let grouped = flux_windows(vec![1.0, 2.0, 4.0, 8.0], vec![1.0, 10.0, 100.0]);
        let mut scores = tally(&[4.0, 0.0, 4.0, 0.0], 100);
        scores.weight = vec![2.0; 4];
        let f = field(&scores, &grouped);
        // Matched to the flux windows over the first voxel's two groups.
        let k = f.scale().expect("two bins are known");
        assert!((k - 4.0).abs() < 1e-12, "{k}");
        let bins = f.merged_bins(std::slice::from_ref(&(0..2)), k);
        assert_eq!(bins.resolved, [true, false]);
        assert!((bins.lower[0] - 2.0).abs() < 1e-12, "{:?}", bins.lower);
        assert!((bins.lower[1] - 4.0).abs() < 1e-12, "{:?}", bins.lower);
        assert_eq!(bins.entered, [Some(4.0), Some(4.0)]);
        let unknown = tally(&[1.0; 4], IMPORTANCE_MIN_ENTRIES - 1);
        assert!(field(&unknown, &grouped).scale().is_none());
    }
}
