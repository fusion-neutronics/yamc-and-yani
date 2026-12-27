//! Weight-window generation: density-reduced passes (DeGVR), forward importance
//! plans, the adapted window mesh, and the pilot runs that weigh a generation
//! against an analog run.
//!
//! These are methods of [`Model`]. Each one runs copies of the model with
//! [`Model::simulate_transport`] and turns what they scored into windows.

use super::*;

impl Model {
    /// `windows` for a generation pass to run under: scaled to the source
    /// births like the windows generation returns, then snapped to the grid
    /// of [`crate::variance_reduction::snapped_to_grid`].
    ///
    /// Scaled: windows scaled to a flux peak that is far from where the
    /// source is born (a plasma: a factor of 3e5 at a quarter of a tokamak's
    /// density, 1e24 at full density) split every source particle to the
    /// history's split budget, and a pass under them crawls.
    ///
    /// Snapped: the windows come from a pass's flux, whose last bits depend on
    /// the order the threads (or MPI ranks) summed it in. Unsnapped, a last
    /// bit could decide a history: scaled to the source, the source voxel's
    /// lower bound sits within rounding of `weight / survival_factor`, 1/3 for
    /// a source of unit weight, which is where the copies of a source
    /// particle split three ways land, and `weight <= lower` then rouletted
    /// them or not run by run. A pass run twice with the same seed, or under
    /// MPI and serially, gave windows a few percent apart. On the grid,
    /// windows a few last bits apart are the same windows, and none sits
    /// within rounding of such a weight.
    fn scaled_for_a_pass(
        mut windows: crate::variance_reduction::WeightWindowBounds,
        births: &[yamc_particle::particle::Particle],
    ) -> crate::variance_reduction::WeightWindowBounds {
        windows.normalise_at_births(births);
        Self::snapped_for_a_pass(windows)
    }

    /// `windows` snapped to the grid (see [`Self::scaled_for_a_pass`] and
    /// [`crate::variance_reduction::WeightWindowBounds::snap_to_grid`]).
    fn snapped_for_a_pass(
        mut windows: crate::variance_reduction::WeightWindowBounds,
    ) -> crate::variance_reduction::WeightWindowBounds {
        windows.snap_to_grid();
        windows
    }

    /// Source particles that generated windows are scaled to (see
    /// [`crate::variance_reduction::WeightWindowBounds::normalise_at_births`]),
    /// sampled on a stream of their own so the generation passes' histories
    /// do not change. None without a source.
    fn normalisation_births(&self) -> Vec<yamc_particle::particle::Particle> {
        if !self.has_source() {
            return Vec::new();
        }
        let mut rng = FastRng::new(0x5EED_4E04);
        (0..NORMALISATION_BIRTHS)
            .map(|_| self.sample_source(&mut rng))
            .collect()
    }

    /// A clone of this model with every material's density scaled by `factor`.
    /// Cheap: macroscopic cross sections are linear in density, so the density
    /// caches are invalidated and rebuilt at run start (reusing the preserved
    /// microscopic cache) without reloading nuclear data. The original model is
    /// untouched. Used by [`Model::generate_weight_windows`] for DeGVR's
    /// reduced-density passes.
    fn scaled_density_copy(&self, factor: f64) -> Result<Model, String> {
        let mut scaled = self.clone();
        // A generation's passes run other tallies, or other windows: they
        // are not compared with a previous generation's estimates.
        scaled.generation_tally_estimates = Vec::new();
        scaled.generation_pass = true;
        for mat_arc in scaled.geometry.materials_mut() {
            let mut mat = (**mat_arc).clone();
            match mat.density {
                Some(d) => mat.density = Some(d * factor),
                None => {
                    return Err(
                        "DeGVR requires materials with an explicit density; sum-mode / \
                         transmuted materials are not yet supported"
                            .to_string(),
                    );
                }
            }
            mat.invalidate_density_caches();
            *mat_arc = std::sync::Arc::new(mat);
        }
        Ok(scaled)
    }

    /// One flux mesh tally per requested particle: each scores a flux over the
    /// window mesh and energy groups, filtered to a single particle type. The
    /// tallies are returned in `generator.particles` order, so the fiducial and
    /// asymptotic passes line up tally `i` with particle `i`.
    ///
    /// A N1S decay-photon problem needs no special filtering here: the single
    /// photon window built from this field is applied to *every* photon in
    /// production (decay and prompt secondary alike), so building it from the
    /// combined photon flux is self-consistent, and decay and prompt gammas share
    /// the same photon cross sections and similar ~MeV energies, so their
    /// deep-penetration shape (all DeGVR extrapolates) matches. Isolating the
    /// decay field with a `parent_nuclide` filter would only reshape the tally
    /// (one bin block per parent) without improving the window.
    ///
    /// `fields[i]` is the generator whose mesh and energy groups particle `i`'s
    /// tally uses: with an automatic grouping each particle has its own.
    /// A flux field flat over (group, voxel) summed over its groups, per
    /// voxel.
    fn sum_groups(flux: &[f64], nv: usize) -> Vec<f64> {
        let mut out = vec![0.0; nv];
        for (b, &x) in flux.iter().enumerate() {
            if x.is_finite() {
                out[b % nv] += x;
            }
        }
        out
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
    #[allow(clippy::too_many_arguments)]
    fn importance_windows(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        targets: &[yamc_tallies::ConvergenceTarget],
        single: &[crate::variance_reduction::WeightWindowBounds],
        grouped: &[crate::variance_reduction::WeightWindowBounds],
        births: &[yamc_particle::particle::Particle],
        cap: f64,
        plan: &ImportancePlan<'_>,
    ) -> Result<ImportanceWindows, String> {
        use crate::forward_importance::{ImportanceBins, ImportanceRequest};
        use crate::variance_reduction::{
            VarianceReduction, WeightWindowBounds, WeightWindowGeneratorDeGVR,
        };
        let nv = generator.mesh.num_voxels();
        let particles = &generator.particles;
        // The groups each particle's importance is estimated in.
        let groups: Vec<Option<Vec<f64>>> = particles
            .iter()
            .map(|&p| {
                if generator.auto_energy_groups {
                    Some(WeightWindowGeneratorDeGVR::with_kept_edges(
                        WeightWindowGeneratorDeGVR::importance_energy_bins(p),
                        &self.tally_energy_edges(p),
                    ))
                } else {
                    generator.energy_bins.clone()
                }
            })
            .collect();
        let n_groups =
            |g: &Option<Vec<f64>>| g.as_ref().map_or(1, |b| b.len().saturating_sub(1).max(1));
        let templates: Vec<WeightWindowBounds> = single
            .iter()
            .zip(&groups)
            .map(|(w, g)| {
                let nb = n_groups(g) * nv;
                WeightWindowBounds {
                    energy_bins: g.clone(),
                    lower_bounds: vec![0.0; nb],
                    upper_bounds: vec![1.0; nb],
                    ..w.clone()
                }
            })
            .collect();
        let bins = ImportanceBins::new(templates)?;
        let one = generator.with_energy_bins(None);
        let ones: Vec<_> = particles.iter().map(|_| one.clone()).collect();
        let mut pass = self.scaled_density_copy(1.0)?;
        pass.tallies = Self::degvr_flux_tallies(generator, &ones)?;
        pass.convergence_targets = targets.to_vec();
        for (w, g) in grouped.iter().zip(&groups) {
            if w.lower_bounds.len() != n_groups(g) * nv {
                return Err(format!(
                    "importance windows: the {:?} flux windows have {} bins, the importance {}",
                    w.particle,
                    w.lower_bounds.len(),
                    n_groups(g) * nv
                ));
            }
        }
        // Scaled to the source together, as the windows returned are, and
        // snapped to the grid every pass's windows are on (see
        // `Self::scaled_for_a_pass`).
        let factor = grouped[0].clone().normalise_at_births(births);
        pass.variance_reduction = grouped
            .iter()
            .map(|w| {
                let mut w = w.clone();
                if let Some(f) = factor {
                    for (lower, upper) in w.lower_bounds.iter_mut().zip(w.upper_bounds.iter_mut()) {
                        if *lower >= 0.0 {
                            *lower *= f;
                            *upper *= f;
                        }
                    }
                }
                w.interpolated |= plan.blend;
                VarianceReduction::WeightWindowBounds(Box::new(Self::snapped_for_a_pass(w)))
            })
            .collect();
        let mut credit: Vec<Option<(usize, Vec<f64>)>> = single
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let weights = w
                    .lower_bounds
                    .iter()
                    .map(|&l| if l > 0.0 { 1.0 / l } else { 0.0 })
                    .collect();
                Some((i.min(yamc_tallies::importance::SLOTS - 1), weights))
            })
            .collect();
        let cap = cap.max(1.0);
        // A generation bounded by particles alone runs every stage to its
        // share of them, and no stage on time: then a fixed seed gives the
        // same windows on any machine at any load. Otherwise the stages run
        // within `cap`.
        let by_particles = settings.total_particles.is_some() && settings.max_runtime.is_none();
        let budget = |share: f64| {
            let mut s = settings.clone();
            if by_particles {
                s.total_particles = s
                    .total_particles
                    .map(|n| ((n as f64 * share).ceil() as usize).max(1));
            } else {
                let t = share * cap;
                s.max_runtime = Some(s.max_runtime.map_or(t, |m| m.min(t)));
            }
            s
        };
        let mut credited = Vec::new();
        // Whether the plan's tally means weighed the scores.
        let mut means_from_plan = false;
        // The model's tallies as every sub-pass that ran them estimated them.
        let mut estimates: Vec<crate::ww_diagnose::TallyEstimate> = Vec::new();
        // The indices of the credited tallies, as `credited` names them.
        let mut credited_tallies: Vec<usize> = Vec::new();
        let mut unreached = Vec::new();
        // The sub-pass that measured the tallies' means, if one ran.
        let mut means_pass: Option<DeGVRPass> = None;
        let mut pass_settings = budget(1.0);
        // One tally of one bin (its emitters aside, whose bins share their
        // summed mean): every score would be weighed by the same constant,
        // which the windows' scaling removes, so no budget goes on measuring
        // it.
        let one_bin = self.tallies.len() == 1
            && self.tallies[0].num_bins() == self.tallies[0].num_parent_nuclide_bins().max(1);
        if one_bin && self.fresh_tallies().is_some() {
            let t = &self.tallies[0];
            credit = vec![Some((0, vec![1.0; t.num_bins()]))];
            credited.push(t.name.clone().unwrap_or_else(|| "tally 0".to_string()));
            credited_tallies.push(0);
            pass.tallies = self.fresh_tallies().ok_or("tallies could not be copied")?;
            pass.convergence_targets = Vec::new();
        } else if let Some(fresh) = self.fresh_tallies() {
            // Means an earlier pass measured, when they cover every tally.
            let planned: Option<Vec<(Vec<f64>, Vec<f64>)>> = plan.tally_means.and_then(|ests| {
                self.tallies
                    .iter()
                    .enumerate()
                    .map(|(i, t)| {
                        let label = Self::tally_label(i, t);
                        ests.iter()
                            .find(|e| e.tally == label && e.mean.len() == t.num_bins())
                            .map(|e| (e.mean.clone(), e.standard_deviation.clone()))
                    })
                    .collect()
            });
            means_from_plan = planned.is_some();
            let means: Vec<(Vec<f64>, Vec<f64>)> = match planned {
                Some(means) => {
                    Self::pool_estimates(
                        &mut estimates,
                        plan.tally_means.unwrap_or_default().to_vec(),
                    );
                    means
                }
                None => {
                    // Up to a quarter of the budget measures each tally bin's
                    // mean under the same windows; the rest credits the scores
                    // by its inverse. The means only weigh the scores, so the
                    // measuring stops once they are good to a fifth.
                    let mut first = self.scaled_density_copy(1.0)?;
                    first.tallies = fresh;
                    first.convergence_targets = vec![yamc_tallies::ConvergenceTarget::new(
                        yamc_tallies::ConvergenceMetric::BinRelativeError,
                        IMPORTANCE_TALLY_MEAN_RELATIVE_ERROR,
                    )];
                    first.variance_reduction = pass.variance_reduction.clone();
                    first.simulate_transport(&budget(IMPORTANCE_TALLY_MEAN_SHARE))?;
                    means_pass = Some(DeGVRPass::of(&first)?);
                    Self::pool_estimates(&mut estimates, Self::tally_estimates(&first.tallies));
                    first
                        .tallies
                        .iter()
                        .map(|t| (t.get_mean(), t.get_standard_deviation()))
                        .collect()
                }
            };
            credit = self
                .tallies
                .iter()
                .zip(means)
                .map(|(t, (mean, sd))| {
                    let mean = summed_over_emitters(t, mean);
                    let var = summed_over_emitters(t, sd.iter().map(|s| s * s).collect());
                    let scored = |m: f64| m > 0.0 && m.is_finite();
                    // The least mean the pass measured to
                    // `IMPORTANCE_CREDIT_MAX_RELATIVE_ERROR` (else the least
                    // it scored at all). A bin it measured worse, or left
                    // unscored, counts as that: its mean is mostly a few
                    // lucky histories and often far too low, and one over it
                    // would outweigh every measured bin's credit.
                    let least = |measured: bool| {
                        mean.iter()
                            .zip(&var)
                            .filter(|&(&m, &v)| {
                                scored(m)
                                    && (!measured
                                        || v.sqrt() <= IMPORTANCE_CREDIT_MAX_RELATIVE_ERROR * m)
                            })
                            .map(|(&m, _)| m)
                            .fold(f64::INFINITY, f64::min)
                    };
                    let floor = Some(least(true))
                        .filter(|f| f.is_finite())
                        .unwrap_or_else(|| least(false));
                    let weights = mean
                        .iter()
                        .map(|&m| {
                            if !floor.is_finite() {
                                0.0
                            } else if scored(m) {
                                1.0 / m.max(floor)
                            } else {
                                1.0 / floor
                            }
                        })
                        .collect();
                    Some((0, weights))
                })
                .collect();
            if credit
                .iter()
                .any(|c| c.as_ref().is_some_and(|(_, w)| w.iter().any(|&x| x > 0.0)))
            {
                // A tally the first pass never scored has no weights, so
                // nothing it would score is credited: the windows do not aim
                // at it.
                for ((i, t), c) in self.tallies.iter().enumerate().zip(&credit) {
                    let name = t.name.clone().unwrap_or_else(|| format!("tally {i}"));
                    if c.as_ref().is_some_and(|(_, w)| w.iter().any(|&x| x > 0.0)) {
                        credited.push(name);
                        credited_tallies.push(i);
                    } else {
                        unreached.push(name);
                    }
                }
                pass.tallies = self.fresh_tallies().ok_or("tallies could not be copied")?;
                pass.convergence_targets = Vec::new();
                pass_settings = budget(1.0 - IMPORTANCE_TALLY_MEAN_SHARE);
            } else if plan.guide_only {
                // No tally scored at all, under a guide that stands in for
                // the flux passes: `single` then holds no flux (one window
                // everywhere), so crediting the flux would weigh every voxel
                // alike and flatten the windows. Keep the guide's, as a
                // generation that resolved nothing keeps its flux-based ones,
                // and say so (`known_share` 0).
                let n = particles.len();
                return Ok(ImportanceWindows {
                    windows: grouped.to_vec(),
                    scale: None,
                    pass: means_pass.unwrap_or(DeGVRPass {
                        n_histories: 0,
                        stop_reason: StopReason::TotalParticles,
                        transport_secs: 0.0,
                        bin_relative_error: Vec::new(),
                        weight_window_counts: None,
                    }),
                    credited,
                    unreached: self
                        .tallies
                        .iter()
                        .enumerate()
                        .map(|(i, t)| t.name.clone().unwrap_or_else(|| format!("tally {i}")))
                        .collect(),
                    known_share: vec![0.0; n],
                    peaks_lowered: vec![0; n],
                    troughs_raised: vec![0; n],
                    unresolved_raised: vec![0; n],
                    credit: Vec::new(),
                    estimates,
                    means_from_plan,
                });
            } else {
                // No tally scored at all: fall back on the flux.
                unreached = self
                    .tallies
                    .iter()
                    .enumerate()
                    .map(|(i, t)| t.name.clone().unwrap_or_else(|| format!("tally {i}")))
                    .collect();
                credit = single
                    .iter()
                    .enumerate()
                    .map(|(i, w)| {
                        let weights = w
                            .lower_bounds
                            .iter()
                            .map(|&l| if l > 0.0 { 1.0 / l } else { 0.0 })
                            .collect();
                        Some((i.min(yamc_tallies::importance::SLOTS - 1), weights))
                    })
                    .collect();
            }
        }
        let request = ImportanceRequest {
            direction_bins: bins.n_bins(),
            bins: bins.clone(),
            credit,
        };
        // The credited tallies' convergence, which a refining stage stops on:
        // one target over every tally when all are credited, else one per
        // credited tally, by its name or id (one with neither is not
        // watched).
        let stop_targets: Vec<yamc_tallies::ConvergenceTarget> = match plan.target {
            Some(r) if !credited.is_empty() => {
                let target = || {
                    yamc_tallies::ConvergenceTarget::new(
                        yamc_tallies::ConvergenceMetric::BinRelativeError,
                        r,
                    )
                };
                if credited_tallies.len() == self.tallies.len() {
                    vec![target()]
                } else {
                    credited_tallies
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
            }
            _ => pass.convergence_targets.clone(),
        };
        let (report, tally) = if plan.guide.is_none() && plan.explore.is_none() {
            pass.importance_estimation = Some(request);
            pass.simulate_transport(&pass_settings)?;
            if !credited.is_empty() {
                Self::pool_estimates(&mut estimates, Self::tally_estimates(&pass.tallies));
            }
            let report = DeGVRPass::of(&pass)?;
            let tally = pass
                .last_importance
                .take()
                .ok_or("the importance pass kept no importances")?;
            (report, tally)
        } else {
            // Explore under the flux windows, then refine under windows from
            // the importance found so far (or refine under the guide's from
            // the start), pooling what every stage credits.
            let total = pass_settings.max_runtime.unwrap_or(cap);
            let started = std::time::Instant::now();
            let snap = |ws: Vec<WeightWindowBounds>| -> Vec<VarianceReduction> {
                ws.into_iter()
                    .map(|mut w| {
                        w.interpolated |= plan.blend;
                        VarianceReduction::WeightWindowBounds(Box::new(Self::snapped_for_a_pass(w)))
                    })
                    .collect()
            };
            let mut pooled: Option<yamc_tallies::importance::ImportanceTally> = None;
            let (mut histories, mut seconds) = (0u64, 0.0f64);
            let mut stage_windows = plan.guide.map(|g| snap(g.to_vec()));
            if let (None, Some(share)) = (plan.guide, plan.explore) {
                let mut s = pass_settings.clone();
                if !by_particles {
                    s.max_runtime = Some(total * share);
                }
                // A particle budget is the whole pass's: the stages share it.
                s.total_particles = s
                    .total_particles
                    .map(|n| ((n as f64 * share).ceil() as usize).max(1));
                pass.importance_estimation = Some(request.clone());
                pass.simulate_transport(&s)?;
                if !credited.is_empty() {
                    Self::pool_estimates(&mut estimates, Self::tally_estimates(&pass.tallies));
                }
                let a_report = DeGVRPass::of(&pass)?;
                let a = pass
                    .last_importance
                    .take()
                    .ok_or("the importance pass kept no importances")?;
                histories += a_report.n_histories;
                seconds += a_report.transport_secs;
                if let Some(p) = self.windows_from_importance(
                    generator,
                    single,
                    grouped,
                    births,
                    &bins,
                    &a,
                    plan.keep_guide,
                )? {
                    stage_windows = Some(snap(p.windows));
                }
                pooled = Some(a);
            }
            // With a floor, the first refining stage runs that long whatever
            // the tallies' error, then the windows are rebuilt and a second
            // stage stops on the targets.
            let floor = plan.floor_secs.filter(|_| !stop_targets.is_empty());
            let refinements = if floor.is_some() { 2 } else { 1 };
            let mut last = None;
            for r in 0..refinements {
                let left = (total - started.elapsed().as_secs_f64()).max(1.0);
                let mut s = pass_settings.clone();
                let floored = r == 0 && floor.is_some();
                if !by_particles {
                    s.max_runtime = Some(match floor {
                        Some(f) if floored => f.min(left),
                        _ => left / (refinements - r) as f64,
                    });
                }
                s.total_particles = s.total_particles.map(|n| {
                    ((n as u64).saturating_sub(histories) as usize / (refinements - r)).max(1)
                });
                let mut stage = self.scaled_density_copy(1.0)?;
                stage.tallies = if credited.is_empty() {
                    Self::degvr_flux_tallies(generator, &ones)?
                } else {
                    self.fresh_tallies().ok_or("tallies could not be copied")?
                };
                stage.convergence_targets = if floored {
                    Vec::new()
                } else {
                    stop_targets.clone()
                };
                stage.variance_reduction = stage_windows
                    .clone()
                    .unwrap_or_else(|| pass.variance_reduction.clone());
                stage.importance_estimation = Some(request.clone());
                stage.simulate_transport(&s)?;
                if !credited.is_empty() {
                    Self::pool_estimates(&mut estimates, Self::tally_estimates(&stage.tallies));
                }
                let b_report = DeGVRPass::of(&stage)?;
                let b = stage
                    .last_importance
                    .take()
                    .ok_or("the importance pass kept no importances")?;
                histories += b_report.n_histories;
                seconds += b_report.transport_secs;
                match pooled.as_mut() {
                    Some(t) => t.merge(&b),
                    None => pooled = Some(b),
                }
                if r + 1 < refinements {
                    let t = pooled.as_ref().expect("pooled after a stage");
                    if let Some(p) = self.windows_from_importance(
                        generator,
                        single,
                        grouped,
                        births,
                        &bins,
                        t,
                        plan.keep_guide,
                    )? {
                        stage_windows = Some(snap(p.windows));
                    }
                }
                last = Some(b_report);
            }
            let mut report = last.expect("at least one refining stage");
            report.n_histories = histories;
            report.transport_secs = seconds;
            (report, pooled.expect("pooled after the stages"))
        };
        // The run that measured the tally means is part of the pass: its
        // histories and time count in the report (17% of a density ramp
        // step's budget on the full-density tokamak benchmark).
        let mut report = report;
        if let Some(m) = &means_pass {
            report.n_histories += m.n_histories;
            report.transport_secs += m.transport_secs;
        }
        match self.windows_from_importance(
            generator,
            single,
            grouped,
            births,
            &bins,
            &tally,
            plan.keep_guide,
        )? {
            // Nothing resolved (a short generation, or targets no particle
            // reached): keep the flux-based windows, as one group's
            // generation would have given, and say so (`known_share` 0;
            // `windows.diagnose()` notes it).
            None => Ok(ImportanceWindows {
                windows: grouped.to_vec(),
                scale: None,
                pass: report,
                credited,
                unreached,
                known_share: vec![0.0; particles.len()],
                peaks_lowered: vec![0; particles.len()],
                troughs_raised: vec![0; particles.len()],
                unresolved_raised: vec![0; particles.len()],
                credit: Vec::new(),
                estimates,
                means_from_plan,
            }),
            Some(p) => Ok(ImportanceWindows {
                windows: p.windows,
                scale: p.scale,
                pass: report,
                credited,
                unreached,
                known_share: p.known_share,
                peaks_lowered: p.peaks_lowered,
                troughs_raised: p.troughs_raised,
                unresolved_raised: p.unresolved_raised,
                credit: p.credit,
                estimates,
                means_from_plan,
            }),
        }
    }

    /// The windows an importance tally gives (see [`Self::importance_windows`]),
    /// or `None` when it resolved no importance. With `keep_guide`, the bins
    /// it leaves without an importance keep their `grouped` window (see
    /// [`ImportancePlan::keep_guide`]).
    #[allow(clippy::too_many_arguments)]
    fn windows_from_importance(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        single: &[crate::variance_reduction::WeightWindowBounds],
        grouped: &[crate::variance_reduction::WeightWindowBounds],
        births: &[yamc_particle::particle::Particle],
        bins: &crate::forward_importance::ImportanceBins,
        tally: &yamc_tallies::importance::ImportanceTally,
        keep_guide: bool,
    ) -> Result<Option<FromImportance>, String> {
        use crate::variance_reduction::{WeightWindowBounds, WeightWindowGeneratorDeGVR};
        let nv = generator.mesh.num_voxels();
        let particles = &generator.particles;
        // A bin's importance from (score, weight, entries) summed over the
        // fine bins `fine` lists.
        let combined = |fine: &[usize]| -> (f64, u64) {
            let (mut s, mut w, mut e) = (0.0, 0.0, 0u64);
            for &b in fine {
                s += tally.score.iter().map(|slot| slot[b]).sum::<f64>();
                w += tally.weight[b];
                e += tally.entries[b];
            }
            (if w > 0.0 && s > 0.0 { s / w } else { 0.0 }, e)
        };
        let known = |(imp, entries): (f64, u64)| imp > 0.0 && entries >= IMPORTANCE_MIN_ENTRIES;
        // Merging groups compares fine bins' windows, so only those whose
        // importance rests on enough scores take part: a fine bin credited a
        // few times is noisier than the ratio groups are merged within.
        let settled =
            |b: usize| known(combined(&[b])) && tally.scored[b] >= IMPORTANCE_MERGE_MIN_SCORED;
        // One scale for every particle, from the first's bins where the
        // importance is known: matched there to its flux-based windows.
        let (first, offset0) = bins
            .field(particles[0])
            .ok_or("the importance bins lost the first particle")?;
        let ng0 = first.n_groups();
        let (mut sum, mut count) = (0.0, 0usize);
        for (b, &l) in grouped[0].lower_bounds.iter().enumerate().take(ng0 * nv) {
            let est = combined(&[offset0 + b]);
            if known(est) && l > 0.0 {
                sum += (l * est.0).ln();
                count += 1;
            }
        }
        if count == 0 {
            // Nothing resolved (a short generation, or targets no particle
            // reached): keep the flux-based windows, as one group's
            // generation would have given, and say so (`known_share` 0;
            // `windows.diagnose()` notes it).
            return Ok(None);
        }
        let k = (sum / count as f64).exp();
        // `fine` are bins of particle `i`'s importance field, which starts at
        // `offset`. An unknown importance keeps the flux-based window, the
        // geometric mean of the fine bins' (or the largest, where some have
        // none).
        let reference = |fine: &[usize], i: usize, offset: usize| -> f64 {
            let refs: Vec<f64> = fine
                .iter()
                .map(|&b| grouped[i].lower_bounds[b - offset])
                .collect();
            if refs.iter().all(|&r| r > 0.0) {
                (refs.iter().map(|r| r.ln()).sum::<f64>() / refs.len() as f64).exp()
            } else {
                refs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            }
        };
        let window = |fine: &[usize], i: usize, offset: usize| -> f64 {
            let est = combined(fine);
            if known(est) {
                return k / est.0;
            }
            reference(fine, i, offset)
        };

        let mut out = Vec::with_capacity(particles.len());
        let mut known_share = Vec::with_capacity(particles.len());
        let mut unresolved_raised = Vec::with_capacity(particles.len());
        let mut credit_per_particle = Vec::with_capacity(particles.len());
        for (i, &particle) in particles.iter().enumerate() {
            let (field, offset) = bins
                .field(particle)
                .ok_or("the importance bins lost a particle")?;
            let ng = field.n_groups();
            // Each output group's fine groups.
            let merged: Vec<(usize, usize)> = if generator.auto_energy_groups {
                let kept = self.tally_energy_edges(particle);
                let lower_edge = |g: usize| {
                    field
                        .energy_bins
                        .as_ref()
                        .and_then(|b| b.get(g).copied())
                        .unwrap_or(0.0)
                };
                let mut edges = vec![0usize];
                let mut lo = vec![f64::INFINITY; nv];
                let mut hi = vec![0.0_f64; nv];
                for g in 0..ng {
                    // A tally's energy edge always starts a group.
                    let forced = g > 0 && WeightWindowGeneratorDeGVR::is_kept(lower_edge(g), &kept);
                    let fits = !forced
                        && (0..nv).all(|v| {
                            let b = offset + g * nv + v;
                            if !settled(b) || hi[v] == 0.0 {
                                return true;
                            }
                            let w = k / combined(&[b]).0;
                            hi[v].max(w) <= generator.ratio * lo[v].min(w)
                        });
                    if !fits {
                        edges.push(g);
                        lo.fill(f64::INFINITY);
                        hi.fill(0.0);
                    }
                    for v in 0..nv {
                        let b = offset + g * nv + v;
                        if settled(b) {
                            let w = k / combined(&[b]).0;
                            lo[v] = lo[v].min(w);
                            hi[v] = hi[v].max(w);
                        }
                    }
                }
                edges.push(ng);
                edges.windows(2).map(|e| (e[0], e[1])).collect()
            } else {
                (0..ng).map(|g| (g, g + 1)).collect()
            };
            let energy_bins = field.energy_bins.as_ref().map(|edges| {
                let mut out: Vec<f64> = merged.iter().map(|&(a, _)| edges[a]).collect();
                out.push(edges[ng]);
                out
            });
            let mut lower = vec![-1.0; merged.len() * nv];
            let mut kept_reference = vec![-1.0; merged.len() * nv];
            let mut resolved = vec![false; merged.len() * nv];
            // With importances by direction, each resolved bin's lobe, where
            // its sums by direction rest on enough scores.
            let by_direction = tally.by_direction.as_deref();
            // The bins to fit a lobe in and their sums, fitted together after
            // (each fit is a simplex search, tens of microseconds).
            let mut to_fit: Vec<(usize, [f64; yamc_tallies::importance::DIRECTION_SUMS])> =
                Vec::new();
            let mut credit_through = vec![0.0; merged.len() * nv];
            let mut scored_through = vec![0u64; merged.len() * nv];
            // The weight that entered each bin, where enough entries brought it.
            let mut entered = vec![None; merged.len() * nv];
            for (m, &(a, z)) in merged.iter().enumerate() {
                for v in 0..nv {
                    let fine: Vec<usize> = (a..z).map(|g| offset + g * nv + v).collect();
                    credit_through[m * nv + v] = fine
                        .iter()
                        .map(|&b| tally.score.iter().map(|slot| slot[b]).sum::<f64>())
                        .sum();
                    scored_through[m * nv + v] = fine.iter().map(|&b| tally.scored[b]).sum();
                    let weight: f64 = fine.iter().map(|&b| tally.weight[b]).sum();
                    let entries: u64 = fine.iter().map(|&b| tally.entries[b]).sum();
                    entered[m * nv + v] =
                        (entries >= IMPORTANCE_MIN_ENTRIES && weight > 0.0).then_some(weight);
                    let l = window(&fine, i, offset);
                    kept_reference[m * nv + v] = reference(&fine, i, offset);
                    if l > 0.0 && known(combined(&fine)) {
                        resolved[m * nv + v] = true;
                    }
                    lower[m * nv + v] = l;
                    if let Some(dt) = by_direction
                        && resolved[m * nv + v]
                    {
                        let mut sums = [0.0; yamc_tallies::importance::DIRECTION_SUMS];
                        let (mut e, mut n) = (0u64, 0u64);
                        let add = |voxel: usize,
                                   sums: &mut [f64; yamc_tallies::importance::DIRECTION_SUMS],
                                   e: &mut u64,
                                   n: &mut u64| {
                            for g in a..z {
                                let b = offset + g * nv + voxel;
                                for (s, x) in sums.iter_mut().zip(&dt.sums[b]) {
                                    *s += x;
                                }
                                *e += dt.entries[b];
                                *n += dt.scored[b];
                            }
                        };
                        add(v, &mut sums, &mut e, &mut n);
                        // Too few scores for a lobe of its own: pool its
                        // face neighbours' in the same group. The importance
                        // by direction changes little from one voxel to the
                        // next, and a bin left without a lobe beside ones
                        // that have them roulettes the particles heading the
                        // way that matters against the window for all
                        // directions.
                        if e < IMPORTANCE_MIN_ENTRIES || n < IMPORTANCE_LOBE_MIN_SCORED {
                            for w in face_neighbours(generator.mesh.shape(), v) {
                                add(w, &mut sums, &mut e, &mut n);
                            }
                        }
                        if e >= IMPORTANCE_MIN_ENTRIES && n >= IMPORTANCE_LOBE_MIN_SCORED {
                            to_fit.push((m * nv + v, sums));
                        }
                    }
                }
            }
            let lobes = by_direction.map(|_| {
                let mut lobes = vec![None; merged.len() * nv];
                let fitted: Vec<_> = to_fit
                    .par_iter()
                    .map(|(b, sums)| (*b, crate::variance_reduction::DirectionLobe::fit(sums)))
                    .collect();
                for (b, lobe) in fitted {
                    lobes[b] = lobe;
                }
                lobes
            });
            // The flux-based windows of the bins the pass left without an
            // importance are not on the importance windows' scale (see
            // `windows_from_entered_weight`). Nor is a guide kept there,
            // though the pass ran under it: the importance windows are
            // matched to the guide only on average over the known bins, so
            // near a source, where they fall far below it, a kept guide
            // would sit orders of magnitude above its resolved neighbours
            // (see `rescale_kept_windows`).
            if !keep_guide {
                windows_from_entered_weight(&mut lower, &resolved, &entered);
            } else {
                rescale_kept_windows(
                    &mut lower,
                    &kept_reference,
                    &resolved,
                    generator.mesh.shape(),
                );
            }
            let windowed = lower.iter().filter(|&&l| l > 0.0).count();
            let from_importance = resolved.iter().filter(|&&r| r).count();
            unresolved_raised.push(if keep_guide {
                0
            } else {
                raise_unresolved_windows(&mut lower, &resolved, nv)
            });
            credit_per_particle.push(BinCredit {
                score: credit_through,
                scored: scored_through,
            });
            known_share.push(if windowed > 0 {
                from_importance as f64 / windowed as f64
            } else {
                0.0
            });
            let upper = lower
                .iter()
                .map(|&l| if l >= 0.0 { generator.ratio * l } else { -1.0 })
                .collect();
            out.push(WeightWindowBounds {
                energy_bins: if merged.len() > 1 { energy_bins } else { None },
                lower_bounds: lower,
                upper_bounds: upper,
                particle,
                // Windows none of whose bins got a lobe ignore direction.
                direction_lobes: lobes.filter(|l| l.iter().any(Option::is_some)),
                ..single[i].clone()
            });
        }
        // Windows far above all their neighbours, from bins credited a few
        // small scores by chance, lowered to one maximal split above them,
        // and windows orders of magnitude below them, where a light particle
        // crossed an unresolved bin, raised.
        let (peaks_lowered, troughs_raised): (Vec<usize>, Vec<usize>) = out
            .iter_mut()
            .map(|w| {
                let ratio = w.max_split as f64;
                w.clamp_isolated_windows(ratio, births)
            })
            .unzip();
        // Every particle scaled to the source together.
        let scale = out[0].normalise_at_births(births);
        if let Some(f) = scale {
            for w in out.iter_mut().skip(1) {
                for (lower, upper) in w.lower_bounds.iter_mut().zip(w.upper_bounds.iter_mut()) {
                    if *lower >= 0.0 {
                        *lower *= f;
                        *upper *= f;
                    }
                }
            }
        }
        for w in &out {
            w.validate()?;
        }
        Ok(Some(FromImportance {
            windows: out,
            scale,
            known_share,
            peaks_lowered,
            troughs_raised,
            unresolved_raised,
            credit: credit_per_particle,
        }))
    }

    /// Fresh copies of this model's tallies, unscored, for a generation pass
    /// to score; `None` without tallies or when one cannot be copied.
    /// A tally's name in findings and reports: its name, `"id N"`, or
    /// `"tally N"` by position.
    pub(super) fn tally_label(i: usize, t: &yamc_tallies::Tally) -> String {
        match (&t.name, t.tally_id) {
            (Some(name), _) => name.clone(),
            (None, Some(id)) => format!("id {id}"),
            (None, None) => format!("tally {i}"),
        }
    }

    /// The tallies of a run that has finished, as estimates, leaving out
    /// those with more than [`crate::ww_diagnose::MAX_ESTIMATE_BINS`] bins.
    fn tally_estimates(
        tallies: &[Arc<yamc_tallies::Tally>],
    ) -> Vec<crate::ww_diagnose::TallyEstimate> {
        tallies
            .iter()
            .enumerate()
            .filter(|(_, t)| t.num_bins() <= crate::ww_diagnose::MAX_ESTIMATE_BINS)
            .map(|(i, t)| crate::ww_diagnose::TallyEstimate {
                tally: Self::tally_label(i, t),
                mean: t.get_mean(),
                standard_deviation: t.get_standard_deviation(),
                n_histories: t.get_n_histories(),
            })
            .collect()
    }

    /// `more` pooled into `into`, tally by tally.
    fn pool_estimates(
        into: &mut Vec<crate::ww_diagnose::TallyEstimate>,
        more: Vec<crate::ww_diagnose::TallyEstimate>,
    ) {
        for m in more {
            match into.iter_mut().find(|e| e.tally == m.tally) {
                Some(e) => {
                    if let Some(p) = crate::ww_diagnose::TallyEstimate::pooled(e, &m) {
                        *e = p;
                    }
                }
                None => into.push(m),
            }
        }
    }

    fn fresh_tallies(&self) -> Option<Vec<Arc<yamc_tallies::Tally>>> {
        if self.tallies.is_empty() {
            return None;
        }
        self.tallies
            .iter()
            .map(|t| {
                let spec = serde_json::to_value(&**t).ok()?;
                let mut copy: yamc_tallies::Tally = serde_json::from_value(spec).ok()?;
                copy.validate().ok()?;
                copy.reset_accumulation();
                Some(Arc::new(copy))
            })
            .collect()
    }

    /// The part of a generation call's `max_runtime` the generation itself
    /// gets: all of it for a model without tallies, and otherwise
    /// `1 / (1 + 2 PILOT_SHARE)` of it, so that with
    /// [`Self::compare_generation_with_analog`]'s two runs after it, each
    /// [`PILOT_SHARE`] of the generation's time, the call keeps within
    /// `max_runtime`.
    pub fn generation_runtime(&self, max_runtime: Option<f64>) -> Option<f64> {
        if self.tallies.is_empty() {
            return max_runtime;
        }
        max_runtime.map(|t| t / (1.0 + 2.0 * PILOT_SHARE))
    }

    /// Run the model's tallies twice after a generation, analog and under
    /// `windows`, each for [`PILOT_SHARE`] of the generation's budget, and
    /// record both runs in `report.pilots`, so the windows' gain can be
    /// weighed against what generating them cost
    /// ([`crate::ww_diagnose::analog_break_even`], whose findings it also
    /// prints). `generation_secs` is the wall-clock time the generation took.
    ///
    /// Each run gets that share of `settings.total_particles` when they alone
    /// bound the generation, and otherwise that share of `generation_secs`
    /// (and of `total_particles`, if set). Nothing runs for a model without
    /// tallies: there is then nothing to weigh the windows on.
    pub fn compare_generation_with_analog(
        &self,
        windows: &[crate::variance_reduction::WeightWindowBounds],
        report: &mut DeGVRReport,
        settings: &TransportSettings,
        generation_secs: f64,
    ) -> Result<(), String> {
        if windows.is_empty() || self.tallies.is_empty() {
            return Ok(());
        }
        let mut s = settings.clone();
        let share = |n: usize| ((n as f64 * PILOT_SHARE).ceil() as usize).max(1);
        s.total_particles = s.total_particles.map(share);
        if settings.max_runtime.is_some() || settings.total_particles.is_none() {
            s.max_runtime = Some((PILOT_SHARE * generation_secs).max(PILOT_MIN_SECS));
        }
        let analog = self.pilot_run(Vec::new(), &s)?;
        let windowed = self.pilot_run(
            windows
                .iter()
                .map(|w| {
                    crate::variance_reduction::VarianceReduction::WeightWindowBounds(Box::new(
                        w.clone(),
                    ))
                })
                .collect(),
            &s,
        )?;
        let (Some(analog), Some(windowed)) = (analog, windowed) else {
            return Ok(());
        };
        report.pilots = Some(GenerationPilots {
            generation_secs,
            analog,
            windowed,
        });
        for f in crate::ww_diagnose::analog_break_even(report) {
            yamc_nuclide::output::warn(f.printed());
        }
        Ok(())
    }

    /// One of [`Self::compare_generation_with_analog`]'s runs: the model's
    /// tallies, fresh, under `variance_reduction`. `None` when a tally cannot
    /// be copied.
    fn pilot_run(
        &self,
        variance_reduction: Vec<crate::variance_reduction::VarianceReduction>,
        settings: &TransportSettings,
    ) -> Result<Option<PilotRun>, String> {
        let Some(tallies) = self.fresh_tallies() else {
            return Ok(None);
        };
        let mut pilot = self.clone();
        pilot.tallies = tallies;
        pilot.variance_reduction = variance_reduction;
        pilot.convergence_targets = Vec::new();
        pilot.generation_tally_estimates = Vec::new();
        pilot.simulate_transport(settings)?;
        Ok(Some(PilotRun {
            n_histories: pilot.tallies.first().map_or(0, |t| t.get_n_histories()),
            transport_secs: pilot.last_transport_secs.unwrap_or(0.0),
            tally_estimates: Self::tally_estimates(&pilot.tallies),
        }))
    }

    /// The energy edges of this model's tallies that score `particle` (those
    /// with an energy filter and either no particle filter or one for
    /// `particle`), sorted: automatic window groups keep them.
    pub(crate) fn tally_energy_edges(&self, particle: yamc_particle::ParticleType) -> Vec<f64> {
        use yamc_tallies::filter::Filter;
        let mut edges = Vec::new();
        for t in &self.tallies {
            let scores_it = t.filters.iter().all(|f| match f {
                Filter::ParticleType(p) => p.particle_type == particle,
                _ => true,
            });
            if !scores_it {
                continue;
            }
            for f in &t.filters {
                if let Filter::Energy(e) = f {
                    edges.extend(e.bins.iter().copied().filter(|x| x.is_finite() && *x > 0.0));
                }
            }
        }
        edges.sort_by(f64::total_cmp);
        edges.dedup_by(|a, b| (*a - *b).abs() <= 1e-9 * a.abs().max(b.abs()));
        edges
    }

    fn degvr_flux_tallies(
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        fields: &[crate::variance_reduction::WeightWindowGeneratorDeGVR],
    ) -> Result<Vec<Arc<yamc_tallies::Tally>>, String> {
        Self::degvr_flux_tallies_named(generator, fields, "")
    }

    /// [`Self::degvr_flux_tallies`] with `suffix` on each tally's name.
    fn degvr_flux_tallies_named(
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        fields: &[crate::variance_reduction::WeightWindowGeneratorDeGVR],
        suffix: &str,
    ) -> Result<Vec<Arc<yamc_tallies::Tally>>, String> {
        use yamc_particle::ParticleType;
        use yamc_tallies::filter::Filter;
        use yamc_tallies::{EnergyFilter, FluxScore, MeshFilter, ParticleTypeFilter, Score, Tally};
        generator
            .particles
            .iter()
            .zip(fields)
            .map(|(&particle, generator)| {
                let mut tally = Tally::new();
                tally.name = Some(match particle {
                    ParticleType::Neutron => format!("degvr_flux_neutron{suffix}"),
                    ParticleType::Photon => format!("degvr_flux_photon{suffix}"),
                });
                tally.scores = vec![Score::Flux(FluxScore)];
                let mut filters = vec![Filter::Mesh(MeshFilter::new(generator.mesh.clone()))];
                if let Some(bins) = &generator.energy_bins {
                    filters.push(Filter::Energy(EnergyFilter::new(bins.clone())));
                }
                filters.push(Filter::ParticleType(ParticleTypeFilter::new(particle)));
                tally.filters = filters;
                tally.validate()?;
                Ok(Arc::new(tally))
            })
            .collect()
    }

    /// Integrate the macroscopic total cross section along a ray, particle-free:
    /// `tau = sum over segments of Sigma_t(energy) * length`, from `start` along
    /// unit `direction` for up to `max_distance`. Void/vacuum segments (no
    /// material) contribute 0. `photon` selects the photon total attenuation
    /// (`calculate_photon_xs`) over the neutron macroscopic total (MT=1); the
    /// matching per-material XS must be built (see
    /// [`Self::estimate_density_reduction`], which prepares a probe). Used by
    /// DeGVR auto-N to estimate the problem's optical thickness.
    fn integrate_optical_depth(
        &self,
        start: [f64; 3],
        direction: [f64; 3],
        max_distance: f64,
        energy: f64,
        photon: bool,
    ) -> f64 {
        const NUDGE: f64 = 1e-8;
        const MAX_STEPS: usize = 100_000;
        let mut pos = start;
        let mut remaining = max_distance;
        let mut tau = 0.0;
        // The surface just stepped NUDGE past, for the next query.
        let mut on_surface = None;
        let mut cell_idx = match self
            .geometry
            .find_cell_index_along((pos[0], pos[1], pos[2]), direction)
        {
            Some(i) => i,
            None => return 0.0,
        };
        for _ in 0..MAX_STEPS {
            let cells = self.geometry.cells();
            // Photon windows attenuate on the photon total cross section; neutron
            // windows on the neutron macroscopic total (MT=1). Using the wrong one
            // gives a physically wrong optical depth (and thus N).
            let sigma_t = self
                .geometry
                .material_for(&cells[cell_idx])
                .map(|m| {
                    if photon {
                        m.calculate_photon_xs(energy).total
                    } else {
                        m.lookup_xs_by_mt(1, energy)
                    }
                })
                .unwrap_or(0.0);
            let hit = self
                .geometry
                .closest_boundary(cell_idx, pos, direction, on_surface);
            on_surface = hit.as_ref().and_then(|h| h.surface_id).map(|surface_id| {
                crate::geometry::backend::OnSurface {
                    surface_id,
                    offset: NUDGE,
                }
            });
            let d = hit.map(|h| h.distance).unwrap_or(remaining);
            let seg = d.min(remaining);
            tau += sigma_t * seg;
            remaining -= seg;
            if remaining <= NUDGE {
                break;
            }
            pos = [
                pos[0] + direction[0] * (d + NUDGE),
                pos[1] + direction[1] * (d + NUDGE),
                pos[2] + direction[2] * (d + NUDGE),
            ];
            cell_idx = match self.geometry.find_cell_index((pos[0], pos[1], pos[2])) {
                Some(i) => i,
                None => break, // left the geometry (vacuum)
            };
        }
        tau
    }

    /// A representative source point, energy, and particle type for the auto-N
    /// ray-trace: the dominant source (max strength), with its spatial + energy
    /// distributions sampled under a fixed seed. Exact for a monoenergetic point
    /// source; a representative draw for distributed / spectrum sources. The
    /// particle type distinguishes a photon *source* (whose energy is the
    /// representative photon energy) from a neutron source that only *drives*
    /// secondary / decay photons.
    fn representative_source(
        &self,
    ) -> Result<([f64; 3], f64, yamc_particle::ParticleType), String> {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        if let Some(s) = &self.surface_source {
            let mut rng = StdRng::seed_from_u64(0x0DE6_2023);
            let first = s.sample(&mut rng);
            let kind = first.particle_type;
            let draws: Vec<f64> = (0..64)
                .map(|_| s.sample(&mut rng))
                .filter(|p| p.particle_type == kind)
                .map(|p| p.energy)
                .chain([first.energy])
                .collect();
            let mean = draws.iter().sum::<f64>() / draws.len() as f64;
            return Ok((first.position, mean, kind));
        }
        let src = self
            .sources
            .iter()
            .max_by(|a, b| {
                a.strength()
                    .partial_cmp(&b.strength())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .ok_or("DeGVR auto density_reduction requires at least one source")?;
        let s = src.source();
        let mut rng = StdRng::seed_from_u64(0x0DE6_2023);
        let pos = s.space.sample(&mut rng);
        // Representative energy: mean of several draws (exact when monoenergetic).
        let e = (0..64).map(|_| s.energy.sample(&mut rng)).sum::<f64>() / 64.0;
        Ok((pos, e, src.particle_type()))
    }

    /// A high percentile of the per-voxel optical depth from `src_pos` to each
    /// window-mesh voxel center, integrated at `energy` using photon attenuation
    /// (`photon`) or the neutron macroscopic total (MT=1). `self` must already
    /// carry original-density macroscopic XS (and photon element data when
    /// `photon`). Drives the auto DeGVR N via `WeightWindowGeneratorDeGVR::n_from_tau`.
    fn optical_depth_percentile(
        &self,
        src_pos: [f64; 3],
        mesh: &yamc_tallies::RegularRectangularMesh,
        energy: f64,
        photon: bool,
    ) -> f64 {
        let ll = mesh.lower_left();
        let w = mesh.width();
        let [nx, ny, nz] = mesh.shape();
        let nv = nx * ny * nz;
        // Cap candidate targets on very fine meshes (a strided scan still spans
        // the depth distribution).
        let stride = (nv / 30_000).max(1);
        // The rays are independent, so they are traced in parallel: on the
        // full-density tokamak benchmark one core took 50 s for each estimate.
        let mut taus: Vec<f64> = (0..nv)
            .into_par_iter()
            .step_by(stride)
            .filter_map(|flat| {
                let (ix, iy, iz) = (flat % nx, (flat / nx) % ny, flat / (nx * ny));
                let center = [
                    ll[0] + (ix as f64 + 0.5) * w[0],
                    ll[1] + (iy as f64 + 0.5) * w[1],
                    ll[2] + (iz as f64 + 0.5) * w[2],
                ];
                let dv = [
                    center[0] - src_pos[0],
                    center[1] - src_pos[1],
                    center[2] - src_pos[2],
                ];
                let l = (dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]).sqrt();
                if l <= 0.0 {
                    return None;
                }
                let dir = [dv[0] / l, dv[1] / l, dv[2] / l];
                Some(self.integrate_optical_depth(src_pos, dir, l, energy, photon))
            })
            .collect();
        // Use a high percentile of the per-voxel optical depth, not the raw max.
        // For a box shield the single deepest voxel is a far corner reached by a
        // grazing oblique ray through several wall-thicknesses, which
        // over-estimates the depth that should set the windows. A percentile
        // rejects that rare corner while preserving a sphere's radial edge (a
        // large fraction of a cubic mesh's voxels sit at the sphere surface / in
        // the surrounding shell, all at the full radial depth).
        const DEPTH_PERCENTILE: f64 = 0.90;
        taus.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        if taus.is_empty() {
            0.0
        } else {
            let idx = (((taus.len() - 1) as f64) * DEPTH_PERCENTILE).round() as usize;
            taus[idx]
        }
    }

    /// Estimate the DeGVR density-reduction factor `N` from the problem's optical
    /// thickness via a particle-free ray-trace from the source to the deepest
    /// mesh voxel. With several requested particles the per-species estimates are
    /// combined by taking the **max** N (thinnest fiducial), so one reduced-density
    /// pair seeds every field. Returns `(n, tau)` for the species with the largest
    /// tau, which sets the max N; where every species sits on the floor of `N`,
    /// the tau is still the deepest species'. The current model is not mutated
    /// (works on a probe clone).
    ///
    /// A photon window's ray-trace integrates the photon attenuation at a
    /// *photon* energy: the source energy when photons are emitted by a photon
    /// source, else the `photon_energy` override or a representative secondary /
    /// decay gamma energy. It must not use the driving neutron energy (14 MeV
    /// attenuation is unlike ~MeV-gamma attenuation). Neutron windows use the
    /// neutron source energy and MT=1.
    pub fn estimate_density_reduction(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
    ) -> Result<(f64, f64), String> {
        use yamc_particle::ParticleType;
        let (src_pos, src_e, src_ptype) = self.representative_source()?;
        let wants_photon = generator.particles.contains(&ParticleType::Photon);
        // Probe carrying original-density macroscopic XS. If any photon window is
        // requested we need the photon attenuation, so keep secondary-photon
        // transport on: `prepare_transport_data` then builds the per-material
        // photon element data that `calculate_photon_xs` reads. Otherwise MT=1
        // suffices and photon init is skipped.
        let mut probe = self.clone();
        probe.transport_secondary_photons = wants_photon;
        probe.variance_reduction = Vec::new();
        probe.prepare_transport_data(&[1], false, false)?;

        let mut best: Option<(f64, f64)> = None;
        for &particle in &generator.particles {
            let photon = particle == ParticleType::Photon;
            let energy = if photon {
                generator.photon_energy.unwrap_or({
                    if src_ptype == ParticleType::Photon {
                        src_e
                    } else {
                        crate::variance_reduction::DEGVR_PHOTON_REP_ENERGY_EV
                    }
                })
            } else {
                src_e
            };
            let tau = probe.optical_depth_percentile(src_pos, &generator.mesh, energy, photon);
            let n = crate::variance_reduction::WeightWindowGeneratorDeGVR::n_from_tau(tau);
            // N does not fall as tau grows, so the deepest species sets it; on the
            // floor every species ties on N and the reported tau stays the deepest.
            if best.is_none_or(|(_, bt)| tau > bt) {
                best = Some((n, tau));
            }
        }
        best.ok_or_else(|| {
            "WeightWindowGeneratorDeGVR requires at least one particle type".to_string()
        })
    }

    /// [`Self::estimate_density_reduction`] on `threads` threads (a
    /// generation's own), or on all of them when `None`.
    fn estimate_density_reduction_on(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        threads: Option<usize>,
    ) -> Result<(f64, f64), String> {
        match threads.and_then(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok()) {
            Some(pool) => pool.install(|| self.estimate_density_reduction(generator)),
            None => self.estimate_density_reduction(generator),
        }
    }

    /// The particles generation makes windows for when a generator names
    /// none: those the sources emit, and photons too when the model
    /// transports secondary photons and a tally scores them (a tally with a
    /// photon filter, or with no particle filter at all), neutrons first.
    pub fn default_window_particles(&self) -> Vec<yamc_particle::ParticleType> {
        use yamc_particle::ParticleType;
        use yamc_tallies::filter::Filter;
        let mut out: Vec<ParticleType> = Vec::new();
        let recorded = self.surface_source.iter().flat_map(|s| s.particles());
        for p in self
            .sources
            .iter()
            .map(|s| s.particle_type())
            .chain(recorded.copied())
        {
            if !out.contains(&p) {
                out.push(p);
            }
        }
        if out.is_empty() {
            out.push(ParticleType::Neutron);
        }
        if self.transport_secondary_photons && !out.contains(&ParticleType::Photon) {
            let scores_photons = self.tallies.iter().any(|t| {
                t.filters.iter().all(|f| match f {
                    Filter::ParticleType(p) => p.particle_type == ParticleType::Photon,
                    _ => true,
                })
            });
            if scores_photons {
                out.push(ParticleType::Photon);
            }
        }
        out.sort_by_key(|p| match p {
            ParticleType::Neutron => 0,
            ParticleType::Photon => 1,
        });
        out
    }

    /// The window mesh generation uses when a generator gives none: the
    /// geometry's bounding box in voxels about one mean free path wide, at
    /// the source energy, in its most attenuating material.
    ///
    /// A window can only fall as fast as particles can be split to follow
    /// it, about a factor of `max_split` per check, and the flux in a shield
    /// falls about e-fold per mean free path: voxels much wider leave the
    /// windows too coarse to follow it, much narrower spend the generation's
    /// histories on bins it cannot resolve. For 14 MeV neutrons in concrete
    /// that is about 10 cm. The voxel count is kept between
    /// [`DEFAULT_WINDOW_MESH_MIN_VOXELS`] and
    /// [`DEFAULT_WINDOW_MESH_MAX_VOXELS`] by coarsening or refining every
    /// axis alike; each axis then has a whole number of voxels, so they are
    /// cubes only to within that rounding. The mean free path is the source
    /// particle's, from the largest macroscopic total cross section of any
    /// material in the geometry at the representative source energy (for a
    /// photon source, the generator's photon energy when it sets one). It is
    /// the source particle's even when photons made in the run are generated
    /// too: they are made where the neutrons go, so their flux falls with the
    /// neutrons', and voxels a photon mean free path wide (2 cm in steel,
    /// against 5 cm for 14 MeV neutrons) left a coupled generation's passes
    /// splitting at every face and its windows unconverged.
    pub fn default_window_mesh(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
    ) -> Result<yamc_tallies::RegularRectangularMesh, String> {
        use yamc_particle::ParticleType;
        let bb = self.geometry.bounding_box();
        let extent: Vec<f64> = (0..3)
            .map(|a| bb.upper_right[a] - bb.lower_left[a])
            .collect();
        if !extent.iter().all(|e| e.is_finite() && *e > 0.0) {
            return Err(
                "the geometry has no finite bounding box, so no window mesh can be chosen \
                 for it: give WeightWindowGeneratorDeGVR a mesh"
                    .to_string(),
            );
        }
        let (_, src_e, src_ptype) = self.representative_source()?;
        let wants_photon = generator.particles.contains(&ParticleType::Photon);
        let mut probe = self.clone();
        probe.transport_secondary_photons = wants_photon;
        probe.variance_reduction = Vec::new();
        probe.prepare_transport_data(&[1], false, false)?;
        let photon = src_ptype == ParticleType::Photon;
        let energy = if photon {
            generator.photon_energy.unwrap_or(src_e)
        } else {
            src_e
        };
        let mut sigma_max = 0.0_f64;
        for cell in probe.geometry.cells() {
            if let Some(m) = probe.geometry.material_for(cell) {
                let sigma = if photon {
                    m.calculate_photon_xs(energy).total
                } else {
                    m.lookup_xs_by_mt(1, energy)
                };
                if sigma.is_finite() {
                    sigma_max = sigma_max.max(sigma);
                }
            }
        }
        let volume: f64 = extent.iter().product();
        let voxels_at = |h: f64| volume / (h * h * h);
        let mut h = if sigma_max > 0.0 {
            1.0 / sigma_max
        } else {
            (volume / DEFAULT_WINDOW_MESH_MIN_VOXELS as f64).cbrt()
        };
        if voxels_at(h) > DEFAULT_WINDOW_MESH_MAX_VOXELS as f64 {
            h = (volume / DEFAULT_WINDOW_MESH_MAX_VOXELS as f64).cbrt();
        }
        if voxels_at(h) < DEFAULT_WINDOW_MESH_MIN_VOXELS as f64 {
            h = (volume / DEFAULT_WINDOW_MESH_MIN_VOXELS as f64).cbrt();
        }
        let shape = [0, 1, 2].map(|a| ((extent[a] / h).round() as usize).max(1));
        yamc_tallies::RegularRectangularMesh::try_new(bb.lower_left, bb.upper_right, shape)
    }

    /// Windows generated on a mesh chosen for them: the importance
    /// gradients a short generation measures on a coarse probe mesh set
    /// each axis's voxel width. `generator.mesh` is ignored.
    ///
    /// The probe runs [`Self::generate_weight_windows`] on about
    /// [`WINDOW_MESH_PROBE_VOXELS`] near cubes over the geometry's bounding
    /// box, with [`WINDOW_MESH_PROBE_SHARE`] of `settings.max_runtime`. Its
    /// importance pass credits each window bin with the score that passed
    /// through it, the flux times the importance there: where the response
    /// flows. Along each axis, across every pair of neighbouring bins in an
    /// energy group, the windows' change in e-folds per cm is weighed by that
    /// score (the geometric mean of the two bins'), and the gradient below
    /// which [`WINDOW_MESH_GRADIENT_QUANTILE`] of the weight lies sets the
    /// axis's voxel width: [`WINDOW_MESH_EFOLDS_PER_VOXEL`] e-folds of
    /// importance per voxel, a fivefold fall. A slab shield gets voxels thin
    /// through it and wide across it, a duct narrow ones across it and long
    /// ones along it, and a void the particles stream through wide ones. No
    /// axis's voxels are more than [`WINDOW_MESH_MAX_ASPECT`] times wider than
    /// another's, and the widths are then scaled alike to between
    /// [`DEFAULT_WINDOW_MESH_MIN_VOXELS`] and [`DEFAULT_WINDOW_MESH_MAX_VOXELS`]
    /// voxels. The windows are generated on that mesh in the time left.
    ///
    /// A generator without the importance pass, or with `targets`, gets
    /// [`Self::default_window_mesh`] without a probe. One whose probe
    /// resolved no gradient gets the coarsest mesh, about
    /// [`DEFAULT_WINDOW_MESH_MIN_VOXELS`] near cubes (see
    /// `chosen_window_shape`). The report's `mesh` says which.
    ///
    /// A model with tallies whose estimated optical depth (an automatic `N`)
    /// exceeds [`DENSITY_RAMP_OPTICAL_DEPTH`] is too deep for one generation:
    /// its passes never carry a particle to the tallies, and windows from
    /// them read the tallies orders of magnitude low. Its windows come from a
    /// density ramp instead (see `Self::generate_weight_windows_by_density_ramp`).
    pub fn generate_weight_windows_on_adapted_mesh(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        relative_error: Option<f64>,
    ) -> Result<
        (
            Vec<crate::variance_reduction::WeightWindowBounds>,
            DeGVRReport,
        ),
        String,
    > {
        // Sampling a source that a run would refuse spins, then panics.
        self.validate_source_domains()?;
        let mut chosen = generator.clone();
        if !generator.importance || !generator.targets.is_empty() {
            chosen.mesh = self.default_window_mesh(generator)?;
            let (windows, mut report) =
                self.generate_weight_windows(&chosen, settings, relative_error)?;
            report.mesh = Some(WindowMeshAdaptation {
                probe_shape: None,
                probe_seconds: 0.0,
                gradient: None,
                widths: chosen.mesh.width(),
                probe_guided: false,
            });
            return Ok((windows, report));
        }
        if generator.density_reduction.is_none() && !self.tallies.is_empty() {
            // The depth is traced to the voxels of a mesh over the whole
            // model: the generator's own mesh is a placeholder here.
            let mut whole = generator.clone();
            whole.mesh = self.default_window_mesh(generator)?;
            let (_, tau) = self.estimate_density_reduction_on(&whole, settings.threads)?;
            if tau > DENSITY_RAMP_OPTICAL_DEPTH {
                return self.generate_weight_windows_by_density_ramp(
                    generator,
                    settings,
                    relative_error,
                    tau,
                );
            }
        }
        let start = std::time::Instant::now();
        let bb = self.geometry.bounding_box();
        let extent: [f64; 3] = std::array::from_fn(|a| bb.upper_right[a] - bb.lower_left[a]);
        if !extent.iter().all(|e| e.is_finite() && *e > 0.0) {
            return Err(
                "the geometry has no finite bounding box, so no window mesh can be chosen \
                 for it: give WeightWindowGeneratorDeGVR a mesh"
                    .to_string(),
            );
        }
        let probe_shape = near_cubes(extent, WINDOW_MESH_PROBE_VOXELS);
        let mut probe = generator.clone();
        probe.mesh = yamc_tallies::RegularRectangularMesh::try_new(
            bb.lower_left,
            bb.upper_right,
            probe_shape,
        )?;
        let mut probe_settings = settings.clone();
        probe_settings.max_runtime = settings.max_runtime.map(|t| t * WINDOW_MESH_PROBE_SHARE);
        // With tallies to credit, the probe only has to find the shape of the
        // importance: its flux passes stop at a looser error, and its
        // importance pass explores briefly and then refines until the
        // credited tallies reach a modest error.
        let guided = !self.tallies.is_empty();
        let (probe_relative_error, probe_plan) = if guided {
            (
                relative_error.map(|r| r.max(WINDOW_MESH_PROBE_RELATIVE_ERROR)),
                ImportancePlan {
                    explore: Some(WINDOW_MESH_PROBE_EXPLORE_SHARE),
                    target: Some(WINDOW_MESH_PROBE_IMPORTANCE_TARGET),
                    ..ImportancePlan::default()
                },
            )
        } else {
            (relative_error, ImportancePlan::default())
        };
        let (probe_windows, probe_report, credit) = self.generate_weight_windows_crediting(
            &probe,
            &probe_settings,
            probe_relative_error,
            &probe_plan,
        )?;
        let probe_seconds = start.elapsed().as_secs_f64();
        let gradient = (!credit.is_empty()).then(|| {
            importance_gradients(
                &probe.mesh,
                &probe_windows,
                &credit,
                WINDOW_MESH_GRADIENT_QUANTILE,
            )
        });
        chosen.mesh = yamc_tallies::RegularRectangularMesh::try_new(
            bb.lower_left,
            bb.upper_right,
            chosen_window_shape(extent, gradient),
        )?;
        // What the probe left, though never under half the rest's share, so
        // a probe that overran its share leaves the generation time to run.
        let mut rest = settings.clone();
        rest.max_runtime = settings
            .max_runtime
            .map(|t| (t - probe_seconds).max(0.5 * (1.0 - WINDOW_MESH_PROBE_SHARE) * t));
        // With tallies, the probe's windows stand in for the flux passes on
        // the chosen mesh, and its importance pass refines under them: first
        // for a floor of a multiple of the probe's time, then until the
        // credited tallies reach their target, within a larger multiple of
        // the probe's time. Only when the
        // probe's own flux passes reached their relative error, though:
        // windows from passes a budget cut short leave the importance pass
        // too little to start from (4,000-history generations of a rod
        // resolved an importance in 2% to 30% of the window bins under them,
        // against 80% under the chosen mesh's own flux passes).
        let converged = |p: &DeGVRPass| p.stop_reason == StopReason::ConvergenceTargets;
        let probe_guided =
            guided && converged(&probe_report.fiducial) && converged(&probe_report.asymptotic);
        let plan = if probe_guided {
            ImportancePlan {
                guide: Some(probe_windows.as_slice()),
                guide_only: true,
                // The probe's importance pass ran the model's tallies under
                // windows of its own: their means are what a first sub-pass
                // here would measure again, so the pass credits from the start.
                tally_means: Some(probe_report.tally_estimates.as_slice()),
                target: Some(WINDOW_MESH_IMPORTANCE_TARGET),
                floor_secs: Some(WINDOW_MESH_IMPORTANCE_FLOOR * probe_seconds),
                cap_secs: Some(WINDOW_MESH_IMPORTANCE_CAP * probe_seconds),
                ..ImportancePlan::default()
            }
        } else {
            ImportancePlan::default()
        };
        let (windows, mut report, _) =
            self.generate_weight_windows_crediting(&chosen, &rest, relative_error, &plan)?;
        if probe_guided {
            // The flux passes these windows rest on are the probe's.
            report.fiducial = probe_report.fiducial;
            report.asymptotic = probe_report.asymptotic;
        }
        report.mesh = Some(WindowMeshAdaptation {
            probe_shape: Some(probe_shape),
            probe_seconds,
            gradient,
            widths: chosen.mesh.width(),
            probe_guided,
        });
        Ok((windows, report))
    }

    /// Windows for a model too deep for one generation (an estimated optical
    /// depth `tau` above [`DENSITY_RAMP_OPTICAL_DEPTH`]), by a density ramp
    /// over the densities [`density_ramp`] gives:
    ///
    /// 1. [`Self::generate_weight_windows_on_adapted_mesh`] on the model at the
    ///    first density, where the optical depth is
    ///    [`DENSITY_RAMP_START_OPTICAL_DEPTH`], with
    ///    [`DENSITY_RAMP_START_SHARE`] of `settings.max_runtime`.
    /// 2. At each higher density in turn, those windows carried up
    ///    ([`crate::variance_reduction::WeightWindowBounds::carried_to_density`])
    ///    guide an importance pass on the model at that density, which runs
    ///    under them in place of flux passes and keeps them where it resolves
    ///    no importance, on a mesh refined from the first generation's (see
    ///    [`density_ramp_mesh`]). Its windows guide the next.
    ///
    /// Every window these passes run under is blended between voxel centres
    /// (`interpolated`), and so are the windows returned. Across a shield's
    /// voxel the windows fall by decades: on the tokamak benchmark, at 80% of
    /// its density, the same windows read the neutron dose 9.1e-11 blended
    /// (5%, two seeds within 1.3%) and 1.2e-11 to 2.0e-11 not.
    ///
    /// Each pass at a higher density runs for its share of what the budget
    /// leaves, in proportion to its density, or without a budget
    /// [`WINDOW_MESH_IMPORTANCE_CAP`] times the first generation's time: all
    /// of it under the guide, as a pass that ends on its tallies' target
    /// stops before it resolves the deep bins. The report is the last
    /// pass's, with the first generation's flux passes, mesh and the ramp
    /// (`density_ramp`).
    ///
    /// These passes split a history less than a run does where time bounds
    /// them (see `density_ramp_split_limits`).
    fn generate_weight_windows_by_density_ramp(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        relative_error: Option<f64>,
        tau: f64,
    ) -> Result<
        (
            Vec<crate::variance_reduction::WeightWindowBounds>,
            DeGVRReport,
        ),
        String,
    > {
        let start = std::time::Instant::now();
        let densities = density_ramp(tau);
        let first = densities[0];
        let mut first_settings = settings.clone();
        first_settings.max_runtime = settings.max_runtime.map(|t| t * DENSITY_RAMP_START_SHARE);
        let (mut windows, first_report) = self
            .scaled_density_copy(first)?
            .generate_weight_windows_on_adapted_mesh(generator, &first_settings, relative_error)?;
        let first_seconds = start.elapsed().as_secs_f64();
        let first_mesh = windows
            .first()
            .ok_or("the density ramp's first generation made no windows")?
            .mesh
            .clone();
        let mut chosen = generator.clone();
        chosen.mesh = density_ramp_mesh(&first_mesh, first)?;
        let mut ramp = vec![(
            first,
            first_report
                .importance
                .clone()
                .unwrap_or_else(|| first_report.asymptotic.clone()),
        )];
        let mut density = first;
        let mut last = None;
        for (k, &d) in densities.iter().enumerate().skip(1) {
            let guide: Vec<_> = windows
                .iter()
                .map(|w| {
                    let mut carried = w.carried_to_density(d / density);
                    carried.interpolated = true;
                    carried
                })
                .collect();
            let secs = match settings.max_runtime {
                Some(t) => {
                    let ahead: f64 = densities[k..].iter().sum();
                    (t - start.elapsed().as_secs_f64()).max(1.0) * d / ahead
                }
                None => WINDOW_MESH_IMPORTANCE_CAP * first_seconds,
            };
            let mut step = settings.clone();
            step.max_runtime = settings.max_runtime.map(|_| secs);
            let plan = ImportancePlan {
                guide: Some(guide.as_slice()),
                guide_only: true,
                target: Some(WINDOW_MESH_IMPORTANCE_TARGET),
                floor_secs: Some(secs),
                cap_secs: Some(secs),
                blend: true,
                keep_guide: true,
                ..ImportancePlan::default()
            };
            let mut model = if d < 1.0 {
                self.scaled_density_copy(d)?
            } else {
                self.clone()
            };
            model.split_limits = density_ramp_split_limits(settings);
            let (next, report, _) =
                model.generate_weight_windows_crediting(&chosen, &step, relative_error, &plan)?;
            ramp.push((
                d,
                report
                    .importance
                    .clone()
                    .unwrap_or_else(|| report.asymptotic.clone()),
            ));
            windows = next;
            density = d;
            last = Some(report);
        }
        let mut report = last.ok_or("a density ramp has at least one step")?;
        // The flux passes these windows rest on are the first generation's,
        // at its density over its N.
        report.density_reduction = first_report.density_reduction / first;
        report.optical_depth = Some(tau);
        report.fiducial = first_report.fiducial;
        report.asymptotic = first_report.asymptotic;
        report.mesh = first_report.mesh.map(|m| WindowMeshAdaptation {
            widths: chosen.mesh.width(),
            probe_guided: true,
            ..m
        });
        report.density_ramp = Some(ramp);
        for w in &mut windows {
            w.interpolated = true;
        }
        Ok((windows, report))
    }

    /// The importance pass's share of a generation's time, in units of the
    /// fiducial and asymptotic passes' time together: one for each group the
    /// importance is estimated in, as every group's bins need about the
    /// statistics one group's do.
    fn importance_groups(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
    ) -> usize {
        use crate::variance_reduction::WeightWindowGeneratorDeGVR;
        generator
            .particles
            .iter()
            .map(|&p| {
                if generator.auto_energy_groups {
                    WeightWindowGeneratorDeGVR::with_kept_edges(
                        WeightWindowGeneratorDeGVR::importance_energy_bins(p),
                        &self.tally_energy_edges(p),
                    )
                    .len()
                        - 1
                } else {
                    generator.n_groups()
                }
            })
            .max()
            .unwrap_or(1)
    }

    /// Generate weight windows with the DeGVR method (density-extrapolation).
    ///
    /// Runs two reduced-density fixed-source passes internally: a low-density
    /// fiducial pass (all densities / N, analog) and a half-reduction
    /// asymptotic pass (all densities / (N / 2)) that applies the fiducial
    /// windows so it reaches the whole mesh. It extrapolates the two flux
    /// fields back to the original density and returns one
    /// [`crate::variance_reduction::WeightWindowBounds`] per requested particle
    /// (in `generator.particles` order) for a clean production run, with a
    /// [`DeGVRReport`] of what the passes did. `settings`
    /// controls the (throwaway) generation passes. The current model is not
    /// mutated.
    ///
    /// For a coupled request (`particles = [Neutron, Photon]`) both windows come
    /// from the **same** pair of passes: the fiducial pass tallies one flux mesh
    /// per particle and builds a fiducial window each; the asymptotic pass
    /// applies *all* the fiducial windows at once and re-tallies every field.
    /// A single N (the max over species when auto) keeps the fiducial thin enough
    /// to seed each field. The photon field captures secondary photons (and, in a
    /// N1S run, decay photons) transported alongside the neutrons.
    ///
    /// Each pass stops at the first of `settings.total_particles` (histories
    /// per pass), its share of `settings.max_runtime` or, with
    /// `relative_error`, once 95% of the scored window-mesh bins of every
    /// requested field reach that relative error (a
    /// [`yamc_tallies::ConvergenceMetric::BinRelativeError`] target). One
    /// target serves both passes: they score the same mesh, and the asymptotic
    /// pass gets there sooner under the fiducial windows. The model's own
    /// convergence targets watch its own tallies, which the passes replace, so
    /// they do not apply here.
    ///
    /// `settings.max_runtime` bounds the whole generation, not each pass (see
    /// `GenerationClock`): the passes share it in the proportions they take
    /// when nothing binds, and what one pass leaves goes to those after it.
    pub fn generate_weight_windows(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        relative_error: Option<f64>,
    ) -> Result<
        (
            Vec<crate::variance_reduction::WeightWindowBounds>,
            DeGVRReport,
        ),
        String,
    > {
        self.generate_weight_windows_crediting(
            generator,
            settings,
            relative_error,
            &ImportancePlan::default(),
        )
        .map(|(windows, report, _)| (windows, report))
    }

    /// [`Self::generate_weight_windows`], with, per particle, what the
    /// importance pass credited to each window bin (see [`BinCredit`]); empty
    /// without an importance pass or when it resolved no importance.
    ///
    /// The windows are snapped to the grid
    /// ([`crate::variance_reduction::WeightWindowBounds::snap_to_grid`]), so
    /// a fixed seed gives the same windows on every call, on any number of
    /// threads.
    #[allow(clippy::type_complexity)]
    fn generate_weight_windows_crediting(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        relative_error: Option<f64>,
        plan: &ImportancePlan<'_>,
    ) -> Result<
        (
            Vec<crate::variance_reduction::WeightWindowBounds>,
            DeGVRReport,
            Vec<BinCredit>,
        ),
        String,
    > {
        let (mut windows, report, credit) =
            self.generate_weight_windows_unsnapped(generator, settings, relative_error, plan)?;
        for w in &mut windows {
            w.snap_to_grid();
        }
        Ok((windows, report, credit))
    }

    /// [`Self::generate_weight_windows_crediting`] before its windows are
    /// snapped to the grid.
    #[allow(clippy::type_complexity)]
    fn generate_weight_windows_unsnapped(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        relative_error: Option<f64>,
        plan: &ImportancePlan<'_>,
    ) -> Result<
        (
            Vec<crate::variance_reduction::WeightWindowBounds>,
            DeGVRReport,
            Vec<BinCredit>,
        ),
        String,
    > {
        use crate::variance_reduction::{VarianceReduction, WeightWindowBounds};
        use yamc_tallies::{ConvergenceMetric, ConvergenceTarget};
        let clock = GenerationClock::start(settings.max_runtime);
        generator.validate()?;
        // Sampling a source that a run would refuse spins, then panics.
        self.validate_source_domains()?;
        if let Some(r) = relative_error.filter(|r| !(*r > 0.0 && r.is_finite())) {
            return Err(format!(
                "relative_error must be positive and finite, got {r}"
            ));
        }
        if settings.total_particles.is_none()
            && settings.max_runtime.is_none()
            && relative_error.is_none()
        {
            return Err(
                "generate_weight_windows needs a stop condition: set relative_error, \
                 total_particles and/or max_runtime"
                    .to_string(),
            );
        }
        let targets: Vec<ConvergenceTarget> = relative_error
            .map(|r| ConvergenceTarget::new(ConvergenceMetric::BinRelativeError, r))
            .into_iter()
            .collect();
        // Resolve N (one N for every species): explicit override, or auto from a
        // particle-free optical-depth ray-trace (max over species).
        let (n, optical_depth) = match generator.density_reduction {
            Some(explicit) => (explicit, None),
            None => {
                let (n, tau) = self.estimate_density_reduction_on(generator, settings.threads)?;
                if self.verbose.summary {
                    println!(
                        "DeGVR auto density_reduction: N = {n:.2} (estimated optical depth tau = {tau:.2})"
                    );
                }
                (n, Some(tau))
            }
        };
        if !generator.targets.is_empty() {
            return self
                .generate_local_weight_windows(
                    generator,
                    settings,
                    &clock,
                    &targets,
                    n,
                    optical_depth,
                )
                .map(|(windows, report)| (windows, report, Vec::new()));
        }
        let nv = generator.mesh.num_voxels();
        let particles = &generator.particles;
        let births = self.normalisation_births();
        // The importance pass takes as long as the two passes before it for
        // each of its groups, so of a time budget the fiducial and asymptotic
        // passes get a share each and the importance pass the groups' shares.
        // One that stops on its credited tallies' target (an adapted mesh's
        // probe's) is held one group's shares: it stops well before its
        // groups' time, and its windows guide the generation only if these
        // passes reached their relative error. Held every group's, a coupled
        // probe's asymptotic pass had a thirteenth of the probe's time, and
        // on 4 and 8 threads stopped on it short of its error.
        let importance_groups = if generator.importance {
            self.importance_groups(generator)
        } else {
            0
        };
        let held_groups = if plan.target.is_some() {
            importance_groups.min(1)
        } else {
            importance_groups
        };
        let importance_shares = 2.0 * held_groups as f64;
        // The groups each particle's fiducial flux is scored in: the given
        // ones, or with an automatic grouping that particle's fine groups.
        // Windows from importances choose their groups in the importance
        // pass, so their passes need only one.
        let flux_groups_chosen = generator.auto_energy_groups && !generator.importance;
        let fine: Vec<_> = particles
            .iter()
            .map(|&particle| {
                if generator.importance && generator.auto_energy_groups {
                    // The importance's own coarse groups, so its pass runs
                    // under windows that follow each group's flux.
                    generator.with_energy_bins(Some(
                        crate::variance_reduction::WeightWindowGeneratorDeGVR::with_kept_edges(
                            crate::variance_reduction::WeightWindowGeneratorDeGVR::importance_energy_bins(
                                particle,
                            ),
                            &self.tally_energy_edges(particle),
                        ),
                    ))
                } else if flux_groups_chosen {
                    generator.with_energy_bins(Some(
                        crate::variance_reduction::WeightWindowGeneratorDeGVR::with_kept_edges(
                            crate::variance_reduction::WeightWindowGeneratorDeGVR::fine_energy_bins(
                                particle,
                            ),
                            &self.tally_energy_edges(particle),
                        ),
                    ))
                } else {
                    generator.clone()
                }
            })
            .collect();

        // A guide that stands in for the flux passes (an adapted mesh's
        // probe, with the model's tallies): no flux passes on this mesh. The
        // guide's windows, read at each voxel's centre, stand in for the
        // flux-based ones: the windows the importance pass falls back on
        // where it resolves nothing, and the scale it matches its own to.
        if let Some(g) = plan
            .guide
            .filter(|_| plan.guide_only && generator.importance && !self.tallies.is_empty())
        {
            use crate::variance_reduction::WeightWindowBounds;
            let [xs, ys, zs] = generator.mesh.centers();
            let [nx, ny, _] = generator.mesh.shape();
            let mut grouped = Vec::with_capacity(particles.len());
            let mut single = Vec::with_capacity(particles.len());
            for (i, &particle) in particles.iter().enumerate() {
                let gw = g
                    .iter()
                    .find(|w| w.particle == particle)
                    .ok_or("the guide has no windows for a generated particle")?;
                let edges = fine[i].energy_bins.clone();
                let ng = fine[i].n_groups();
                let mid = |k: usize| -> f64 {
                    match &edges {
                        Some(ed) => {
                            let (lo, hi) = (ed[k], ed[k + 1]);
                            if lo > 0.0 {
                                (lo * hi).sqrt()
                            } else {
                                0.5 * hi
                            }
                        }
                        None => 1.0e6,
                    }
                };
                let mut lower = Vec::with_capacity(ng * nv);
                for k in 0..ng {
                    let e = mid(k);
                    for v in 0..nv {
                        let (ix, iy, iz) = (v % nx, (v / nx) % ny, v / (nx * ny));
                        lower.push(
                            gw.locate([xs[ix], ys[iy], zs[iz]], e)
                                .map(|b| gw.lower_bounds[b])
                                .unwrap_or(-1.0),
                        );
                    }
                }
                let upper = lower
                    .iter()
                    .map(|&l| if l >= 0.0 { generator.ratio * l } else { -1.0 })
                    .collect();
                grouped.push(WeightWindowBounds {
                    lower_bounds: lower,
                    upper_bounds: upper,
                    ..fine[i].build_bounds(&vec![1.0; ng * nv], particle)
                });
                single.push(
                    generator
                        .with_energy_bins(None)
                        .build_bounds(&vec![1.0; nv], particle),
                );
            }
            // The pass stops on its tallies' targets, within the time left
            // and the plan's cap.
            let cap = match (clock.left(), plan.cap_secs) {
                (Some(left), Some(c)) => left.min(c),
                (Some(left), None) => left,
                (None, Some(c)) => c,
                (None, None) => GUIDE_ONLY_CAP_SECS,
            };
            let ImportanceWindows {
                windows: imp_windows,
                scale,
                pass,
                credited,
                unreached,
                known_share,
                peaks_lowered,
                troughs_raised,
                unresolved_raised,
                credit,
                estimates,
                means_from_plan,
            } = self.importance_windows(
                generator, settings, &targets, &single, &grouped, &births, cap, plan,
            )?;
            let fell_back = known_share.iter().all(|&x| x == 0.0);
            let none = DeGVRPass {
                n_histories: 0,
                stop_reason: StopReason::TotalParticles,
                transport_secs: 0.0,
                bin_relative_error: Vec::new(),
                weight_window_counts: None,
            };
            let windows = if fell_back { grouped } else { imp_windows };
            let report = DeGVRReport {
                decay_photons: self.use_decay_photons,
                density_reduction: n,
                optical_depth,
                fiducial: none.clone(),
                asymptotic: none,
                importance: Some(pass),
                importance_tallies: credited,
                tally_estimates: estimates,
                importance_unreached: unreached,
                importance_known_share: known_share,
                importance_peaks_lowered: peaks_lowered,
                importance_troughs_raised: troughs_raised,
                importance_unresolved_raised: unresolved_raised,
                importance_tally_means_from_probe: means_from_plan,
                fine_energy_bins: fine.into_iter().map(|f| f.energy_bins).collect(),
                window_relative_error: windows
                    .iter()
                    .map(|w| vec![f64::NAN; w.lower_bounds.len()])
                    .collect(),
                source_scale: vec![scale; windows.len()],
                local: None,
                mesh: None,
                density_ramp: None,
                pilots: None,
            };
            return Ok((windows, report, if fell_back { Vec::new() } else { credit }));
        }

        // Fiducial pass: all densities / N, analog; one flux mesh per particle.
        let mut fiducial = self.scaled_density_copy(1.0 / n)?;
        // With an automatic grouping the passes also score each particle's
        // flux summed over energy, and a relative_error stop watches that
        // alone: the fine groups' bins, two per decade, never all reach it,
        // and a pass waiting for them ran to its time limit. The groups are
        // then chosen from as many histories as one group needs.
        let (pass_tallies, pass_targets) = if generator.auto_energy_groups {
            let summed: Vec<_> = particles
                .iter()
                .map(|_| generator.with_energy_bins(None))
                .collect();
            let mut tallies = Self::degvr_flux_tallies(generator, &fine)?;
            tallies.extend(Self::degvr_flux_tallies_named(
                generator, &summed, "_summed",
            )?);
            let watched: Vec<ConvergenceTarget> = targets
                .iter()
                .flat_map(|target| {
                    tallies[particles.len()..]
                        .iter()
                        .map(|t| target.clone().for_name(t.name.clone().unwrap_or_default()))
                })
                .collect();
            (tallies, watched)
        } else {
            (Self::degvr_flux_tallies(generator, &fine)?, targets.clone())
        };
        fiducial.tallies = pass_tallies.clone();
        fiducial.convergence_targets.clone_from(&pass_targets);
        fiducial.variance_reduction = Vec::new();
        fiducial.simulate_transport(&clock.pass(settings, 1.0, 2.0 + importance_shares))?;
        let fiducial_pass = DeGVRPass::of(&fiducial)?.watching(particles.len());
        let mut fiducial_fields: Vec<Vec<f64>> = Vec::with_capacity(particles.len());
        let mut fiducial_windows: Vec<WeightWindowBounds> = Vec::with_capacity(particles.len());
        for (i, &particle) in particles.iter().enumerate() {
            let f = fiducial.tallies[i].get_mean();
            let expected = fine[i].n_groups() * nv;
            if f.len() != expected {
                return Err(format!(
                    "DeGVR fiducial {particle:?} flux tally returned {} bins, expected {expected}",
                    f.len()
                ));
            }
            // The asymptotic pass runs under one window per voxel, from the
            // groups' flux summed: it has only to reach the mesh, and the
            // windows of many fine groups each scaled to its own peak split
            // and roulette particles at every change of group.
            let single = fine[i].with_energy_bins(None);
            fiducial_windows.push(Self::scaled_for_a_pass(
                single.build_bounds(&Self::sum_groups(&f, nv), particle),
                &births,
            ));
            fiducial_fields.push(f);
        }

        // Asymptotic pass: all densities / (N/2), applying every fiducial window.
        let mut asymptotic = self.scaled_density_copy(2.0 / n)?;
        asymptotic.tallies = pass_tallies;
        asymptotic.convergence_targets = pass_targets;
        asymptotic.variance_reduction = fiducial_windows
            .into_iter()
            .map(|w| VarianceReduction::WeightWindowBounds(Box::new(w)))
            .collect();
        asymptotic.simulate_transport(&clock.pass(settings, 1.0, 1.0 + importance_shares))?;
        let asymptotic_pass = DeGVRPass::of(&asymptotic)?.watching(particles.len());

        // Extrapolate each field to the original density and build each window.
        // With an automatic grouping the groups are chosen here, on the
        // extrapolated field: it is the one the windows are built from, at the
        // full density, where flux shapes differ most between energies (at the
        // fiducial density they are flatter, and would merge groups that
        // differ in the real problem). A bin takes part only where both passes
        // scored it well.
        let mut windows = Vec::with_capacity(particles.len());
        let mut window_relative_error = Vec::with_capacity(particles.len());
        let mut source_scale = Vec::with_capacity(particles.len());
        // Each particle's windows of one group, from its extrapolated flux
        // summed over energy: the importance pass runs under them, and they
        // are the reference for its windows.
        let mut single_windows = Vec::with_capacity(particles.len());
        for (i, &particle) in particles.iter().enumerate() {
            let h = asymptotic.tallies[i].get_mean();
            let expected = fine[i].n_groups() * nv;
            if h.len() != expected {
                return Err(format!(
                    "DeGVR asymptotic {particle:?} flux tally returned {} bins, expected {expected}",
                    h.len()
                ));
            }
            let rf = fiducial.tallies[i].get_rel_error();
            let rh = asymptotic.tallies[i].get_rel_error();
            let ng = fine[i].n_groups();
            // The windows, their relative errors, and the field summed over
            // energy that the windows of one group come from.
            let (built, g_error, summed) = if ng == 1 {
                // Each voxel's ratio smoothed with its neighbours' before the
                // extrapolation raises it N - 1-fold.
                let (g, e) = fine[i].extrapolate_smoothed(&fiducial_fields[i], &h, &rf, &rh, n);
                (fine[i].build_bounds(&g, particle), e, g)
            } else {
                // Energy-dependent windows, aligned to the single-group ones
                // (see `WeightWindowGeneratorDeGVR::aligned_field`).
                let bins = fine[i].energy_bins.clone().unwrap_or_default();
                let whole = [bins[0], bins[bins.len() - 1]];
                let f_sum = fine[i].collapse_groups(&bins, &fiducial_fields[i], &whole);
                let h_sum = fine[i].collapse_groups(&bins, &h, &whole);
                let rf_sum =
                    fine[i].collapse_relative_errors(&bins, &fiducial_fields[i], &rf, &whole);
                let rh_sum = fine[i].collapse_relative_errors(&bins, &h, &rh, &whole);
                // The single-group field, smoothed as one group's is.
                let (single, single_error) =
                    fine[i].extrapolate_smoothed(&f_sum, &h_sum, &rf_sum, &rh_sum, n);
                let peak = single
                    .iter()
                    .copied()
                    .filter(|x| x.is_finite())
                    .fold(0.0_f64, f64::max);
                let fine_field = fine[i].aligned_field(
                    &fiducial_fields[i],
                    &h,
                    &rf,
                    &rh,
                    n,
                    &single,
                    &single_error,
                );
                let (field, aligned) = if flux_groups_chosen {
                    let merged = fine[i].merge_energy_groups(
                        &bins,
                        &fine_field,
                        &self.tally_energy_edges(particle),
                    );
                    let field = fine[i].with_energy_bins(Some(merged.clone()));
                    let f_m = fine[i].collapse_groups(&bins, &fiducial_fields[i], &merged);
                    let h_m = fine[i].collapse_groups(&bins, &h, &merged);
                    let rf_m =
                        fine[i].collapse_relative_errors(&bins, &fiducial_fields[i], &rf, &merged);
                    let rh_m = fine[i].collapse_relative_errors(&bins, &h, &rh, &merged);
                    let aligned =
                        field.aligned_field(&f_m, &h_m, &rf_m, &rh_m, n, &single, &single_error);
                    (field, aligned)
                } else {
                    (fine[i].clone(), fine_field)
                };
                (
                    field.build_bounds_at_peak(&aligned.flux, peak, particle),
                    aligned.relative_error,
                    single,
                )
            };
            if generator.importance {
                let one = generator.with_energy_bins(None);
                single_windows.push(one.build_bounds(&summed, particle));
            }
            let (mut built, mut g_error) = (built, g_error);
            source_scale.push(built.normalise_at_births(&births));
            // A bin without a window has no error to speak of.
            for (e, &l) in g_error.iter_mut().zip(&built.lower_bounds) {
                if l < 0.0 {
                    *e = f64::NAN;
                }
            }
            windows.push(built);
            window_relative_error.push(g_error);
        }
        let mut importance_pass = None;
        let mut importance_tallies = Vec::new();
        let mut tally_estimates = Vec::new();
        let mut importance_unreached = Vec::new();
        let mut importance_known_share = Vec::new();
        let mut importance_peaks_lowered = Vec::new();
        let mut importance_troughs_raised = Vec::new();
        let mut importance_unresolved_raised = Vec::new();
        let mut importance_tally_means_from_probe = false;
        let mut importance_credit = Vec::new();
        if generator.importance {
            // As long as the two passes took, for each group the importance
            // is estimated in, within what is left of a time budget.
            let mut cap = (fiducial_pass.transport_secs + asymptotic_pass.transport_secs)
                * importance_groups as f64;
            if let Some(left) = clock.left() {
                cap = cap.min(left);
            }
            let ImportanceWindows {
                windows: imp_windows,
                scale,
                pass,
                credited,
                unreached,
                known_share,
                peaks_lowered,
                troughs_raised,
                unresolved_raised,
                credit,
                estimates,
                means_from_plan,
            } = self.importance_windows(
                generator,
                settings,
                &targets,
                &single_windows,
                &windows,
                &births,
                cap,
                plan,
            )?;
            // With no importance resolved the flux-based windows stand, with
            // their errors and source scale.
            let fell_back = known_share.iter().all(|&s| s == 0.0);
            importance_tallies = credited;
            tally_estimates = estimates;
            importance_unreached = unreached;
            importance_known_share = known_share;
            importance_peaks_lowered = peaks_lowered;
            importance_troughs_raised = troughs_raised;
            importance_unresolved_raised = unresolved_raised;
            importance_tally_means_from_probe = means_from_plan;
            if !fell_back {
                window_relative_error = imp_windows
                    .iter()
                    .map(|w| vec![f64::NAN; w.lower_bounds.len()])
                    .collect();
                source_scale = vec![scale; imp_windows.len()];
                windows = imp_windows;
                importance_credit = credit;
            }
            importance_pass = Some(pass);
        }
        let report = DeGVRReport {
            decay_photons: self.use_decay_photons,
            density_reduction: n,
            optical_depth,
            fiducial: fiducial_pass,
            asymptotic: asymptotic_pass,
            importance: importance_pass,
            importance_tallies,
            tally_estimates,
            importance_unreached,
            importance_known_share,
            importance_peaks_lowered,
            importance_troughs_raised,
            importance_unresolved_raised,
            importance_tally_means_from_probe,
            fine_energy_bins: if flux_groups_chosen {
                fine.into_iter().map(|f| f.energy_bins).collect()
            } else if generator.auto_energy_groups {
                particles
                    .iter()
                    .map(|&p| {
                        Some(
                            crate::variance_reduction::WeightWindowGeneratorDeGVR::with_kept_edges(
                                crate::variance_reduction::WeightWindowGeneratorDeGVR::importance_energy_bins(
                                    p,
                                ),
                                &self.tally_energy_edges(p),
                            ),
                        )
                    })
                    .collect()
            } else {
                Vec::new()
            },
            window_relative_error,
            source_scale,
            local: None,
            mesh: None,
            density_ramp: None,
            pilots: None,
        };
        Ok((windows, report, importance_credit))
    }

    /// Local windows for `generator.targets`: the corridor-masked density ramp.
    ///
    /// 1. Two analog passes at density / N: one from the model's sources and
    ///    one from the targets (particles born uniformly in the target cells,
    ///    isotropic, with the sources' energies). The product of their fluxes,
    ///    voxel by voxel, is a contributon map: large where particles from the
    ///    source pass on their way to the targets. The voxels holding the top
    ///    half of it are the corridor, and outside it the windows are raised by
    ///    the square of the shortfall, so particles there are rouletted rather
    ///    than followed. The ideal local window is the global one divided by
    ///    the contributon flux, which is nearly constant along the corridor,
    ///    so the map needs only the corridor's shape, not its magnitude.
    /// 2. Passes at densities rising 1.6-fold per step to the full density,
    ///    each under masked windows predicted from the passes before it by a
    ///    one-step log-log extrapolation, so no window rests on a long
    ///    extrapolation.
    /// 3. The windows are the full-density flux, masked.
    #[allow(clippy::too_many_arguments)]
    fn generate_local_weight_windows(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        clock: &GenerationClock,
        targets: &[yamc_tallies::ConvergenceTarget],
        n: f64,
        optical_depth: Option<f64>,
    ) -> Result<
        (
            Vec<crate::variance_reduction::WeightWindowBounds>,
            DeGVRReport,
        ),
        String,
    > {
        use crate::variance_reduction::{VarianceReduction, WeightWindowGeneratorDeGVR};
        // `validate` has refused more than one particle with targets but a
        // coupled run's neutrons and photons. The corridor and the ramp are
        // the source particle's; a coupled run's windows then come from the
        // particles' forward importances for the targets.
        let Some(&particle) = generator.particles.first() else {
            return Err("targets= needs a particle".to_string());
        };
        let coupled = generator.particles.len() > 1;
        let source_field = WeightWindowGeneratorDeGVR {
            particles: vec![particle],
            ..generator.clone()
        };
        let generator = &source_field;
        if self.surface_source.is_some() {
            return Err(
                "targets= does not support a surface source: generate the windows \
                        without targets"
                    .to_string(),
            );
        }
        if self.sources.is_empty() || self.sources.iter().any(|s| s.particle_type() != particle) {
            return Err(format!(
                "targets= makes windows for the particle the sources emit, and these sources \
                 do not all emit {}s",
                format!("{particle:?}").to_lowercase()
            ));
        }
        let nv = generator.mesh.num_voxels();
        let ng = generator.n_groups();
        let reverse_sources = self.target_sources(generator)?;
        let births = self.normalisation_births();

        // The two analog passes, the ramp's, and for a coupled run the
        // importance pass, each with an equal share of a time budget.
        let ramp_steps = {
            let (mut d, mut k) = (1.0 / n, 0usize);
            while d < 1.0 {
                d = (d * LOCAL_RAMP_STEP).min(1.0);
                k += 1;
            }
            k
        };
        let passes = (2 + ramp_steps + usize::from(coupled)) as f64;
        let passes_run = std::cell::Cell::new(0.0_f64);
        let one_field = std::slice::from_ref(generator);
        let run_pass = |density: f64,
                        windows: Option<crate::variance_reduction::WeightWindowBounds>,
                        sources: Option<&Vec<yamc_source::source::ParticleSource>>|
         -> Result<(Vec<f64>, Vec<f64>, DeGVRPass), String> {
            let share = clock.pass(settings, 1.0, passes - passes_run.get());
            passes_run.set(passes_run.get() + 1.0);
            let mut pass = self.scaled_density_copy(density)?;
            pass.tallies = Self::degvr_flux_tallies(generator, one_field)?;
            pass.convergence_targets = targets.to_vec();
            pass.variance_reduction = windows
                .into_iter()
                .map(|w| VarianceReduction::WeightWindowBounds(Box::new(w)))
                .collect();
            if let Some(s) = sources {
                pass.sources = s.clone();
            }
            pass.simulate_transport(&share)?;
            let report = DeGVRPass::of(&pass)?;
            let mean = pass.tallies[0].get_mean();
            if mean.len() != ng * nv {
                return Err(format!(
                    "local generation flux tally returned {} bins, expected {}",
                    mean.len(),
                    ng * nv
                ));
            }
            Ok((mean, pass.tallies[0].get_rel_error(), report))
        };

        // 1. The two analog passes, and the corridor mask.
        let d0 = 1.0 / n;
        let (forward, _, forward_pass) = run_pass(d0, None, None)?;
        let (reverse, _, reverse_pass) = run_pass(d0, None, Some(&reverse_sources))?;
        let (mask, corridor_voxels, scored_voxels) =
            WeightWindowGeneratorDeGVR::corridor_mask(&forward, &reverse, ng, nv);
        let masked = |flux: &[f64]| {
            let mut w = generator.build_bounds(flux, particle);
            // Bins are group-major, so bin b is voxel b % nv.
            for (b, (lower, upper)) in w
                .lower_bounds
                .iter_mut()
                .zip(w.upper_bounds.iter_mut())
                .enumerate()
            {
                if *lower >= 0.0 {
                    *lower *= mask[b % nv];
                    *upper *= mask[b % nv];
                }
            }
            w
        };

        // 2. The density ramp.
        let mut densities = vec![d0];
        while *densities.last().unwrap_or(&1.0) < 1.0 {
            let next = (densities.last().copied().unwrap_or(1.0) * LOCAL_RAMP_STEP).min(1.0);
            densities.push(next);
        }
        let mut fields: Vec<Vec<f64>> = vec![forward];
        let mut ramp = Vec::with_capacity(densities.len() - 1);
        let mut last_error = Vec::new();
        for k in 1..densities.len() {
            let predicted = if k >= 2 {
                let p = (densities[k] / densities[k - 1]).ln()
                    / (densities[k - 1] / densities[k - 2]).ln();
                fields[k - 1]
                    .iter()
                    .zip(&fields[k - 2])
                    .map(|(&a, &b)| {
                        if a > 0.0 && b > 0.0 {
                            let g = a * (a / b).powf(p);
                            if g.is_finite() {
                                g
                            } else {
                                0.0
                            }
                        } else {
                            a
                        }
                    })
                    .collect()
            } else {
                fields[0].clone()
            };
            let windows = Self::scaled_for_a_pass(masked(&predicted), &births);
            let (flux, error, pass) = run_pass(densities[k], Some(windows), None)?;
            fields.push(flux);
            last_error = error;
            ramp.push((densities[k], pass));
        }

        // 3. The full-density flux, masked.
        let full = fields.last().cloned().unwrap_or_default();
        let mut windows = masked(&full);
        if coupled {
            let final_pass = ramp
                .last()
                .map(|(_, p)| p.clone())
                .ok_or("the local ramp ran no pass")?;
            return self.coupled_importance_windows(
                generator,
                &clock.pass(settings, 1.0, 1.0),
                targets,
                windows,
                &births,
                CoupledReport {
                    density_reduction: n,
                    optical_depth,
                    forward: forward_pass,
                    final_pass,
                    local: LocalGeneration {
                        targets: generator.targets.clone(),
                        reverse: reverse_pass,
                        ramp,
                        corridor_voxels,
                        scored_voxels,
                        importance: None,
                    },
                    last_error,
                },
            );
        }
        // Scaled to the source only now: the passes ran under the windows
        // they always have, so their histories do not change.
        let scale = windows.normalise_at_births(&births);
        let window_relative_error: Vec<f64> = last_error
            .iter()
            .zip(&windows.lower_bounds)
            .map(|(&e, &l)| if l < 0.0 { f64::NAN } else { e })
            .collect();
        let final_pass = ramp
            .last()
            .map(|(_, p)| p.clone())
            .ok_or("the local ramp ran no pass")?;
        let report = DeGVRReport {
            decay_photons: self.use_decay_photons,
            density_reduction: n,
            optical_depth,
            fiducial: forward_pass,
            asymptotic: final_pass,
            fine_energy_bins: Vec::new(),
            importance: None,
            importance_tallies: Vec::new(),
            tally_estimates: Vec::new(),
            importance_unreached: Vec::new(),
            importance_known_share: Vec::new(),
            importance_peaks_lowered: Vec::new(),
            importance_troughs_raised: Vec::new(),
            importance_unresolved_raised: Vec::new(),
            importance_tally_means_from_probe: false,
            window_relative_error: vec![window_relative_error],
            source_scale: vec![scale],
            mesh: None,
            density_ramp: None,
            pilots: None,
            local: Some(LocalGeneration {
                targets: generator.targets.clone(),
                reverse: reverse_pass,
                ramp,
                corridor_voxels,
                scored_voxels,
                importance: None,
            }),
        };
        Ok((vec![windows], report))
    }

    /// A coupled run's local windows from forward importances: one
    /// full-density pass under the corridor's neutron windows `neutron`,
    /// crediting every score of the neutrons' and the photons' flux in the
    /// target cells to the window bins the scoring track and its ancestors
    /// entered (a photon's ancestors are the neutrons that made it). Each
    /// target is weighted by the inverse of the flux the pass measured for
    /// it, so both get about the same relative error. A bin's window is then
    /// the inverse of its importance, the score expected per unit weight
    /// there: a particle anywhere then carries about the same expected
    /// contribution, neutron or photon. Bins entered too seldom keep the
    /// corridor's window (neutrons, matched to the importance windows where
    /// both are known) or take the highest photon window. The windows of both
    /// particles are scaled together to the source.
    fn coupled_importance_windows(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        targets: &[yamc_tallies::ConvergenceTarget],
        mut neutron: crate::variance_reduction::WeightWindowBounds,
        births: &[yamc_particle::particle::Particle],
        carried: CoupledReport,
    ) -> Result<
        (
            Vec<crate::variance_reduction::WeightWindowBounds>,
            DeGVRReport,
        ),
        String,
    > {
        use crate::forward_importance::{ImportanceBins, ImportanceRequest};
        use crate::variance_reduction::{VarianceReduction, WeightWindowBounds};
        use yamc_particle::ParticleType;
        use yamc_tallies::filter::Filter;
        use yamc_tallies::{CellFilter, FluxScore, ParticleTypeFilter, Score, Tally};
        let mut photon = WeightWindowBounds {
            particle: ParticleType::Photon,
            ..neutron.clone()
        };
        let mut pass = self.scaled_density_copy(1.0)?;
        pass.tallies = [ParticleType::Neutron, ParticleType::Photon]
            .into_iter()
            .map(|p| {
                let mut t = Tally::new();
                t.name = Some(format!("importance_target_{p:?}").to_lowercase());
                t.scores = vec![Score::Flux(FluxScore)];
                t.filters = vec![
                    Filter::Cell(CellFilter::from_ids(generator.targets.clone())),
                    Filter::ParticleType(ParticleTypeFilter::new(p)),
                ];
                t.validate()?;
                Ok(Arc::new(t))
            })
            .collect::<Result<_, String>>()?;
        pass.convergence_targets = targets.to_vec();
        pass.variance_reduction = vec![VarianceReduction::WeightWindowBounds(Box::new(
            Self::scaled_for_a_pass(neutron.clone(), births),
        ))];
        let n_cells = generator.targets.len();
        pass.importance_estimation = Some(ImportanceRequest {
            bins: ImportanceBins::new(vec![neutron.clone(), photon.clone()])?,
            credit: vec![Some((0, vec![1.0; n_cells])), Some((1, vec![1.0; n_cells]))],
            direction_bins: 0,
        });
        pass.simulate_transport(settings)?;
        let report = DeGVRPass::of(&pass)?;
        let tally = pass
            .last_importance
            .take()
            .ok_or("the importance pass kept no importances")?;
        let flux: Vec<f64> = pass
            .tallies
            .iter()
            .map(|t| t.get_mean().iter().sum())
            .collect();
        let inverse = |f: f64| {
            if f > 0.0 && f.is_finite() {
                1.0 / f
            } else {
                0.0
            }
        };
        let slot_weights = [inverse(flux[0]), inverse(flux[1])];
        if slot_weights == [0.0, 0.0] {
            return Err(
                "the importance pass scored nothing in the targets: generate longer, or with \
                 a smaller relative_error"
                    .to_string(),
            );
        }
        let importance = tally.importance(slot_weights);
        let n_bins = neutron.lower_bounds.len();
        let (imp_n, imp_p) = importance.split_at(n_bins);
        let (entries_n, entries_p) = tally.entries.split_at(n_bins);
        // Neutrons: the inverse importance where it is known, matched on a log
        // average to the corridor's windows where both are, which keep the
        // rest.
        let (scored_n, scored_p) = tally.scored.split_at(n_bins);
        let known = |imp: f64, entries: u64, scored: u64| {
            imp > 0.0 && entries >= IMPORTANCE_MIN_ENTRIES && scored >= IMPORTANCE_MIN_SCORED
        };
        let within = |w: f64, reference: f64| {
            w.clamp(
                reference / IMPORTANCE_MAX_SHIFT,
                reference * IMPORTANCE_MAX_SHIFT,
            )
        };
        let (mut sum, mut count) = (0.0, 0usize);
        for b in 0..n_bins {
            if known(imp_n[b], entries_n[b], scored_n[b]) && neutron.lower_bounds[b] > 0.0 {
                sum += (neutron.lower_bounds[b] * imp_n[b]).ln();
                count += 1;
            }
        }
        if count == 0 {
            return Err(
                "the importance pass resolved no neutron window bin: generate longer".to_string(),
            );
        }
        let k = (sum / count as f64).exp();
        let ratio = generator.ratio;
        // The corridor's windows are the reference: importance refines them,
        // by at most IMPORTANCE_MAX_SHIFT either way.
        for b in 0..n_bins {
            let reference = neutron.lower_bounds[b];
            if known(imp_n[b], entries_n[b], scored_n[b]) && reference > 0.0 {
                let lower = within(k / imp_n[b], reference);
                neutron.lower_bounds[b] = lower;
                neutron.upper_bounds[b] = ratio * lower;
            }
        }
        // Photons: the same constant, so a photon carries the contribution a
        // neutron at its birth did. A photon starts with the weight of the
        // neutron that made it, so the neutron's window in the same bin is
        // the reference: where too few photons went or scored, and the bound
        // on how far importance may move the window elsewhere.
        for b in 0..n_bins {
            let reference = neutron.lower_bounds[b];
            let lower = if reference < 0.0 {
                -1.0
            } else if known(imp_p[b], entries_p[b], scored_p[b]) && reference > 0.0 {
                within(k / imp_p[b], reference)
            } else {
                reference
            };
            photon.lower_bounds[b] = lower;
            photon.upper_bounds[b] = if lower >= 0.0 { ratio * lower } else { -1.0 };
        }
        // Both scaled to the neutron source.
        let scale = neutron.normalise_at_births(births);
        if let Some(f) = scale {
            for (lower, upper) in photon
                .lower_bounds
                .iter_mut()
                .zip(photon.upper_bounds.iter_mut())
            {
                if *lower >= 0.0 {
                    *lower *= f;
                    *upper *= f;
                }
            }
        }
        let neutron_error: Vec<f64> = carried
            .last_error
            .iter()
            .zip(&neutron.lower_bounds)
            .map(|(&e, &l)| if l < 0.0 { f64::NAN } else { e })
            .collect();
        let photon_error = vec![f64::NAN; n_bins];
        let mut local = carried.local;
        local.importance = Some(report);
        let report = DeGVRReport {
            decay_photons: self.use_decay_photons,
            density_reduction: carried.density_reduction,
            optical_depth: carried.optical_depth,
            fiducial: carried.forward,
            asymptotic: carried.final_pass,
            fine_energy_bins: Vec::new(),
            importance: None,
            importance_tallies: Vec::new(),
            tally_estimates: Vec::new(),
            importance_unreached: Vec::new(),
            importance_known_share: Vec::new(),
            importance_peaks_lowered: Vec::new(),
            importance_troughs_raised: Vec::new(),
            importance_unresolved_raised: Vec::new(),
            importance_tally_means_from_probe: false,
            window_relative_error: vec![neutron_error, photon_error],
            source_scale: vec![scale, scale],
            local: Some(local),
            mesh: None,
            density_ramp: None,
            pilots: None,
        };
        neutron.validate()?;
        photon.validate()?;
        Ok((vec![neutron, photon], report))
    }

    /// One source per target cell of `generator`: particles of its particle
    /// type born uniformly in the cell (a box over its bounding box, kept
    /// within the cell), isotropic, with the model's first source's energies,
    /// each cell weighted by its bounding box's volume.
    fn target_sources(
        &self,
        generator: &crate::variance_reduction::WeightWindowGeneratorDeGVR,
    ) -> Result<Vec<yamc_source::source::ParticleSource>, String> {
        use yamc_source::distribution::mesh::{MeshDistribution, MeshElements, SourceDomain};
        use yamc_source::source::{ParticleSource, Source, SourceSpatialDistribution};
        let energy = self
            .sources
            .first()
            .map(|s| s.source().energy.clone())
            .ok_or("targets= needs the model to have a source")?;
        let mut out = Vec::new();
        for &id in &generator.targets {
            let cell = self
                .geometry
                .cells()
                .iter()
                .find(|c| c.cell_id == Some(id))
                .ok_or_else(|| format!("target cell id {id} is not a cell of the geometry"))?;
            let bbox = cell.region.bounding_box();
            let width = [0, 1, 2].map(|i| bbox.upper_right[i] - bbox.lower_left[i]);
            if !width.iter().all(|w| w.is_finite() && *w > 0.0) {
                return Err(format!(
                    "target cell id {id} is unbounded: a target must be a bounded cell"
                ));
            }
            let space = MeshDistribution::new(
                MeshElements::Rectangular {
                    lower_left: bbox.lower_left,
                    width,
                    shape: [1, 1, 1],
                },
                None,
            )?
            .with_domain(SourceDomain::Cells(vec![id]))?;
            let source = Source {
                space: SourceSpatialDistribution::Mesh(Box::new(space)),
                angle: yamc_source::distribution::angular::AngularDistribution::Isotropic,
                energy: energy.clone(),
                strength: width.iter().product(),
            };
            out.push(match generator.particles.first() {
                Some(yamc_particle::ParticleType::Photon) => ParticleSource::Photon(source),
                _ => ParticleSource::Neutron(source),
            });
        }
        Ok(out)
    }
}

/// What one DeGVR generation pass did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DeGVRPass {
    /// Histories the pass ran.
    pub n_histories: u64,
    /// Why the pass stopped.
    pub stop_reason: StopReason,
    /// Transport seconds.
    pub transport_secs: f64,
    /// Per generated particle field, in the generator's order: the relative
    /// error 95% of the scored window-mesh bins reached, which the
    /// `relative_error` target watches. Infinite before a field has two
    /// histories, which JSON holds as null.
    #[serde(with = "crate::variance_reduction::infinite_as_null")]
    pub bin_relative_error: Vec<f64>,
    /// What the windows did; `None` for the fiducial pass, which has none.
    pub weight_window_counts: Option<WeightWindowCounts>,
}

/// The share of a generation's budget each of the two runs after it gets
/// (see [`Model::compare_generation_with_analog`]).
pub const PILOT_SHARE: f64 = 0.05;

/// The fewest seconds each of those runs gets when time bounds them.
pub const PILOT_MIN_SECS: f64 = 0.1;

/// How [`Model::generate_weight_windows`] made its windows.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct DeGVRReport {
    /// The density-reduction factor N.
    pub density_reduction: f64,
    /// The estimated optical depth an automatic N came from; `None` when N
    /// was given.
    pub optical_depth: Option<f64>,
    /// The analog pass at density / N. On an adapted mesh guided by its
    /// probe (see [`WindowMeshAdaptation::probe_guided`]), which runs no flux
    /// passes of its own, the probe's.
    pub fiducial: DeGVRPass,
    /// The pass at density / (N/2) under the fiducial windows. On an
    /// adapted mesh guided by its probe, the probe's.
    pub asymptotic: DeGVRPass,
    /// With an automatic grouping, the fine group edges each particle's flux
    /// was scored in by both passes, in `particles` order; the windows carry
    /// the merged groups as their `energy_bins`. Empty when the groups were
    /// given (and when reading a report that does not record them).
    #[serde(default)]
    pub fine_energy_bins: Vec<Option<Vec<f64>>>,
    /// Per particle, in `particles` order, the relative error of each window
    /// bin's extrapolated flux, in the windows' bin order (see
    /// `WeightWindowGeneratorDeGVR::extrapolation_relative_error`); NaN for a
    /// bin without a window. Saved windows keep their own particle's as a
    /// column of the Arrow file rather than in the JSON, so it is skipped
    /// here; empty for windows saved without it.
    #[serde(skip)]
    pub window_relative_error: Vec<Vec<f64>>,
    /// Per particle, in `particles` order, the factor the windows were scaled
    /// by so the source particles start at their survival weight (see
    /// [`crate::variance_reduction::WeightWindowBounds::normalise_at_births`]):
    /// 1 for a point source at the flux peak, `None` for a particle no source
    /// emits (secondary photons), whose windows keep their scaling to the
    /// flux peak.
    #[serde(default)]
    pub source_scale: Vec<Option<f64>>,
    /// For local windows (generated with `targets`), how: the reverse pass,
    /// the density ramp and the corridor. `fiducial` is then the forward
    /// analog pass and `asymptotic` the last, full-density pass of the ramp.
    #[serde(default)]
    pub local: Option<LocalGeneration>,
    /// With `importance`, the full-density pass that estimated the
    /// windows' forward importances.
    #[serde(default)]
    pub importance: Option<DeGVRPass>,
    /// The tallies that pass credited, by name: the model's own, so the
    /// windows serve them. Empty when it credited the flux in the window
    /// mesh instead (a model without tallies, or none of whose tallies
    /// scored).
    #[serde(default)]
    pub importance_tallies: Vec<String>,
    /// The model's tallies as the importance pass estimated them, pooled
    /// over its sub-passes (an unbiased estimate under other windows than
    /// the ones returned), for a run to compare its own with
    /// ([`crate::ww_diagnose::check_generation_agreement`]). Tallies of more
    /// than [`crate::ww_diagnose::MAX_ESTIMATE_BINS`] bins are left out.
    /// Empty without an importance pass, or when it ran none of the model's
    /// tallies.
    #[serde(default)]
    pub tally_estimates: Vec<crate::ww_diagnose::TallyEstimate>,
    /// The model's tallies the importance pass never scored, by name: their
    /// scores were never credited, so the windows do not aim at them.
    #[serde(default)]
    pub importance_unreached: Vec<String>,
    /// Per particle, the share of its window bins whose window came from an
    /// importance; the rest took theirs from the weight that entered them,
    /// or have none. Empty without an importance pass.
    #[serde(default)]
    pub importance_known_share: Vec<f64>,
    /// Per particle, how many of its windows were lowered as isolated peaks:
    /// more than `max_split` above the median of their neighbours (see
    /// [`crate::variance_reduction::WeightWindowBounds::clamp_isolated_windows`]).
    /// Empty without an importance pass.
    #[serde(default)]
    pub importance_peaks_lowered: Vec<usize>,
    /// Per particle, how many of its windows were raised as isolated
    /// troughs: more than `max_split` cubed below the median of their
    /// neighbours. The windows the source particles start in are never
    /// moved. Empty without an importance pass.
    #[serde(default)]
    pub importance_troughs_raised: Vec<usize>,
    /// Per particle, how many windows of bins without an importance were
    /// raised to the lowest window an importance set in their energy group.
    /// Empty without an importance pass.
    #[serde(default)]
    pub importance_unresolved_raised: Vec<usize>,
    /// Whether the importance pass weighed its tally scores by the means an
    /// adapted mesh's probe measured, in place of a first sub-pass measuring
    /// them (see [`Model::generate_weight_windows_on_adapted_mesh`]).
    #[serde(default)]
    pub importance_tally_means_from_probe: bool,
    /// How the window mesh was chosen, when the generation chose it (see
    /// [`Model::generate_weight_windows_on_adapted_mesh`]); `None` for a mesh
    /// the generator was given.
    #[serde(default)]
    pub mesh: Option<WindowMeshAdaptation>,
    /// For windows generated by a density ramp (a model too deep for one
    /// generation, see [`Model::generate_weight_windows_on_adapted_mesh`]),
    /// each density they were generated at in turn, as a fraction of the
    /// model's, with the importance pass there: the first density's is its
    /// whole generation's, each later one's ran under the windows before it
    /// carried up, and the last is [`Self::importance`]. The flux passes
    /// are the first density's, so [`Self::density_reduction`] is its N
    /// divided by that density (the passes' density as a fraction of the
    /// model's is 1 / N, as without a ramp), and [`Self::optical_depth`] is
    /// the model's, which set the densities. `None` otherwise.
    #[serde(default)]
    pub density_ramp: Option<Vec<(f64, DeGVRPass)>>,
    /// Whether the model's photons were its decay photons
    /// (`use_decay_photons`): their windows aim at the dose of every emitter
    /// as the run scores it, before any time correction.
    #[serde(default)]
    pub decay_photons: bool,
    /// The two short runs of the model's tallies, analog and under the
    /// windows, that [`Model::compare_generation_with_analog`] weighed the
    /// windows' gain against their generation with; `None` when none ran.
    #[serde(default)]
    pub pilots: Option<GenerationPilots>,
}

/// Two short runs of a model's tallies after its windows were generated (see
/// [`Model::compare_generation_with_analog`]): one analog and one under the
/// windows, so the windows' gain can be weighed against what generating them
/// cost.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct GenerationPilots {
    /// Wall-clock seconds the generation took, these runs aside.
    pub generation_secs: f64,
    /// The analog run.
    pub analog: PilotRun,
    /// The run under the windows.
    pub windowed: PilotRun,
}

/// One of a generation's [`GenerationPilots`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PilotRun {
    /// Histories it ran.
    pub n_histories: u64,
    /// Its transport seconds.
    pub transport_secs: f64,
    /// The model's tallies as it estimated them; tallies of more than
    /// [`crate::ww_diagnose::MAX_ESTIMATE_BINS`] bins are left out.
    pub tally_estimates: Vec<crate::ww_diagnose::TallyEstimate>,
}

/// How [`Model::generate_weight_windows_on_adapted_mesh`] chose the window
/// mesh.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WindowMeshAdaptation {
    /// The probe mesh's voxels along x, y and z, near cubes over the
    /// geometry's bounding box; `None` without a probe (a generation without
    /// the importance pass, or with `targets`), whose mesh is
    /// [`Model::default_window_mesh`].
    pub probe_shape: Option<[usize; 3]>,
    /// Wall-clock seconds the probe generation took; 0 without one.
    pub probe_seconds: f64,
    /// Along x, y and z, the importance gradient (e-folds per cm) below
    /// which [`WINDOW_MESH_GRADIENT_QUANTILE`] of the response crossed the
    /// probe's voxel faces; zero along an axis no response crossed. `None`
    /// without a probe, when the mesh is [`Model::default_window_mesh`], or
    /// when the probe resolved no importance. Without a gradient on any axis
    /// the mesh is the coarsest, about [`DEFAULT_WINDOW_MESH_MIN_VOXELS`]
    /// near cubes.
    pub gradient: Option<[f64; 3]>,
    /// The chosen mesh's voxel widths along x, y and z, cm.
    pub widths: [f64; 3],
    /// Whether the probe's windows stood in for the chosen mesh's flux
    /// passes, with its importance pass refining under them: a model with
    /// tallies whose probe's flux passes reached their relative error.
    /// Otherwise the chosen mesh ran its own flux passes.
    #[serde(default)]
    pub probe_guided: bool,
}

/// How local windows were generated; see `Model::generate_weight_windows`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct LocalGeneration {
    /// The target cells' ids.
    pub targets: Vec<u32>,
    /// The analog pass at density / N from the targets.
    pub reverse: DeGVRPass,
    /// Each pass of the density ramp, with its density factor.
    pub ramp: Vec<(f64, DeGVRPass)>,
    /// Voxels in the corridor, and voxels both analog passes scored.
    pub corridor_voxels: usize,
    pub scored_voxels: usize,
    /// For a coupled run's windows, the full-density pass that estimated the
    /// neutrons' and photons' forward importances for the targets.
    #[serde(default)]
    pub importance: Option<DeGVRPass>,
}

/// Most voxels a window mesh the generation chooses has (see
/// `Model::default_window_mesh` and
/// `Model::generate_weight_windows_on_adapted_mesh`): beyond this its voxels
/// are made wider. A 3 m concrete bioshield's tokamak hall, 42 m across, then
/// has cubes about 1 m wide.
///
/// The passes that generate windows split particles to fill every voxel
/// alike, so a history's particles grow with the voxels and, within a time
/// budget, each voxel's statistics fall as the voxels grow. On the benchmark
/// suite, meshes of 250,000 voxels (10 cm in a labyrinth, 1.7 cm around a
/// tungsten shield) ran their importance passes at 7,000 to 10,000 particles
/// a history, resolved few voxels' importances in 15 minutes, and gave windows
/// no better than analog; around the tungsten shield, 41,000 to 48,000 voxels
/// gave about 400 to 500 times analog's figure of merit.
pub const DEFAULT_WINDOW_MESH_MAX_VOXELS: usize = 50_000;

/// Voxels of the probe mesh
/// `Model::generate_weight_windows_on_adapted_mesh` measures the importance
/// gradients on: coarse enough for a short generation to resolve it.
pub const WINDOW_MESH_PROBE_VOXELS: usize = 8_000;

/// The share of a generation's time budget its probe takes (see
/// `Model::generate_weight_windows_on_adapted_mesh`).
pub const WINDOW_MESH_PROBE_SHARE: f64 = 0.2;

/// The relative error the probe's flux passes stop at, at the least, when
/// the model has tallies to credit: the probe only has to find the shape of
/// the importance, which its importance pass measures.
pub const WINDOW_MESH_PROBE_RELATIVE_ERROR: f64 = 0.2;

/// The share of the probe's importance pass spent exploring under its flux
/// windows before it refines under windows from what it found.
pub const WINDOW_MESH_PROBE_EXPLORE_SHARE: f64 = 0.08;

/// The relative error of the credited tallies at which the probe's
/// importance pass stops refining.
pub const WINDOW_MESH_PROBE_IMPORTANCE_TARGET: f64 = 0.1;

/// The relative error of the credited tallies at which the importance pass
/// on an adapted mesh stops, once past its floor.
pub const WINDOW_MESH_IMPORTANCE_TARGET: f64 = 0.03;

/// The importance pass on an adapted mesh runs at least this many times the
/// probe's time before it rebuilds its windows and stops on its target.
/// On five suite cases (photons through tungsten and an offset concrete duct,
/// neutrons along a straight and an offset duct, a coupled steel and water
/// shield), one and a half times kept the figure of merit of three times
/// (0.94 to 1.15 of it, within the runs' scatter) for 30% to 50% less
/// generation time, the floor being what ended every one of these passes;
/// three quarters lost about 30% of it on three of the five.
pub const WINDOW_MESH_IMPORTANCE_FLOOR: f64 = 1.5;

/// The importance pass on an adapted mesh runs at most this many times the
/// probe's time.
pub const WINDOW_MESH_IMPORTANCE_CAP: f64 = 6.0;

/// The share of the response, by the score crossing each voxel face, whose
/// importance gradient an adapted window mesh resolves to
/// [`WINDOW_MESH_EFOLDS_PER_VOXEL`] e-folds per voxel (see
/// `Model::generate_weight_windows_on_adapted_mesh`). Lower shares let the
/// steep few percent (a shield face, a duct wall) set no voxel width at all.
pub const WINDOW_MESH_GRADIENT_QUANTILE: f64 = 0.95;

/// The fall of importance, in e-folds, across an adapted window mesh's voxel
/// along each axis (see `Model::generate_weight_windows_on_adapted_mesh`): a
/// fivefold fall. An e-fold per voxel gave concrete shields five to ten times
/// the voxels of mean-free-path cubes, more than a generation's passes could
/// resolve in their time, and on the benchmark suite lost to them.
pub const WINDOW_MESH_EFOLDS_PER_VOXEL: f64 = 1.6;

/// Most times wider than its narrowest an adapted window mesh's voxels are
/// along any axis: a gradient measured on few voxel faces cannot stretch the
/// mesh into slabs.
pub const WINDOW_MESH_MAX_ASPECT: f64 = 8.0;

/// Fewest voxels a default window mesh has: a thin or transparent geometry
/// still gets windows that vary across it.
pub const DEFAULT_WINDOW_MESH_MIN_VOXELS: usize = 1_000;

/// A model whose estimated optical depth (see
/// `Model::estimate_density_reduction`) exceeds this gets its windows from a
/// density ramp (see `Model::generate_weight_windows_on_adapted_mesh`). The
/// benchmark suite's cases reach about 30; the full-density tokamak benchmark
/// (a 3 m concrete bioshield behind a blanket) about 119, where one
/// generation never reached its detector.
pub const DENSITY_RAMP_OPTICAL_DEPTH: f64 = 50.0;

/// The estimated optical depth a density ramp's first generation runs at: the
/// deepest of the benchmark suite's, whose generations reach their tallies.
pub const DENSITY_RAMP_START_OPTICAL_DEPTH: f64 = 30.0;

/// The most a density ramp raises the density in one step. On the tokamak
/// benchmark, windows generated at 40% density and carried to 80% read the
/// neutron dose there 6 times low, but an importance pass at 80% under them
/// gave windows that read it right; carried by 1.11 from 90%, windows read
/// it right at full density with no pass there.
pub const DENSITY_RAMP_MAX_STEP: f64 = 2.5;

/// How far the guided passes of a density ramp may split one history, where
/// time bounds them (see `density_ramp_split_limits`). A guide
/// carried up in density is wrong in places, and under a run's limits a few
/// histories there split until they have used the pass's time: the pass then
/// flies too few histories to correct the guide, and the windows it leaves
/// make every later history as dear. On the full-density tokamak of
/// `tools/vr_suite`, 45 minute generations flew 2,600 to 39,000 histories in
/// their last pass under a run's limits and gave windows that cost 160 to
/// 2,200 particles a history; under these, 62,000 to 216,000 histories and 88
/// to 157 particles (four seeds each).
pub const DENSITY_RAMP_SPLIT_LIMITS: SplitLimits = SplitLimits {
    held: 1_000,
    made: 30_000,
};

/// How far a density ramp's guided passes may split one history under
/// `settings`: [`DENSITY_RAMP_SPLIT_LIMITS`] where time bounds them, a run's
/// limits where only a number of histories does. A pass of a fixed number of
/// histories flies no more of them for the time the tighter limits save, and
/// learns less from each: on a 5 m aluminium rod (16 seeds), windows from
/// 4,000 histories a pass came out about 0.7 times as efficient under them,
/// and windows from a 20 s generation about 3 times as efficient.
fn density_ramp_split_limits(settings: &TransportSettings) -> SplitLimits {
    if settings.max_runtime.is_none() && settings.total_particles.is_some() {
        SplitLimits::default()
    } else {
        DENSITY_RAMP_SPLIT_LIMITS
    }
}

/// The share of a density ramp's time budget its first generation takes; the
/// passes at the higher densities share the rest in proportion to their
/// densities, a history costing more the denser the model.
pub const DENSITY_RAMP_START_SHARE: f64 = 0.2;

/// Most voxels a density ramp's window mesh has. The first generation's mesh
/// is refined by the density ratio along each axis, the gradients being that
/// much steeper at the model's density, within this: each importance pass's
/// histories spread over every bin, and on the tokamak benchmark 13,328 voxels
/// of 1.5 m (6 neutron groups) gave windows whose runs agreed.
pub const DENSITY_RAMP_MAX_VOXELS: usize = 15_000;

/// The densities, as fractions of the model's, a density ramp generates
/// windows at for a model of estimated optical depth `tau`: first where the
/// optical depth is [`DENSITY_RAMP_START_OPTICAL_DEPTH`], then rising by equal
/// factors of at most [`DENSITY_RAMP_MAX_STEP`] to the model's own.
fn density_ramp(tau: f64) -> Vec<f64> {
    let first = (DENSITY_RAMP_START_OPTICAL_DEPTH / tau).min(1.0);
    let steps = ((1.0 / first).ln() / DENSITY_RAMP_MAX_STEP.ln())
        .ceil()
        .max(1.0) as usize;
    (0..=steps)
        .map(|k| {
            if k == steps {
                1.0
            } else {
                first.powf(1.0 - k as f64 / steps as f64)
            }
        })
        .collect()
}

/// A density ramp's window mesh: `first`, the mesh its first generation (at
/// `density` of the model's) chose, with `1 / density` times the voxels along
/// each axis, scaled down alike to at most [`DENSITY_RAMP_MAX_VOXELS`], but
/// never coarser than `first`.
fn density_ramp_mesh(
    first: &yamc_tallies::RegularRectangularMesh,
    density: f64,
) -> Result<yamc_tallies::RegularRectangularMesh, String> {
    let base = first.shape();
    let mut shape = base.map(|n| (n as f64 / density).round().max(1.0));
    let voxels: f64 = shape.iter().product();
    if voxels > DENSITY_RAMP_MAX_VOXELS as f64 {
        let scale = (DENSITY_RAMP_MAX_VOXELS as f64 / voxels).cbrt();
        shape = shape.map(|n| (n * scale).round().max(1.0));
    }
    let shape: [usize; 3] = std::array::from_fn(|a| (shape[a] as usize).max(base[a]));
    yamc_tallies::RegularRectangularMesh::try_new(first.lower_left(), first.upper_right(), shape)
}

/// What a coupled local generation carries from its ramp to its importance
/// pass, for the report.
struct CoupledReport {
    density_reduction: f64,
    optical_depth: Option<f64>,
    forward: DeGVRPass,
    final_pass: DeGVRPass,
    local: LocalGeneration,
    last_error: Vec<f64>,
}

/// Window bins entered fewer times than this in the importance pass, or
/// whose entries went on to score fewer times than
/// [`IMPORTANCE_MIN_SCORED`], keep their reference window (see
/// `Model::coupled_importance_windows`): a ratio of few entries or few scores
/// is mostly noise.
pub(crate) const IMPORTANCE_MIN_ENTRIES: u64 = 20;

/// See [`IMPORTANCE_MIN_ENTRIES`].
pub(crate) const IMPORTANCE_MIN_SCORED: u64 = 10;

/// The voxels sharing a face with voxel `v` of a mesh of `shape` (x fastest).
fn face_neighbours(shape: [usize; 3], v: usize) -> impl Iterator<Item = usize> {
    let ijk = [
        v % shape[0],
        (v / shape[0]) % shape[1],
        v / (shape[0] * shape[1]),
    ];
    let stride = [1, shape[0], shape[0] * shape[1]];
    (0..3).flat_map(move |axis| {
        let below = (ijk[axis] > 0).then(|| v - stride[axis]);
        let above = (ijk[axis] + 1 < shape[axis]).then(|| v + stride[axis]);
        below.into_iter().chain(above)
    })
}

/// Bins whose entries and turns went on to score fewer times than this get
/// no direction lobe of their own: the direction of a mean resultant from a
/// few scores is mostly noise, and a lobe from it would turn windows the
/// wrong way. Such a bin's sums are pooled with its face neighbours', and it
/// gets a lobe from those when they together reach this many.
pub(crate) const IMPORTANCE_LOBE_MIN_SCORED: u64 = 30;

/// Fine bins whose entries went on to score fewer times than this take no
/// part in merging automatic groups of windows from importances: at about
/// 1/sqrt(30) their importances are good to 20%, inside the window ratio.
const IMPORTANCE_MERGE_MIN_SCORED: u64 = 30;

/// Voxels along each axis for about `voxels` near cubes over `extent` (cm),
/// at least one per axis.
fn near_cubes(extent: [f64; 3], voxels: usize) -> [usize; 3] {
    let h = (extent.iter().product::<f64>() / voxels.max(1) as f64).cbrt();
    extent.map(|e| ((e / h).round() as usize).max(1))
}

/// The voxels along x, y and z of the mesh
/// [`Model::generate_weight_windows_on_adapted_mesh`] chooses over a bounding
/// box of `extent` from its probe's `gradient` (see [`adapted_window_shape`]).
///
/// A probe that resolved no gradient, with no importance at all (`None`) or
/// none between neighbouring bins on any axis, met a problem too deep for its
/// [`WINDOW_MESH_PROBE_VOXELS`] voxels in a fifth of the time, and says
/// nothing about the voxels' shape. The rest of the generation then gets the
/// coarsest mesh, about [`DEFAULT_WINDOW_MESH_MIN_VOXELS`] near cubes, so its
/// passes spread their histories over the fewest bins. On the quarter-density
/// tokamak mean-free-path cubes there, at the voxel limit, left the
/// deep voxels without windows, and the importance pass under them reached
/// neither detector or only one; on 12 x 12 x 7 voxels it reached both.
fn chosen_window_shape(extent: [f64; 3], gradient: Option<[f64; 3]>) -> [usize; 3] {
    match gradient {
        Some(g) if g.iter().any(|&x| x > 0.0) => adapted_window_shape(extent, g),
        _ => near_cubes(extent, DEFAULT_WINDOW_MESH_MIN_VOXELS),
    }
}

/// Along x, y and z, the gradient of `windows` on `mesh` (e-folds per cm)
/// below which `quantile` of the response crosses the voxel faces, from what
/// an importance pass credited each window's bins (`credit`, one per
/// window). Each pair of neighbouring bins in an energy group, both with a
/// window and an importance resting on at least
/// [`IMPORTANCE_MERGE_MIN_SCORED`] scores, weighs by the geometric mean of
/// their scores. Its step between the two, in e-folds, is first shortened
/// by its noise, at least `sqrt(1/n_a + 1/n_b)` for `n` scores each, so a
/// step within that reads as no gradient. (Split copies make a bin's scores
/// correlated, so its importance is noisier than that: a probe too short to
/// resolve its importances overstates their gradients, and the mesh comes
/// out finer than it needs, within the voxel limit.) Zero along an axis no
/// response crossed.
fn importance_gradients(
    mesh: &yamc_tallies::RegularRectangularMesh,
    windows: &[crate::variance_reduction::WeightWindowBounds],
    credit: &[BinCredit],
    quantile: f64,
) -> [f64; 3] {
    let [nx, ny, nz] = mesh.shape();
    let nv = nx * ny * nz;
    let width = mesh.width();
    std::array::from_fn(|axis| {
        let stride = [1, nx, nx * ny][axis];
        let along = [nx, ny, nz][axis];
        let mut pairs: Vec<(f64, f64)> = Vec::new();
        for (w, c) in windows.iter().zip(credit) {
            let lower = &w.lower_bounds;
            if c.score.len() != lower.len() || c.scored.len() != lower.len() || nv == 0 {
                continue;
            }
            for g in 0..lower.len() / nv {
                for v in 0..nv {
                    if (v / stride) % along + 1 >= along {
                        continue;
                    }
                    let (a, b) = (g * nv + v, g * nv + v + stride);
                    let (na, nb) = (c.scored[a], c.scored[b]);
                    let weight = (c.score[a] * c.score[b]).sqrt();
                    if lower[a] > 0.0
                        && lower[b] > 0.0
                        && na >= IMPORTANCE_MERGE_MIN_SCORED
                        && nb >= IMPORTANCE_MERGE_MIN_SCORED
                        && weight > 0.0
                        && weight.is_finite()
                    {
                        let noise = (1.0 / na as f64 + 1.0 / nb as f64).sqrt();
                        let step = ((lower[b] / lower[a]).ln().abs() - noise).max(0.0);
                        pairs.push((step / width[axis], weight));
                    }
                }
            }
        }
        weighted_quantile(&mut pairs, quantile)
    })
}

/// The `quantile` of `(value, weight)` pairs by weight: the least value with
/// at least that share of the weight at or below it. Zero without weight.
fn weighted_quantile(pairs: &mut [(f64, f64)], quantile: f64) -> f64 {
    let total: f64 = pairs.iter().map(|p| p.1).sum();
    if !(total > 0.0 && total.is_finite()) {
        return 0.0;
    }
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut below = 0.0;
    for &(value, weight) in pairs.iter() {
        below += weight;
        if below >= quantile * total {
            return value;
        }
    }
    pairs.last().map_or(0.0, |p| p.0)
}

/// Voxels along x, y and z for a window mesh over `extent` (cm) whose
/// importance falls `gradient` e-folds per cm along each axis:
/// [`WINDOW_MESH_EFOLDS_PER_VOXEL`] e-folds per voxel (the whole extent along
/// an axis without a gradient), no axis's
/// voxels more than [`WINDOW_MESH_MAX_ASPECT`] times wider than another's,
/// then widened or narrowed alike to between
/// [`DEFAULT_WINDOW_MESH_MIN_VOXELS`] and [`DEFAULT_WINDOW_MESH_MAX_VOXELS`]
/// voxels (as near as whole voxels allow).
fn adapted_window_shape(extent: [f64; 3], gradient: [f64; 3]) -> [usize; 3] {
    let mut h: [f64; 3] = std::array::from_fn(|a| {
        if gradient[a] > 0.0 && gradient[a].is_finite() {
            (WINDOW_MESH_EFOLDS_PER_VOXEL / gradient[a]).min(extent[a])
        } else {
            extent[a]
        }
    });
    let narrowest = h.iter().copied().fold(f64::INFINITY, f64::min);
    for w in h.iter_mut() {
        *w = w.min(WINDOW_MESH_MAX_ASPECT * narrowest);
    }
    let shape_of = |h: &[f64; 3]| -> [usize; 3] {
        std::array::from_fn(|a| ((extent[a] / h[a]).round() as usize).max(1))
    };
    for _ in 0..200 {
        let shape = shape_of(&h);
        let n = shape.iter().product::<usize>();
        let factor = if n > DEFAULT_WINDOW_MESH_MAX_VOXELS {
            (n as f64 / DEFAULT_WINDOW_MESH_MAX_VOXELS as f64)
                .cbrt()
                .max(1.01)
        } else if n < DEFAULT_WINDOW_MESH_MIN_VOXELS {
            (n as f64 / DEFAULT_WINDOW_MESH_MIN_VOXELS as f64)
                .cbrt()
                .min(0.99)
        } else {
            return shape;
        };
        for (a, w) in h.iter_mut().enumerate() {
            *w = (*w * factor).min(extent[a]);
        }
    }
    shape_of(&h)
}

/// Give every window bin without an importance (`resolved` false) that the
/// importance pass entered often enough a window from the weight that
/// entered it (`entered`, a flux), scaled by the log average of window over
/// entered weight in the resolved bins entered as often; a bin entered too
/// few times (`entered` `None`) gets no window. Changes nothing, and
/// returns false, when no resolved bin was entered often enough.
///
/// A particle arriving in such a bin at the weight particles entered it
/// with is then neither split nor rouletted on average, where a flux-based
/// window is not on the importance windows' scale. Behind 130 cm of iron
/// the bins around a detector the pass left unresolved kept flux-based
/// windows four decades above the importance windows in front of them, a
/// wall that rouletted what reached it, and half the generations scored
/// the detector at 10x analog or less (one not at all). At the edges of a
/// 90 cm concrete slab, low-energy photon bins kept flux-based windows a
/// thousandfold below their neighbours, and a photon scattered there split
/// until its history's budget was spent. Decay photons, born wherever
/// neutrons activated the material at a neutron's weight times its yield,
/// were split without end under flux-based windows on a 40 cm steel slab.
pub(crate) fn windows_from_entered_weight(
    lower: &mut [f64],
    resolved: &[bool],
    entered: &[Option<f64>],
) -> bool {
    let (mut sum, mut count) = (0.0, 0usize);
    for ((&l, &r), &w) in lower.iter().zip(resolved).zip(entered) {
        if let (true, Some(w)) = (r, w) {
            sum += (l / w).ln();
            count += 1;
        }
    }
    if count == 0 {
        return false;
    }
    let c = (sum / count as f64).exp();
    for ((l, &r), &w) in lower.iter_mut().zip(resolved).zip(entered) {
        if !r {
            *l = w.map_or(-1.0, |w| c * w);
        }
    }
    true
}

/// The least share of the bins with a window that a density-ramp step must
/// resolve for [`rescale_kept_windows`] to move the others. The 5 m aluminium
/// rod the rescaling was made for resolves about half of its bins, and its
/// windows are as good without it on a generation that resolves 9%. A
/// full-density tokamak resolves 0.5% to 3%, and there the rescaling carried
/// windows down to 1e-24 where the guide's lowest was 1e-18, so that
/// particles split until their history's limits stopped them.
const KEPT_RESCALE_MIN_SHARE: f64 = 0.25;

/// Put the guide windows a density-ramp step kept, where its pass left the
/// importance unknown, on the scale of the importance windows around them;
/// returns how many windows moved.
///
/// `lower` holds groups of `nv` bins (the mesh's voxels, `shape`), negative
/// where a bin has no window; `reference` holds the guide's window of each
/// bin, and `resolved` whether a bin's window came from its importance. A
/// resolved bin's ratio of its window to the guide's is carried out to the
/// unresolved bins around it, layer by layer through the voxels' faces, each
/// new bin taking the geometric mean of the ratios of its neighbours already
/// reached. A group with no resolved bin takes, at each voxel, the geometric
/// mean of the other groups' ratios there.
///
/// Without this, the importance windows near a source fall far below the
/// guide (they are matched to it only on average), while the unresolved
/// voxels beside them keep the guide's: on a 5 m aluminium rod a step of
/// about 1e5 between neighbouring voxels, across which roulette survivors
/// carry weights 1e5 times their neighbours', which made the near tally bins
/// heavy-tailed and biased low.
///
/// Does nothing where fewer than [`KEPT_RESCALE_MIN_SHARE`] of the bins with
/// a window are resolved: the ratios of a few bins, each noisy, would then set
/// the windows of most of the mesh.
pub(crate) fn rescale_kept_windows(
    lower: &mut [f64],
    reference: &[f64],
    resolved: &[bool],
    shape: [usize; 3],
) -> usize {
    let nv: usize = shape.iter().product();
    if nv == 0 {
        return 0;
    }
    let windowed = lower.iter().filter(|&&l| l > 0.0).count();
    let known = lower
        .iter()
        .zip(resolved)
        .filter(|&(&l, &r)| r && l > 0.0)
        .count();
    if (known as f64) < KEPT_RESCALE_MIN_SHARE * windowed as f64 {
        return 0;
    }
    let ng = lower.len() / nv;
    let mut log_ratio = vec![f64::NAN; lower.len()];
    for g in 0..ng {
        let base = g * nv;
        let field = &mut log_ratio[base..base + nv];
        let mut frontier: Vec<usize> = Vec::new();
        for v in 0..nv {
            let (l, r) = (lower[base + v], reference[base + v]);
            if resolved[base + v] && l > 0.0 && r > 0.0 {
                field[v] = (l / r).ln();
                frontier.push(v);
            }
        }
        while !frontier.is_empty() {
            let mut next: Vec<(usize, f64)> = Vec::new();
            let mut seen = std::collections::HashSet::new();
            for &v in &frontier {
                for w in face_neighbours(shape, v) {
                    if field[w].is_nan() && seen.insert(w) {
                        let (mut sum, mut n) = (0.0, 0usize);
                        for u in face_neighbours(shape, w) {
                            if !field[u].is_nan() {
                                sum += field[u];
                                n += 1;
                            }
                        }
                        next.push((w, sum / n as f64));
                    }
                }
            }
            for &(w, x) in &next {
                field[w] = x;
            }
            frontier = next.into_iter().map(|(w, _)| w).collect();
        }
    }
    let mut moved = 0;
    for v in 0..nv {
        let (mut sum, mut n) = (0.0, 0usize);
        for g in 0..ng {
            let x = log_ratio[g * nv + v];
            if !x.is_nan() {
                sum += x;
                n += 1;
            }
        }
        let mean = if n > 0 { sum / n as f64 } else { 0.0 };
        for g in 0..ng {
            let b = g * nv + v;
            if resolved[b] || lower[b] <= 0.0 {
                continue;
            }
            let x = if log_ratio[b].is_nan() {
                mean
            } else {
                log_ratio[b]
            };
            if x != 0.0 {
                lower[b] *= x.exp();
                moved += 1;
            }
        }
    }
    moved
}

/// Raise every window of a bin without an importance (`resolved` false) to
/// the lowest window of a bin with one in the same energy group, where it is
/// below that; `lower` holds groups of `nv` bins each, negative for bins
/// without a window. Returns how many were raised.
///
/// A bin the importance pass did not resolve takes its window from the
/// weight that entered it (see [`windows_from_entered_weight`]), and where
/// a few light particles entered it that window can sit orders of
/// magnitude below its neighbours (flux-based windows sat at 1e-8 behind a
/// shield whose measured windows are 1e-6, and at 1e-39 for decay photons). A
/// particle straying into it splits until its history's budget is spent,
/// and the copies carry on together. No window the pass could not measure
/// asks for more splitting than the most important bin it did measure.
pub(crate) fn raise_unresolved_windows(lower: &mut [f64], resolved: &[bool], nv: usize) -> usize {
    let mut raised = 0;
    for (group, known) in lower.chunks_mut(nv).zip(resolved.chunks(nv)) {
        let floor = group
            .iter()
            .zip(known)
            .filter(|&(&l, &k)| k && l > 0.0)
            .map(|(&l, _)| l)
            .fold(f64::INFINITY, f64::min);
        if !floor.is_finite() {
            continue;
        }
        for (l, &k) in group.iter_mut().zip(known) {
            if !k && *l > 0.0 && *l < floor {
                *l = floor;
                raised += 1;
            }
        }
    }
    raised
}

/// What `Model::importance_windows` made: each particle's windows, the
/// factor they were scaled to the source by, the importance pass, and the
/// names of the tallies it credited (empty when it credited the flux).
struct ImportanceWindows {
    windows: Vec<crate::variance_reduction::WeightWindowBounds>,
    scale: Option<f64>,
    pass: DeGVRPass,
    credited: Vec<String>,
    /// The model's tallies the pass never scored, so did not credit.
    unreached: Vec<String>,
    /// Per particle, the share of its window bins whose window came from an
    /// importance rather than from the weight that entered it.
    known_share: Vec<f64>,
    /// Per particle, the windows lowered as isolated peaks and raised as
    /// isolated troughs (see `WeightWindowBounds::clamp_isolated_windows`).
    peaks_lowered: Vec<usize>,
    troughs_raised: Vec<usize>,
    /// Per particle, the flux-based windows raised to the lowest window an
    /// importance set in their group (see `raise_unresolved_windows`).
    unresolved_raised: Vec<usize>,
    /// Per particle, what the pass credited to each window bin. Empty when
    /// no importance was resolved.
    credit: Vec<BinCredit>,
    /// The model's tallies as the pass estimated them, pooled over its
    /// sub-passes; empty when it ran none of them.
    estimates: Vec<crate::ww_diagnose::TallyEstimate>,
    /// Whether the plan's tally means (the probe's) weighed the scores, in
    /// place of a first sub-pass measuring them.
    means_from_plan: bool,
}

/// The windows `Model::windows_from_importance` builds from an importance
/// tally, with what it did to them.
struct FromImportance {
    windows: Vec<crate::variance_reduction::WeightWindowBounds>,
    scale: Option<f64>,
    known_share: Vec<f64>,
    peaks_lowered: Vec<usize>,
    troughs_raised: Vec<usize>,
    unresolved_raised: Vec<usize>,
    credit: Vec<BinCredit>,
}

/// How a generation's importance pass runs (see `Model::importance_windows`).
/// The default is one stage under the flux windows for the pass's budget.
#[derive(Debug, Clone, Copy, Default)]
struct ImportancePlan<'a> {
    /// Windows the pass refines under from the start (an adapted mesh's
    /// probe's), in place of exploring under the flux windows.
    guide: Option<&'a [crate::variance_reduction::WeightWindowBounds]>,
    /// With a guide: the guide's windows stand in for the flux passes on
    /// this mesh, which are then not run.
    guide_only: bool,
    /// Without a guide: explore under the flux windows for this share of the
    /// pass's time, then refine under windows from the importance found.
    explore: Option<f64>,
    /// A refining stage stops once every credited tally's bins reach this
    /// relative error.
    target: Option<f64>,
    /// The first refining stage runs this long (seconds) whatever the
    /// tallies' error; the windows are then rebuilt from what it found and a
    /// second stage stops on `target`.
    floor_secs: Option<f64>,
    /// With `guide_only`: the pass's time limit (seconds), within the
    /// generation's.
    cap_secs: Option<f64>,
    /// The model's tallies as an earlier pass estimated them (an adapted
    /// mesh's probe's importance pass): when they cover every tally, their
    /// means weigh the scores, and no first sub-pass measures them.
    tally_means: Option<&'a [crate::ww_diagnose::TallyEstimate]>,
    /// Blend every window the pass runs under between voxel centres (see
    /// [`crate::variance_reduction::WeightWindowBounds::interpolated`]): a
    /// density ramp's, whose windows fall by decades across a shield's voxel.
    blend: bool,
    /// Keep the guide's window in every bin the pass leaves without an
    /// importance, rather than one from the weight that entered it raised
    /// to the lowest an importance set: a density ramp's guide is the
    /// windows of the density before, the best there is where this one
    /// resolves nothing.
    keep_guide: bool,
}

/// The importance pass's time limit when a guide stands in for the flux
/// passes and neither the generation nor the plan sets one (the pass
/// otherwise stops on its tallies' target).
const GUIDE_ONLY_CAP_SECS: f64 = 600.0;

/// What an importance pass credited to each bin of one particle's windows,
/// summed over the bin's fine bins.
struct BinCredit {
    /// The score that passed through the bin: flux times importance there,
    /// so where the response flows.
    score: Vec<f64>,
    /// The bin's entries that went on to score: its importance is good to
    /// about one over the square root of this.
    scored: Vec<u64>,
}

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

/// The furthest an importance window may move from its reference window,
/// either way. At full tokamak depth a pass of 2e5 histories credited some
/// bins with one or two scores, and unbounded windows from them spanned 1e-43
/// to 6e3: a few histories split without end and nothing reached the target.
const IMPORTANCE_MAX_SHIFT: f64 = 100.0;

/// Source particles sampled to scale generated windows to the source: enough
/// that the geometric mean of their windows is good to about 1% however
/// widely the windows vary over a volume source.
const NORMALISATION_BIRTHS: usize = 4096;

/// How much the density rises per step of the local generation's ramp.
const LOCAL_RAMP_STEP: f64 = 1.6;

/// A weight-window generation's time budget, `max_runtime`, shared out
/// among its passes as they start. Each pass gets its part of what is left:
/// a pass that converges early leaves its time to the passes after it, and
/// one that overruns (`max_runtime` is checked between chunks) takes it from
/// them, so the generation as a whole keeps to the budget.
struct GenerationClock {
    start: std::time::Instant,
    budget: Option<f64>,
}

impl GenerationClock {
    fn start(budget: Option<f64>) -> Self {
        Self {
            start: std::time::Instant::now(),
            budget,
        }
    }

    /// Seconds of the budget left, or `None` without one.
    fn left(&self) -> Option<f64> {
        self.budget
            .map(|b| (b - self.start.elapsed().as_secs_f64()).max(0.0))
    }

    /// `settings` for a pass that takes `share` of the `shares_left` still
    /// to run, its own included.
    fn pass(
        &self,
        settings: &TransportSettings,
        share: f64,
        shares_left: f64,
    ) -> TransportSettings {
        let mut s = settings.clone();
        s.max_runtime = self
            .left()
            .map(|left| left * share / shares_left.max(share));
        s
    }
}

impl DeGVRPass {
    /// For a pass that scored each of `n` fields twice, in fine groups and
    /// summed over energy (an automatic grouping), the relative errors of the
    /// summed tallies, which its stop rule watched.
    fn watching(mut self, n: usize) -> Self {
        if self.bin_relative_error.len() == 2 * n {
            self.bin_relative_error = self.bin_relative_error.split_off(n);
        }
        self
    }

    /// Read a pass off its model after the run; the model's tallies are the
    /// pass's flux tallies, one per generated particle field.
    fn of(pass: &Model) -> Result<Self, String> {
        let stop_reason = pass
            .last_stop_reason
            .ok_or("a DeGVR pass did not record why it stopped")?;
        let bin_relative_error = pass
            .tallies
            .iter()
            .map(|t| {
                // As the stop rule: no estimate before two histories.
                if t.get_n_histories() < 2 {
                    return f64::INFINITY;
                }
                let mean = t.get_mean();
                let errors = mean
                    .iter()
                    .zip(t.get_standard_deviation())
                    .filter(|(m, _)| **m != 0.0)
                    .map(|(m, s)| s / m.abs())
                    .collect();
                yamc_tallies::welford::relative_error_quantile(
                    errors,
                    yamc_tallies::BIN_RELATIVE_ERROR_QUANTILE,
                )
            })
            .collect();
        Ok(Self {
            n_histories: pass.tallies.first().map_or(0, |t| t.get_n_histories()),
            stop_reason,
            transport_secs: pass.last_transport_secs.unwrap_or(0.0),
            bin_relative_error,
            weight_window_counts: pass.last_weight_window_counts,
        })
    }
}

/// A tally's bin means with each replaced by the sum over its emitters (the
/// parent-nuclide axis of a N1S tally), so that the emitters scored in one
/// place share one importance credit. They are parts of one dose: credited
/// each by its own mean, the rarest emitters, which add least to the dose,
/// would take the windows. A tally without emitter bins is returned as is.
fn summed_over_emitters(tally: &yamc_tallies::Tally, mean: Vec<f64>) -> Vec<f64> {
    let emitters = tally.num_parent_nuclide_bins();
    let inner = tally.num_energy_bins() * tally.num_mesh_bins();
    if emitters <= 1 || inner == 0 || !mean.len().is_multiple_of(emitters * inner) {
        return mean;
    }
    let mut summed = vec![0.0; mean.len()];
    for outer in 0..mean.len() / (emitters * inner) {
        for i in 0..inner {
            let at = |k: usize| (outer * emitters + k) * inner + i;
            let total: f64 = (0..emitters)
                .map(|k| mean[at(k)])
                .filter(|m| m.is_finite())
                .sum();
            for k in 0..emitters {
                summed[at(k)] = total;
            }
        }
    }
    summed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::{BoundaryType, Surface};
    use crate::geo::{HalfspaceType, Region};
    use crate::geometry::cell::Cell;
    use yamc_materials::material::Material;

    #[test]
    fn face_neighbours_stay_inside_the_mesh() {
        let shape = [3, 2, 2];
        let mut corner: Vec<usize> = super::face_neighbours(shape, 0).collect();
        corner.sort();
        assert_eq!(corner, vec![1, 3, 6]);
        // The voxel at (1, 1, 1): x neighbours 9 and 11, y 7, z 4.
        let mut inner: Vec<usize> = super::face_neighbours(shape, 10).collect();
        inner.sort();
        assert_eq!(inner, vec![4, 7, 9, 11]);
    }

    #[test]
    fn kept_guide_windows_take_their_resolved_neighbours_scale() {
        let close = |a: f64, b: f64| (a / b - 1.0).abs() < 1e-12;
        // Four voxels in a row, two energy groups. Group 0 is resolved at
        // both ends, 100 and 10,000 times below its guide; voxel 1 of group 1
        // has no window.
        let shape = [1, 1, 4];
        let reference = vec![1.0, 2.0, 4.0, 8.0, 1.0, 1.0, 1.0, 1.0];
        let mut lower = vec![0.01, 2.0, 4.0, 8e-4, 1.0, -1.0, 1.0, 1.0];
        let resolved = [true, false, false, true, false, false, false, false];
        let moved = super::rescale_kept_windows(&mut lower, &reference, &resolved, shape);
        // The resolved windows stay; voxels 1 and 2 of group 0 are reached
        // from one side each in the first layer.
        assert!(close(lower[0], 0.01) && close(lower[3], 8e-4));
        assert!(close(lower[1], 2.0 * 0.01));
        assert!(close(lower[2], 4.0 * 1e-4));
        // Group 1 has no resolved voxel: each takes group 0's ratio there,
        // and a bin without a window keeps none.
        assert!(close(lower[4], 0.01) && close(lower[6], 1e-4) && close(lower[7], 1e-4));
        assert_eq!(lower[5], -1.0);
        assert_eq!(moved, 5);

        // A voxel reached from both sides at once takes the geometric mean.
        let mut lower = vec![0.01, 1.0, 1e-4];
        let moved = super::rescale_kept_windows(
            &mut lower,
            &[1.0, 1.0, 1.0],
            &[true, false, true],
            [1, 1, 3],
        );
        assert!(close(lower[1], 1e-3));
        assert_eq!(moved, 1);
    }

    #[test]
    fn a_few_resolved_windows_do_not_move_the_rest() {
        // One resolved voxel of five (and one without a window, which does
        // not count) leaves the guide alone; two of five move it.
        let reference = vec![1.0; 6];
        let kept = vec![1e-6, 1.0, 1.0, 1.0, 1.0, -1.0];
        let mut lower = kept.clone();
        let mut resolved = [true, false, false, false, false, false];
        let shape = [6, 1, 1];
        assert_eq!(
            super::rescale_kept_windows(&mut lower, &reference, &resolved, shape),
            0
        );
        assert_eq!(lower, kept);
        // Voxel 4's window equals its guide, so voxel 3 beside it stays, voxel 1
        // takes voxel 0's ratio and voxel 2 the geometric mean of theirs.
        resolved[4] = true;
        let moved = super::rescale_kept_windows(&mut lower, &reference, &resolved, shape);
        assert_eq!(moved, 2);
        for (l, expected) in lower.iter().zip([1e-6, 1e-6, 1e-3, 1.0, 1.0, -1.0]) {
            assert!((l / expected - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn emitters_of_one_bin_share_their_summed_mean() {
        use yamc_tallies::filter::Filter;
        use yamc_tallies::{EnergyFilter, ParentNuclideFilter};
        let mut tally = yamc_tallies::Tally::new();
        tally.scores = vec![yamc_tallies::score::Score::Flux(
            yamc_tallies::score::FluxScore,
        )];
        tally.filters = vec![
            Filter::Energy(EnergyFilter::new(vec![0.0, 1e6, 20e6])),
            Filter::ParentNuclide(ParentNuclideFilter::new(
                ["Co58", "Mn56", "Cr51"].map(String::from).to_vec(),
            )),
        ];
        // Emitter-major: emitter k, energy bin e at k * 2 + e. An unscored
        // bin adds nothing.
        let mean = vec![1.0, 2.0, 3.0, f64::NAN, 5.0, 6.0];
        assert_eq!(
            summed_over_emitters(&tally, mean),
            vec![9.0, 8.0, 9.0, 8.0, 9.0, 8.0]
        );
        tally.filters.pop();
        assert_eq!(summed_over_emitters(&tally, vec![1.0, 2.0]), vec![1.0, 2.0]);
    }

    #[test]
    fn unresolved_photon_windows_come_from_the_weight_that_entered_them() {
        // Two bins with an importance, entered by 10 and 40 (windows 2 and
        // 2, so the windows are 1/5 and 1/20 of the weight that entered:
        // a log average of 1/10), one entered often without one, one barely
        // entered and one with a flux-based window but never entered.
        let mut lower = vec![2.0, 2.0, 1e-30, 1e-30, 7.0];
        let resolved = [true, true, false, false, false];
        let entered = [Some(10.0), Some(40.0), Some(300.0), None, None];
        assert!(windows_from_entered_weight(&mut lower, &resolved, &entered));
        assert_eq!(&lower[..2], &[2.0, 2.0]);
        assert!((lower[2] - 30.0).abs() < 1e-12);
        assert_eq!(&lower[3..], &[-1.0, -1.0]);
        // No resolved bin entered often: nothing to match on, nothing changed.
        let mut lower = vec![2.0, 1e-30];
        assert!(!windows_from_entered_weight(
            &mut lower,
            &[true, false],
            &[None, Some(5.0)]
        ));
        assert_eq!(lower, vec![2.0, 1e-30]);
    }

    #[test]
    fn unresolved_windows_rise_to_the_lowest_resolved_one_of_their_group() {
        // Two groups of four bins; the last bin has no window.
        let mut lower = vec![
            1e-2, 1e-3, 1e-8, -1.0, // resolved, resolved, not, no window
            5.0, 1e-9, 2.0, 0.5, // not, not, resolved, resolved
        ];
        let resolved = [true, true, false, false, false, false, true, true];
        assert_eq!(raise_unresolved_windows(&mut lower, &resolved, 4), 2);
        assert_eq!(&lower[..4], &[1e-2, 1e-3, 1e-3, -1.0]);
        // Above the floor stays; below rises to the group's own floor.
        assert_eq!(&lower[4..], &[5.0, 0.5, 2.0, 0.5]);
        // A group with nothing resolved is left alone.
        let mut lone = vec![1e-9, 1.0];
        assert_eq!(raise_unresolved_windows(&mut lone, &[false, false], 2), 0);
        assert_eq!(lone, vec![1e-9, 1.0]);
    }

    /// Windows on 1 cm cubes, 4 x 3 x 5, from `lower(ix, iy, iz)`.
    fn windows_on_cubes(
        lower: impl Fn(usize, usize, usize) -> f64,
    ) -> crate::variance_reduction::WeightWindowBounds {
        let mesh = yamc_tallies::RegularRectangularMesh::try_new(
            [0.0, 0.0, 0.0],
            [4.0, 3.0, 5.0],
            [4, 3, 5],
        )
        .unwrap();
        let mut bounds = Vec::new();
        for iz in 0..5 {
            for iy in 0..3 {
                for ix in 0..4 {
                    bounds.push(lower(ix, iy, iz));
                }
            }
        }
        crate::variance_reduction::WeightWindowBounds {
            mesh,
            particle: yamc_particle::ParticleType::Neutron,
            energy_bins: None,
            upper_bounds: bounds.iter().map(|l| 5.0 * l).collect(),
            lower_bounds: bounds,
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            checks: None,
            crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        }
    }

    /// Credit of `score` in every bin, each resting on `scored` scores.
    fn credit(score: Vec<f64>, scored: u64) -> BinCredit {
        let n = score.len();
        BinCredit {
            score,
            scored: vec![scored; n],
        }
    }

    #[test]
    fn importance_gradients_follow_the_windows_where_the_response_flows() {
        // Windows falling three e-folds per cm along z, flat across, every
        // bin's importance resting on a million scores (noise 0.0014).
        let w = windows_on_cubes(|_, _, iz| (-3.0 * iz as f64).exp());
        let everywhere = || credit(vec![1.0; 60], 1_000_000);
        let g = importance_gradients(&w.mesh, std::slice::from_ref(&w), &[everywhere()], 0.95);
        assert_eq!(g[0], 0.0);
        assert_eq!(g[1], 0.0);
        assert!((g[2] - 3.0).abs() < 2e-3, "{g:?}");
        // A steep step along x where no response flows does not count: the
        // windows jump four e-folds between ix 2 and 3, credited nothing.
        let w = windows_on_cubes(|ix, _, iz| {
            (-3.0 * iz as f64 - if ix == 3 { 4.0 } else { 0.0 }).exp()
        });
        let off = credit(
            (0..60)
                .map(|v| if v % 4 == 3 { 0.0 } else { 1.0 })
                .collect(),
            1_000_000,
        );
        let g = importance_gradients(&w.mesh, std::slice::from_ref(&w), &[off], 0.95);
        assert_eq!(g[0], 0.0, "{g:?}");
        // Credited, it sets the x gradient: a quarter of the x faces cross
        // it, above the 5% the quantile leaves out.
        let g = importance_gradients(&w.mesh, std::slice::from_ref(&w), &[everywhere()], 0.95);
        assert!((g[0] - 4.0).abs() < 2e-3, "{g:?}");
        // On 100 scores a bin's importance is good to 10%, a pair's step to
        // 0.14 e-folds, and steps that small read as no gradient at all.
        let noisy =
            windows_on_cubes(|ix, iy, iz| (0.1 * ((ix + 2 * iy + 3 * iz) % 2) as f64).exp());
        let g = importance_gradients(
            &noisy.mesh,
            std::slice::from_ref(&noisy),
            &[credit(vec![1.0; 60], 100)],
            0.95,
        );
        assert_eq!(g, [0.0; 3]);
        // Importances on fewer scores than a merge needs take no part.
        assert_eq!(
            importance_gradients(
                &w.mesh,
                std::slice::from_ref(&w),
                &[credit(vec![1.0; 60], 29)],
                0.95
            ),
            [0.0; 3]
        );
        // Bins without a window, or credit of a different length, add nothing.
        let mut none = w.clone();
        none.lower_bounds.fill(-1.0);
        assert_eq!(
            importance_gradients(
                &none.mesh,
                std::slice::from_ref(&none),
                &[everywhere()],
                0.95
            ),
            [0.0; 3]
        );
        assert_eq!(
            importance_gradients(
                &w.mesh,
                std::slice::from_ref(&w),
                &[credit(vec![1.0; 7], 1_000_000)],
                0.95
            ),
            [0.0; 3]
        );
    }

    #[test]
    fn weighted_quantile_is_the_least_value_holding_its_share() {
        let mut pairs = vec![(3.0, 1.0), (1.0, 1.0), (2.0, 2.0)];
        assert_eq!(weighted_quantile(&mut pairs, 0.25), 1.0);
        assert_eq!(weighted_quantile(&mut pairs, 0.5), 2.0);
        assert_eq!(weighted_quantile(&mut pairs, 0.75), 2.0);
        assert_eq!(weighted_quantile(&mut pairs, 0.95), 3.0);
        assert_eq!(weighted_quantile(&mut [], 0.5), 0.0);
        assert_eq!(weighted_quantile(&mut [(1.0, 0.0)], 0.5), 0.0);
    }

    #[test]
    fn an_adapted_window_shape_resolves_each_axis_gradient_within_the_budget() {
        // A slab: a voxel's worth of e-folds per cm through it (z), a tenth
        // of that across. Unbounded that is 1,000 x 1,000 x 100 voxels; the
        // aspect limit brings x and y to 8 cm, and the budget then widens all
        // alike.
        let per_cm = WINDOW_MESH_EFOLDS_PER_VOXEL;
        let shape = adapted_window_shape(
            [1000.0, 1000.0, 100.0],
            [0.1 * per_cm, 0.1 * per_cm, per_cm],
        );
        let n: usize = shape.iter().product();
        assert!(n <= DEFAULT_WINDOW_MESH_MAX_VOXELS, "{shape:?}");
        assert!(n >= DEFAULT_WINDOW_MESH_MAX_VOXELS / 2, "{shape:?}");
        let widths = [
            1000.0 / shape[0] as f64,
            1000.0 / shape[1] as f64,
            100.0 / shape[2] as f64,
        ];
        let aspect = widths[0] / widths[2];
        assert!((aspect - WINDOW_MESH_MAX_ASPECT).abs() < 1.0, "{widths:?}");
        // Within the budget each axis gets a voxel's worth of e-folds per
        // voxel.
        assert_eq!(
            adapted_window_shape([40.0, 40.0, 40.0], [0.5 * per_cm, 0.5 * per_cm, per_cm]),
            [20, 20, 40]
        );
        // No gradient along an axis: one voxel there, unless the aspect
        // limit and the voxel floor need more.
        let shape = adapted_window_shape([100.0, 100.0, 100.0], [0.0, 0.0, 0.0]);
        let n: usize = shape.iter().product();
        assert!(n >= DEFAULT_WINDOW_MESH_MIN_VOXELS, "{shape:?}");
        assert_eq!(shape[0], shape[2]);
        assert_eq!(near_cubes([200.0, 100.0, 50.0], 8_000), [40, 20, 10]);
    }

    #[test]
    fn a_density_ramp_climbs_from_the_suites_depth_in_equal_steps() {
        // The full-density tokamak benchmark: an estimated optical depth of 119.
        let ramp = density_ramp(118.9);
        assert_eq!(ramp.len(), 3);
        assert!((ramp[0] - DENSITY_RAMP_START_OPTICAL_DEPTH / 118.9).abs() < 1e-12);
        assert_eq!(ramp[2], 1.0);
        let steps: Vec<f64> = ramp.windows(2).map(|p| p[1] / p[0]).collect();
        assert!(
            steps
                .iter()
                .all(|&s| s > 1.0 && s <= DENSITY_RAMP_MAX_STEP + 1e-12),
            "{steps:?}"
        );
        assert!((steps[0] / steps[1] - 1.0).abs() < 1e-9, "{steps:?}");
        // Just past the threshold, one step.
        assert_eq!(density_ramp(60.0), vec![0.5, 1.0]);
    }

    #[test]
    fn a_density_ramp_splits_less_only_where_time_bounds_it() {
        let limits = |total_particles, max_runtime| {
            density_ramp_split_limits(&TransportSettings {
                total_particles,
                max_runtime,
                ..TransportSettings::default()
            })
        };
        assert_eq!(limits(None, Some(60.0)), DENSITY_RAMP_SPLIT_LIMITS);
        assert_eq!(limits(Some(1_000), Some(60.0)), DENSITY_RAMP_SPLIT_LIMITS);
        // A relative error alone: each pass runs a multiple of the first
        // generation's time.
        assert_eq!(limits(None, None), DENSITY_RAMP_SPLIT_LIMITS);
        assert_eq!(limits(Some(1_000), None), SplitLimits::default());
    }

    #[test]
    fn a_density_ramps_mesh_is_refined_by_the_density_within_its_voxel_limit() {
        let mesh = |shape| {
            yamc_tallies::RegularRectangularMesh::try_new(
                [-2100.0, -2100.0, -1300.0],
                [2100.0, 2100.0, 1300.0],
                shape,
            )
            .unwrap()
        };
        // The quarter-density tokamak's coarsest mesh, refined about fourfold
        // along each axis, then scaled down alike to the voxel limit: about
        // 1.4 m cubes.
        let first = mesh([12, 12, 7]);
        assert_eq!(
            density_ramp_mesh(&first, 0.2523).unwrap().shape(),
            [30, 30, 17]
        );
        // A refinement within the limit is kept whole.
        assert_eq!(
            density_ramp_mesh(&first, 0.5).unwrap().shape(),
            [24, 24, 14]
        );
        // Never coarser than the first generation's mesh.
        let fine = mesh([40, 40, 40]);
        assert_eq!(density_ramp_mesh(&fine, 0.9).unwrap().shape(), [40, 40, 40]);
    }

    #[test]
    fn a_probe_that_resolved_no_gradient_leaves_the_coarsest_mesh() {
        // The quarter-density tokamak's bounding box: 42 m across, 26 m high.
        let extent = [4200.0, 4200.0, 2600.0];
        let shape = chosen_window_shape(extent, None);
        assert_eq!(shape, [12, 12, 7]);
        let n: usize = shape.iter().product();
        assert!(n.abs_diff(DEFAULT_WINDOW_MESH_MIN_VOXELS) * 10 < DEFAULT_WINDOW_MESH_MIN_VOXELS);
        // An importance without a gradient on any axis says no more.
        assert_eq!(chosen_window_shape(extent, Some([0.0; 3])), shape);
        // A gradient sets the shape.
        let g = [0.005; 3];
        assert_eq!(
            chosen_window_shape(extent, Some(g)),
            adapted_window_shape(extent, g)
        );
    }

    #[test]
    fn generation_clock_shares_out_what_is_left() {
        let settings = TransportSettings {
            total_particles: Some(7),
            max_runtime: Some(1.0),
            ..Default::default()
        };
        // No budget: no pass gets a time limit, and the other settings stand.
        let unbounded = GenerationClock::start(None);
        assert_eq!(unbounded.left(), None);
        let s = unbounded.pass(&settings, 1.0, 4.0);
        assert_eq!(s.max_runtime, None);
        assert_eq!(s.total_particles, Some(7));
        // A budget: a pass gets its share of what is left, and the last
        // pass all of it.
        let clock = GenerationClock {
            start: std::time::Instant::now(),
            budget: Some(1000.0),
        };
        let first = clock.pass(&settings, 1.0, 4.0).max_runtime.unwrap();
        assert!((249.0..=250.0).contains(&first), "{first}");
        let last = clock.pass(&settings, 1.0, 1.0).max_runtime.unwrap();
        assert!((999.0..=1000.0).contains(&last), "{last}");
        // Spent: nothing left, never negative.
        let spent = GenerationClock {
            start: std::time::Instant::now() - std::time::Duration::from_secs(5),
            budget: Some(1.0),
        };
        assert_eq!(spent.left(), Some(0.0));
        assert_eq!(spent.pass(&settings, 1.0, 2.0).max_runtime, Some(0.0));
    }

    /// `use_decay_photons` puts photons in flight, so the predicate that gates
    /// photon data has to count it. It did not.
    ///
    /// The gap was invisible from Python, whose constructor refuses
    /// `use_decay_photons` without `transport_secondary_photons`, so the two
    /// flags can never disagree there. From Rust, which has no such
    /// validation, it was a trap: the model reported no photons, so
    /// `ensure_photon_data_for_gpu` returned before its missing-data check,
    /// and the coupled path then panicked where that check exists to produce a
    /// clean error.
    ///
    /// A convergence target that matches no tally would never be evaluated and
    /// so would count as met at the first checkpoint. It is rejected up front.
    ///
    /// A generation call's `max_runtime` leaves room for the two pilot runs
    /// when the model has tallies for them, and is all the generation's when
    /// it has none.
    #[test]
    fn a_generation_leaves_its_pilots_room_in_max_runtime() {
        let sphere = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            10.0,
            Some(1),
            Some(BoundaryType::Vacuum),
        ));
        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
        let geometry = Geometry::new(vec![Cell::new(Some(1), region, None, None)], vec![]).unwrap();
        let bare = Model::new(geometry.clone(), vec![], vec![]);
        assert_eq!(bare.generation_runtime(Some(110.0)), Some(110.0));
        let tallied = Model::new(geometry, vec![], vec![Arc::new(Tally::new())]);
        let generation = tallied.generation_runtime(Some(110.0)).unwrap();
        assert!((generation * (1.0 + 2.0 * PILOT_SHARE) - 110.0).abs() < 1e-9);
        assert_eq!(tallied.generation_runtime(None), None);
    }

    /// The particle-free auto-N ray-marcher integrates `Sigma_t * length`: a ray
    /// from the centre of a homogeneous Fe sphere straight out must give
    /// `tau = Sigma_t(E) * radius` (then vacuum contributes nothing).
    #[test]
    fn integrate_optical_depth_matches_sigma_t_times_length() {
        if !std::path::Path::new("tests/Fe56.arrow").exists() {
            eprintln!("Skipping: tests/Fe56.arrow not found");
            return;
        }
        let r = 10.0;
        let e = 1.0e6;
        let sphere = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            r,
            Some(1),
            Some(BoundaryType::Vacuum),
        ));
        let mut mat = Material::new(
            HashMap::from([("Fe56".into(), 1.0)]),
            "atom",
            "g/cm3",
            Some(7.874),
        )
        .unwrap();
        mat.set_temperature("294");
        let mut nuclide_map = HashMap::new();
        nuclide_map.insert("Fe56".to_string(), "tests/Fe56.arrow".to_string());
        mat.read_nuclear_data(&nuclide_map, None).unwrap();
        mat.calculate_macroscopic_xs(&vec![1], true);
        let sigma_t = mat.lookup_xs_by_mt(1, e);
        assert!(sigma_t > 0.0, "Sigma_t should be positive");

        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere.clone()));
        let cell = Cell::new(Some(1), region, None, Some(0));
        let geometry = Geometry::new(vec![cell], vec![Arc::new(mat)]).unwrap();
        let model = Model::new(geometry, vec![], vec![]);

        // Centre -> +x: `r` cm of Fe, then vacuum. tau == Sigma_t * r.
        let tau = model.integrate_optical_depth([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], r, e, false);
        let expected = sigma_t * r;
        assert!(
            (tau - expected).abs() < 1e-6 * expected.max(1.0),
            "ray-trace tau {tau} != Sigma_t*r {expected}"
        );

        // A ray shorter than the radius integrates only that length.
        let half =
            model.integrate_optical_depth([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], r / 2.0, e, false);
        assert!((half - sigma_t * r / 2.0).abs() < 1e-6 * expected.max(1.0));
    }
}
