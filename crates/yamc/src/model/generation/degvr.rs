//! One DeGVR generation: two flux passes at reduced density, their
//! extrapolation to the model's own, and the importance pass that refines the
//! windows it gives.

use super::importance::{FluxWindows, ImportancePlan, ImportanceWindows, GUIDE_ONLY_CAP_SECS};
use super::*;
use crate::variance_reduction::{
    VarianceReduction, WeightWindowBounds, WeightWindowGeneratorDeGVR,
};
use yamc_tallies::{ConvergenceMetric, ConvergenceTarget};

/// Windows, how they were made, and per particle what the importance pass
/// credited to each window bin.
pub(super) type CreditedWindows = (Vec<WeightWindowBounds>, DeGVRReport, Vec<BinCredit>);

/// The convergence target of a generation's passes, checked to be one of the
/// conditions that stop them.
fn generation_targets(
    settings: &TransportSettings,
    relative_error: Option<f64>,
) -> Result<Vec<ConvergenceTarget>, String> {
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
    Ok(relative_error
        .map(|r| ConvergenceTarget::new(ConvergenceMetric::BinRelativeError, r))
        .into_iter()
        .collect())
}

impl Model {
    /// [`Self::generate_weight_windows_crediting`] before its windows are
    /// snapped to the grid.
    pub(super) fn generate_weight_windows_unsnapped(
        &self,
        generator: &WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
        relative_error: Option<f64>,
        plan: &ImportancePlan<'_>,
    ) -> Result<CreditedWindows, String> {
        let clock = GenerationClock::start(settings.max_runtime);
        generator.validate()?;
        // Sampling a source that a run would refuse spins, then panics.
        self.validate_source_domains()?;
        let targets = generation_targets(settings, relative_error)?;
        let (n, optical_depth) = self.density_reduction(generator, settings)?;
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
        let generation = Generation {
            model: self,
            generator,
            settings,
            clock,
            targets,
            n,
            optical_depth,
            births: self.normalisation_births(),
            fine: self.flux_groups(generator),
        };
        let stands_in = plan.guide_only && generator.importance && !self.tallies.is_empty();
        match plan.guide.filter(|_| stands_in) {
            Some(guide) => generation.refine_guide(guide, plan),
            None => generation.run(plan),
        }
    }

    /// N, one for every species, and the optical depth it came from: the
    /// generator's own, or one from a particle-free optical-depth ray-trace
    /// (the most over the species).
    fn density_reduction(
        &self,
        generator: &WeightWindowGeneratorDeGVR,
        settings: &TransportSettings,
    ) -> Result<(f64, Option<f64>), String> {
        if let Some(explicit) = generator.density_reduction {
            return Ok((explicit, None));
        }
        let (n, tau) = self.estimate_density_reduction_on(generator, settings.threads)?;
        if self.verbose.summary {
            println!(
                "DeGVR auto density_reduction: N = {n:.2} (estimated optical depth tau = {tau:.2})"
            );
        }
        Ok((n, Some(tau)))
    }

    /// Per particle, the generator with the groups its flux is scored in: the
    /// given ones, or with an automatic grouping that particle's fine groups
    /// (before an importance pass, the importance's own coarse groups, so its
    /// pass runs under windows that follow each group's flux).
    fn flux_groups(
        &self,
        generator: &WeightWindowGeneratorDeGVR,
    ) -> Vec<WeightWindowGeneratorDeGVR> {
        generator
            .particles
            .iter()
            .map(|&particle| {
                if !generator.auto_energy_groups {
                    return generator.clone();
                }
                generator.with_energy_bins(Some(if generator.importance {
                    self.importance_energy_groups(particle)
                } else {
                    WeightWindowGeneratorDeGVR::with_kept_edges(
                        WeightWindowGeneratorDeGVR::fine_energy_bins(particle),
                        &self.tally_energy_edges(particle),
                    )
                }))
            })
            .collect()
    }
}

/// What the stages of one generation share.
struct Generation<'a> {
    model: &'a Model,
    generator: &'a WeightWindowGeneratorDeGVR,
    settings: &'a TransportSettings,
    clock: GenerationClock,
    targets: Vec<ConvergenceTarget>,
    /// The density-reduction factor N, and the optical depth it came from.
    n: f64,
    optical_depth: Option<f64>,
    births: Vec<yamc_particle::particle::Particle>,
    /// See [`Model::flux_groups`].
    fine: Vec<WeightWindowGeneratorDeGVR>,
}

/// One particle's flux from a pass, with its relative errors.
struct Flux {
    mean: Vec<f64>,
    error: Vec<f64>,
}

/// One particle's flux extrapolated to the model's density.
struct Extrapolated {
    windows: WeightWindowBounds,
    /// The relative error of each window bin's flux.
    error: Vec<f64>,
    /// The flux summed over energy, per voxel.
    summed: Vec<f64>,
}

impl Generation<'_> {
    /// The windows from two flux passes, and with `generator.importance` from
    /// an importance pass under those.
    fn run(&self, plan: &ImportancePlan<'_>) -> Result<CreditedWindows, String> {
        // The importance pass takes as long as the two passes before it for
        // each of its groups, so of a time budget the fiducial and asymptotic
        // passes get a share each and the importance pass the groups' shares.
        // One that stops on its credited tallies' target (an adapted mesh's
        // probe's) is held one group's shares: it stops well before its
        // groups' time, and its windows guide the generation only if these
        // passes reached their relative error. Held every group's, a coupled
        // probe's asymptotic pass had a thirteenth of the probe's time, and
        // on 4 and 8 threads stopped on it short of its error.
        let generator = self.generator;
        let importance_groups = if generator.importance {
            self.model.importance_groups(generator)
        } else {
            0
        };
        let held_groups = if plan.target.is_some() {
            importance_groups.min(1)
        } else {
            importance_groups
        };
        let importance_shares = 2.0 * held_groups as f64;

        // Fiducial pass: all densities / N, analog. Asymptotic pass: all
        // densities / (N/2), under every fiducial window.
        let (fiducial_pass, fiducial) = self.flux_pass(
            "fiducial",
            1.0 / self.n,
            Vec::new(),
            2.0 + importance_shares,
        )?;
        let (asymptotic_pass, asymptotic) = self.flux_pass(
            "asymptotic",
            2.0 / self.n,
            self.windows_of_one_group(&fiducial),
            1.0 + importance_shares,
        )?;
        // As long as the two passes took, for each group the importance is
        // estimated in.
        let importance_secs = (fiducial_pass.transport_secs + asymptotic_pass.transport_secs)
            * importance_groups as f64;

        let mut report = self.report(fiducial_pass, asymptotic_pass);
        let mut windows = Vec::with_capacity(self.fine.len());
        // Each particle's windows of one group: the reference for the
        // importance's.
        let mut single = Vec::new();
        for (i, (f, h)) in fiducial.iter().zip(&asymptotic).enumerate() {
            let mut x = self.extrapolated(i, f, h);
            if generator.importance {
                let one = generator.with_energy_bins(None);
                single.push(one.build_bounds(&x.summed, generator.particles[i]));
            }
            report
                .source_scale
                .push(x.windows.normalise_at_births(&self.births));
            // A bin without a window has no error to speak of.
            for (e, &l) in x.error.iter_mut().zip(&x.windows.lower_bounds) {
                if l < 0.0 {
                    *e = f64::NAN;
                }
            }
            windows.push(x.windows);
            report.window_relative_error.push(x.error);
        }
        if !generator.importance {
            return Ok((windows, report, Vec::new()));
        }
        let cap = self
            .clock
            .left()
            .map_or(importance_secs, |left| importance_secs.min(left));
        let made = self.importance_windows(&single, &windows, cap, plan)?;
        let credit = report.take_importance(&mut windows, made);
        Ok((windows, report, credit))
    }

    /// The windows from an importance pass under `guide`'s, which stand in
    /// for the flux passes (an adapted mesh's probe, with the model's
    /// tallies): no flux passes on this mesh. The guide's windows, read at
    /// each voxel's centre, are the ones the importance pass falls back on
    /// where it resolves nothing, and the scale it matches its own to.
    fn refine_guide(
        &self,
        guide: &[WeightWindowBounds],
        plan: &ImportancePlan<'_>,
    ) -> Result<CreditedWindows, String> {
        let nv = self.generator.mesh.num_voxels();
        let one = self.generator.with_energy_bins(None);
        let particles = self.generator.particles.iter();
        let (single, mut windows): (Vec<_>, Vec<_>) = particles
            .zip(&self.fine)
            .map(|(&particle, fine)| {
                let guide = guide
                    .iter()
                    .find(|w| w.particle == particle)
                    .ok_or("the guide has no windows for a generated particle")?;
                Ok((
                    one.build_bounds(&vec![1.0; nv], particle),
                    windows_read_from(guide, fine),
                ))
            })
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .unzip();
        // The pass stops on its tallies' targets, within the time left and
        // the plan's cap.
        let cap = match (self.clock.left(), plan.cap_secs) {
            (Some(left), Some(c)) => left.min(c),
            (Some(t), None) | (None, Some(t)) => t,
            (None, None) => GUIDE_ONLY_CAP_SECS,
        };
        let made = self.importance_windows(&single, &windows, cap, plan)?;
        let mut report = self.report(DeGVRPass::not_run(), DeGVRPass::not_run());
        report.window_relative_error = without_errors(&windows);
        report.source_scale = vec![None; windows.len()];
        let credit = report.take_importance(&mut windows, made);
        Ok((windows, report, credit))
    }

    fn importance_windows(
        &self,
        single: &[WeightWindowBounds],
        grouped: &[WeightWindowBounds],
        cap: f64,
        plan: &ImportancePlan<'_>,
    ) -> Result<ImportanceWindows, String> {
        let flux = FluxWindows {
            generator: self.generator,
            single,
            grouped,
            births: &self.births,
        };
        self.model
            .importance_windows(&flux, self.settings, &self.targets, cap, plan)
    }

    fn report(&self, fiducial: DeGVRPass, asymptotic: DeGVRPass) -> DeGVRReport {
        let mut report =
            DeGVRReport::of_passes(self.model, self.n, self.optical_depth, fiducial, asymptotic);
        if self.generator.auto_energy_groups {
            report.fine_energy_bins = self.fine.iter().map(|f| f.energy_bins.clone()).collect();
        }
        report
    }

    /// The tallies a flux pass scores and the targets it stops on.
    ///
    /// With an automatic grouping a pass also scores each particle's flux
    /// summed over energy, and a `relative_error` stop watches that alone:
    /// the fine groups' bins, two per decade, never all reach it, and a pass
    /// waiting for them ran to its time limit. The groups are then chosen
    /// from as many histories as one group needs.
    fn flux_tallies(
        &self,
    ) -> Result<(Vec<Arc<yamc_tallies::Tally>>, Vec<ConvergenceTarget>), String> {
        let mut tallies = Model::degvr_flux_tallies(self.generator, &self.fine)?;
        if !self.generator.auto_energy_groups {
            return Ok((tallies, self.targets.clone()));
        }
        let one = vec![self.generator.with_energy_bins(None); self.fine.len()];
        let summed = Model::degvr_flux_tallies_named(self.generator, &one, "_summed")?;
        let watched = self
            .targets
            .iter()
            .flat_map(|target| {
                summed
                    .iter()
                    .map(|t| target.clone().for_name(t.name.clone().unwrap_or_default()))
            })
            .collect();
        tallies.extend(summed);
        Ok((tallies, watched))
    }

    /// The `name` pass, at `density` times the model's, under `windows`, for
    /// one of the `shares_left` of the time budget: its report and each
    /// particle's flux.
    fn flux_pass(
        &self,
        name: &str,
        density: f64,
        windows: Vec<WeightWindowBounds>,
        shares_left: f64,
    ) -> Result<(DeGVRPass, Vec<Flux>), String> {
        let mut pass = self.model.scaled_density_copy(density)?;
        (pass.tallies, pass.convergence_targets) = self.flux_tallies()?;
        pass.variance_reduction = windows
            .into_iter()
            .map(|w| VarianceReduction::WeightWindowBounds(Box::new(w)))
            .collect();
        pass.simulate_transport(&self.clock.pass(self.settings, 1.0, shares_left))?;
        let nv = self.generator.mesh.num_voxels();
        let fluxes = (self.generator.particles.iter().zip(&self.fine))
            .zip(&pass.tallies)
            .map(|((particle, fine), tally)| {
                let mean = tally.get_mean();
                let expected = fine.n_groups() * nv;
                if mean.len() != expected {
                    return Err(format!(
                        "DeGVR {name} {particle:?} flux tally returned {} bins, expected {expected}",
                        mean.len()
                    ));
                }
                Ok(Flux {
                    mean,
                    error: tally.get_rel_error(),
                })
            })
            .collect::<Result<_, String>>()?;
        Ok((DeGVRPass::of(&pass)?.watching(self.fine.len()), fluxes))
    }

    /// The windows the asymptotic pass runs under: one per voxel, from the
    /// groups' flux summed. It has only to reach the mesh, and the windows of
    /// many fine groups each scaled to its own peak split and roulette
    /// particles at every change of group.
    fn windows_of_one_group(&self, fiducial: &[Flux]) -> Vec<WeightWindowBounds> {
        let nv = self.generator.mesh.num_voxels();
        let one = self.generator.with_energy_bins(None);
        let particles = self.generator.particles.iter();
        particles
            .zip(fiducial)
            .map(|(&particle, f)| {
                Model::scaled_for_a_pass(
                    one.build_bounds(&Model::sum_groups(&f.mean, nv), particle),
                    &self.births,
                )
            })
            .collect()
    }

    /// Particle `i`'s flux in the fiducial (`f`) and asymptotic (`h`) passes
    /// extrapolated to the model's density, and the windows it gives.
    ///
    /// With an automatic grouping the groups are chosen here, on the
    /// extrapolated field: it is the one the windows are built from, at the
    /// full density, where flux shapes differ most between energies (at the
    /// fiducial density they are flatter, and would merge groups that differ
    /// in the real problem). A bin takes part only where both passes scored
    /// it well.
    fn extrapolated(&self, i: usize, f: &Flux, h: &Flux) -> Extrapolated {
        let (fine, particle, n) = (&self.fine[i], self.generator.particles[i], self.n);
        if fine.n_groups() == 1 {
            // Each voxel's ratio smoothed with its neighbours' before the
            // extrapolation raises it N - 1-fold.
            let (summed, error) =
                fine.extrapolate_smoothed(&f.mean, &h.mean, &f.error, &h.error, n);
            return Extrapolated {
                windows: fine.build_bounds(&summed, particle),
                error,
                summed,
            };
        }
        // Energy-dependent windows, aligned to the single-group ones (see
        // `WeightWindowGeneratorDeGVR::aligned_field`).
        let bins = fine.energy_bins.clone().unwrap_or_default();
        let collapsed = |x: &Flux, to: &[f64]| Flux {
            mean: fine.collapse_groups(&bins, &x.mean, to),
            error: fine.collapse_relative_errors(&bins, &x.mean, &x.error, to),
        };
        // The single-group field, smoothed as one group's is.
        let whole = [bins[0], bins[bins.len() - 1]];
        let (f1, h1) = (collapsed(f, &whole), collapsed(h, &whole));
        let (single, single_error) =
            fine.extrapolate_smoothed(&f1.mean, &h1.mean, &f1.error, &h1.error, n);
        let aligned = |field: &WeightWindowGeneratorDeGVR, f: &Flux, h: &Flux| {
            field.aligned_field(
                &f.mean,
                &h.mean,
                &f.error,
                &h.error,
                n,
                &single,
                &single_error,
            )
        };
        let mut field = fine.clone();
        let mut flux = aligned(fine, f, h);
        // Windows from importances choose their groups in the importance pass.
        if self.generator.auto_energy_groups && !self.generator.importance {
            let kept = self.model.tally_energy_edges(particle);
            let merged = fine.merge_energy_groups(&bins, &flux, &kept);
            field = fine.with_energy_bins(Some(merged.clone()));
            flux = aligned(&field, &collapsed(f, &merged), &collapsed(h, &merged));
        }
        let peak = single
            .iter()
            .copied()
            .filter(|x| x.is_finite())
            .fold(0.0_f64, f64::max);
        Extrapolated {
            windows: field.build_bounds_at_peak(&flux.flux, peak, particle),
            error: flux.relative_error,
            summed: single,
        }
    }
}

/// `guide`'s windows on the mesh and groups of `on`: each bin's is the
/// guide's at the voxel's centre and the group's middle energy.
fn windows_read_from(
    guide: &WeightWindowBounds,
    on: &WeightWindowGeneratorDeGVR,
) -> WeightWindowBounds {
    let [xs, ys, zs] = on.mesh.centers();
    let [nx, ny, _] = on.mesh.shape();
    let (ng, nv) = (on.n_groups(), on.mesh.num_voxels());
    let mut lower_bounds = Vec::with_capacity(ng * nv);
    for g in 0..ng {
        let energy = on.energy_bins.as_ref().map_or(1.0e6, |edges| {
            let (lo, hi) = (edges[g], edges[g + 1]);
            if lo > 0.0 {
                (lo * hi).sqrt()
            } else {
                0.5 * hi
            }
        });
        lower_bounds.extend((0..nv).map(|v| {
            let centre = [xs[v % nx], ys[(v / nx) % ny], zs[v / (nx * ny)]];
            guide
                .locate(centre, energy)
                .map_or(-1.0, |b| guide.lower_bounds[b])
        }));
    }
    WeightWindowBounds {
        upper_bounds: lower_bounds
            .iter()
            .map(|&l| if l >= 0.0 { on.ratio * l } else { -1.0 })
            .collect(),
        lower_bounds,
        ..on.build_bounds(&vec![1.0; ng * nv], guide.particle)
    }
}

/// The relative errors of windows that have none: no flux gave them.
fn without_errors(windows: &[WeightWindowBounds]) -> Vec<Vec<f64>> {
    windows
        .iter()
        .map(|w| vec![f64::NAN; w.lower_bounds.len()])
        .collect()
}

impl DeGVRReport {
    /// A report of a generation's two flux passes alone, on `model` at
    /// density reduction `n`.
    pub(super) fn of_passes(
        model: &Model,
        n: f64,
        optical_depth: Option<f64>,
        fiducial: DeGVRPass,
        asymptotic: DeGVRPass,
    ) -> Self {
        Self {
            decay_photons: model.use_decay_photons,
            density_reduction: n,
            optical_depth,
            fiducial,
            asymptotic,
            fine_energy_bins: Vec::new(),
            window_relative_error: Vec::new(),
            source_scale: Vec::new(),
            local: None,
            importance: None,
            importance_tallies: Vec::new(),
            tally_estimates: Vec::new(),
            importance_unreached: Vec::new(),
            importance_known_share: Vec::new(),
            importance_peaks_lowered: Vec::new(),
            importance_troughs_raised: Vec::new(),
            importance_unresolved_raised: Vec::new(),
            importance_tally_means_from_probe: false,
            mesh: None,
            density_ramp: None,
            pilots: None,
        }
    }

    /// Record the importance pass that `made` windows, which replace the
    /// flux-based `windows` unless it resolved no importance: those then
    /// stand, with their errors and source scale. Returns what it credited.
    fn take_importance(
        &mut self,
        windows: &mut Vec<WeightWindowBounds>,
        made: ImportanceWindows,
    ) -> Vec<BinCredit> {
        let resolved = made.built.resolved();
        let built = made.built;
        self.importance = Some(made.pass);
        self.importance_tallies = made.credited;
        self.tally_estimates = made.estimates;
        self.importance_unreached = made.unreached;
        self.importance_known_share = built.known_share;
        self.importance_peaks_lowered = built.peaks_lowered;
        self.importance_troughs_raised = built.troughs_raised;
        self.importance_unresolved_raised = built.unresolved_raised;
        self.importance_tally_means_from_probe = made.means_from_plan;
        if !resolved {
            return Vec::new();
        }
        self.window_relative_error = without_errors(&built.windows);
        self.source_scale = vec![built.scale; built.windows.len()];
        *windows = built.windows;
        built.credit
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yamc_particle::ParticleType;

    fn generator(energy_bins: Option<Vec<f64>>) -> WeightWindowGeneratorDeGVR {
        WeightWindowGeneratorDeGVR {
            mesh: yamc_tallies::RegularRectangularMesh::new([0.0; 3], [2.0, 1.0, 1.0], [2, 1, 1]),
            energy_bins,
            particles: vec![ParticleType::Neutron],
            photon_energy: None,
            density_reduction: Some(4.0),
            ratio: 5.0,
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            auto_energy_groups: true,
            targets: Vec::new(),
            importance: false,
        }
    }

    /// The passes run one after the other and both fluxes are read: were a
    /// tally shared, the second pass would overwrite the first's errors.
    #[test]
    fn each_flux_pass_scores_tallies_of_its_own() {
        let model = Model::new(
            crate::geometry::Geometry::new(Vec::new(), Vec::new()).expect("an empty geometry"),
            Vec::new(),
            Vec::new(),
        );
        let generator = generator(None);
        let settings = TransportSettings::default();
        let generation = Generation {
            model: &model,
            generator: &generator,
            settings: &settings,
            clock: GenerationClock::start(None),
            targets: generation_targets(&settings, Some(0.1)).expect("a target"),
            n: 4.0,
            optical_depth: None,
            births: Vec::new(),
            fine: model.flux_groups(&generator),
        };
        let (first, targets) = generation.flux_tallies().expect("tallies");
        let (second, _) = generation.flux_tallies().expect("tallies");
        assert_eq!(first.len(), 2, "the fine groups' flux and its sum");
        assert_eq!(targets.len(), 1, "the sum alone is watched");
        for (a, b) in first.iter().zip(&second) {
            assert!(!Arc::ptr_eq(a, b));
        }
    }

    #[test]
    fn a_generation_needs_a_condition_that_stops_it() {
        let endless = TransportSettings {
            total_particles: None,
            max_runtime: None,
            ..Default::default()
        };
        let error = |r| generation_targets(&endless, r).expect_err("refused");
        assert!(error(None).contains("needs a stop condition"));
        assert!(error(Some(-0.1)).contains("positive and finite, got -0.1"));
        assert_eq!(
            generation_targets(&endless, Some(0.1)).map(|t| t.len()),
            Ok(1)
        );
    }

    #[test]
    fn a_guide_is_read_at_each_voxel_and_group() {
        let coarse = generator(Some(vec![1.0, 100.0, 1e4]));
        let guide = WeightWindowBounds {
            lower_bounds: vec![1.0, 2.0, 3.0, -1.0],
            ..coarse.build_bounds(&[1.0; 4], ParticleType::Neutron)
        };
        // Three groups, the last outside the guide's.
        let on = generator(Some(vec![1.0, 10.0, 1e3, 1e6]));
        let read = windows_read_from(&guide, &on);
        // The middle of 10 to 1000 is 100, the edge that starts the guide's
        // second group; that of 1e3 to 1e6 is above every group of it.
        assert_eq!(read.lower_bounds, [1.0, 2.0, 3.0, -1.0, -1.0, -1.0]);
        assert_eq!(read.upper_bounds, [5.0, 10.0, 15.0, -1.0, -1.0, -1.0]);
    }
}
