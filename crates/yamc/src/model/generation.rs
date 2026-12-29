//! Weight-window generation: density-reduced passes (DeGVR), forward importance
//! plans, the adapted window mesh, and the pilot runs that weigh a generation
//! against an analog run.
//!
//! These are methods of [`Model`]. Each one runs copies of the model with
//! [`Model::simulate_transport`] and turns what they scored into windows.

mod degvr;
mod importance;

use super::*;
use importance::{BinCredit, ImportancePlan};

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
        if self.sources.is_empty() {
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

    /// Copies of the tallies without their results; `None` for a model with
    /// no tallies.
    pub(super) fn fresh_tallies(&self) -> Option<Vec<Arc<yamc_tallies::Tally>>> {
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
        let src = self
            .sources
            .iter()
            .max_by(|a, b| {
                a.strength()
                    .partial_cmp(&b.strength())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .ok_or("DeGVR auto density_reduction requires at least one source")?;
        let mut rng = StdRng::seed_from_u64(0x0DE6_2023);
        let Some(s) = src.source() else {
            let p = src.sample(&mut rng);
            return Ok((p.position, p.energy, p.particle_type));
        };
        let pos = s.space.sample(&mut rng);
        // Representative energy: mean of several draws (exact when monoenergetic).
        let e = (0..64).map(|_| s.energy.sample(&mut rng)).sum::<f64>() / 64.0;
        let particle = if src.emits(yamc_particle::ParticleType::Photon) {
            yamc_particle::ParticleType::Photon
        } else {
            yamc_particle::ParticleType::Neutron
        };
        Ok((pos, e, particle))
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
        for s in &self.sources {
            for p in [ParticleType::Neutron, ParticleType::Photon] {
                if s.emits(p) && !out.contains(&p) {
                    out.push(p);
                }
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
        generator
            .particles
            .iter()
            .map(|&p| {
                if generator.auto_energy_groups {
                    self.importance_energy_groups(p).len() - 1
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
        if self.sources.is_empty() || self.sources.iter().any(|s| !s.emits_only(particle)) {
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
            window_relative_error: vec![window_relative_error],
            source_scale: vec![scale],
            local: Some(LocalGeneration {
                targets: generator.targets.clone(),
                reverse: reverse_pass,
                ramp,
                corridor_voxels,
                scored_voxels,
                importance: None,
            }),
            ..DeGVRReport::of_passes(self, n, optical_depth, forward_pass, final_pass)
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
            photon.scale(f);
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
            window_relative_error: vec![neutron_error, photon_error],
            source_scale: vec![scale, scale],
            local: Some(local),
            ..DeGVRReport::of_passes(
                self,
                carried.density_reduction,
                carried.optical_depth,
                carried.forward,
                carried.final_pass,
            )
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
            .ok_or("targets= needs the model to have a source")?
            .source()
            .map(|s| s.energy.clone())
            .ok_or("targets= does not support a recorded surface source")?;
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
    /// A pass that was not needed.
    fn not_run() -> Self {
        Self {
            n_histories: 0,
            stop_reason: StopReason::TotalParticles,
            transport_secs: 0.0,
            bin_relative_error: Vec::new(),
            weight_window_counts: None,
        }
    }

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
