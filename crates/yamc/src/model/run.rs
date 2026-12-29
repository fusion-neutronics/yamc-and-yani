//! The CPU run: chunks of histories over the rayon pool, the checkpoints
//! between chunks that decide when to stop, and what the run leaves on the
//! [`Model`] and its tallies.

mod chunks;
mod history;

use super::*;
use crate::util::lost_particle::{LostParticle, LostParticles};
use chunks::{ChunkSchedule, RunError};
use history::{if_activation, HistoryId, HistorySetup, HistoryWorker};

/// What a build without the `activation` feature answers to a run that needs it.
const NO_ACTIVATION: &str = "this build has no shutdown dose, transmutation or nuclear-data \
                             uncertainty: they need yamc's `activation` feature";

/// What a run was asked for.
struct RunRequest<'a> {
    settings: &'a TransportSettings,
    transmutation: Option<Arc<TransmutationTallies>>,
    /// A shutdown dose run's schedule and options.
    dose_plan: Option<&'a crate::shutdown_dose::DosePlan>,
    dose_options: Option<crate::shutdown_dose::DoseRunOptions<'a>>,
    /// The activated regions an R2S run draws its source photons from.
    cell_source: Option<&'a crate::r2s::CellDecaySource<'a>>,
    /// Go on until every scored bin of every tally passes the statistical
    /// checks of `settings.convergence`: the run was given no other stop
    /// condition. An uncapped run with a `max_runtime` or convergence targets
    /// ends on those instead, collectively under MPI.
    until_converged: bool,
    debug: bool,
}

impl<'a> RunRequest<'a> {
    /// The request, and where a staged run's result goes.
    fn new(
        model: &Model,
        settings: &'a TransportSettings,
        transmutation: Option<Arc<TransmutationTallies>>,
        staged: Option<crate::shutdown_dose::StagedRun<'a>>,
    ) -> Result<(Self, Option<&'a mut Option<crate::shutdown_dose::DoseRun>>), String> {
        use crate::shutdown_dose::StagedRun;
        if !cfg!(feature = "activation") && (staged.is_some() || transmutation.is_some()) {
            return Err(NO_ACTIVATION.to_string());
        }
        let (dose_plan, dose_options, dose_out, cell_source) = match if_activation(staged) {
            None => (None, None, None, None),
            Some(StagedRun::ShutdownDose { plan, options, out }) => {
                (Some(plan), Some(options), Some(out), None)
            }
            Some(StagedRun::Cells { source, out }) => (None, None, Some(out), Some(source)),
        };
        let run = Self {
            settings,
            transmutation: if_activation(transmutation),
            dose_plan,
            dose_options,
            cell_source,
            until_converged: settings.total_particles.is_none()
                && settings.max_runtime.is_none()
                && model.convergence_targets.is_empty()
                && dose_plan.is_none(),
            debug: std::env::var("YAMC_DEBUG").is_ok(),
        };
        Ok((run, dose_out))
    }
}

/// What a run loads before its first history.
struct RunData<'a> {
    load_secs: f64,
    /// The nuclear-data draws, when the run carries any.
    replica: Option<crate::transport::replica::ReplicaContext>,
    /// Per material, the decay photons its nuclides make under N1S.
    decay_photons: Vec<Vec<yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData>>,
    /// An R2S source's parents, as this run's ids.
    cell_source_ids: Vec<yamc_nuclide::nuclide_registry::NuclideId>,
    /// Per tally, an R2S run's fold by emitter.
    cell_folds: Option<Vec<Arc<yamc_tallies::welford::ClassFold>>>,
    dose: Option<crate::shutdown_dose::DoseSetup<'a>>,
}

/// What the transport of a run's histories leaves, before it is put on the
/// model.
struct Transported {
    secs: f64,
    particles_run: u64,
    /// The particles stopped at the recorded surfaces, over every rank.
    recorded: Vec<(u64, yamc_source::surface_source::RecordedParticle)>,
    stop_reason: StopReason,
    tracks: TrackStorage,
    importance: Option<yamc_tallies::importance::ImportanceTally>,
    /// Where the run's scores came from, when it traced them.
    score_origins: Option<yamc_tallies::origins::OriginTally>,
    ww_counts: WeightWindowCounts,
    window_maps: Vec<crate::ww_maps::WeightWindowMap>,
    window_coverage: Vec<crate::variance_reduction::WindowCoverage>,
    /// What the checks before transport found about the windows.
    window_findings: Vec<crate::ww_diagnose::Finding>,
}

/// Print the findings worth acting on.
fn warn_of_windows(findings: &[crate::ww_diagnose::Finding]) {
    for f in findings
        .iter()
        .filter(|f| f.severity == crate::ww_diagnose::Severity::Warning)
    {
        yamc_nuclide::output::warn(f.printed());
    }
}

impl Model {
    /// Internal generic transport loop - monomorphized for each tracker type.
    /// When T=NoOpTracker, all tracking calls optimize to nothing.
    pub(crate) fn run_internal<T: Tracker + Clone>(
        &mut self,
        settings: &TransportSettings,
        selection: Option<HistorySelection>,
        transmutation_tallies: Option<Arc<TransmutationTallies>>,
        print_tracking_summary: bool,
    ) -> Result<TrackStorage, String> {
        self.run_core::<T>(
            settings,
            selection,
            transmutation_tallies,
            print_tracking_summary,
            None,
        )
    }

    /// A CPU run that transports a shutdown dose schedule's decay photons
    /// (see [`crate::shutdown_dose`]) or an R2S decay-photon source.
    pub(crate) fn run_staged(
        &mut self,
        settings: &TransportSettings,
        staged: crate::shutdown_dose::StagedRun<'_>,
    ) -> Result<(), String> {
        self.run_core::<NoOpTracker>(settings, None, None, false, Some(staged))
            .map(|_| ())
    }

    fn run_core<T: Tracker + Clone>(
        &mut self,
        settings: &TransportSettings,
        selection: Option<HistorySelection>,
        transmutation_tallies: Option<Arc<TransmutationTallies>>,
        print_tracking_summary: bool,
        staged: Option<crate::shutdown_dose::StagedRun<'_>>,
    ) -> Result<TrackStorage, String> {
        self.forget_last_run();
        let settings = &*self.limited_to_recording(settings)?;
        let (run, dose_out) = RunRequest::new(self, settings, transmutation_tallies, staged)?;
        let start_time = crate::util::timer::Timer::start();
        let mpi_ctx = self.check_run(&run)?;
        // An optional local Rayon thread pool, if a specific thread count is
        // requested.
        let pool = settings
            .threads
            .and_then(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok());
        let data = self.load_run_data(&run, mpi_ctx.is_root())?;
        // `None` means "no explicit selection" -- the tracker type alone
        // decides whether anything is captured.
        let selection = selection.unwrap_or(HistorySelection::All);
        let lost = LostParticles::new(self.max_lost_particles);
        let transported = self.transport_histories::<T>(
            &run,
            &mpi_ctx,
            pool.as_ref(),
            &data,
            &lost,
            &selection,
            dose_out,
        );
        let done = match transported {
            Ok(done) => done,
            Err(RunError::Refused(message)) => return Err(message),
            Err(RunError::TooManyLost(count)) => {
                self.lost_particles = lost.into_collected();
                return Err(crate::transport::too_many_lost(
                    count,
                    self.max_lost_particles,
                ));
            }
        };
        let tracks = self.finish_run(
            &run,
            &mpi_ctx,
            done,
            data.load_secs,
            start_time.elapsed_secs(),
        );

        // Collect lost particles into the model
        let total_lost = lost.count();
        self.lost_particles = lost.into_collected();
        if total_lost > 0 && mpi_ctx.is_root() {
            yamc_nuclide::output::warn(format!(
                "{total_lost} lost particle(s) detected. Geometry may have gaps."
            ));
        }

        // Print tracking summary if enabled, with the "summary" verbosity, so
        // verbose=[] keeps a run with capture_tracks silent.
        if print_tracking_summary
            && mpi_ctx.is_root()
            && self.verbose.summary
            && !tracks.tracks.is_empty()
        {
            println!(
                "Tracked {} particles from {} histories with {} total events",
                tracks.tracks.len(),
                tracks
                    .tracks
                    .chunk_by(|a, b| a.history == b.history)
                    .count(),
                tracks.total_events()
            );
        }
        Ok(tracks)
    }

    /// Rerun the one history `lost` was lost in, and return the tracks of every
    /// particle in it. The lost particle's own ends in a
    /// [`TrackEventType::Lost`](crate::track::TrackEventType::Lost) event at
    /// `lost.position`. The model, its tallies' results and its lost particles
    /// are left as they are.
    pub fn track_lost_particle(&self, lost: &LostParticle) -> Result<TrackStorage, String> {
        let history = lost.history.as_ref().ok_or(
            "this particle's history cannot be replayed: it was lost on the GPU, or among the \
             photons of a shutdown dose or R2S run. A particle lost by simulate_transport on \
             the CPU can be",
        )?;
        let mut model = Self {
            // The tallies are shared with this model, which keeps its results.
            tallies: self.fresh_tallies().unwrap_or_default(),
            verbose: Verbose::silent(),
            ..self.clone()
        };
        let (run, _) = RunRequest::new(&model, &history.settings, None, None)?;
        model.check_run(&run)?;
        let data = model.load_run_data(&run, false)?;
        let replayed = LostParticles::of_replay();
        // One thread, so that one set of statistics is allocated.
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().ok();
        let setup = HistorySetup::new(&model, &run, &data, &replayed, pool.as_ref())?;
        let id = HistoryId {
            chunk: 0,
            global: history.index,
            in_chunk: 0,
        };
        let mut worker = HistoryWorker::<RealTracker>::new(&model, HistorySelection::All);
        setup.histories().run(id, &mut worker);
        drop(setup);
        let same = |l: &LostParticle| {
            l.particle_type == lost.particle_type
                && l.position == lost.position
                && l.direction == lost.direction
                && l.energy == lost.energy
        };
        if !replayed.into_collected().iter().any(same) {
            return Err(format!(
                "replaying history {} did not lose this particle again, so the model is no \
                 longer the one that lost it: run it again and track a particle that run loses",
                history.index
            ));
        }
        let mut tracks = worker.tracker.into_storage();
        tracks.sort();
        Ok(tracks)
    }

    /// A run that fails must not leave the previous run's counts behind.
    fn forget_last_run(&mut self) {
        self.last_weight_window_counts = None;
        self.last_weight_window_coverage.clear();
        self.last_weight_window_maps.clear();
        self.last_importance = None;
        self.last_surface_source = None;
        self.last_weight_window_findings.clear();
        self.last_stop_reason = None;
        self.last_particles_run = 0;
    }

    /// Refuse a run the model or its settings cannot give right answers for,
    /// before any expensive work, and join the MPI run.
    ///
    /// Two settings of the model are completed here: photon transport, when a
    /// source emits photons, and a whole-model mesh's vacuum box.
    fn check_run(&mut self, run: &RunRequest) -> Result<MpiContext, String> {
        let settings = run.settings;
        self.validate_variance_reduction()?;
        self.validate_convergence_targets()?;
        self.check_decay_photon_sources()?;
        self.validate_source_domains()?;
        self.check_surface_tracking_needs(settings)?;
        self.check_surface_recording(settings, run.dose_plan.is_some())?;
        if self
            .sources
            .iter()
            .any(|s| s.emits(yamc_particle::particle::ParticleType::Photon))
        {
            self.transport_secondary_photons = true;
        }

        // No-op if MPI is not compiled.
        let mpi_ctx = MpiContext::init();
        let is_root = mpi_ctx.is_root();
        // Forward importances are summed over this process's threads only.
        if self.importance_estimation.is_some() && mpi_ctx.size() > 1 {
            return Err(
                "forward importance estimation runs on one MPI rank: generate the windows \
                 without MPI"
                    .to_string(),
            );
        }
        if is_root && mpi_ctx.size() > 1 {
            println!("Running with MPI: {} ranks", mpi_ctx.size());
        }

        // A whole-model mesh with no vacuum boundary gets a vacuum box, or
        // the run is refused when its implicit complement holds a material.
        self.close_mesh_geometry(is_root)?;
        // After the vacuum box, which is part of the geometry a particle can
        // be born in. A cell-source run does not sample the model's sources
        // (a shutdown dose run holds every pulse's).
        if run.cell_source.is_none() {
            self.check_source_in_geometry()?;
        }
        self.check_cell_overlaps()?;
        self.check_tet_fields(settings, run.transmutation.is_some())?;

        // Nuclear-data replica weights: refuse what they do not carry yet, and
        // load covariance before the tables are prepared from the same data.
        if let Some(data) = &settings.data_uncertainty {
            if !cfg!(feature = "activation") {
                return Err(NO_ACTIVATION.to_string());
            }
            self.validate_data_uncertainty(
                data,
                run.transmutation.is_some(),
                run.dose_plan.is_some() || run.cell_source.is_some(),
            )?;
            self.load_covariance_for_replicas()?;
        }

        if run.until_converged && self.tallies.is_empty() {
            return Err(
                "A run with no stop condition stops once every tally passes its \
                        statistical checks, but the model has no tallies. Set total_particles \
                        or max_runtime."
                    .to_string(),
            );
        }
        if run.until_converged && mpi_ctx.size() > 1 {
            return Err(
                "A run with no stop condition (stop once the statistical checks pass) is not \
                 supported under MPI yet. Set total_particles, max_runtime, or convergence \
                 targets for MPI runs."
                    .to_string(),
            );
        }

        if run.debug || (is_root && mpi_ctx.size() > 1) {
            let (particles, offset) = mpi_decompose(
                settings.total_particles.unwrap_or(0),
                mpi_ctx.rank(),
                mpi_ctx.size(),
            );
            eprintln!(
                "[MPI Rank {}] ~{particles} particles (indices {offset}..{}) across {} chunks",
                mpi_ctx.rank(),
                offset + particles,
                ChunkSchedule::new(settings, run.until_converged).n_chunks,
            );
        }
        Ok(mpi_ctx)
    }

    /// Load the nuclear data the run needs, and ready the tallies for it.
    fn load_run_data<'a>(
        &mut self,
        run: &'a RunRequest<'a>,
        is_root: bool,
    ) -> Result<RunData<'a>, String> {
        if run.debug {
            eprintln!(
                "[DEBUG] Preparing materials: {} cells in geometry",
                self.geometry.num_cells()
            );
        }
        let mt_filter = self.transport_mt_filter();
        let has_nuclide_tallies = self.tallies.iter().any(|t| !t.nuclides.is_empty());
        // Log each nuclear-data file as it loads when verbose "nuclear_data" is
        // set, for the data-load phase only: the module setting is put back
        // afterwards, even if loading errors.
        let load_secs = yamc_nuclide::output::with_nuclear_data(self.verbose.nuclear_data, || {
            self.prepare_transport_data(&mt_filter, has_nuclide_tallies, run.debug)
        })?;
        let replica = self.replica_context(run)?;

        // Clear any accumulation left over from a previous run.
        for tally in &self.tallies {
            tally.reset_accumulation_shared();
        }
        // Filter consistency, multiply_density requirements, score/estimator
        // compatibility.
        for tally in &self.tallies {
            tally
                .validate()
                .map_err(|e| format!("Tally validation error: {e}"))?;
        }
        self.prepare_overlay_tallies(&mt_filter)?;
        if run.until_converged && run.transmutation.is_none() {
            self.check_tallies_can_score()?;
        }

        // Under N1S, chain data replaces prompt photon yields with decay photon
        // yields here, avoiding per-collision chain lookups during transport.
        // The registry interns the nuclide names used on the hot path
        // (Particle.parent_nuclide and ParentNuclideFilter).
        let mut registry = yamc_nuclide::nuclide_registry::NuclideRegistry::new();
        let decay_photons = self.prepare_decay_photon_data(&mut registry, is_root)?;
        // Resolve any parent-nuclide filters now that N1S target names have been
        // interned. Filter names that aren't N1S targets still get ids (they
        // simply won't match any particle).
        for tally in &self.tallies {
            if let Some(filter) = tally.get_parent_nuclide_filter() {
                filter.resolve(&mut registry);
            }
        }
        // An R2S source's photons carry their parents as this run's ids,
        // interned after the filters so a parent the filters name matches them.
        let cell_source_ids = run.cell_source.map_or_else(Vec::new, |c| {
            c.parents().iter().map(|n| registry.intern(n)).collect()
        });
        // An R2S source's tallies, folded by emitter (its photons' class) onto
        // one row: the dose and each emitter's share.
        let cell_folds = run
            .cell_source
            .map(|c| {
                self.tallies
                    .iter()
                    .map(|t| {
                        yamc_tallies::welford::ClassFold::new(t.num_bins(), 1, c.classes())
                            .map(Arc::new)
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        // A shutdown dose run's classes, over every radionuclide the N1S data
        // can stamp on a decay photon.
        let dose = match (run.dose_plan, &run.dose_options) {
            (Some(plan), Some(options)) if cfg!(feature = "activation") => {
                let tallies: Vec<&Tally> = self.tallies.iter().map(Arc::as_ref).collect();
                Some(plan.setup(&registry, &decay_photons, &tallies, options)?)
            }
            _ => None,
        };
        Ok(RunData {
            load_secs,
            replica,
            decay_photons,
            cell_source_ids,
            cell_folds,
            dose,
        })
    }

    /// The nuclear-data draws, tabulated per material for the transport loop.
    /// An R2S source's photons carry their replicas' activation from birth,
    /// and photon data moves nothing, so its run needs no draws.
    fn replica_context(
        &self,
        run: &RunRequest,
    ) -> Result<Option<crate::transport::replica::ReplicaContext>, String> {
        use crate::transport::replica::ReplicaContext;
        let cell_replicas = run.cell_source.and_then(|c| c.replicas());
        match (&run.settings.data_uncertainty, cell_replicas) {
            (Some(data), _) if cfg!(feature = "activation") => ReplicaContext::new(
                self.geometry.materials(),
                // A transmutation's replicas are its own tally's; the model's
                // tallies are scored at nominal alongside (see
                // `validate_data_uncertainty`).
                if run.transmutation.is_some() {
                    &[]
                } else {
                    &self.tallies
                },
                run.transmutation.as_deref(),
                data.replicas,
                data.seed,
            )
            .map(Some),
            (None, Some(r)) if cfg!(feature = "activation") => Ok(Some(ReplicaContext::photons(r))),
            _ => Ok(None),
        }
    }

    /// Transport the histories and fold their statistics, over the workers and
    /// the MPI ranks, onto the tallies, or into `dose_out` for a staged run.
    #[allow(clippy::too_many_arguments)]
    fn transport_histories<T: Tracker + Clone>(
        &self,
        run: &RunRequest,
        mpi_ctx: &MpiContext,
        pool: Option<&rayon::ThreadPool>,
        data: &RunData,
        lost: &LostParticles,
        selection: &HistorySelection,
        dose_out: Option<&mut Option<crate::shutdown_dose::DoseRun>>,
    ) -> Result<Transported, RunError> {
        let timer = crate::util::timer::Timer::start();
        #[cfg(feature = "debug_diagnostics")]
        photon_diag::reset();
        let mut setup = HistorySetup::new(self, run, data, lost, pool)?;
        let window_coverage = self.window_coverage();
        // Said once per transmutation, before its first transport.
        let window_findings = if run.transmutation.is_none() {
            self.checked_window_findings()
        } else {
            Vec::new()
        };
        if mpi_ctx.is_root() {
            warn_of_windows(&window_findings);
        }
        let chunks = self.run_chunks::<T>(run, mpi_ctx, pool, &setup, selection, &timer)?;

        let (importance, score_origins) = if setup.tallies.is_empty() {
            (None, None)
        } else {
            install_statistics(
                mpi_ctx,
                std::mem::take(&mut setup.workers),
                &setup.tallies,
                chunks.convergence_history,
                dose_out,
                |per_tally| match (&data.dose, run.cell_source, &data.cell_folds) {
                    (Some(d), _, _) => Some(d.finish(std::mem::take(per_tally))),
                    (None, Some(c), Some(f)) => Some(c.finish(std::mem::take(per_tally), f)),
                    _ => None,
                },
            )
        };
        // Transmutation accumulators are rank-local while their normalisation
        // denominator is global, so they must be summed across ranks before any
        // rate is read; without this every inventory came out low
        // by exactly 1/n_ranks. Runs before the barrier below since it is itself
        // collective.
        if let Some(tallies) = &run.transmutation {
            tallies.reduce_across_ranks(mpi_ctx);
        }
        if mpi_ctx.size() > 1 {
            mpi_ctx.barrier();
        }

        #[cfg(feature = "debug_timing")]
        eprintln!(
            "[TIMING] run_internal particle transport: {:.3}s",
            timer.elapsed_secs()
        );
        Ok(Transported {
            secs: timer.elapsed_secs(),
            recorded: crate::surface_source::gather(mpi_ctx, chunks.recorded),
            particles_run: chunks.particles_run,
            stop_reason: chunks.stop_reason,
            tracks: chunks.tracks,
            importance,
            score_origins,
            ww_counts: chunks.ww_counts,
            window_maps: setup.window_maps(),
            window_coverage,
            window_findings,
        })
    }

    /// Each worker thread's empty statistics, refusing a run whose statistics
    /// would not fit in memory rather than letting it fail allocating them.
    fn statistics_workers(
        &self,
        run: &RunRequest,
        data: &RunData,
        tallies: &[&Tally],
        traces_origins: bool,
        n_threads: usize,
    ) -> Result<Vec<WelfordSlot>, String> {
        let num_bins: Vec<usize> = tallies.iter().map(|t| t.num_bins()).collect();
        let covariance: Vec<bool> = tallies.iter().map(|t| t.covariance).collect();
        for (i, t) in tallies.iter().enumerate() {
            if t.covariance && t.num_bins() > yamc_tallies::tally::MAX_COVARIANCE_BINS {
                return Err(format!(
                    "tally {i} asks for its covariance over {} bins; covariance is \
                     limited to {} bins, since it costs bins^2 / 2 doubles per worker \
                     thread. It is meant for spectra, not meshes: tally the spectrum \
                     you need the covariance of on its own.",
                    t.num_bins(),
                    yamc_tallies::tally::MAX_COVARIANCE_BINS
                ));
            }
        }
        // A transmutation's replica weights are carried for its own tally
        // alone, so the model's tallies keep no replica sums.
        let cell_replicas = run.cell_source.and_then(|c| c.replicas());
        let replicas = run
            .settings
            .data_uncertainty
            .filter(|_| run.transmutation.is_none())
            .or(cell_replicas.map(|replicas| TransportDataUncertainty { seed: 0, replicas }));
        // Replica sums cost `(2R + 2)` doubles per bin per worker, and with
        // `K` modes `2K + 2R + 2` more.
        if let Some(uncertainty) = &run.settings.data_uncertainty {
            check_replica_memory(
                uncertainty,
                if replicas.is_some() {
                    num_bins.iter().sum()
                } else {
                    0
                },
                data.replica.as_ref().map_or(0, |r| r.n_modes()),
                run.transmutation.as_deref(),
                n_threads,
            )?;
        }
        let plan = WorkerPlan {
            num_bins: &num_bins,
            covariance: &covariance,
            mesh_sums: &tallies
                .iter()
                .map(|t| t.mesh_sum_axes())
                .collect::<Vec<_>>(),
            replicas,
            modes: data.replica.as_ref().and_then(|r| r.modes.clone()),
            dose: data.dose.as_ref(),
            cell_folds: data.cell_folds.as_deref(),
            bin_tails: run.until_converged && run.settings.convergence.needs_tail(),
            importance: self.importance_estimation.as_ref(),
            origins: traces_origins,
        };
        let workers = (0..n_threads)
            .map(|_| plan.slot())
            .collect::<Result<_, String>>()?;
        // The transmutation tally's per-history statistics, when on, keep a
        // scratch vector per rayon worker the same way; size it for this pool.
        if let Some(tallies) = &run.transmutation {
            tallies.prepare_workers(n_threads)?;
        }
        Ok(workers)
    }

    /// How much of the geometry each weight window covers.
    ///
    /// A window mesh smaller than the geometry is legal and unbiased, but
    /// silent: particles outside it go analog and the only symptom is that the
    /// window did not help. Said once here, where the mesh and the geometry are
    /// both in hand, rather than counted per collision.
    fn window_coverage(&self) -> Vec<crate::variance_reduction::WindowCoverage> {
        let windows = self.weight_windows();
        if windows.is_empty() {
            return Vec::new();
        }
        let bounds = self.geometry.bounding_box();
        let coverage: Vec<_> = windows.iter().map(|ww| ww.coverage_of(&bounds)).collect();
        if self.verbose.summary {
            for c in coverage.iter().filter(|c| !c.short_on.is_empty()) {
                println!(
                    "Weight window for {:?} covers {:.1}% of the geometry bounding box \
                     and stops short on {}; particles outside it run analog.",
                    c.particle,
                    c.fraction * 100.0,
                    c.short_on.join(", ")
                );
            }
        }
        coverage
    }

    /// Keep what the run did on the model and print its summary; the run's
    /// tracks.
    fn finish_run(
        &mut self,
        run: &RunRequest,
        mpi_ctx: &MpiContext,
        done: Transported,
        data_load_secs: f64,
        elapsed_secs: f64,
    ) -> TrackStorage {
        // Particles actually processed: less than the request when an early
        // stop fired, and simply the whole count for an uncapped run. The real
        // count keeps the summary total and the throughput accurate, which the
        // figure-of-merit comparison use case relies on.
        let particles_run = done.particles_run as usize;
        let total_particles = run
            .settings
            .total_particles
            .map_or(particles_run, |cap| particles_run.min(cap));
        let particles_per_second = (total_particles as f64 / elapsed_secs) as u64;
        self.last_elapsed_secs = Some(elapsed_secs);
        self.last_particles_per_second = Some(particles_per_second);
        self.last_data_load_secs = Some(data_load_secs);
        self.last_transport_secs = Some(done.secs);
        self.last_stop_reason = Some(done.stop_reason);
        self.last_particles_run = total_particles;
        self.last_importance = done.importance;
        if !run.settings.record_surfaces.is_empty() {
            self.last_surface_source = Some(
                yamc_source::surface_source::SurfaceSource::new(done.recorded, done.particles_run)
                    .expect("transported particles are well formed, from this run's histories"),
            );
        }

        // What the weight windows did, summed over ranks so every rank holds
        // the run's totals.
        let mut ww_counts = sum_weight_window_counts(mpi_ctx, &done.ww_counts);
        ww_counts.split_budget = self.split_limits.held as u64;
        // A shutdown dose run's own windows count as the model's would; a
        // generation's passes run under stand-ins, which are counted (what a
        // pass's history costs) but not checked.
        let dose_windows = run.dose_options.as_ref().filter(|o| o.windows.is_some());
        let windowed =
            !self.weight_windows().is_empty() || dose_windows.is_some_and(|o| !o.generation);
        let generation_pass = dose_windows.is_some_and(|o| o.generation);
        self.last_weight_window_counts = (windowed || generation_pass).then_some(ww_counts);
        self.last_weight_window_coverage = done.window_coverage;
        self.last_weight_window_maps = sum_weight_window_maps(mpi_ctx, done.window_maps);
        let score_origins = done.score_origins.map(|o| sum_score_origins(mpi_ctx, o));
        let run_findings = self.check_windows_after_run(
            &ww_counts,
            score_origins,
            windowed,
            run.dose_options.is_some(),
        );

        // Only root rank prints the summary (or all ranks if single process),
        // and only when the `summary` verbose flag is set.
        if mpi_ctx.is_root() && self.verbose.summary {
            // A shutdown dose run's statistics are folded per step and handed
            // back in its DoseResult; its tallies' own accumulators stay empty,
            // so their per-tally lines would read zero.
            self.print_run_summary(
                elapsed_secs,
                data_load_secs,
                done.secs,
                total_particles,
                particles_per_second,
                run.dose_plan.is_none(),
            );
        }
        if mpi_ctx.is_root() && windowed {
            self.report_weight_windows(&ww_counts, &run_findings);
        }
        self.last_weight_window_findings = done.window_findings;
        self.last_weight_window_findings.extend(run_findings);
        let mut tracks = done.tracks;
        tracks.sort();
        tracks
    }

    /// Refuse what needs a particle to stop on surfaces under delta tracking,
    /// which does not, and surface tallies with nuclear-data replicas.
    fn check_surface_tracking_needs(&self, settings: &TransportSettings) -> Result<(), String> {
        // Bodies require surface tracking: Woodcock/hybrid flights cross
        // cells against a global majorant and never see the body surfaces,
        // so results would be silently biased.
        if self.tracking_mode != TrackingMode::Surface && self.geometry.has_bodies() {
            return Err(format!(
                "tracking_mode='{}' does not support bodies (Cell(bodies=...)): \
                 delta tracking never sees the body surfaces. Use tracking_mode='surface'.",
                self.tracking_mode
            ));
        }

        // A reflection or periodic move happens where a flight meets the
        // surface, which only surface tracking finds: a delta-tracking flight
        // would fly through it and out of the geometry.
        if self.tracking_mode != TrackingMode::Surface && self.geometry.has_returning_surfaces() {
            return Err(format!(
                "tracking_mode='{}' does not support reflective, periodic or stellarator-symmetric surfaces: \
                 delta tracking does not stop on surfaces, so it cannot turn a particle \
                 back there. Use tracking_mode='surface'.",
                self.tracking_mode
            ));
        }

        // Surface tallies score at exact surface crossings, which only
        // surface tracking produces: delta tracking flies through surfaces
        // against a majorant and never stops on them.
        let has_surface_tallies = self.tallies.iter().any(|t| t.is_surface_tally());
        if has_surface_tallies && self.tracking_mode != TrackingMode::Surface {
            return Err(format!(
                "tracking_mode='{}' does not support surface tallies: delta tracking \
                 does not stop on surfaces, so it cannot score crossings. Use \
                 tracking_mode='surface'.",
                self.tracking_mode
            ));
        }
        if has_surface_tallies && settings.data_uncertainty.is_some() {
            return Err(
                "data_uncertainty does not yet cover surface tallies: run them without \
                 data_uncertainty, or tally a cell instead"
                    .to_string(),
            );
        }
        Ok(())
    }

    /// Refuse a geometry with per-tet fields where the run does not carry them.
    fn check_tet_fields(
        &self,
        settings: &TransportSettings,
        transmutes: bool,
    ) -> Result<(), String> {
        if self.geometry.has_tet_fields() {
            if self.tracking_mode == TrackingMode::Surface {
                return Err(
                    "per-tet fields (density factors, temperatures, materials) need \
                            delta tracking: set tracking_mode='hybrid' (or 'woodcock')"
                        .to_string(),
                );
            }
            if settings.data_uncertainty.is_some() {
                return Err("data_uncertainty does not yet support per-tet fields".to_string());
            }
            if transmutes {
                return Err(
                    "transport-coupled transmutation does not yet support per-tet fields"
                        .to_string(),
                );
            }
        }
        Ok(())
    }

    /// Refuse a run with no stop condition holding a tally of reactions that
    /// no material it covers has: it stays at zero, so its statistical checks
    /// never pass and the run would never stop.
    fn check_tallies_can_score(&self) -> Result<(), String> {
        use yamc_tallies::{filter::Filter, score::Score};
        if self.geometry.has_tet_fields() {
            return Ok(());
        }
        for tally in self.tallies.iter().filter(|t| t.multiply_density) {
            let covers = |cell: &&crate::Cell| {
                tally.filters.iter().all(|f| match f {
                    Filter::Cell(f) => cell.cell_id.is_some_and(|id| f.matches(id)),
                    Filter::Material(f) => f
                        .get_bin(
                            self.geometry
                                .material_for(cell)
                                .and_then(|m| m.get_material_id()),
                        )
                        .is_some(),
                    _ => true,
                })
            };
            let can_score = |score: &Score| match score {
                Score::Production(_) | Score::ReactionRate(_) => score.mt().is_none_or(|mt| {
                    // A photon scores a total too, off its own data.
                    mt.as_i32() == 1
                        || self
                            .geometry
                            .cells()
                            .iter()
                            .filter(covers)
                            .filter_map(|cell| self.geometry.material_for(cell))
                            .any(|material| material.has_reaction(mt.as_i32()))
                }),
                _ => true,
            };
            if !tally.scores.iter().any(can_score) {
                let scores: Vec<String> = tally.scores.iter().map(Score::name).collect();
                return Err(format!(
                    "Tally '{}' can only be zero: no material it covers has a cross section \
                     for {}. A run with no stop condition waits for every tally to score, so \
                     it would never stop. Remove the tally, or set total_particles or \
                     max_runtime.",
                    tally.name.as_deref().unwrap_or("(unnamed)"),
                    scores.join(", ")
                ));
            }
        }
        Ok(())
    }

    /// Give each tally with `multiply_density = false` the cross sections it
    /// scores with.
    fn prepare_overlay_tallies(&self, mt_filter: &[i32]) -> Result<(), String> {
        // Prepare overlay XS for tallies with multiply_density=false.
        // Collect photon data paths from all materials for photon overlay.
        let has_overlay_tallies = self.tallies.iter().any(|t| !t.multiply_density);
        if has_overlay_tallies {
            let mut all_photon_paths: HashMap<String, String> = HashMap::new();
            for mat in self.geometry.materials() {
                for (elem, path) in &mat.photon_data_paths {
                    all_photon_paths
                        .entry(elem.clone())
                        .or_insert_with(|| path.clone());
                }
            }
            // Which species can actually score an overlay tally in THIS run:
            // what the model transports, narrowed by the tally's ParticleType
            // filter. Missing data for a species that will score is fatal --
            // continuing would score the plain, un-responded quantity (or a flat
            // zero) behind a warning. Missing data for a species
            // that cannot score is irrelevant and stays a warning.
            let model_has_neutrons = self
                .sources
                .iter()
                .any(|s| s.emits(yamc_particle::particle::ParticleType::Neutron));
            let model_has_photons = self.has_photons();
            for tally_arc in &self.tallies {
                if !tally_arc.multiply_density {
                    let filtered = tally_arc.filters.iter().find_map(|f| match f {
                        yamc_tallies::filter::Filter::ParticleType(pf) => Some(pf.particle_type),
                        _ => None,
                    });
                    let allows =
                        |p: yamc_particle::particle::ParticleType| filtered.is_none_or(|f| f == p);
                    tally_arc.prepare_overlay_xs(
                        mt_filter,
                        &all_photon_paths,
                        model_has_neutrons
                            && allows(yamc_particle::particle::ParticleType::Neutron),
                        model_has_photons && allows(yamc_particle::particle::ParticleType::Photon),
                    )?;
                }
            }
        }
        Ok(())
    }

    /// Whether every convergence target is met, and how many times the
    /// histories so far they need (on root).
    ///
    /// Each rank transports its own share, so its aggregate is a
    /// partial view: testing a target against it would stop the run
    /// at the wrong precision, and ranks disagreeing about when to
    /// stop would desync the post-loop gather collectives. So the
    /// per-tally moments are gathered to root, folded there with
    /// Chen's exact parallel combine (the same fold the post-loop
    /// tally reduction uses), evaluated once, and the single decision
    /// bit is broadcast -- the same shape as the `max_runtime`
    /// collective stop. Evaluating on root and broadcasting, rather
    /// than each rank allreducing and deciding for itself, keeps the
    /// decision bit-identical across ranks: a borderline target must
    /// not flip on summation order.
    ///
    /// The collective runs at every checkpoint whenever targets are
    /// set (and not at all when they are not), so every rank reaches
    /// it in lockstep.
    fn check_convergence_targets(
        &self,
        mpi_ctx: &MpiContext,
        tallies: &[&Tally],
        welford_workers: &[WelfordSlot],
        local_aggs: &[yamc_tallies::welford::AggMoments],
    ) -> (bool, Option<f64>) {
        let mpi_size = mpi_ctx.size();
        let mut targets_ratio = None;
        let bin_errors = self.bin_target_errors(mpi_ctx, tallies, welford_workers);
        let all_targets_met = if self.convergence_targets.is_empty() {
            false
        } else if mpi_size > 1 {
            let mut packed: Vec<f64> = Vec::with_capacity(local_aggs.len() * 5);
            for a in local_aggs {
                packed.extend_from_slice(&[a.n as f64, a.mean, a.m2, a.m3, a.m4]);
            }
            let gathered = mpi_ctx.gather_f64(&packed, 0);
            let mut decision = [0.0_f64];
            if let Some(g) = gathered {
                let n_tallies = local_aggs.len();
                let mut folded = vec![yamc_tallies::welford::AggMoments::ZERO; n_tallies];
                for r in 0..mpi_size as usize {
                    for (t, slot) in folded.iter_mut().enumerate() {
                        let off = (r * n_tallies + t) * 5;
                        slot.combine(&yamc_tallies::welford::AggMoments {
                            n: g[off] as u64,
                            mean: g[off + 1],
                            m2: g[off + 2],
                            m3: g[off + 3],
                            m4: g[off + 4],
                        });
                    }
                }
                targets_ratio = convergence_targets_ratio(
                    &folded,
                    tallies,
                    &self.convergence_targets,
                    &bin_errors,
                );
                decision[0] = if convergence_targets_met(
                    &folded,
                    tallies,
                    &self.convergence_targets,
                    &bin_errors,
                ) {
                    1.0
                } else {
                    0.0
                };
            }
            mpi_ctx.broadcast_f64(&mut decision, 0);
            decision[0] > 0.5
        } else {
            targets_ratio = convergence_targets_ratio(
                local_aggs,
                tallies,
                &self.convergence_targets,
                &bin_errors,
            );
            convergence_targets_met(local_aggs, tallies, &self.convergence_targets, &bin_errors)
        };
        (all_targets_met, targets_ratio)
    }

    /// Per-bin relative errors, only for tallies a bin target
    /// watches (NaN elsewhere). Under MPI root folds every
    /// rank's raw bins, so only root's values are meaningful,
    /// and only root decides below.
    fn bin_target_errors(
        &self,
        mpi_ctx: &MpiContext,
        tallies: &[&Tally],
        welford_workers: &[WelfordSlot],
    ) -> Vec<f64> {
        let mpi_size = mpi_ctx.size();
        tallies
            .iter()
            .enumerate()
            .map(|(ti, tally)| {
                if !self.convergence_targets.iter().any(|t| {
                    t.metric == yamc_tallies::ConvergenceMetric::BinRelativeError
                        && t.targets(tally)
                }) {
                    return f64::NAN;
                }
                let mut n_hist = 0_u64;
                let mut bins: Vec<yamc_tallies::welford::WelfordBin> = Vec::new();
                for w in welford_workers.iter() {
                    let g = w.lock();
                    n_hist += g.n_histories;
                    let b = &g.tallies[ti].welford;
                    if bins.is_empty() {
                        bins = b.clone();
                    } else {
                        yamc_tallies::welford::combine_bins(&mut bins, b);
                    }
                }
                if mpi_size > 1 {
                    let mut packed = Vec::with_capacity(1 + 3 * bins.len());
                    packed.push(n_hist as f64);
                    for b in &bins {
                        packed.extend_from_slice(&[b.n_touched as f64, b.mean, b.m2]);
                    }
                    let Some(g) = mpi_ctx.gather_f64(&packed, 0) else {
                        return f64::NAN;
                    };
                    n_hist = 0;
                    bins.fill(yamc_tallies::welford::WelfordBin::ZERO);
                    for rank in g.chunks_exact(packed.len()) {
                        n_hist += rank[0] as u64;
                        let other: Vec<_> = rank[1..]
                            .as_chunks::<3>()
                            .0
                            .iter()
                            .map(|&[n, mean, m2]| yamc_tallies::welford::WelfordBin {
                                n_touched: n as u32,
                                mean,
                                m2,
                                // The relative-error quantile reads
                                // only the mean and M2.
                                ..yamc_tallies::welford::WelfordBin::ZERO
                            })
                            .collect();
                        yamc_tallies::welford::combine_bins(&mut bins, &other);
                    }
                }
                yamc_tallies::welford::bin_relative_error_quantile(
                    &bins,
                    n_hist,
                    yamc_tallies::BIN_RELATIVE_ERROR_QUANTILE,
                )
            })
            .collect()
    }

    /// Check what the weight windows did in the run just finished, and keep
    /// where its scores came from on the model and its window maps.
    fn check_windows_after_run(
        &mut self,
        ww_counts: &WeightWindowCounts,
        score_origins: Option<yamc_tallies::origins::OriginTally>,
        windowed: bool,
        doses: bool,
    ) -> Vec<crate::ww_diagnose::Finding> {
        let mut run_findings = if windowed {
            crate::ww_diagnose::check_run(
                ww_counts,
                &self.last_weight_window_coverage,
                &self.weight_windows(),
                &self.last_weight_window_maps,
            )
        } else {
            Vec::new()
        };
        if let Some(origins) = &score_origins {
            let labels: Vec<String> = self
                .tallies
                .iter()
                .enumerate()
                .map(|(i, t)| Self::tally_label(i, t))
                .collect();
            run_findings.extend(crate::ww_diagnose::check_score_origins(
                origins,
                &self.weight_windows(),
                &labels,
            ));
            let mut offset = 0usize;
            for map in self.last_weight_window_maps.iter_mut() {
                let n = map.n_bins();
                map.score_origins =
                    crate::ww_maps::ScoreOriginShares::from_origins(origins, offset, n, &labels);
                offset += n;
            }
        }
        self.last_score_origins = score_origins;
        // The tallies against the windows' generation's estimates of them. A
        // run that records a surface source or starts from one scores its part
        // of the problem only.
        let whole = self.last_surface_source.is_none() && self.recorded_source().is_none();
        if windowed && !doses && whole && !self.generation_tally_estimates.is_empty() {
            let run: Vec<crate::ww_diagnose::TallyEstimate> = self
                .tallies
                .iter()
                .enumerate()
                .map(|(i, t)| (Self::tally_label(i, t), t))
                .filter(|(label, _)| {
                    self.generation_tally_estimates
                        .iter()
                        .any(|g| &g.tally == label)
                })
                .map(|(label, t)| crate::ww_diagnose::TallyEstimate {
                    tally: label,
                    mean: t.get_mean(),
                    standard_deviation: t.get_standard_deviation(),
                    n_histories: t.get_n_histories(),
                })
                .collect();
            run_findings.extend(crate::ww_diagnose::check_generation_agreement(
                &run,
                &self.generation_tally_estimates,
            ));
        }
        run_findings
    }

    /// Scatter aiming for the window sets that ask for it: the run's,
    /// and a shutdown dose run's photon windows per configuration (its
    /// neutron walks score nothing, so have nothing to aim at). Under
    /// surface tracking only: a delta-tracking collision does not end
    /// the streaming an aimed outcome starts.
    /// Photons' first, then neutrons'.
    fn scatter_aims(
        &self,
        tallies: &[&Tally],
        weight_window_refs: &[&crate::variance_reduction::WeightWindowBounds],
        dose: Option<&crate::shutdown_dose::DoseSetup<'_>>,
        pool: Option<&rayon::ThreadPool>,
    ) -> [Option<Arc<crate::transport::scatter_aim::ScatterAimSetup>>; 2] {
        let dose_windows: Vec<&crate::variance_reduction::WeightWindowBounds> = dose
            .map(|d| d.walk_windows())
            .unwrap_or_default()
            .into_iter()
            .flat_map(|[_, photon]| photon)
            .collect();
        // Source particles the aim weighs the targets' direct arrivals
        // by, on a stream of their own.
        let aim_births: Vec<yamc_particle::particle::Particle> = if self.tracking_mode
            == TrackingMode::Surface
            && !self.sources.is_empty()
            && weight_window_refs
                .iter()
                .chain(&dose_windows)
                .any(|w| w.scatter_aim)
        {
            let selector = SourceSelector::new(&self.sources);
            let mut rng = FastRng::new(0x5EED_A1D5);
            (0..crate::transport::scatter_aim::DIRECT_BIRTHS)
                .map(|_| self.sample_source_with(&selector, &mut rng))
                .collect()
        } else {
            Vec::new()
        };
        [
            yamc_particle::particle::ParticleType::Photon,
            yamc_particle::particle::ParticleType::Neutron,
        ]
        .map(|particle| {
            if self.tracking_mode != TrackingMode::Surface {
                return None;
            }
            // The aim's setup works out sight in parallel, on the run's
            // threads.
            let setup = || {
                crate::transport::scatter_aim::ScatterAimSetup::for_run(
                    &self.scatter_aim_cache,
                    &self.geometry,
                    tallies,
                    weight_window_refs
                        .iter()
                        .copied()
                        .chain(dose_windows.iter().copied()),
                    particle,
                    &aim_births,
                )
            };
            match pool {
                Some(pool) => pool.install(setup),
                None => setup(),
            }
        })
    }

    /// The plain-mode progress line at a chunk's start, when the histories done
    /// have crossed another tenth of the total.
    fn print_chunk_start(
        &self,
        batch: usize,
        particles_done: usize,
        total: usize,
        elapsed: f64,
        last_bucket: &mut i64,
    ) {
        let bucket = ((particles_done as u128 * 10) / total as u128) as i64;
        if bucket == *last_bucket {
            return;
        }
        *last_bucket = bucket;
        if self.verbose.shows_progress() {
            if self.verbose.eta {
                if batch == 0 {
                    println!("Progress: 0/{total} particles (0%)");
                } else {
                    // Average wall-clock so far is over the
                    // completed chunks.
                    let frac_done = particles_done as f64 / total as f64;
                    let eta = if frac_done > 0.0 {
                        elapsed * (1.0 - frac_done) / frac_done
                    } else {
                        0.0
                    };
                    println!(
                        "Progress: {particles_done}/{total} particles ({pct}%) \
                         (elapsed {el}, ETA ~{eta_s})",
                        pct = bucket * 10,
                        el = format_secs(elapsed),
                        eta_s = format_secs(eta),
                    );
                }
            } else {
                println!(
                    "Progress: {particles_done}/{total} particles ({pct}%)",
                    pct = bucket * 10,
                );
            }
        }
    }

    /// The weight-window line of the run summary (with `verbose.summary`), and
    /// warnings at every verbosity when the windows misbehaved: the split
    /// budget reached in a noticeable share of histories, the weight floor
    /// playing roulette inside the windows, or windows that never acted. The causes they name are
    /// in the windows, which the user controls; the limits themselves are not
    /// settings.
    fn report_weight_windows(
        &self,
        c: &WeightWindowCounts,
        findings: &[crate::ww_diagnose::Finding],
    ) {
        if self.verbose.summary {
            println!(
                "Weight windows: {} splits ({} copies, {} capped at max_split), {} of {} \
                 roulettes lost, {} of {} weight-floor roulettes lost; split budget reached in \
                 {} of {} histories ({} copies refused); no window at {} of {} collisions; at \
                 most {} particles in one history",
                c.split_events,
                c.split_copies,
                c.splits_capped_at_max_split,
                c.roulette_kills,
                c.roulette_kills + c.roulette_survivals,
                c.weight_floor_kills,
                c.weight_floor_roulettes,
                c.histories_at_split_budget,
                c.histories,
                c.splits_cut_short,
                c.no_window,
                c.checks + c.no_window,
                c.max_particles_per_history,
            );
        }
        warn_of_windows(findings);
    }

    /// Print the end-of-run summary on the root rank: timing / throughput
    /// line, per-tally figure-of-merit, and (under the respective debug
    /// features) photon diagnostics and runtime collision counters.
    fn print_run_summary(
        &self,
        elapsed_secs: f64,
        data_load_secs: f64,
        transport_secs: f64,
        total_particles: usize,
        particles_per_second: u64,
        tally_statistics: bool,
    ) {
        // Format numbers with thousand separators
        let format_with_commas = |n: u64| -> String {
            n.to_string()
                .as_bytes()
                .rchunks(3)
                .rev()
                .map(std::str::from_utf8)
                .collect::<Result<Vec<&str>, _>>()
                .unwrap()
                .join(",")
        };

        let formatted_pps = format_with_commas(particles_per_second);
        let formatted_total = format_with_commas(total_particles as u64);

        let transport_pps = if transport_secs > 0.0 {
            format_with_commas((total_particles as f64 / transport_secs) as u64)
        } else {
            "N/A".to_string()
        };

        println!("Transport simulation complete.");
        println!(
            "Time: {elapsed_secs:.3} s (data load: {data_load_secs:.3} s, transport: {transport_secs:.3} s) | \
                 Particles/s: {formatted_pps} (transport only: {transport_pps}) | Total: {formatted_total} particles"
        );

        // Final figure-of-merit per tally -- FOM = 1 / (rel_err² × elapsed),
        // the standard Monte Carlo convergence metric. Computed once
        // against the converged state at end-of-run. Mesh / multi-bin
        // tallies also get min/median/max across nonzero per-bin FOMs so
        // the aggregate doesn't hide bin-level spread on dense meshes.
        if tally_statistics && !self.tallies.is_empty() {
            println!("Tally statistics:");
            for tally in &self.tallies {
                let name = tally.name.as_deref().unwrap_or("(unnamed)");
                let result = tally.finalize().with_fom(elapsed_secs);
                let agg = result.aggregate_figure_of_merit;
                let checks = result.statistical_checks();
                let verdict = if checks.n_evaluated() == 0 {
                    "n/a".to_string()
                } else {
                    format!(
                        "{} ({}/{})",
                        if checks.passed() { "PASSED" } else { "FAILED" },
                        checks.n_passed(),
                        checks.n_evaluated()
                    )
                };
                // The total of several scores mixes units, so its figure of merit
                // describes whichever is largest: only the bins are reported.
                let fom = if tally.scores.len() > 1 {
                    String::new()
                } else {
                    format!("{agg:.3e} ")
                };
                if tally.num_bins() > 1 {
                    let mut nonzero: Vec<f64> = result
                        .figure_of_merit
                        .iter()
                        .copied()
                        .filter(|f| f.is_finite() && *f > 0.0)
                        .collect();
                    if nonzero.is_empty() {
                        println!("  {name}: FOM = {fom}(no nonzero bins)  checks={verdict}");
                    } else {
                        nonzero.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let min = nonzero[0];
                        let max = nonzero[nonzero.len() - 1];
                        let median = nonzero[nonzero.len() / 2];
                        println!(
                            "  {name}: FOM = {fom}(per-bin: min={min:.2e}, median={median:.2e}, max={max:.2e})  checks={verdict}",
                        );
                    }
                } else {
                    let mean = result.aggregate_mean();
                    let std = result.aggregate_standard_deviation();
                    let rel = result.aggregate_relative_error() * 100.0;
                    println!(
                        "  {name}: mean={mean:.4e} +/- {std:.2e} ({rel:.1}% r.e.)  FOM={agg:.3e}  VOV={:.2e}  checks={verdict}",
                        result.aggregate_variance_of_variance(),
                    );
                }
            }
        }

        #[cfg(feature = "debug_diagnostics")]
        photon_diag::print_summary();

        #[cfg(feature = "debug_runtime")]
        {
            let (collisions, scattering, absorption, fission, mt2, mt_other) = get_debug_counters();
            let elastic_count = get_elastic_scatter_count();
            println!(
                "Collisions: {collisions} | Scattering: {scattering} | Absorption: {absorption} | Fission: {fission}"
            );
            println!(
                "Scattering MT breakdown: MT2(elastic)={mt2} | Other={mt_other} | Logged elastic={elastic_count}"
            );
        }
    }
}

/// One rayon thread's Welford accumulators, on its own cache line so the
/// lock and counts each thread writes at every history share no line with
/// another thread's.
type WelfordSlot = CachePadded<parking_lot::Mutex<yamc_tallies::welford::WelfordWorkerState>>;

/// Format a duration in seconds as a short human-friendly string for
/// Redraw a fixed-height status block in place on a TTY. On the first
/// call (`*prev_lines == 0`) it just prints the lines; on later calls it
/// moves the cursor up `*prev_lines` rows and overwrites each line
/// (clearing to end-of-line first), so the block updates in place rather
/// than scrolling a fresh copy. The block grows once in practice
/// (progress-only -> progress+tally at the first checkpoint); if it ever
/// shrinks, the orphaned trailing rows are cleared so no stale text is
/// left behind.
fn render_status_block(lines: &[String], prev_lines: &mut usize) {
    let mut buf = String::new();
    if *prev_lines > 0 {
        // Move the cursor back up to the top of the previous block.
        buf.push_str(&format!("\x1b[{}A", *prev_lines));
    }
    for line in lines {
        // Return to col 0, clear the whole line, write content, newline.
        buf.push_str("\r\x1b[2K");
        buf.push_str(line);
        buf.push('\n');
    }
    // If the block shrank, clear the now-orphaned rows below, then move the
    // cursor back up so the next redraw's `prev_lines` accounting is right.
    let orphaned = prev_lines.saturating_sub(lines.len());
    for _ in 0..orphaned {
        buf.push_str("\r\x1b[2K\n");
    }
    if orphaned > 0 {
        buf.push_str(&format!("\x1b[{orphaned}A"));
    }
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(buf.as_bytes());
    let _ = out.flush();
    *prev_lines = lines.len();
}

/// Shared state for the live status panel. Written by the main thread at
/// chunk boundaries (fresh tally snapshot) and re-drawn by both the main
/// thread and the heartbeat thread -- all under one mutex so they never
/// fight over the cursor / current line.
#[derive(Default)]
struct LivePanel {
    /// Lines drawn last time (TTY/ANSI mode), so the next draw knows how
    /// far to move the cursor up.
    prev_lines: usize,
    /// Length of the last single-line draw (Jupyter `\r` mode), so a shorter
    /// update can pad away the previous line's trailing characters.
    jupyter_prev_len: usize,
    /// On a run with no stop condition, the last checkpoint's convergence
    /// state and the level's number of checks.
    convergence: Option<(yamc_tallies::ConvergenceStatus, usize)>,
    /// Per-tally value lines from the most recent chunk boundary (empty
    /// until the first boundary, or when `tally` verbosity is off).
    tally_values: Vec<String>,
    /// Transport-elapsed seconds when `tally_values` was captured, so the
    /// heartbeat can show how stale the tally snapshot is.
    checkpoint_elapsed_secs: f64,
}

/// Build the panel's lines: a progress/ETA line (always current -- `done`
/// comes from the continuously-advancing global particle counter) plus,
/// when `tally` is on, the last checkpoint's per-tally lines tagged with
/// their age.
fn build_panel_lines(
    panel: &LivePanel,
    done: u64,
    total: u64,
    elapsed_secs: f64,
    show_progress: bool,
    show_eta: bool,
    show_tally: bool,
) -> Vec<String> {
    let mut block: Vec<String> = Vec::new();
    if show_progress || show_eta {
        if total == 0 {
            // Uncapped run: no denominator, so there is no percentage or ETA
            // to show -- report the running count (with elapsed if eta is on).
            if show_eta {
                block.push(format!(
                    "Progress: {done} particles  elapsed {}{}",
                    format_secs(elapsed_secs),
                    panel
                        .convergence
                        .map(|c| convergence_eta(c, done, elapsed_secs))
                        .unwrap_or_default(),
                ));
            } else {
                block.push(format!("Progress: {done} particles"));
            }
        } else {
            let frac = done as f64 / total as f64;
            let pct = (frac * 100.0) as u64;
            if show_eta {
                let eta = if frac > 0.0 {
                    elapsed_secs * (1.0 - frac) / frac
                } else {
                    0.0
                };
                block.push(format!(
                    "Progress: {done}/{total} particles ({pct}%)  elapsed {}, ETA ~{}",
                    format_secs(elapsed_secs),
                    format_secs(eta),
                ));
            } else {
                block.push(format!("Progress: {done}/{total} particles ({pct}%)"));
            }
        }
    }
    if show_tally && !panel.tally_values.is_empty() {
        let age = (elapsed_secs - panel.checkpoint_elapsed_secs).max(0.0);
        let age_str = format_secs(age);
        for line in &panel.tally_values {
            block.push(format!("{line}   [checkpoint {age_str} ago]"));
        }
    }
    block
}

/// Redraw the live panel under the panel mutex. On a real terminal
/// (`jupyter == false`) this is a multi-line ANSI in-place block. Under a
/// Jupyter kernel (`jupyter == true`) ANSI cursor moves aren't rendered but
/// `\r` is treated as an in-place line replace, so the panel collapses to a
/// single carriage-return-updated line (padded to erase a longer previous
/// draw). No trailing newline in Jupyter mode -- the caller emits one once,
/// after the run. Called by both the boundary render and the heartbeat.
#[allow(clippy::too_many_arguments)]
fn render_live_panel(
    panel: &mut LivePanel,
    done: u64,
    total: u64,
    elapsed_secs: f64,
    show_progress: bool,
    show_eta: bool,
    show_tally: bool,
    jupyter: bool,
) {
    let block = build_panel_lines(
        panel,
        done,
        total,
        elapsed_secs,
        show_progress,
        show_eta,
        show_tally,
    );
    if jupyter {
        let line = block.join("   |   ");
        let len = line.chars().count();
        let pad = panel.jupyter_prev_len.saturating_sub(len);
        let mut out = std::io::stdout().lock();
        let _ = write!(out, "\r{line}{}", " ".repeat(pad));
        let _ = out.flush();
        panel.jupyter_prev_len = len;
    } else {
        render_status_block(&block, &mut panel.prev_lines);
    }
}

/// RAII guard that stops and joins the heartbeat thread on drop -- including
/// on early return or panic -- so the background thread can never outlive
/// the run. The thread is parked between wakeups, so it costs nothing while
/// alive (see `derive_chunk_count` for why feedback is boundary-driven).
struct HeartbeatGuard {
    stop: Arc<std::sync::atomic::AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for HeartbeatGuard {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// progress / ETA prints. Sub-second → ms, < 60s → "X.Xs", < 1h →
/// "Mm SSs", longer → "Hh MMm".
fn format_secs(s: f64) -> String {
    if !s.is_finite() || s < 0.0 {
        return "?".to_string();
    }
    if s < 1.0 {
        return format!("{} ms", (s * 1000.0).round() as u64);
    }
    if s < 60.0 {
        return format!("{s:.1}s");
    }
    let total = s.round() as u64;
    let h = total / 3600;
    let m = (total % 3600) / 60;
    let sec = total % 60;
    if h > 0 {
        format!("{h}h {m:02}m")
    } else {
        format!("{m}m {sec:02}s")
    }
}

/// Each convergence target's statistic now, per tally it watches: the
/// tally's relative error or standard deviation, the variance of its
/// variance, or the bin relative error from `bin_errors` (NaN where that was
/// not computed). Shared by [`convergence_targets_met`] and
/// [`convergence_targets_ratio`].
fn convergence_target_statistics<'t>(
    aggs: &[yamc_tallies::welford::AggMoments],
    tallies: &[&yamc_tallies::tally::Tally],
    targets: &'t [yamc_tallies::ConvergenceTarget],
    bin_errors: &[f64],
) -> Vec<(&'t yamc_tallies::ConvergenceTarget, f64)> {
    let mut statistics = Vec::new();
    for (ti, (agg, tally)) in aggs.iter().zip(tallies.iter()).enumerate() {
        let std = if agg.n >= 2 {
            let n = agg.n as f64;
            (agg.m2 / ((n - 1.0) * n)).max(0.0).sqrt()
        } else {
            0.0
        };
        let rel = if agg.mean.abs() > 0.0 {
            std / agg.mean.abs()
        } else {
            0.0
        };
        let vov = agg.variance_of_variance();
        for target in targets {
            if !target.targets(tally) {
                continue;
            }
            let value = match target.metric {
                yamc_tallies::ConvergenceMetric::RelativeError => rel,
                yamc_tallies::ConvergenceMetric::StandardDeviation => std,
                yamc_tallies::ConvergenceMetric::VarianceOfVariance => vov,
                // Not computed for this tally (no bin target, or a backend
                // without per-bin checkpoints): never met.
                yamc_tallies::ConvergenceMetric::BinRelativeError => {
                    bin_errors.get(ti).copied().unwrap_or(f64::NAN)
                }
            };
            statistics.push((target, value));
        }
    }
    statistics
}

/// Whether every active convergence target is satisfied by these per-tally
/// aggregate moments (false when there are none).
///
/// `aggs` is indexed like `tallies`. A target with no tally selector applies to
/// every tally; one with a selector applies only to the tallies it names. All
/// active targets must hold, so the run stops at the first checkpoint where the
/// whole set is satisfied.
///
/// Shared by the single-process path and the MPI path (which passes the
/// rank-folded moments), so both decide from one implementation and cannot
/// drift on the metric formulas.
pub(crate) fn convergence_targets_met(
    aggs: &[yamc_tallies::welford::AggMoments],
    tallies: &[&yamc_tallies::tally::Tally],
    targets: &[yamc_tallies::ConvergenceTarget],
    bin_errors: &[f64],
) -> bool {
    !targets.is_empty()
        && convergence_target_statistics(aggs, tallies, targets, bin_errors)
            .iter()
            .all(|(target, value)| target.is_satisfied_by(*value))
}

/// How many times the histories run so far the convergence targets need,
/// projected from where each target's statistic stands: a relative error,
/// standard deviation or bin relative error falls as 1/sqrt(n), and a
/// variance of variance as 1/n. The largest ratio over the targets, at least
/// 1, or `None` when there are no targets or a statistic cannot be projected
/// yet (nothing scored).
pub(crate) fn convergence_targets_ratio(
    aggs: &[yamc_tallies::welford::AggMoments],
    tallies: &[&yamc_tallies::tally::Tally],
    targets: &[yamc_tallies::ConvergenceTarget],
    bin_errors: &[f64],
) -> Option<f64> {
    if targets.is_empty() {
        return None;
    }
    let mut ratio = 1.0_f64;
    for (target, value) in convergence_target_statistics(aggs, tallies, targets, bin_errors) {
        if !(value.is_finite() && value > 0.0 && target.threshold > 0.0) {
            return None;
        }
        let power = match target.metric {
            yamc_tallies::ConvergenceMetric::VarianceOfVariance => 1,
            _ => 2,
        };
        ratio = ratio.max((value / target.threshold).powi(power));
    }
    Some(ratio)
}

/// Distribute `particles_per_chunk` particles across MPI ranks
/// (embarrassingly parallel decomposition over the per-chunk slice --
/// each rank processes its share of `particles_per_chunk` particles
/// each batch). Returns `(local_particles, particle_offset)` for the
/// given rank.
fn mpi_decompose(particles_per_chunk: usize, mpi_rank: i32, mpi_size: i32) -> (usize, usize) {
    let particles_per_rank = particles_per_chunk / (mpi_size as usize);
    let extra_particles = particles_per_chunk % (mpi_size as usize);

    // Ranks 0..extra_particles get one extra particle
    let local_particles = if (mpi_rank as usize) < extra_particles {
        particles_per_rank + 1
    } else {
        particles_per_rank
    };

    // Calculate starting particle index for this rank
    let particle_offset = if (mpi_rank as usize) < extra_particles {
        (mpi_rank as usize) * (particles_per_rank + 1)
    } else {
        extra_particles * (particles_per_rank + 1)
            + ((mpi_rank as usize) - extra_particles) * particles_per_rank
    };

    (local_particles, particle_offset)
}

/// Whether a wall-time budget has been exhausted. Returns true once
/// `elapsed_secs` has reached `max_runtime` (when a budget is set); always
/// false when `max_runtime` is `None`. Factored out so the `max_runtime`
/// stop condition is unit-testable without a full transport run.
pub(crate) fn runtime_budget_exhausted(max_runtime: Option<f64>, elapsed_secs: f64) -> bool {
    matches!(max_runtime, Some(budget) if elapsed_secs >= budget)
}

/// Largest number of source particles processed in one CPU transport chunk.
///
/// The loop consults `max_runtime` and refreshes the per-tally convergence
/// snapshot only at chunk boundaries, so bounding the chunk size bounds how far
/// past a wall-clock budget a run can overshoot, and keeps a huge
/// `total_particles` from being scheduled as a few enormous chunks. Without the
/// cap, a `1e12` total split into 10 chunks gives `1e11`-particle chunks whose
/// allocation fails outright, and `max_runtime`, consulted only between those
/// never-finishing chunks, never takes effect. Mirrors the GPU path's
/// `MAX_PARTICLES_PER_GPU_DISPATCH`, without the watchdog motivation.
///
/// Sized to keep the per-chunk re-init cost negligible on realistic runs while
/// still checking `max_runtime` often. It bounds the overshoot to one chunk's
/// wall-time; that is sub-second for analog transport but can be minutes for
/// weight-window runs, where a single source history processes thousands of
/// split particles. An uncapped timed run sizes its chunks from the measured
/// rate instead ([`budgeted_chunk_size`]).
pub(crate) const MAX_PARTICLES_PER_CPU_CHUNK: usize = 20_000;

/// Number of chunks the CPU transport loop splits `total_particles` into.
///
/// At least `TARGET_CHUNKS` (so short runs still refresh the convergence
/// snapshot ~10 times), but enough that no chunk exceeds
/// [`MAX_PARTICLES_PER_CPU_CHUNK`] -- so `max_runtime` checkpoints frequently
/// and an arbitrarily large `total_particles` yields many small chunks rather
/// than a few enormous ones. Never more chunks than particles.
///
/// Derived from `total_particles` alone, so every MPI rank computes the
/// identical count (required for lock-step collectives); combined with
/// per-history Welford and index-keyed seeds the chunk shape never changes
/// results. Chunk sizes come from [`derive_chunk_size`], which the loop
/// evaluates lazily so a huge total never materialises a giant schedule.
pub(crate) fn derive_chunk_count(total_particles: usize) -> usize {
    if total_particles == 0 {
        return 0;
    }
    const TARGET_CHUNKS: usize = 10;
    total_particles
        .div_ceil(MAX_PARTICLES_PER_CPU_CHUNK)
        .max(TARGET_CHUNKS)
        .min(total_particles)
}

/// Size of chunk `batch` (of `n_chunks`, from [`derive_chunk_count`]) when
/// `total_particles` is split as evenly as possible: the first
/// `total_particles % n_chunks` chunks get one extra particle, so the sizes sum
/// to exactly `total_particles` (max - min <= 1).
pub(crate) fn derive_chunk_size(total_particles: usize, n_chunks: usize, batch: usize) -> usize {
    let base = total_particles / n_chunks;
    let rem = total_particles % n_chunks;
    if batch < rem {
        base + 1
    } else {
        base
    }
}

/// Fold every rank's per-history Welford state of each tally in `per_tally`
/// into the run's, in rank order, and give every rank the result. Without
/// MPI, or on one rank, unchanged.
fn fold_stats_across_ranks(
    mpi_ctx: &crate::mpi_context::MpiContext,
    per_tally: &mut [yamc_tallies::welford::WelfordTallyStats],
) {
    let mpi_size = mpi_ctx.size();
    if mpi_size <= 1 {
        return;
    }
    use yamc_tallies::welford::WelfordTallyStats;
    let ranks = mpi_size as usize;
    let n_local = per_tally.first().map(|t| t.n_histories).unwrap_or(0);
    let rank_n = mpi_ctx.gather_u64(&[n_local], 0);
    let mut n_total = [rank_n.as_ref().map_or(0, |n| n.iter().sum())];
    mpi_ctx.broadcast_u64(&mut n_total, 0);
    for stats in per_tally.iter_mut() {
        let bins = stats.mean.len();
        if bins == 0 {
            continue;
        }
        let means = mpi_ctx.gather_f64(&stats.mean, 0);
        let m2s = mpi_ctx.gather_f64(&stats.m2, 0);
        // Every rank keeps the per-bin higher moments, as
        // every CPU run does.
        let m3s = mpi_ctx.gather_f64(&stats.m3, 0);
        let m4s = mpi_ctx.gather_f64(&stats.m4, 0);
        // A covariance's raw products are sums, so they reduce
        // rather than fold. Every rank carries them or none do:
        // the flag is the tally's, and every rank has the same
        // tallies.
        let mut summed_comoment = stats.comoment.clone().map(|mut c| {
            mpi_ctx.reduce_sum_f64(&mut c, 0);
            c
        });
        let mesh_sums = (stats.mesh_sums.as_ref())
            .and_then(|sums| mpi_ctx.gather_f64(&sums.m2, 0).map(|m2| (sums.axes, m2)));
        // So are the nuclear-data replicas' sums: every rank
        // draws the same replicas from the same seed, and the
        // sums of their scores over each rank's histories add.
        let mut summed_replicas = stats.replicas.clone().map(|mut r| {
            mpi_ctx.reduce_sum_f64(&mut r.sums, 0);
            r
        });
        // The per-history totals' moments and score PDF, which the tally's
        // reliability statistics and checks read.
        let (agg_u, agg_f) = pack_aggregate(stats);
        let agg_us = mpi_ctx.gather_u64(&agg_u, 0);
        let agg_fs = mpi_ctx.gather_f64(&agg_f, 0);
        if let (
            Some(means),
            Some(m2s),
            Some(m3s),
            Some(m4s),
            Some(rank_n),
            Some(agg_us),
            Some(agg_fs),
        ) = (means, m2s, m3s, m4s, rank_n.as_ref(), agg_us, agg_fs)
        {
            let mut folded: Option<WelfordTallyStats> = None;
            for r in 0..ranks {
                let (agg, score_pdf) = unpack_aggregate(
                    &agg_us[r * AGGREGATE_U64S..(r + 1) * AGGREGATE_U64S],
                    &agg_fs[r * AGGREGATE_F64S..(r + 1) * AGGREGATE_F64S],
                );
                let rank_stats = WelfordTallyStats {
                    mean: means[r * bins..(r + 1) * bins].to_vec(),
                    m2: m2s[r * bins..(r + 1) * bins].to_vec(),
                    m3: m3s[r * bins..(r + 1) * bins].to_vec(),
                    m4: m4s[r * bins..(r + 1) * bins].to_vec(),
                    n_histories: rank_n[r],
                    agg,
                    score_pdf,
                    comoment: None,
                    mesh_sums: mesh_sums.as_ref().map(|(axes, m2)| {
                        let n = m2.len() / ranks;
                        yamc_tallies::mesh_sums::MeshSums {
                            axes: *axes,
                            m2: m2[r * n..(r + 1) * n].to_vec(),
                        }
                    }),
                    replicas: None,
                };
                match &mut folded {
                    None => folded = Some(rank_stats),
                    Some(acc) => acc
                        .combine(&rank_stats)
                        .expect("rank Welford states share bin counts"),
                }
            }
            if let Some(mut folded) = folded {
                // Raw products add across ranks.
                folded.comoment = summed_comoment.take();
                folded.replicas = summed_replicas.take();
                *stats = folded;
            }
        }
        mpi_ctx.broadcast_f64(&mut stats.mean, 0);
        mpi_ctx.broadcast_f64(&mut stats.m2, 0);
        mpi_ctx.broadcast_f64(&mut stats.m3, 0);
        mpi_ctx.broadcast_f64(&mut stats.m4, 0);
        if let Some(c) = stats.comoment.as_mut() {
            mpi_ctx.broadcast_f64(c, 0);
        }
        if let Some(sums) = stats.mesh_sums.as_mut() {
            mpi_ctx.broadcast_f64(&mut sums.m2, 0);
        }
        if let Some(r) = stats.replicas.as_mut() {
            mpi_ctx.broadcast_f64(&mut r.sums, 0);
        }
        stats.n_histories = n_total[0];
        let (mut agg_u, mut agg_f) = pack_aggregate(stats);
        mpi_ctx.broadcast_u64(&mut agg_u, 0);
        mpi_ctx.broadcast_f64(&mut agg_f, 0);
        (stats.agg, stats.score_pdf) = unpack_aggregate(&agg_u, &agg_f);
    }
}

/// Length of the u64 record [`pack_aggregate`] makes.
const AGGREGATE_U64S: usize = 4 + yamc_tallies::welford::PDF_NBINS;

/// Length of the f64 record [`pack_aggregate`] makes.
const AGGREGATE_F64S: usize = 4 + yamc_tallies::welford::PDF_TAIL_K;

/// A tally's per-history aggregate moments and score PDF as two records of
/// fixed length, the same on every rank, so ranks can gather and broadcast
/// them: `[agg.n, has a PDF, PDF zero count, top length, PDF counts...]` and
/// `[agg.mean, agg.m2, agg.m3, agg.m4, top...]`, padded with zeros.
fn pack_aggregate(stats: &yamc_tallies::welford::WelfordTallyStats) -> (Vec<u64>, Vec<f64>) {
    use yamc_tallies::welford::{PDF_NBINS, PDF_TAIL_K};
    let pdf = &stats.score_pdf;
    let counts = &pdf.counts[..pdf.counts.len().min(PDF_NBINS)];
    let top = &pdf.top[pdf.top.len().saturating_sub(PDF_TAIL_K)..];
    let mut u = vec![0_u64; AGGREGATE_U64S];
    u[..4].copy_from_slice(&[
        stats.agg.n,
        u64::from(!pdf.is_empty()),
        pdf.zero,
        top.len() as u64,
    ]);
    u[4..4 + counts.len()].copy_from_slice(counts);
    let a = &stats.agg;
    let mut f = vec![0.0_f64; AGGREGATE_F64S];
    f[..4].copy_from_slice(&[a.mean, a.m2, a.m3, a.m4]);
    f[4..4 + top.len()].copy_from_slice(top);
    (u, f)
}

/// The moments and score PDF [`pack_aggregate`] packed.
fn unpack_aggregate(
    u: &[u64],
    f: &[f64],
) -> (
    yamc_tallies::welford::AggMoments,
    yamc_tallies::welford::ScorePdf,
) {
    use yamc_tallies::welford::{AggMoments, ScorePdf, PDF_NBINS};
    let agg = AggMoments {
        n: u[0],
        mean: f[0],
        m2: f[1],
        m3: f[2],
        m4: f[3],
    };
    let pdf = if u[1] == 0 {
        ScorePdf::default()
    } else {
        ScorePdf {
            counts: u[4..4 + PDF_NBINS].to_vec(),
            zero: u[2],
            top: f[4..4 + u[3] as usize].to_vec(),
        }
    };
    (agg, pdf)
}

/// Each tally's per-history aggregate moments and score-PDF tail slope over
/// all MPI ranks' histories, the same on every rank: root folds the ranks'
/// moments and largest scores in rank order and broadcasts the result.
/// Without MPI, or on one rank, the local ones. A collective: every rank
/// calls it at the same checkpoints.
fn fold_aggregates_across_ranks(
    mpi_ctx: &crate::mpi_context::MpiContext,
    aggs: &[yamc_tallies::welford::AggMoments],
    pdfs: &[yamc_tallies::welford::ScorePdf],
) -> (Vec<yamc_tallies::welford::AggMoments>, Vec<f64>) {
    use yamc_tallies::welford::{AggMoments, PDF_TAIL_K};
    if mpi_ctx.size() <= 1 {
        return (aggs.to_vec(), pdfs.iter().map(|p| p.tail_slope()).collect());
    }
    // Per tally: the moments, then how many of the largest scores follow,
    // then those scores, padded to PDF_TAIL_K.
    const WIDTH: usize = 6 + PDF_TAIL_K;
    let mut packed = vec![0.0_f64; aggs.len() * WIDTH];
    for ((rec, a), p) in packed
        .as_chunks_mut::<WIDTH>()
        .0
        .iter_mut()
        .zip(aggs)
        .zip(pdfs)
    {
        let top = &p.top[p.top.len().saturating_sub(PDF_TAIL_K)..];
        rec[..6].copy_from_slice(&[a.n as f64, a.mean, a.m2, a.m3, a.m4, top.len() as f64]);
        rec[6..6 + top.len()].copy_from_slice(top);
    }
    // On root, the run's: per tally the five moments and the tail slope.
    let mut run = vec![0.0_f64; aggs.len() * 6];
    if let Some(all) = mpi_ctx.gather_f64(&packed, 0) {
        for (t, out) in run.as_chunks_mut::<6>().0.iter_mut().enumerate() {
            let mut agg = AggMoments::ZERO;
            let mut top: Vec<f64> = Vec::new();
            for rank in all.chunks_exact(packed.len()) {
                let rec = &rank[t * WIDTH..(t + 1) * WIDTH];
                agg.combine(&AggMoments {
                    n: rec[0] as u64,
                    mean: rec[1],
                    m2: rec[2],
                    m3: rec[3],
                    m4: rec[4],
                });
                yamc_tallies::welford::merge_top(&mut top, &rec[6..6 + rec[5] as usize]);
            }
            out.copy_from_slice(&[
                agg.n as f64,
                agg.mean,
                agg.m2,
                agg.m3,
                agg.m4,
                yamc_tallies::welford::hill_tail_slope(&top),
            ]);
        }
    }
    mpi_ctx.broadcast_f64(&mut run, 0);
    run.as_chunks::<6>()
        .0
        .iter()
        .map(|r| {
            (
                AggMoments {
                    n: r[0] as u64,
                    mean: r[1],
                    m2: r[2],
                    m3: r[3],
                    m4: r[4],
                },
                r[5],
            )
        })
        .unzip()
}

/// Sum one tally's per-class raw sums (`(class, per-bin sums)`, sorted by
/// class) over MPI ranks, in rank order, so every rank holds the run's. Ranks
/// score different classes, so each sends its records padded to the most any
/// rank has, a padding record's class not a number. Without MPI, or on one
/// rank, unchanged.
fn sum_class_sums(
    mpi_ctx: &crate::mpi_context::MpiContext,
    sums: Vec<(u32, Vec<f64>)>,
) -> Vec<(u32, Vec<f64>)> {
    if mpi_ctx.size() <= 1 {
        return sums;
    }
    let width = sums.first().map_or(0, |s| s.1.len());
    let local = [width as u64, sums.len() as u64];
    let mut shape = mpi_ctx.gather_u64(&local, 0).map_or([0, 0], |all| {
        all.as_chunks::<2>()
            .0
            .iter()
            .fold([0, 0], |m, r| [m[0].max(r[0]), m[1].max(r[1])])
    });
    mpi_ctx.broadcast_u64(&mut shape, 0);
    let (width, records) = (shape[0] as usize, shape[1] as usize);
    if width == 0 {
        return sums;
    }
    let stride = width + 1;
    let mut flat = vec![f64::NAN; records * stride];
    for (k, (class, bins)) in sums.iter().enumerate() {
        flat[k * stride] = f64::from(*class);
        flat[k * stride + 1..(k + 1) * stride].copy_from_slice(bins);
    }
    let mut merged = Vec::new();
    if let Some(all) = mpi_ctx.gather_f64(&flat, 0) {
        let mut total: std::collections::BTreeMap<u32, Vec<f64>> = Default::default();
        for record in all.chunks_exact(stride).filter(|r| !r[0].is_nan()) {
            let bins = total
                .entry(record[0] as u32)
                .or_insert_with(|| vec![0.0; width]);
            bins.iter_mut().zip(&record[1..]).for_each(|(t, x)| *t += x);
        }
        merged = total
            .into_iter()
            .flat_map(|(class, bins)| std::iter::once(f64::from(class)).chain(bins))
            .collect();
    }
    let mut n = [merged.len() as u64];
    mpi_ctx.broadcast_u64(&mut n, 0);
    merged.resize(n[0] as usize, 0.0);
    mpi_ctx.broadcast_f64(&mut merged, 0);
    merged
        .chunks_exact(stride)
        .map(|r| (r[0] as u32, r[1..].to_vec()))
        .collect()
}

/// Sum each weight-window map over MPI ranks, so every rank holds the run's
/// totals. Without MPI, or on one rank, unchanged.
/// Sum the score origins of every MPI rank, so every rank holds the run's.
fn sum_score_origins(
    mpi_ctx: &crate::mpi_context::MpiContext,
    origins: yamc_tallies::origins::OriginTally,
) -> yamc_tallies::origins::OriginTally {
    if mpi_ctx.size() <= 1 {
        return origins;
    }
    // Ranks trace different origins: pad each rank's quadruples to the
    // longest, with a tally that is not a number.
    let mut flat = origins.to_flat();
    let mut len = [flat.len() as u64];
    let longest = mpi_ctx
        .gather_u64(&len, 0)
        .map_or(0, |all| all.into_iter().max().unwrap_or(0));
    len[0] = longest;
    mpi_ctx.broadcast_u64(&mut len, 0);
    flat.resize(len[0] as usize, f64::NAN);
    let mut total = yamc_tallies::origins::OriginTally::new(origins.by_tally.len());
    let mut merged = Vec::new();
    if let Some(all) = mpi_ctx.gather_f64(&flat, 0) {
        total.add_flat(&all);
        merged = total.to_flat();
    }
    let mut n = [merged.len() as u64];
    mpi_ctx.broadcast_u64(&mut n, 0);
    merged.resize(n[0] as usize, f64::NAN);
    mpi_ctx.broadcast_f64(&mut merged, 0);
    let mut out = yamc_tallies::origins::OriginTally::new(origins.by_tally.len());
    out.add_flat(&merged);
    out
}

fn sum_weight_window_maps(
    mpi_ctx: &crate::mpi_context::MpiContext,
    mut maps: Vec<crate::ww_maps::WeightWindowMap>,
) -> Vec<crate::ww_maps::WeightWindowMap> {
    if mpi_ctx.size() <= 1 {
        return maps;
    }
    for map in &mut maps {
        let n = map.counts.len();
        let bins = map.n_bins();
        let mut local: Vec<u64> = map.counts.clone();
        local.extend(&map.log_above_sum);
        local.extend(&map.log_below_sum);
        let k = local.len();
        let mut total = vec![0u64; k];
        if let Some(all) = mpi_ctx.gather_u64(&local, 0) {
            for rank in all.chunks_exact(k) {
                for (t, &v) in total.iter_mut().zip(rank) {
                    *t = t.wrapping_add(v);
                }
            }
        }
        mpi_ctx.broadcast_u64(&mut total, 0);
        map.counts.copy_from_slice(&total[..n]);
        map.log_above_sum.copy_from_slice(&total[n..n + bins]);
        map.log_below_sum.copy_from_slice(&total[n + bins..]);
    }
    maps
}

/// Sum `counts` over MPI ranks (the per-history maxima take the largest), so
/// every rank holds the run's totals. Without MPI, or on one rank, a copy.
fn sum_weight_window_counts(
    mpi_ctx: &crate::mpi_context::MpiContext,
    counts: &WeightWindowCounts,
) -> WeightWindowCounts {
    if mpi_ctx.size() <= 1 {
        return *counts;
    }
    let c = counts;
    let local = [
        c.histories,
        c.particles,
        c.max_particles_per_history,
        c.checks,
        c.no_window,
        c.split_events,
        c.split_copies,
        c.max_split_copies_per_history,
        c.splits_capped_at_max_split,
        c.histories_at_split_budget,
        c.splits_cut_short,
        c.roulette_kills,
        c.roulette_survivals,
        c.weight_floor_roulettes,
        c.weight_floor_kills,
        c.crossing_checks,
        c.split_copies_into_void,
    ];
    let k = local.len();
    let mut out = local;
    if let Some(all) = mpi_ctx.gather_u64(&local, 0) {
        let mut total = WeightWindowCounts::default();
        for rank in all.chunks_exact(k) {
            total.merge(&WeightWindowCounts {
                histories: rank[0],
                particles: rank[1],
                max_particles_per_history: rank[2],
                checks: rank[3],
                no_window: rank[4],
                split_events: rank[5],
                split_copies: rank[6],
                max_split_copies_per_history: rank[7],
                splits_capped_at_max_split: rank[8],
                histories_at_split_budget: rank[9],
                splits_cut_short: rank[10],
                roulette_kills: rank[11],
                roulette_survivals: rank[12],
                weight_floor_roulettes: rank[13],
                weight_floor_kills: rank[14],
                crossing_checks: rank[15],
                split_copies_into_void: rank[16],
                split_budget: 0,
            });
        }
        let t = total;
        out = [
            t.histories,
            t.particles,
            t.max_particles_per_history,
            t.checks,
            t.no_window,
            t.split_events,
            t.split_copies,
            t.max_split_copies_per_history,
            t.splits_capped_at_max_split,
            t.histories_at_split_budget,
            t.splits_cut_short,
            t.roulette_kills,
            t.roulette_survivals,
            t.weight_floor_roulettes,
            t.weight_floor_kills,
            t.crossing_checks,
            t.split_copies_into_void,
        ];
    }
    mpi_ctx.broadcast_u64(&mut out, 0);
    WeightWindowCounts {
        histories: out[0],
        particles: out[1],
        max_particles_per_history: out[2],
        checks: out[3],
        no_window: out[4],
        split_events: out[5],
        split_copies: out[6],
        max_split_copies_per_history: out[7],
        splits_capped_at_max_split: out[8],
        histories_at_split_budget: out[9],
        splits_cut_short: out[10],
        roulette_kills: out[11],
        roulette_survivals: out[12],
        weight_floor_roulettes: out[13],
        weight_floor_kills: out[14],
        crossing_checks: out[15],
        split_copies_into_void: out[16],
        split_budget: counts.split_budget,
    }
}

/// Why a CPU transport run stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum StopReason {
    /// It ran every history of `total_particles`.
    TotalParticles,
    /// `max_runtime` ran out.
    MaxRuntime,
    /// Every convergence target was met.
    ConvergenceTargets,
    /// With no stop condition, every scored bin passed the statistical checks.
    StatisticalChecks,
}

impl StopReason {
    /// The name the Python results report.
    pub fn name(self) -> &'static str {
        match self {
            StopReason::TotalParticles => "total_particles",
            StopReason::MaxRuntime => "max_runtime",
            StopReason::ConvergenceTargets => "convergence_targets",
            StopReason::StatisticalChecks => "statistical_checks",
        }
    }
}

/// Chunk size for an uncapped run with a `max_runtime` of `budget` seconds,
/// after `done` histories in `elapsed` seconds: the histories expected, at the
/// rate so far, to take a tenth of the time left, with `schedule` (from
/// [`uncapped_chunk_size`]) as the upper limit.
///
/// The budget is only checked between chunks, so a fixed schedule overshoots
/// by up to one chunk, and with weight windows one source history can carry
/// thousands of split particles: a 100_000 history chunk then takes minutes
/// and a 100 s budget ran to 300-700 s. Sized from the rate, the last chunk
/// takes about a tenth of what was left when it started; at least one history,
/// so a run whose histories each take longer than that still advances.
/// Chunk shape never
/// affects results (per-history Welford; seeds keyed to the global particle
/// index).
pub(crate) fn budgeted_chunk_size(schedule: usize, done: u64, elapsed: f64, budget: f64) -> usize {
    if done == 0 || elapsed <= 0.0 {
        return schedule;
    }
    let fits = done as f64 / elapsed * (budget - elapsed).max(0.0) / 10.0;
    (fits as usize).clamp(1, schedule)
}

/// Progress-line suffix for an uncapped run that stops on `max_runtime` or
/// convergence targets: the time left of the budget, and the time the targets
/// are projected to need at the current rate (`targets_ratio` is the
/// histories they need over those run, see [`convergence_targets_ratio`]).
fn stop_condition_eta(
    max_runtime: Option<f64>,
    targets_ratio: Option<f64>,
    elapsed: f64,
) -> String {
    let mut parts = Vec::new();
    if let Some(ratio) = targets_ratio {
        parts.push(format!(
            "convergence targets projected in ~{}",
            format_secs(elapsed * (ratio - 1.0).max(0.0))
        ));
    }
    if let Some(budget) = max_runtime {
        parts.push(format!(
            "{} left of max_runtime",
            format_secs((budget - elapsed).max(0.0))
        ));
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(", {}", parts.join(", "))
    }
}

/// Progress-line suffix for a run that stops on convergence: ETA from the
/// projected histories at the current rate, and how many checks the worst
/// bin passes.
fn convergence_eta(
    (status, n_checks): (yamc_tallies::ConvergenceStatus, usize),
    done: u64,
    elapsed: f64,
) -> String {
    let checks = match status.holding {
        Some((_, _, check)) => format!(
            "statistical checks {}/{n_checks} passing, waiting on '{check}'",
            status.passing
        ),
        None => format!("statistical checks {}/{n_checks} passing", status.passing),
    };
    match status.needed {
        Some(n) if n > done && done > 0 => format!(
            ", ETA ~{} ({checks})",
            format_secs(elapsed * (n - done) as f64 / done as f64)
        ),
        Some(_) => format!(", {checks}"),
        None => format!(", ETA n/a until every tally has a scored bin ({checks})"),
    }
}

/// Chunk size for an uncapped run (`total_particles == None`) after `done`
/// histories: a quarter of `done`, at least 100. Checkpoints thus come every
/// ~25% more histories, giving the trend checks a spread in log N and
/// keeping the per-bin checks of a run that stops on convergence to a few
/// dozen checkpoints. With a `max_runtime` or convergence target (`converge`
/// false) the chunk is capped at 100_000, and with a `max_runtime`
/// [`budgeted_chunk_size`] fits it to the time left. Chunk shape never affects
/// results (per-history Welford; seeds keyed to the global particle index).
pub(crate) fn uncapped_chunk_size(done: u64, converge: bool) -> usize {
    let size = ((done / 4) as usize).max(100);
    if converge {
        size
    } else {
        size.min(100_000)
    }
}

/// Refuse a run whose replica sums, over `bins` tally bins and `modes`
/// principal modes, or whose transmutation replicas would not fit in memory.
fn check_replica_memory(
    data: &TransportDataUncertainty,
    bins: usize,
    modes: usize,
    transmutation_tallies: Option<&TransmutationTallies>,
    n_rayon_threads: usize,
) -> Result<(), String> {
    let width = 2 * data.replicas
        + 2
        + if modes > 0 {
            2 * modes + 2 * data.replicas + 2
        } else {
            0
        };
    let bytes = bins as f64 * width as f64 * 8.0 * n_rayon_threads as f64;
    const LIMIT: f64 = 8.0 * 1024.0 * 1024.0 * 1024.0;
    let transmutation_bytes =
        transmutation_tallies.map_or(0.0, |t| t.replica_doubles(n_rayon_threads) as f64 * 8.0);
    if transmutation_bytes > LIMIT {
        return Err(format!(
            "data_uncertainty would keep {:.1} GiB of transmutation replica sums \
                     ({} replicas x the rates, yield channels and flux bins of every \
                     transmutable material, x {n_rayon_threads} threads); reduce samples or \
                     threads",
            transmutation_bytes / 1024f64.powi(3),
            data.replicas
        ));
    }
    if bytes > LIMIT {
        return Err(format!(
            "data_uncertainty would keep {:.1} GiB of replica sums ({bins} tally bins x \
                     {} replicas x {n_rayon_threads} threads); reduce samples, threads or the \
                     number of tally bins",
            bytes / 1024f64.powi(3),
            data.replicas
        ));
    }
    Ok(())
}

/// What each worker thread's statistics keep in one run.
struct WorkerPlan<'a> {
    /// Bins of each tally.
    num_bins: &'a [usize],
    /// Which tallies keep their covariance.
    covariance: &'a [bool],
    /// The axes each mesh tally's voxels are summed over.
    mesh_sums: &'a [Option<yamc_tallies::mesh_sums::MeshSumAxes>],
    replicas: Option<TransportDataUncertainty>,
    modes: Option<Arc<yamc_tallies::welford::ReplicaModes>>,
    dose: Option<&'a crate::shutdown_dose::DoseSetup<'a>>,
    cell_folds: Option<&'a [Arc<yamc_tallies::welford::ClassFold>]>,
    /// Keep each bin's largest scores, for its tail slope.
    bin_tails: bool,
    importance: Option<&'a crate::forward_importance::ImportanceRequest>,
    /// Trace which window bin each score came from.
    origins: bool,
}

impl WorkerPlan<'_> {
    /// One worker's empty statistics.
    fn slot(&self) -> Result<WelfordSlot, String> {
        let state = yamc_tallies::welford::WelfordWorkerState::new(self.num_bins)
            .with_covariance(self.covariance);
        let state = match &self.replicas {
            Some(data) => state.with_replicas(
                &vec![true; self.num_bins.len()],
                data.replicas,
                data.seed,
                self.modes.clone(),
            ),
            None => state,
        };
        // A shutdown dose run takes the statistics of each
        // history's time-corrected dose, by class, rather than
        // of its raw tallies.
        let state = match (self.dose, self.cell_folds) {
            (Some(d), _) => {
                state.with_class_folds(&d.folds.iter().cloned().map(Some).collect::<Vec<_>>())?
            }
            (None, Some(f)) => {
                state.with_class_folds(&f.iter().cloned().map(Some).collect::<Vec<_>>())?
            }
            (None, None) => state,
        };
        let state = state.with_mesh_sums(self.mesh_sums);
        // A run stopping on convergence at the strict level keeps
        // each bin's largest scores for its tail slope.
        let state = if self.bin_tails {
            state.with_bin_tails()
        } else {
            state
        };
        let state = match self.importance {
            Some(request) => {
                let importance = yamc_tallies::importance::ImportanceState::new(
                    request.bins.n_bins(),
                    request.credit.clone(),
                );
                let importance = if request.direction_bins > 0 {
                    importance.with_directions(request.direction_bins)
                } else {
                    importance
                };
                // A shutdown dose pass credits its copies' scores
                // by what they add to the time-corrected rows.
                let importance = match self.dose.and_then(|d| d.class_credit.clone()) {
                    Some(c) => importance.with_class_credit(c),
                    None => importance,
                };
                state.with_importance(importance)
            }
            None => state,
        };
        let state = if self.origins {
            state.with_origins()
        } else {
            state
        };
        Ok(CachePadded::new(parking_lot::Mutex::new(state)))
    }
}

/// Heartbeat thread: re-draws progress/ETA periodically even
/// mid-chunk (read from the global particle counter), so a long
/// chunk on a large run never looks hung. Parked between wakeups
/// (~zero CPU), only reads an already-hot atomic, never touches the
/// per-particle path. Non-wasm only (no threads on wasm32).
///
/// Dropping the guard stops and joins the thread, also on an early return or a
/// panic.
#[cfg_attr(target_arch = "wasm32", allow(unused_variables))]
fn start_heartbeat(
    live_panel: &Arc<Mutex<LivePanel>>,
    histories_begun: &Arc<Vec<CachePadded<AtomicU64>>>,
    total: u64,
    ranks: u64,
    spawn_elapsed: f64,
    verbose: &crate::options::Verbose,
    jupyter: bool,
) -> HeartbeatGuard {
    #[cfg(target_arch = "wasm32")]
    return HeartbeatGuard::idle();
    #[cfg(not(target_arch = "wasm32"))]
    {
        const HEARTBEAT_SECS: u64 = 60;
        let panel = Arc::clone(live_panel);
        let counter = Arc::clone(histories_begun);
        let guard_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop = Arc::clone(&guard_stop);
        let show_progress = verbose.progress;
        let show_eta = verbose.eta;
        let show_tally = verbose.tally_stream;
        let handle = std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let step = std::time::Duration::from_millis(200);
            let interval = std::time::Duration::from_secs(HEARTBEAT_SECS);
            let mut since = std::time::Duration::ZERO;
            while !stop.load(std::sync::atomic::Ordering::Acquire) {
                std::thread::sleep(step);
                since += step;
                if since < interval {
                    continue;
                }
                since = std::time::Duration::ZERO;
                // Root's counter covers only its own MPI
                // share; scale to a global estimate (ranks==1
                // for the common single-process case). An
                // uncapped run (total == 0) has nothing to cap
                // against, so report the raw scaled count.
                let scaled = counter
                    .iter()
                    .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
                    .sum::<u64>()
                    .saturating_mul(ranks);
                let done = if total == 0 {
                    scaled
                } else {
                    scaled.min(total)
                };
                let elapsed = spawn_elapsed + start.elapsed().as_secs_f64();
                let mut p = panel.lock().unwrap_or_else(|e| e.into_inner());
                render_live_panel(
                    &mut p,
                    done,
                    total,
                    elapsed,
                    show_progress,
                    show_eta,
                    show_tally,
                    jupyter,
                );
            }
        });
        HeartbeatGuard {
            stop: guard_stop,
            handle: Some(handle),
        }
    }
}

impl HeartbeatGuard {
    /// No heartbeat: nothing to stop.
    fn idle() -> Self {
        Self {
            stop: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            handle: None,
        }
    }
}

/// Each tally's aggregate moments and score distribution over this rank's
/// workers.
fn rank_aggregates(
    welford_workers: &[WelfordSlot],
    n_tallies: usize,
) -> (
    Vec<yamc_tallies::welford::AggMoments>,
    Vec<yamc_tallies::welford::ScorePdf>,
) {
    let mut local_aggs: Vec<yamc_tallies::welford::AggMoments> = Vec::with_capacity(n_tallies);
    let mut local_pdfs: Vec<yamc_tallies::welford::ScorePdf> = Vec::with_capacity(n_tallies);
    for ti in 0..n_tallies {
        let mut agg = yamc_tallies::welford::AggMoments::ZERO;
        let mut pdf = yamc_tallies::welford::ScorePdf::default();
        for w in welford_workers.iter() {
            let g = w.lock();
            if let Some(tw) = g.tallies.get(ti) {
                agg.combine(&tw.agg);
                pdf.combine(&tw.score_pdf);
            }
        }
        local_aggs.push(agg);
        local_pdfs.push(pdf);
    }
    (local_aggs, local_pdfs)
}

/// Add this checkpoint to each tally's convergence history, and return the
/// line that shows it for each tally.
fn record_checkpoint(
    tallies: &[&Tally],
    run_aggs: &[yamc_tallies::welford::AggMoments],
    tail_slopes: &[f64],
    elapsed: f64,
    convergence_history: &mut [Vec<yamc_tallies::ConvergencePoint>],
) -> Vec<String> {
    let mut lines = Vec::new();
    for (ti, tally) in tallies.iter().enumerate() {
        let agg = run_aggs[ti];
        let std = if agg.n >= 2 {
            let n = agg.n as f64;
            (agg.m2 / ((n - 1.0) * n)).max(0.0).sqrt()
        } else {
            0.0
        };
        let rel = if agg.mean.abs() > 0.0 {
            std / agg.mean.abs()
        } else {
            0.0
        };
        let vov = agg.variance_of_variance();
        let fom = if rel > 0.0 && elapsed > 0.0 {
            1.0 / (rel * rel * elapsed)
        } else {
            0.0
        };
        let tail_slope = tail_slopes[ti];
        convergence_history[ti].push(yamc_tallies::ConvergencePoint {
            n_histories: agg.n,
            mean: agg.mean,
            relative_error: rel,
            variance_of_variance: vov,
            figure_of_merit: fom,
            tail_slope,
            elapsed_secs: elapsed,
        });
        // Live convergence line from the freshly-combined
        // aggregate. Mesh tallies are skipped: their summed-
        // across-bins mean isn't physically meaningful (users
        // care about per-voxel error, not a single scalar).
        if !tally.has_mesh_filter() {
            let name = tally.name.as_deref().unwrap_or("(unnamed)");
            lines.push(if rel > 0.0 {
                format!(
                    "  {name:<24} {:.4e} ± {std:.2e}   ({:.1}% r.e.)",
                    agg.mean,
                    rel * 100.0
                )
            } else {
                format!("  {name:<24} {:.4e}", agg.mean)
            });
        }
    }
    lines
}

/// A run with no stop condition: every scored bin of every tally judged at
/// each checkpoint, until they all pass.
struct UntilConverged<'a> {
    level: yamc_tallies::ConvergenceLevel,
    bins: yamc_tallies::BinConvergence,
    /// Passing checkpoints in a row.
    streak: u32,
    /// The last checkpoint's state and its number of checks, for the progress
    /// line.
    state: Option<(yamc_tallies::ConvergenceStatus, usize)>,
    hard_warned: bool,
    unscored_warned: bool,
    /// When every scored bin's error first projected as converged.
    errors_met_at: Option<u64>,
    /// Whether the run has warned that a check still holds it.
    held_warned: bool,
    verbose: &'a crate::options::Verbose,
    is_root: bool,
    panel_active: bool,
}

impl<'a> UntilConverged<'a> {
    fn new(
        level: yamc_tallies::ConvergenceLevel,
        verbose: &'a crate::options::Verbose,
        is_root: bool,
        panel_active: bool,
    ) -> Self {
        Self {
            level,
            bins: yamc_tallies::BinConvergence::new(level),
            streak: 0,
            state: None,
            hard_warned: false,
            unscored_warned: false,
            errors_met_at: None,
            held_warned: false,
            verbose,
            is_root,
            panel_active,
        }
    }

    /// A warning worth acting on while the run goes: printed at once with the
    /// progress, else said with the others at the end.
    fn say_now(&self, message: String) {
        if self.verbose.shows_progress() {
            eprintln!("WARNING: {message}");
        } else {
            yamc_nuclide::output::warn(message);
        }
    }

    /// Judge the run so far; `true` once it may stop.
    ///
    /// Two checkpoints in a row must pass, so a run checked over
    /// and over does not stop on one chance pass.
    /// Every scored bin of every tally is judged like a
    /// single-bin tally, all bins as one Bonferroni family.
    fn checkpoint(
        &mut self,
        welford_workers: &[WelfordSlot],
        tallies: &[&Tally],
        elapsed: f64,
        next_status: &mut f64,
    ) -> bool {
        let guards: Vec<_> = welford_workers.iter().map(|w| w.lock()).collect();
        let done: u64 = guards.iter().map(|g| g.n_histories).sum();
        let status = self.bins.checkpoint(guards.iter().map(|g| &**g), done);
        drop(guards);
        let n_checks = self.level.n_checks();
        self.streak = if status.converged { self.streak + 1 } else { 0 };
        self.state = Some((status, n_checks));
        if self.streak >= 2 {
            if self.is_root && self.verbose.summary {
                println!(
                    "Every scored bin passed the {} statistical checks ({n_checks}) \
                                     after {done} particles; stopping.",
                    self.level.name()
                );
            }
            return true;
        }
        if self.is_root && !self.panel_active && self.verbose.eta && elapsed >= *next_status {
            println!(
                "Progress: {done} particles  elapsed {}{}",
                format_secs(elapsed),
                convergence_eta((status, n_checks), done, elapsed)
            );
            *next_status = (elapsed * 2.0).max(elapsed + 1.0).min(elapsed + 60.0);
        }
        if let (false, Some(ti)) = (self.unscored_warned, status.unscored)
            && self.is_root
            && elapsed >= 60.0
        {
            self.unscored_warned = true;
            let name = tallies[ti].name.as_deref().unwrap_or("(unnamed)");
            self.say_now(format!(
                "tally '{name}' has not scored in {done} particles, and the run goes on until \
                 every tally does. If few particles reach it, variance reduction (weight \
                 windows) helps; if none can, stop the run and set total_particles or \
                 max_runtime."
            ));
        }
        // Warn once when the projection says the run will
        // take ten times as long again as it has so far.
        if let (false, Some(needed), Some((ti, bin, rel))) =
            (self.hard_warned, status.needed, status.worst)
        {
            let eta = elapsed * needed.saturating_sub(done) as f64 / done as f64;
            if self.is_root && elapsed >= 60.0 && eta > 10.0 * elapsed {
                self.hard_warned = true;
                let name = tallies[ti].name.as_deref().unwrap_or("(unnamed)");
                self.say_now(format!(
                    "slow to converge. Tally '{name}' bin {bin} has a \
                                     relative error of {:.1}% after {done} particles; at this rate \
                                     the statistical checks pass in ~{}. Variance reduction \
                                     (weight windows) speeds this up, or set total_particles, \
                                     max_runtime or a convergence target to stop sooner.",
                    rel * 100.0,
                    format_secs(eta)
                ));
            }
        }
        // Warn once when every scored bin's error has
        // converged but a check still holds the run, after
        // four times the histories that took.
        if status.needed.is_some_and(|n| n <= done) {
            self.errors_met_at.get_or_insert(done);
        }
        if let (false, Some(met), Some((ti, bin, check))) =
            (self.held_warned, self.errors_met_at, status.holding)
            && self.is_root
            && elapsed >= 60.0
            && done >= 4 * met
        {
            self.held_warned = true;
            let name = tallies[ti].name.as_deref().unwrap_or("(unnamed)");
            let what = if self.level.needs_higher_moments() {
                "relative error and variance of the variance"
            } else {
                "relative error"
            };
            self.say_now(format!(
                "every scored bin's {what} reached 0.10 by {met} \
                                 particles, but after {done} tally '{name}' bin {bin} still \
                                 does not pass '{check}'. Its scores may hold rare large \
                                 values the run has not yet outgrown. Variance reduction \
                                 (weight windows) speeds this up, or set total_particles, \
                                 max_runtime or a convergence target to stop sooner."
            ));
        }
        false
    }
}

/// Combine the workers' statistics, fold them across ranks and install them on
/// the tallies, or hand a staged run's back in `dose_out`. Returns the
/// importances and score origins the run kept.
fn install_statistics(
    mpi_ctx: &MpiContext,
    welford_workers: Vec<WelfordSlot>,
    tallies: &[&Tally],
    mut convergence_history: Vec<Vec<yamc_tallies::ConvergencePoint>>,
    dose_out: Option<&mut Option<crate::shutdown_dose::DoseRun>>,
    finish_dose: impl Fn(
        &mut Vec<yamc_tallies::welford::WelfordTallyStats>,
    ) -> Option<crate::shutdown_dose::DoseRun>,
) -> (
    Option<yamc_tallies::importance::ImportanceTally>,
    Option<yamc_tallies::origins::OriginTally>,
) {
    let combined: Option<yamc_tallies::welford::WelfordWorkerState> = welford_workers
        .into_iter()
        .map(|m| CachePadded::into_inner(m).into_inner())
        .reduce(|a, b| a.combine(b));
    let Some(mut combined) = combined else {
        return (None, None);
    };
    let importance = combined.importance.take().map(|state| state.tally);
    let score_origins = combined.origins.take().map(|state| state.tally);
    let mut global_stats = combined.finalize();
    // A shutdown dose run hands back its folded statistics as
    // they are: the tallies' own layout is the raw one, not the
    // folded.
    // Under MPI the folded statistics fold across ranks as any
    // tally's do, and the class sums, being sums, add.
    if let Some(out) = dose_out
        && let Some(mut run) = finish_dose(&mut global_stats.per_tally)
    {
        fold_stats_across_ranks(mpi_ctx, &mut run.per_tally);
        for sums in &mut run.class_sums {
            *sums = sum_class_sums(mpi_ctx, std::mem::take(sums));
        }
        *out = Some(run);
    }
    // Under MPI each rank's Welford state covers only its own
    // particle range. Gather the per-rank raw (mean, m2, n)
    // state to root and fold in rank order with the same Chen
    // combine used for thread reduction. (A moment-space
    // reduce_sum would be cheaper but reconstructing m2 from
    // summed squares is catastrophically cancellation-prone, so
    // the raw state is gathered instead.) Root then broadcasts
    // the folded state, so every rank installs the same complete
    // statistics and anything read from the tallies after the
    // run (the DeGVR passes, for one) agrees across ranks. Every
    // rank holding the same global result is also why
    // `combine_results` refuses non-root MPI results: combining
    // two ranks' results would count the run twice.
    fold_stats_across_ranks(mpi_ctx, &mut global_stats.per_tally);
    for (i, tally) in tallies.iter().enumerate() {
        if let Some(ts) = global_stats.per_tally.get(i) {
            tally.install_finalized(ts.clone());
        }
        tally.install_convergence_history(std::mem::take(&mut convergence_history[i]));
    }
    (importance, score_origins)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_secs_picks_a_sensible_unit() {
        // Sub-second → ms (rounded), no fractional ms.
        assert_eq!(format_secs(0.001), "1 ms");
        assert_eq!(format_secs(0.0234), "23 ms");
        assert_eq!(format_secs(0.9999), "1000 ms");
        // < 60s → "X.Xs".
        assert_eq!(format_secs(1.0), "1.0s");
        assert_eq!(format_secs(12.345), "12.3s");
        assert_eq!(format_secs(59.9), "59.9s");
        // < 1h → "Mm SSs".
        assert_eq!(format_secs(60.0), "1m 00s");
        assert_eq!(format_secs(125.0), "2m 05s");
        // ≥ 1h → "Hh MMm".
        assert_eq!(format_secs(3600.0), "1h 00m");
        assert_eq!(format_secs(7325.0), "2h 02m");
        // Edge: negative / NaN → "?".
        assert_eq!(format_secs(-1.0), "?");
        assert_eq!(format_secs(f64::NAN), "?");
    }

    #[test]
    fn runtime_budget_exhausted_predicate() {
        // No budget set: never exhausted, regardless of elapsed time.
        assert!(!runtime_budget_exhausted(None, 0.0));
        assert!(!runtime_budget_exhausted(None, 1e9));
        // Budget set: exhausted exactly once elapsed reaches it.
        assert!(!runtime_budget_exhausted(Some(5.0), 4.999));
        assert!(runtime_budget_exhausted(Some(5.0), 5.0)); // boundary is inclusive
        assert!(runtime_budget_exhausted(Some(5.0), 5.001));
        // Degenerate zero budget: exhausted at the first checkpoint.
        assert!(runtime_budget_exhausted(Some(0.0), 0.0));
    }

    #[test]
    fn chunk_schedule_sums_to_total_caps_size_and_is_even() {
        use super::{derive_chunk_count, derive_chunk_size, MAX_PARTICLES_PER_CPU_CHUNK};
        // Edge totals.
        assert_eq!(derive_chunk_count(0), 0);
        assert_eq!(derive_chunk_count(1), 1);
        assert_eq!(derive_chunk_size(1, 1, 0), 1);

        for &total in &[7usize, 10, 100, 999, 1000, 12_345, 1_000_000, 100_000_007] {
            let n = derive_chunk_count(total);
            assert!(n >= 1, "total={total}");
            let sizes: Vec<usize> = (0..n).map(|b| derive_chunk_size(total, n, b)).collect();
            assert!(
                sizes.iter().all(|&s| s > 0),
                "non-positive chunk, total={total}"
            );
            // Sums to exactly the total (no truncation, no overshoot).
            assert_eq!(
                sizes.iter().sum::<usize>(),
                total,
                "schedule must sum to total ({total})"
            );
            // No chunk exceeds the cap, and chunks are evenly sized.
            assert!(
                sizes.iter().all(|&s| s <= MAX_PARTICLES_PER_CPU_CHUNK),
                "chunk exceeds cap for {total}"
            );
            let (lo, hi) = (*sizes.iter().min().unwrap(), *sizes.iter().max().unwrap());
            assert!(hi - lo <= 1, "chunks not even for {total}: {lo}..={hi}");
        }
        // Short runs still use exactly TARGET_CHUNKS (=10) for the snapshot cadence.
        assert_eq!(derive_chunk_count(100), 10);
        // Large runs cap chunk size instead of ballooning it: the count scales
        // with the total (total / cap chunks), not a fixed 10.
        assert_eq!(
            derive_chunk_count(1_000_000),
            1_000_000 / MAX_PARTICLES_PER_CPU_CHUNK
        );
        // A very large total is handled without a giant chunk or a giant Vec:
        // the count scales up and every chunk stays within the
        // cap. The loop evaluates sizes lazily, so nothing this large is built.
        // 1e12 only fits a 64-bit usize; a 32-bit target (wasm32) cannot even
        // represent a run this large, so gate the stress value to 64-bit.
        #[cfg(target_pointer_width = "64")]
        {
            let huge = 1_000_000_000_000usize; // 1e12
            let n = derive_chunk_count(huge);
            assert_eq!(n, huge.div_ceil(MAX_PARTICLES_PER_CPU_CHUNK));
            assert!(derive_chunk_size(huge, n, 0) <= MAX_PARTICLES_PER_CPU_CHUNK);
            assert!(derive_chunk_size(huge, n, n - 1) <= MAX_PARTICLES_PER_CPU_CHUNK);
        }
    }

    #[test]
    fn convergence_targets_ratio_projects_each_metric() {
        use yamc_tallies::{ConvergenceMetric, ConvergenceTarget};
        let tally = yamc_tallies::tally::Tally::new();
        let tallies = [&tally];
        // 100 histories, mean 1, relative error 0.1 (std of the mean 0.1).
        let n = 100.0;
        let agg = yamc_tallies::welford::AggMoments {
            n: 100,
            mean: 1.0,
            m2: 0.1 * 0.1 * (n - 1.0) * n,
            m3: 0.0,
            m4: 0.0,
        };
        let rel = |threshold| ConvergenceTarget::new(ConvergenceMetric::RelativeError, threshold);
        // Halving the error takes four times the histories.
        let ratio = convergence_targets_ratio(&[agg], &tallies, &[rel(0.05)], &[]).unwrap();
        assert!((ratio - 4.0).abs() < 1e-9, "{ratio}");
        // Met already: no more needed.
        assert_eq!(
            convergence_targets_ratio(&[agg], &tallies, &[rel(0.5)], &[]),
            Some(1.0)
        );
        // The largest over the targets.
        let both =
            convergence_targets_ratio(&[agg], &tallies, &[rel(0.05), rel(0.02)], &[]).unwrap();
        assert!((both - 25.0).abs() < 1e-9, "{both}");
        // Nothing scored yet: no projection.
        let empty = yamc_tallies::welford::AggMoments::ZERO;
        assert_eq!(
            convergence_targets_ratio(&[empty], &tallies, &[rel(0.05)], &[]),
            None
        );
        assert_eq!(convergence_targets_ratio(&[agg], &tallies, &[], &[]), None);
    }

    #[test]
    fn stop_condition_eta_names_the_budget_and_the_targets() {
        assert_eq!(stop_condition_eta(None, None, 10.0), "");
        assert_eq!(
            stop_condition_eta(Some(70.0), None, 10.0),
            ", 1m 00s left of max_runtime"
        );
        assert_eq!(
            stop_condition_eta(Some(70.0), Some(4.0), 10.0),
            ", convergence targets projected in ~30.0s, 1m 00s left of max_runtime"
        );
        assert_eq!(
            stop_condition_eta(Some(5.0), None, 10.0),
            ", 0 ms left of max_runtime"
        );
    }

    #[test]
    fn budgeted_chunk_size_fits_a_tenth_of_the_time_left() {
        use super::budgeted_chunk_size;
        // nothing measured yet: the schedule
        assert_eq!(budgeted_chunk_size(100, 0, 0.0, 10.0), 100);
        // 1000 histories/s, 9 s left: 900 histories
        assert_eq!(budgeted_chunk_size(100_000, 1_000, 1.0, 10.0), 900);
        // fast enough that the schedule is the limit
        assert_eq!(budgeted_chunk_size(250, 1_000, 0.001, 10.0), 250);
        // slow, or out of time: one history
        assert_eq!(budgeted_chunk_size(100_000, 10, 1.0, 1.5), 1);
        assert_eq!(budgeted_chunk_size(100_000, 10_000, 20.0, 10.0), 1);
    }

    #[test]
    fn uncapped_chunk_size_grows_geometrically_then_steadies() {
        // Checkpoints every ~25% more histories (from 100), so the trend checks
        // of a run stopping on convergence see a spread in log N; then a
        // steady 100_000 chunk bounds the max_runtime overshoot.
        assert_eq!(super::uncapped_chunk_size(0, false), 100);
        assert_eq!(super::uncapped_chunk_size(1_000, false), 250);
        assert_eq!(super::uncapped_chunk_size(10_000_000, false), 100_000);
        // Stopping on convergence keeps growing by a quarter, uncapped.
        assert_eq!(super::uncapped_chunk_size(10_000_000, true), 2_500_000);
        assert!((0..50).all(|n| super::uncapped_chunk_size(n * 1000, false) > 0));
    }
}
