//! One source history: what every history of a run reads ([`HistorySetup`]),
//! the state a worker thread carries from one to the next ([`HistoryWorker`]),
//! and the history itself ([`Histories::run`]).

use super::*;
use crate::r2s::CellDecaySource;
use crate::shutdown_dose::DoseSetup;
use crate::transport::scatter_aim::ScatterAimSetup;
use crate::variance_reduction::WeightWindowBounds;
use std::sync::atomic::Ordering::Relaxed;
use yamc_particle::particle::{Particle, ParticleType};
use yamc_source::surface_source::{RecordedParticle, SurfaceSource};
use yamc_tallies::welford::WelfordWorkerState;

/// The branch of a history's seed tree a replayed recording's particles are
/// on (see `Histories::replay`).
const REPLAY_STREAM: u32 = u32::MAX - 0x5AFE;

/// `staged` where the build can use it, and a constant `None` where it leaves
/// the `activation` feature out, so that nothing it reaches is linked.
#[inline(always)]
pub(super) fn if_activation<T>(staged: Option<T>) -> Option<T> {
    if cfg!(feature = "activation") {
        staged
    } else {
        None
    }
}

/// The particles a run lost (thread-safe).
#[derive(Default)]
pub(super) struct LostParticles {
    pub(super) count: std::sync::atomic::AtomicUsize,
    pub(super) collected: Mutex<Vec<crate::util::lost_particle::LostParticle>>,
}

impl LostParticles {
    pub(super) fn count(&self) -> usize {
        self.count.load(Relaxed)
    }

    pub(super) fn into_collected(self) -> Vec<crate::util::lost_particle::LostParticle> {
        self.collected
            .into_inner()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// What the histories of a run read, and the statistics they fill.
pub(super) struct HistorySetup<'a> {
    model: &'a Model,
    run: &'a RunRequest<'a>,
    data: &'a RunData<'a>,
    lost: &'a LostParticles,
    pub(super) tallies: Vec<&'a Tally>,
    /// Each rayon thread's statistics, kept from one chunk to the next so
    /// they are allocated once per run. The mutex is never contended (each
    /// thread always locks its own slot); `parking_lot::Mutex` cuts the
    /// uncontended lock+unlock from ~30 ns to ~5 ns.
    pub(super) workers: Vec<WelfordSlot>,
    /// Histories begun, one counter per rayon thread for the heartbeat to
    /// sum. Each on its own cache line, as the Welford slots are: one
    /// counter shared by every thread was written at every history, and on
    /// a processor of two core complexes that line crossed between them each
    /// time, which cost several percent of short (photon) histories.
    pub(super) histories_begun: Arc<Vec<CachePadded<AtomicU64>>>,
    majorant: Option<Arc<dyn yamc_materials::Majorant>>,
    photon_majorant: Option<Arc<dyn yamc_materials::Majorant>>,
    /// Per-cell mean chord lengths for the Woodcock hybrid dispatch
    /// (cells-per-mean-free-path decision), from each cell's region bounding
    /// box; an unbounded cell yields infinity, which always surface-tracks
    /// it. Empty in the other modes, which never read it.
    cell_mean_chords: Vec<f64>,
    /// Per-tally eligibility for true track-length scoring along Woodcock
    /// flight segments; all-false under surface tracking, which never
    /// consults it.
    woodcock_tl_mesh_eligible: Vec<bool>,
    /// Weight-window maps borrowed for the run (empty if none).
    weight_windows: Vec<&'a WeightWindowBounds>,
    /// A shutdown dose run's windows per configuration, `[neutron walks,
    /// photon walks]`.
    dose_walk_windows: Vec<[Vec<&'a WeightWindowBounds>; 2]>,
    /// Per-voxel counters of what each window does, when the run asked for
    /// them.
    window_maps: Vec<crate::ww_maps::WeightWindowMapAccumulator>,
    /// Flattened per-(nuclide, MT) inelastic kinematics tables, built lazily
    /// on first use and shared across threads. Its keys are nuclide
    /// addresses, so it is deliberately scoped to one run: it is dropped with
    /// this setup, well before the nuclide data it was filled from.
    inelastic_flat_cache: InelasticFlatCache,
    surface_scoring: Option<crate::transport::SurfaceScoring>,
    /// Whole recorded histories to replay, when that is the model's source.
    replay: Option<Arc<SurfaceSource>>,
    photon_aim: Option<Arc<ScatterAimSetup>>,
    neutron_aim: Option<Arc<ScatterAimSetup>>,
    source_selector: SourceSelector,
    #[cfg(feature = "debug_diagnostics")]
    pub(super) walks: AtomicU64,
}

impl<'a> HistorySetup<'a> {
    pub(super) fn new(
        model: &'a Model,
        run: &'a RunRequest<'a>,
        data: &'a RunData<'a>,
        lost: &'a LostParticles,
        pool: Option<&rayon::ThreadPool>,
    ) -> Result<Self, String> {
        let tallies: Vec<&Tally> = model.tallies.iter().map(Arc::as_ref).collect();
        let n_threads = pool.map_or_else(rayon::current_num_threads, |p| p.current_num_threads());
        // A run keeping weight-window maps also traces where its scores come
        // from: the window bin in which each scoring track's weight was last
        // raised by roulette (see `yamc_tallies::origins`). A pass estimating
        // importances uses the particles' ledger entries for its own.
        let weight_windows = model.weight_windows();
        let traces_origins = run.settings.weight_window_maps
            && model.importance_estimation.is_none()
            && !weight_windows.is_empty();
        let workers = model.statistics_workers(run, data, &tallies, traces_origins, n_threads)?;

        // Pure Woodcock requires a majorant that bounds Σ_t along the entire
        // flight path (see `build_majorant`); the photon majorant covers the
        // photon channel when photons can appear.
        // With replica weights the neutron majorant also bounds every
        // replica's total, so delta tracking's virtual-collision factors stay
        // positive (`ReplicaContext::majorant`).
        let majorant = match (model.build_majorant(), data.replica.as_ref()) {
            (Some(m), Some(r)) => Some(r.majorant(m)),
            (m, _) => m,
        };
        let photon_majorant = model.build_photon_majorant();
        let cell_mean_chords = if model.tracking_mode == TrackingMode::Hybrid {
            model
                .geometry
                .cells()
                .iter()
                .map(|c| cell_mean_chord(&c.region.bounding_box()))
                .collect()
        } else {
            Vec::new()
        };
        let woodcock_tl_mesh_eligible = tallies
            .iter()
            .map(|t| {
                model.tracking_mode != TrackingMode::Surface
                    && crate::transport::woodcock_mesh_track_length_eligible(t)
            })
            .collect();
        let window_maps = if run.settings.weight_window_maps {
            window_map_accumulators(&weight_windows, traces_origins)
        } else {
            Vec::new()
        };
        let surface_scoring = crate::transport::SurfaceScoring::build(&model.geometry, &tallies)?;
        let dose = if_activation(data.dose.as_ref());
        let [photon_aim, neutron_aim] = model.scatter_aims(&tallies, &weight_windows, dose, pool);
        Ok(Self {
            model,
            run,
            data,
            lost,
            tallies,
            workers,
            histories_begun: Arc::new((0..n_threads).map(|_| CachePadded::default()).collect()),
            majorant,
            photon_majorant,
            cell_mean_chords,
            woodcock_tl_mesh_eligible,
            weight_windows,
            dose_walk_windows: dose.map(|d| d.walk_windows()).unwrap_or_default(),
            window_maps,
            inelastic_flat_cache: InelasticFlatCache::default(),
            surface_scoring,
            replay: model.recorded_source().cloned(),
            photon_aim,
            neutron_aim,
            // Built once for the whole run: with a many-source model (a
            // parametric plasma source is one ring source per mesh voxel per
            // reaction) rebuilding the strength table per history would cost
            // more than the transport.
            source_selector: SourceSelector::new(&model.sources),
            #[cfg(feature = "debug_diagnostics")]
            walks: AtomicU64::new(0),
        })
    }

    /// What each weight window did, when the run asked for its maps.
    pub(super) fn window_maps(&self) -> Vec<crate::ww_maps::WeightWindowMap> {
        self.window_maps
            .iter()
            .zip(&self.weight_windows)
            .map(|(acc, w)| acc.snapshot(w))
            .collect()
    }

    /// The histories of the run, ready to transport.
    pub(super) fn histories(&self) -> Histories<'_> {
        let scoring = self.scoring_ctx();
        // The same without tallies, for the walks of a shutdown dose run
        // that score nothing (its neutrons).
        let quiet = TransportCtx {
            tallies: &[],
            score_urr_xs: false,
            woodcock_tl_mesh_eligible: &[],
            surface_scoring: None,
            neutron_aim: None,
            ..scoring
        };
        let configurations = self
            .dose_walk_windows
            .iter()
            .map(|[neutron, photon]| {
                [
                    TransportCtx {
                        weight_windows: neutron,
                        ww_maps: None,
                        ..quiet
                    },
                    TransportCtx {
                        weight_windows: photon,
                        ww_maps: None,
                        ..scoring
                    },
                ]
            })
            .collect();
        let cell_source = if_activation(self.run.cell_source);
        Histories {
            setup: self,
            scoring,
            quiet,
            configurations,
            dose: self.data.dose.as_ref(),
            cell_source,
            birth_window: cell_source.and_then(|_| {
                self.weight_windows
                    .iter()
                    .copied()
                    .find(|w| w.particle == ParticleType::Photon)
            }),
        }
    }

    /// Read-only inputs shared by every walk that scores.
    fn scoring_ctx(&self) -> TransportCtx<'_> {
        let model = self.model;
        // The scalar form of survival biasing the hot loop consumes. Defaults
        // are placeholders when the technique is off (the bool gates all use).
        let survival = model.survival_biasing().copied().unwrap_or_default();
        TransportCtx {
            geometry: &model.geometry,
            photon_cutoff_energy: model.photon_cutoff_energy,
            transport_secondary_photons: model.transport_secondary_photons,
            use_decay_photons: model.use_decay_photons,
            free_gas_threshold: model.free_gas_threshold,
            survival_biasing: model.survival_biasing().is_some(),
            weight_cutoff: survival.weight_cutoff,
            weight_survive: survival.weight_survive,
            tallies: &self.tallies,
            score_urr_xs: self.tallies.iter().any(|t| t.reads_urr_xs()),
            woodcock_tl_mesh_eligible: &self.woodcock_tl_mesh_eligible,
            weight_windows: &self.weight_windows,
            ww_maps: (!self.window_maps.is_empty()).then_some(&self.window_maps[..]),
            // A replayed particle's copies each carry a share of its weight,
            // which counts against the windows as the whole.
            window_factor: self.replay.as_ref().map_or(1.0, |r| f64::from(r.replays())),
            transmutation_tallies: if_activation(self.run.transmutation.as_deref()),
            decay_photon_nuclide_data: &self.data.decay_photons,
            lost_particle_count: &self.lost.count,
            lost_particles_collected: &self.lost.collected,
            max_lost: model.max_lost_particles,
            debug: self.run.debug,
            inelastic_flat_cache: &self.inelastic_flat_cache,
            replica: self.data.replica.as_ref(),
            surface_scoring: self.surface_scoring.as_ref(),
            record_surfaces: &self.run.settings.record_surfaces,
            importance: model.importance_estimation.as_ref().map(|r| &r.bins),
            photon_aim: self.photon_aim.as_deref(),
            neutron_aim: self.neutron_aim.as_deref(),
            photon_sight_from_neighbours: !model.generation_pass,
        }
    }
}

/// A counter map for each of `windows`.
fn window_map_accumulators(
    windows: &[&WeightWindowBounds],
    traces_origins: bool,
) -> Vec<crate::ww_maps::WeightWindowMapAccumulator> {
    let mut offset = 0u32;
    windows
        .iter()
        .map(|w| {
            let acc = crate::ww_maps::WeightWindowMapAccumulator::new(w);
            let acc = if traces_origins {
                acc.with_origin_offset(offset)
            } else {
                acc
            };
            offset += (w.n_groups() * w.num_voxels()) as u32;
            acc
        })
        .collect()
}

/// What one worker thread carries from one history to the next: allocations
/// and caches, no physics.
pub(super) struct HistoryWorker<T> {
    pub(super) bank: ParticleBank,
    rng: FastRng,
    pub(super) tracker: T,
    /// The particles its histories stopped at the recorded surfaces.
    pub(super) recorded: Vec<(u64, RecordedParticle)>,
    neighbors: NeighborLists,
    photon_xs: yamc_materials::PhotonXsCache,
}

impl<T: Tracker> HistoryWorker<T> {
    pub(super) fn new(model: &Model, selection: HistorySelection) -> Self {
        Self {
            bank: ParticleBank::with_capacity(64).with_split_limits(model.split_limits),
            rng: FastRng::new(0),
            tracker: T::new_with_selection(selection),
            recorded: Vec::new(),
            neighbors: NeighborLists::new(model.geometry.num_cells()),
            photon_xs: yamc_materials::PhotonXsCache::default(),
        }
    }
}

/// Which history to run.
#[derive(Clone, Copy)]
pub(super) struct HistoryId {
    /// The chunk it runs in, for its tracks.
    pub(super) chunk: usize,
    /// Its place in the whole run, which alone fixes its random numbers.
    pub(super) global: u64,
    /// Its place in its chunk.
    pub(super) in_chunk: usize,
}

/// A history under way.
struct History<'h, T> {
    id: HistoryId,
    worker: &'h mut HistoryWorker<T>,
    stats: &'h mut WelfordWorkerState,
    /// Root of the history's collision-stream tree. The source particle
    /// transports on it; each banked secondary gets its OWN seed derived from
    /// it.
    seed: u32,
    /// The shutdown dose stage whose neutron the bank holds.
    stage: usize,
    /// Tracked histories only: the (id, generation) of the particle that
    /// banked each entry, kept parallel to the bank.
    lineage: Vec<Option<(u64, u32)>>,
    /// Particles popped so far.
    popped: usize,
}

/// The histories of a run: the setup they share and the contexts of their
/// walks.
pub(super) struct Histories<'a> {
    setup: &'a HistorySetup<'a>,
    /// For the walks that score.
    scoring: TransportCtx<'a>,
    /// For a shutdown dose run's neutrons, which score nothing.
    quiet: TransportCtx<'a>,
    /// A shutdown dose run with windows per configuration: per
    /// configuration, the contexts of its neutron walks (quiet, with the
    /// neutron window) and of its photon copies (the photon window).
    configurations: Vec<[TransportCtx<'a>; 2]>,
    dose: Option<&'a DoseSetup<'a>>,
    cell_source: Option<&'a CellDecaySource<'a>>,
    /// The photon window an R2S decay photon (a cell source's) meets where it
    /// is born.
    birth_window: Option<&'a WeightWindowBounds>,
}

impl<'a> Histories<'a> {
    fn dose(&self) -> Option<&'a DoseSetup<'a>> {
        if_activation(self.dose)
    }

    fn cell_source(&self) -> Option<&'a CellDecaySource<'a>> {
        if_activation(self.cell_source)
    }

    fn transmutation(&self) -> Option<&'a TransmutationTallies> {
        if_activation(self.scoring.transmutation_tallies)
    }

    /// Whether the run has lost more particles than it may, and so stops at
    /// the end of its chunk.
    pub(super) fn too_many_lost(&self) -> bool {
        self.setup.lost.count() > self.setup.model.max_lost_particles
    }

    pub(super) fn lost_count(&self) -> usize {
        self.setup.lost.count()
    }

    /// Transport one source history to its end: its source particle and
    /// everything that descends from it.
    pub(super) fn run<T: Tracker>(&self, id: HistoryId, worker: &mut HistoryWorker<T>) {
        // Clear the bank for reuse (preserves capacity, avoids reallocation)
        worker.bank.clear();
        // The seed depends only on the history's place in the run, not on how
        // histories are grouped into chunks. The stride is shared with the
        // combine_results stream-overlap validation so they cannot drift.
        let base_seed = self.setup.run.settings.seed;
        worker.rng.reseed(
            base_seed.wrapping_add(
                id.global
                    .wrapping_mul(yamc_tallies::combine::PARTICLE_SEED_STRIDE),
            ),
        );
        // Keyed by the global index so the captured set is the same
        // regardless of chunking/thread scheduling.
        worker.tracker.start_history(id.chunk, id.global as usize);
        // The transmutation tally's per-replica sums keep even and odd
        // histories apart, for the Monte Carlo noise; a no-op without
        // replicas.
        if let Some(tallies) = self.transmutation() {
            tallies.begin_history(id.global);
        }

        // This rayon thread's slot, in the Welford pool and the heartbeat's
        // counters, locked for the whole history. No contention: each rayon
        // thread always touches the same slot.
        let thread_idx = rayon::current_thread_index().unwrap_or(0);
        self.setup.histories_begun[thread_idx].fetch_add(1, Relaxed);
        let mut stats = self.setup.workers[thread_idx].lock();
        let mut history = History {
            id,
            worker,
            stats: &mut stats,
            // Built by the shared `history_seed` -- the single definition of
            // per-history seeding, also used to build the GPU seed buffer --
            // so the CPU and GPU consume the identical 64-bit stream and
            // per-history diffing is bit-exact. Keyed on the base seed as
            // well as the global index, so re-running with a different `seed`
            // gives an independent collision realisation, not just a
            // re-sampled source.
            seed: yamc_rng::history_seed(base_seed, id.global),
            stage: 0,
            lineage: Vec::new(),
            popped: 0,
        };
        match &self.setup.replay {
            Some(recording) => self.replay(&mut history, recording),
            None => self.bank_source(&mut history),
        }
        loop {
            while let Some(particle) = history.worker.bank.pop_particle() {
                self.walk(&mut history, particle);
            }
            if !self.bank_next_stage(&mut history) {
                break;
            }
        }

        let popped = history.popped as u64;
        worker.tracker.finish_history();
        worker.recorded.extend(
            worker
                .bank
                .recorded()
                .iter()
                .map(|p| (id.global, RecordedParticle::of(p))),
        );
        worker.bank.finish_history(popped);
        // No-op when no tally uses per-history Welford (zero-sized scratch ⇒
        // touched_bins empty).
        stats.finish_history();
        if let Some(tallies) = self.transmutation() {
            tallies.finish_history();
        }
    }

    /// Transport every particle one recorded history sent through the surface,
    /// each `replays` times, one after another. The streams are not those of
    /// the recording run's history of the same number and seed, which the
    /// particles' own past is made of.
    fn replay<T: Tracker>(&self, h: &mut History<T>, recording: &SurfaceSource) {
        let root = yamc_rng::secondary_seed(h.seed, REPLAY_STREAM);
        // A window generation's passes may ask for more histories than were
        // recorded, and go round again (see `Model::limited_to_recording`).
        let particles = recording.history(h.id.global % recording.source_particles());
        let copies = particles
            .iter()
            .flat_map(|p| std::iter::repeat_n(p, recording.replays() as usize));
        for (i, recorded) in copies.enumerate() {
            let mut particle = recorded.particle();
            particle.weight /= f64::from(recording.replays());
            h.worker
                .bank
                .add_next_source_particle(particle, yamc_rng::secondary_seed(root, i as u32));
            if h.worker.tracker.should_track() {
                h.lineage.push(None);
            }
            while let Some(particle) = h.worker.bank.pop_particle() {
                self.walk(h, particle);
            }
        }
    }

    /// Start the history with its source particle: a shutdown dose history's
    /// first irradiation stage's.
    fn bank_source<T: Tracker>(&self, h: &mut History<T>) {
        let model = self.setup.model;
        let rng = &mut h.worker.rng;
        let mut particle = match (self.cell_source(), self.dose()) {
            (Some(c), _) => c.sample(rng, &self.setup.data.cell_source_ids),
            (None, Some(d)) => d.source_particle(model, 0, rng),
            (None, None) => model.sample_source_with(&self.setup.source_selector, rng),
        };
        particle.alive = true;
        // Every replica starts at the source with the nominal's weight,
        // unless the source gave it the replicas' own.
        if let Some(r) = self.scoring.replica
            && particle.replica.is_none()
        {
            particle.replica = Some(r.source_state());
        }
        match if_activation(self.birth_window) {
            // An R2S decay photon, emitted evenly over directions, is aimed
            // where it is born and meets its window there, as a shutdown dose
            // run's decay-photon copies are and do.
            Some(ww) => {
                let mut aim_rng = FastRng::new(yamc_rng::expand_seed(yamc_rng::secondary_seed(
                    h.seed,
                    crate::shutdown_dose::BIRTH_AIM,
                )));
                crate::transport::aim_even_emission(&self.scoring, &mut particle, &mut aim_rng);
                crate::shutdown_dose::check_at_birth(ww, particle, 1.0, h.seed, &mut h.worker.bank);
            }
            None => h.worker.bank.add_source_particle(particle, h.seed),
        }
        if h.worker.tracker.should_track() {
            h.lineage.resize(h.worker.bank.len(), None);
        }
    }

    /// Bank the source neutron of a shutdown dose history's next irradiation
    /// stage, on a stream of its own; `false` when the history is over. The
    /// stages run one after another.
    fn bank_next_stage<T: Tracker>(&self, h: &mut History<T>) -> bool {
        let Some(d) = self.dose() else { return false };
        h.stage += 1;
        if h.stage >= d.n_stages() {
            return false;
        }
        let seed = yamc_rng::secondary_seed(h.seed, u32::MAX - h.stage as u32);
        let rng = &mut h.worker.rng;
        rng.reseed(yamc_rng::expand_seed(seed));
        let mut particle = d.source_particle(self.setup.model, h.stage, rng);
        particle.alive = true;
        if let Some(r) = self.scoring.replica {
            particle.replica = Some(r.source_state());
        }
        h.worker.bank.add_source_particle(particle, seed);
        h.worker.bank.record_extra_lineages(1);
        if h.worker.tracker.should_track() {
            h.lineage.push(None);
        }
        true
    }

    /// Transport `particle`, just popped from the bank, banking whatever it
    /// makes.
    fn walk<T: Tracker>(&self, h: &mut History<T>, mut particle: Particle) {
        // Start this walk on ITS OWN stream. The seed came from the
        // particle's place in the history's emission tree, not from where the
        // parent's state happened to be when the walk was scheduled, so the
        // drain order does not select the physics and the GPU's in-thread
        // FIFO reproduces this LIFO stack's results. For the source particle
        // (always the first pop) this is the history's seed.
        let mut pcg_state = yamc_rng::expand_seed(h.worker.bank.walk_seed());
        h.popped += 1;
        #[cfg(feature = "debug_diagnostics")]
        self.setup.walks.fetch_add(1, Relaxed);
        // Last-resort ceiling on the per-history population.
        // Weight-window splitting is bounded by a per-history split budget
        // (`Model::split_limits`), which stops splitting while leaving
        // particles intact (weight conserved), so the bank drains well below
        // this ceiling. Reaching it means the history is not draining at all,
        // which in practice means a multiplying (near- or supercritical)
        // chain, so it ABORTS rather than breaking out: truncating here would
        // discard every still-queued particle's weight and bias every tally
        // low, silently. The fission-progeny path has its own, earlier and
        // better-diagnosed ceiling (FISSION_BANK_LIMIT_PER_HISTORY in
        // transport::fission); this one is the backstop for a chain that
        // grows too slowly to trip it.
        //
        // The allowance scales with the lineages: MAX_PARTICLES_PER_LINEAGE
        // particles that do not start a lineage for the source, each
        // weight-window split copy and each shutdown dose stage neutron and
        // decay-photon copy, pooled over the history, so one runaway lineage
        // can use it all. A copy carries a share of its parent's weight and
        // starts a chain like the source's, so a fixed ceiling refused
        // subcritical multiplying models under splitting windows as critical,
        // and shutdown dose histories with many views as not draining.
        // Without windows or a shutdown dose run it is the fixed ceiling;
        // with windows it is at most MAX_PARTICLES_PER_LINEAGE x (1 + the
        // split budget), so under splitting windows the fission-bank guard is
        // what stops a supercritical chain promptly.
        if h.worker.bank.past_drain_ceiling(h.popped) {
            panic!("{}", undrained(h.id.global, h.popped, &h.worker.bank));
        }

        // Tracked histories: who banked this particle.
        let parent = h
            .worker
            .tracker
            .should_track()
            .then(|| h.lineage.pop().flatten());

        // A shutdown dose run transports a decay photon as its copies, one
        // per view it scores in, each where its emitter decays there; other
        // photons without a class are not transported, as they would score
        // nothing (see `crate::shutdown_dose`).
        let unclassed = particle.decay_class == yamc_particle::NO_DECAY_CLASS;
        if let Some(d) = self.dose()
            && unclassed
            && particle.particle_type != ParticleType::Neutron
        {
            if let Some(emitter) = particle.parent_nuclide {
                self.bank_copies(d, h, &particle, emitter, parent);
            }
            return;
        }
        // A class-folded tally scores under the walk's class; a shutdown dose
        // run's neutrons score nothing at all.
        h.stats.class = particle.decay_class;
        // A decay photon's copy draws its flights from a stream of its own,
        // as it does its collisions, so the copies of one photon in several
        // views share every random number (common random numbers), and the
        // history's stream is left as it was.
        let mut copy_rng = (self.dose().is_some() && !unclassed).then(|| {
            FastRng::new(yamc_rng::expand_seed(yamc_rng::secondary_seed(
                h.worker.bank.walk_seed(),
                u32::MAX,
            )))
        });

        // Every walk opens its own track.
        let me = parent.map(|parent| self.record_birth(&mut h.worker.tracker, &particle, parent));

        let (base, factor) = self.walk_context(&particle);
        let factored;
        let ctx = if factor == 1.0 {
            base
        } else {
            factored = TransportCtx {
                window_factor: factor,
                ..*base
            };
            &factored
        };
        let HistoryWorker {
            bank,
            rng,
            tracker,
            neighbors,
            photon_xs,
            recorded: _,
        } = &mut *h.worker;
        let rng = copy_rng.as_mut().unwrap_or(rng);
        let walk = Walk {
            ctx,
            particle: &mut particle,
            rng,
            pcg: &mut pcg_state,
            tracker,
            neighbors,
            bank,
            particle_idx: h.id.in_chunk,
            stats: h.stats,
            photon_xs,
        };
        match self.setup.model.tracking_mode {
            TrackingMode::Surface => transport_particle(walk),
            // The photon majorant is Some whenever transport_secondary_photons
            // is on, and the chords are only read in hybrid mode.
            mode @ (TrackingMode::Woodcock | TrackingMode::Hybrid) => transport_particle_woodcock(
                walk,
                self.setup
                    .majorant
                    .as_deref()
                    .expect("Woodcock majorant must be built for tracking_mode=Woodcock/Hybrid"),
                self.setup.photon_majorant.as_deref(),
                &self.setup.cell_mean_chords,
                mode == TrackingMode::Hybrid,
            ),
        }
        // Whatever this walk banked descends from it.
        if let Some(me) = me {
            h.lineage.resize(h.worker.bank.len(), Some(me));
        }
    }

    /// The context `particle` walks in, and what its weight counts for
    /// against the windows and on an importance pass's ledger: its class's
    /// factor, for a shutdown dose run's copy.
    fn walk_context(&self, particle: &Particle) -> (&TransportCtx<'a>, f64) {
        let Some(d) = self.dose() else {
            return (&self.scoring, 1.0);
        };
        let classed = particle.decay_class != yamc_particle::NO_DECAY_CLASS;
        let base = if !self.configurations.is_empty() {
            &self.configurations[particle.configuration as usize][usize::from(classed)]
        } else if classed {
            &self.scoring
        } else {
            &self.quiet
        };
        let factor = if classed {
            d.factor(particle.decay_class)
        } else {
            1.0
        };
        (base, factor)
    }

    /// Bank a shutdown dose run's copies of the decay photon `photon`.
    fn bank_copies<T: Tracker>(
        &self,
        dose: &DoseSetup<'_>,
        h: &mut History<T>,
        photon: &Particle,
        emitter: yamc_nuclide::nuclide_registry::NuclideId,
        parent: Option<Option<(u64, u32)>>,
    ) {
        // With windows, each copy is aimed where it is born as its view's
        // photon walks aim an even emission.
        let mut aim_at_birth = |copy: &mut Particle, to: usize, rng: &mut FastRng| {
            crate::transport::aim_even_emission(&self.configurations[to][1], copy, rng)
        };
        let aim: Option<crate::shutdown_dose::AimAtBirth<'_>> =
            (!self.configurations.is_empty()).then_some(&mut aim_at_birth);
        dose.emit_copies(
            &self.setup.model.geometry,
            photon,
            emitter,
            h.stage,
            h.worker.bank.walk_seed(),
            &mut h.worker.bank,
            h.stats.importance.as_deref_mut(),
            aim,
        );
        if let Some(p) = parent {
            h.lineage.resize(h.worker.bank.len(), p);
        }
    }

    /// Open `particle`'s track; the (id, generation) its secondaries descend
    /// from. A source particle, without a `parent`, is generation 0.
    fn record_birth<T: Tracker>(
        &self,
        tracker: &mut T,
        particle: &Particle,
        parent: Option<(u64, u32)>,
    ) -> (u64, u32) {
        let geometry = &self.setup.model.geometry;
        let id = tracker.next_particle_id();
        let generation = parent.map_or(0, |(_, g)| g + 1);
        let cell = geometry
            .find_cell_index_along_in(
                particle.position.into(),
                particle.direction,
                particle.configuration as usize,
            )
            .and_then(|i| geometry.cells()[i].cell_id);
        tracker.record_birth(
            id,
            parent.map(|(pid, _)| pid),
            generation,
            particle.particle_type,
            particle.position,
            particle.direction,
            particle.energy,
            particle.weight,
            cell,
            particle.birth_mt,
        );
        (id, generation)
    }
}

/// What a history that does not drain stops the run with, `popped` particles
/// in.
#[cold]
fn undrained(history: u64, popped: usize, bank: &ParticleBank) -> String {
    let copies = bank.ww_splits();
    let lineages = bank.extra_lineages();
    // The particle just popped is not transported.
    let transported = popped - 1;
    let queued = bank.len() + 1;
    let progeny = bank.fission_progeny();
    // Name the cause only when fission actually accounts for the population. A
    // trace-fissile model that fails to drain for some other reason gets the
    // bare count instead of a wrong diagnosis.
    let mut diagnosis = if progeny * 4 >= popped {
        format!(
            " {progeny} fission neutrons were produced along the way, so this geometry is at or \
             above critical; yamc does fixed-source transport only and has no \
             criticality/eigenvalue mode."
        )
    } else if progeny > 0 {
        format!(" {progeny} of them were fission neutrons.")
    } else {
        String::new()
    };
    if copies > 0 {
        diagnosis += &format!(" The weight windows made {copies} split copies in this history.");
    }
    if lineages > 0 {
        diagnosis += &format!(
            " The shutdown dose run started {lineages} more lineages in this history (a source \
             neutron per later irradiation stage, and a copy of each decay photon per view it \
             scores in)."
        );
    }
    format!(
        "Source history {history} did not drain: {transported} particles transported with \
         {queued} still queued.{diagnosis} The run stops here rather than truncating the \
         history, because dropping the queued particles would destroy their weight and bias \
         every tally low without saying so."
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::{BoundaryType, HalfspaceType, Region, Surface};
    use crate::geometry::cell::Cell;
    use yamc_source::distribution::angular::AngularDistribution;
    use yamc_source::distribution::energy::Discrete;
    use yamc_source::distribution::spatial::Point;
    use yamc_source::source::{Source, SourceEnergyDistribution};

    /// A void sphere of radius 10 with a source 5 from its centre, so a
    /// history's flux is the length of its one flight, from 5 to 15.
    fn off_centre_void() -> Model {
        let sphere = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            10.0,
            Some(1),
            Some(BoundaryType::Vacuum),
        ));
        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
        let source = Source {
            space: SourceSpatialDistribution::Point(Point::new([5.0, 0.0, 0.0])),
            angle: AngularDistribution::Isotropic,
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![1e6], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        };
        let mut flux = Tally::new();
        flux.scores = vec![yamc_tallies::score::Score::Flux(
            yamc_tallies::score::FluxScore,
        )];
        Model::new(
            Geometry::new(vec![Cell::new(Some(1), region, None, None)], vec![]).unwrap(),
            vec![ParticleSource::Neutron(source)],
            vec![Arc::new(flux)],
        )
    }

    /// The flux of history `global` alone, and what its track recorded, after
    /// the histories `before` on the same worker.
    fn flux_of(model: &mut Model, global: u64, before: std::ops::Range<u64>) -> (f64, u64) {
        let settings = TransportSettings::default();
        let (run, _) = RunRequest::new(model, &settings, None, None).unwrap();
        let data = model.load_run_data(&run, true).unwrap();
        let lost = LostParticles::default();
        let setup = HistorySetup::new(model, &run, &data, &lost, None).unwrap();
        let histories = setup.histories();
        let mut worker = HistoryWorker::<RealTracker>::new(model, HistorySelection::All);
        let id = |global| HistoryId {
            chunk: 0,
            global,
            in_chunk: 0,
        };
        let sum = |setup: &HistorySetup| {
            let stats = setup.workers[0].lock();
            let agg = &stats.tallies[0].agg;
            (agg.mean * agg.n as f64, agg.n)
        };
        for g in before.clone() {
            histories.run(id(g), &mut worker);
        }
        let (flux_before, n_before) = sum(&setup);
        assert_eq!(n_before, before.count() as u64);
        histories.run(id(global), &mut worker);
        let (flux, _) = sum(&setup);
        assert_eq!(lost.count(), 0);
        let last = worker.tracker.into_storage().tracks.pop().unwrap();
        (flux - flux_before, last.history as u64)
    }

    #[test]
    fn a_history_is_its_own_whatever_ran_before_it() {
        let mut model = off_centre_void();
        let (alone, history) = flux_of(&mut model, 41, 0..0);
        assert_eq!(history, 41);
        assert!((5.0..=15.0).contains(&alone), "{alone}");
        let (after_others, _) = flux_of(&mut model, 41, 0..17);
        assert!((alone - after_others).abs() < 1e-9);
        let (other, _) = flux_of(&mut model, 42, 0..0);
        assert!((alone - other).abs() > 1e-9);
    }

    #[test]
    fn a_history_that_does_not_drain_names_its_cause() {
        let mut bank = ParticleBank::with_capacity(4);
        let plain = undrained(7, 11, &bank);
        assert!(plain.contains("Source history 7 did not drain: 10 particles transported with 1"));
        assert!(!plain.contains("shutdown dose"));
        bank.record_extra_lineages(3);
        assert!(undrained(7, 11, &bank).contains("started 3 more lineages"));
    }
}
