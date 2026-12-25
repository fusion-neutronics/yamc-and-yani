use crate::geometry::backend::GeometryKind;
use crate::geometry::neighbor_lists::NeighborLists;
use crate::geometry::Geometry;
use crate::mpi_context::MpiContext;
use crate::track::{HistorySelection, NoOpTracker, RealTracker, TrackStorage, Tracker};
use crate::util::fast_rng::FastRng;
use crate::variance_reduction::{SurvivalBiasing, VarianceReduction};
use crossbeam_utils::CachePadded;
use rand::RngExt;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::{IsTerminal, Write};
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::sync::Mutex;
use yamc_nuclide::config::ChainUse;
use yamc_physics::gpu::flat::inelastic_flat::InelasticFlatCache;
use yamc_physics::util::bank::{ParticleBank, SplitLimits, WeightWindowCounts};
use yamc_source::distribution::mesh::{SourceDomain, DOMAIN_CHECK_TRIES, MAX_DOMAIN_TRIES};

/// Source particles [`Model::check_source_in_geometry`] samples before a run.
const SOURCE_SITE_CHECKS: usize = 1000;
/// Points tested for overlapping cells before transport, over every cell's box.
const OVERLAP_CHECKS: u64 = 1_000_000;

use yamc_source::source::{ParticleSource, SourceSelector, SourceSpatialDistribution};
use yamc_tallies::tally::Tally;
use yani_transmute::TransmutationTallies;

// Re-export the model-configuration enums (moved to `crate::options`) so that
// `yamc::model::Verbose` / `yamc::model::TrackingMode` keep resolving for
// external crates (e.g. yamc-python).
pub use crate::options::{TrackingMode, Verbose};

// Transport / collision free functions (moved to `crate::transport`).
// `run_internal` calls into these (tests import `handle_photon_collision`
// directly inside the `tests` module).
use crate::transport::{
    cell_mean_chord, transport_particle, transport_particle_woodcock, TransportCtx,
};

// Debug-instrumentation cluster (statics + dual-cfg helpers) moved to
// `crate::transport::debug`. The only call sites left in `model.rs` are the
// batch-summary counters, read inside a `#[cfg(feature = "debug_runtime")]`
// block; gate the import to match so the default build stays warning-free.
#[cfg(feature = "debug_runtime")]
use crate::transport::debug::{get_debug_counters, get_elastic_scatter_count};

/// Why a run other than the shutdown dose refuses a model that carries
/// windows made for a schedule.
pub(crate) const DOSE_WINDOWS_ELSEWHERE: &str = "the model carries weight windows made for a \
    shutdown dose schedule (DecayPhotonWeightWindows): only yamc.simulate_decay_photons runs \
    under them, as a decay photon's weight counts against them for its radionuclide's time \
    corrections over that schedule. For one model over a schedule, \
    simulate_decay_photons(model, schedule, tallies) gives every step's dose directly; for this \
    run, take them off (model.variance_reduction).";

/// One rayon thread's Welford accumulators, on its own cache line so the
/// lock and counts each thread writes at every history share no line with
/// another thread's.
type WelfordSlot = CachePadded<parking_lot::Mutex<yamc_tallies::welford::WelfordWorkerState>>;

/// Per-batch and per-event diagnostic counters for photon transport debugging.
/// Implementation lives in `yamc-physics` so the photon-secondary samplers
/// (bremsstrahlung, N1S) can write into the same counters that this engine
/// reads at batch boundaries. Compiled away when `debug_diagnostics` is off.
#[cfg(feature = "debug_diagnostics")]
pub use yamc_physics::photon_diag;

/// Mutex serialising photon / TTB global-state setup.
///
/// The global TTB energy grids go through a LINEAR → LOG conversion during
/// `model.simulate_transport()`. When cargo test runs multiple model tests in parallel they
/// would race on that shared state.  Holding this lock for the entire
/// material-prep + grid-conversion section prevents the race.
static PHOTON_INIT_LOCK: std::sync::LazyLock<Mutex<()>> =
    std::sync::LazyLock::new(|| Mutex::new(()));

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

/// How charged-particle (electron) energy from photon interactions is handled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ElectronTreatment {
    /// Thick-target bremsstrahlung: secondary photons are produced from the
    /// electron slowing-down spectrum.
    #[default]
    Ttb,
    /// Local energy deposition: charged-particle energy is deposited at the
    /// interaction site; no bremsstrahlung photons are produced.
    Local,
}

impl ElectronTreatment {
    /// Whether thick-target bremsstrahlung is enabled.
    pub fn ttb(self) -> bool {
        matches!(self, ElectronTreatment::Ttb)
    }

    /// The lowercase string form (`"ttb"` or `"local"`).
    pub fn as_str(self) -> &'static str {
        match self {
            ElectronTreatment::Ttb => "ttb",
            ElectronTreatment::Local => "local",
        }
    }
}

impl std::str::FromStr for ElectronTreatment {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "ttb" => Ok(ElectronTreatment::Ttb),
            "local" => Ok(ElectronTreatment::Local),
            other => Err(format!(
                "invalid electron_treatment {other:?}; expected \"ttb\" or \"local\""
            )),
        }
    }
}

/// `serde` default for boolean fields that default to `true` (e.g.
/// [`Model::gpu_fission_bank`]), so an older serialized model without the field
/// deserializes to the enabled state rather than `false`.
fn default_true() -> bool {
    true
}

/// Per-run execution settings for [`Model::simulate_transport`] and the other
/// run entry points ([`Model::run_with_tracking`], [`Model::transmute`], the
/// GPU dispatch).
///
/// These are properties of one *execution* -- how many histories to sample,
/// from which RNG stream, with what parallelism and time budget -- not of the
/// model. Two runs of the same model with different settings estimate the same
/// quantities (only the statistics differ) and are poolable via
/// `combine_results`; the model fingerprint accordingly never includes them.
#[derive(Debug, Clone, PartialEq)]
pub struct TransportSettings {
    /// Particle-history budget for the run, or `None` for no particle cap.
    /// When `Some(n)` the runtime internally chunks `n` into
    /// `particles_per_chunk` slices for rayon parallelism; chunking is just a
    /// progress-reporting convenience (every tally uses per-history Welford so
    /// the chunk shape doesn't affect statistics). When `None` the run has no
    /// particle limit and continues until another stop condition trips
    /// (`max_runtime` or `convergence_targets`); it is the caller's job to set
    /// one, or the run never ends. Default: `Some(1000)`.
    pub total_particles: Option<usize>,
    /// Base RNG seed. It fully determines the run: BOTH per-history streams
    /// derive from it, the source-sampling `FastRng` (via the shared
    /// `PARTICLE_SEED_STRIDE`) and the collision-physics PCG (via
    /// [`yamc_rng::history_seed`], the single definition shared
    /// with the GPU seed buffer). Two runs differing only in `seed` are
    /// therefore independent realisations of the whole simulation, so their
    /// spread is a valid run-to-run error estimate. Give each run a distinct
    /// seed when accumulating statistics across runs with `combine_results`.
    /// Default: 1.
    pub seed: u64,
    /// Worker threads for CPU transport; `None` uses all available cores.
    /// Ignored by the GPU dispatch. Default: None.
    pub threads: Option<usize>,
    /// Optional wall-time budget in seconds. When set, the transport loop stops
    /// at the first chunk checkpoint where elapsed wall time has reached this
    /// budget, then finalizes tallies normally so the results carry valid
    /// statistics and FOM. Composes with the other stop conditions: the run
    /// ends at the first of {`total_particles` exhausted, all
    /// `convergence_targets` met, `max_runtime` elapsed}. Under MPI
    /// (`mpi_size > 1`) the stop is COLLECTIVE (each rank checks its own
    /// elapsed time; an OR-reduce agrees one global stop bit so ranks break
    /// together), as is the convergence early-stop, which gathers the per-tally
    /// moments to root, folds them and broadcasts one decision bit.
    /// Default: None.
    pub max_runtime: Option<f64>,
    /// Nuclear-data uncertainty on every tally, by correlated replica weights
    /// (see [`TransportDataUncertainty`]). `None` runs exactly as before.
    /// Default: None.
    pub data_uncertainty: Option<TransportDataUncertainty>,
    /// The statistical checks every scored tally bin must pass before a run
    /// with no stop condition (no `total_particles`, `max_runtime` or
    /// convergence targets) ends. Ignored when any of those is set.
    /// Default: [`yamc_tallies::ConvergenceLevel::Standard`].
    pub convergence: yamc_tallies::ConvergenceLevel,
    /// Keep per-voxel maps of what the weight windows did (see
    /// [`crate::ww_maps`]), read back from [`Model::last_weight_window_maps`].
    /// Ignored without weight windows. Default: false.
    pub weight_window_maps: bool,
}

/// Nuclear-data uncertainty for one transport run.
///
/// Each history carries `replicas` weight ratios, one per draw of the
/// evaluations' cross-section covariance from the counter streams seeded by
/// `seed`, and every tally keeps per-replica sums beside its nominal ones. The
/// nominal tally is unchanged, bit for bit; the nuclear-data standard
/// deviation and the replica mean come from the sums (see
/// `yamc_tallies::TallyResult::nuclear_data_standard_deviation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TransportDataUncertainty {
    pub seed: u64,
    pub replicas: usize,
}

impl Default for TransportSettings {
    fn default() -> Self {
        TransportSettings {
            total_particles: Some(1000),
            seed: 1,
            threads: None,
            max_runtime: None,
            data_uncertainty: None,
            convergence: Default::default(),
            weight_window_maps: false,
        }
    }
}

/// Model is what gets serialized by `Model.to_json()` / `Model.from_json()` /
/// `model.to_html()`. Run-time results (timing stats, lost-particle
/// diagnostics) are skipped -- a Model on disk is a *specification*,
/// not a *result*. Per-run execution parameters (particle count, seed,
/// threads, time budget) are not part of the model at all -- they are
/// supplied per call via [`TransportSettings`].
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct Model {
    pub geometry: GeometryKind,
    pub sources: Vec<ParticleSource>,
    /// Free-gas threshold multiplier for elastic scattering. Default: 400.0
    pub free_gas_threshold: f64,
    /// Whether to transport secondary photons produced by neutron
    /// interactions (coupled neutron->photon). A photon *source* always
    /// transports photons regardless of this flag -- use [`Model::has_photons`]
    /// to ask "will any photons be in flight?". Default: false
    pub transport_secondary_photons: bool,
    /// Whether the GPU transport uses a device FISSION PARTICLE BANK to follow
    /// the true fission chain instead of the legacy
    /// `weight *= nu_bar` + weight-cap terminator. When enabled the GPU
    /// stochastically rounds nu_bar to an integer N at each fission, continues
    /// one progeny, and banks the other N-1 to transport in subsequent
    /// generations -- the GPU twin of the CPU `sample_fission_neutrons` chain.
    /// Has NO effect on the CPU path (which always banks) and NO effect on a
    /// model with no fissile material (the fission branch is never entered, so
    /// the run is byte-identical regardless). Default: true.
    #[serde(default = "default_true")]
    pub gpu_fission_bank: bool,
    /// Energy cutoff for photons in eV. Default: 1000.0
    pub photon_cutoff_energy: f64,
    /// How electron energy from photon interactions is handled. Default: Ttb.
    pub electron_treatment: ElectronTreatment,
    /// Maximum lost particles before aborting. Default: 10
    pub max_lost_particles: usize,
    /// Hard cap on transport steps per particle on the GPU path.
    /// CPU transport terminates particles naturally (absorption /
    /// leakage / lost-particle diagnostics) and ignores this; the
    /// GPU kernel needs an explicit cap because it has no concept of
    /// "lost". Default: 100000.
    ///
    /// The default is deliberately high so the GPU matches the CPU's
    /// run-to-completion behaviour even for strong, near-pure
    /// scatterers (e.g. a pure-H2 sphere, where a 14 MeV neutron can
    /// undergo many hundreds of elastic collisions before leaking).
    /// A 1000-step cap silently truncated those histories on the GPU
    /// (~10% integral-flux deficit on H2) while the CPU ran them to
    /// completion. The loop exits as soon as a particle is absorbed or
    /// leaks, so the high cap is free for fast-escaping problems and
    /// only costs work the CPU also does for genuine moderators.
    ///
    /// A cap that binds is an error, not a warning: a GPU launch in which
    /// any history was still transporting at the cap fails the run with
    /// `GpuDispatchError::HistoriesTruncated` (with the `gpu` feature),
    /// because the under-counted flux it would return is not a valid
    /// answer. Raise the cap or run on the CPU.
    pub gpu_max_steps_per_particle: u32,
    /// Whether to use decay photons (N1S method). Default: false
    pub use_decay_photons: bool,
    /// Particle-transport tracking algorithm. Default:
    /// [`TrackingMode::Surface`] (standard distance-to-nearest-boundary).
    /// [`TrackingMode::Woodcock`] is pure delta tracking (best on dense,
    /// void-free models); [`TrackingMode::Hybrid`] is delta tracking with
    /// an automatic surface fallback in voids/low-density cells. See
    /// [`TrackingMode`] for which to pick.
    ///
    /// CPU only. The GPU kernels always surface-track: a Woodcock or Hybrid
    /// request on the GPU prints a one-line notice to stderr at every
    /// verbosity and proceeds, since the surface-tracked flux is an unbiased
    /// estimate of the same quantity.
    #[serde(default)]
    pub tracking_mode: TrackingMode,
    /// Variance-reduction techniques applied during transport. Empty (the
    /// default) is fully analog. Techniques compose; multiplicity rules
    /// are validated at run start (at most one
    /// [`SurvivalBiasing`]
    /// entry). See [`crate::variance_reduction`].
    #[serde(default)]
    pub variance_reduction: Vec<VarianceReduction>,
    #[serde(skip_serializing_if = "crate::variance_reduction::skip_in_fingerprint")]
    pub tallies: Vec<Arc<Tally>>,
    /// Progress output level for `simulate_transport` (reported in source
    /// particles). Default: `Stream`. See [`Verbose`] for the levels.
    #[serde(default)]
    pub verbose: Verbose,
    #[serde(skip)]
    pub last_elapsed_secs: Option<f64>,
    #[serde(skip)]
    pub last_particles_per_second: Option<u64>,
    #[serde(skip)]
    pub last_data_load_secs: Option<f64>,
    #[serde(skip)]
    pub last_transport_secs: Option<f64>,
    /// Why the last CPU run stopped; `None` before a run, after a GPU run, and
    /// after a run that failed.
    #[serde(skip)]
    pub last_stop_reason: Option<StopReason>,
    /// How many histories the last run processed, tallied or not.
    #[serde(skip)]
    pub last_particles_run: usize,
    /// What the weight windows did in the last run; `None` when it had none.
    #[serde(skip)]
    pub last_weight_window_counts: Option<WeightWindowCounts>,
    /// How much of the geometry each weight window of the last run covered.
    #[serde(skip)]
    pub last_weight_window_coverage: Vec<crate::variance_reduction::WindowCoverage>,
    /// Scatter aiming's setup from the last run, reused by the next while it
    /// still fits (see [`crate::variance_reduction::ScatterAimCache`]).
    #[serde(skip)]
    pub scatter_aim_cache: crate::variance_reduction::ScatterAimCache,
    /// Per-voxel maps of what each weight window did in the last run, in the
    /// order of [`Model::weight_windows`]; empty unless the run asked for them
    /// with [`TransportSettings::weight_window_maps`].
    #[serde(skip)]
    pub last_weight_window_maps: Vec<crate::ww_maps::WeightWindowMap>,
    /// Estimate forward importances in the next run (see
    /// [`crate::forward_importance`]): window generation sets it on the
    /// copies of the model its passes run.
    #[serde(skip)]
    pub importance_estimation: Option<crate::forward_importance::ImportanceRequest>,
    /// The importances the last run estimated, when it estimated them.
    #[serde(skip)]
    pub last_importance: Option<yamc_tallies::importance::ImportanceTally>,
    /// Where the last run's scores came from, per tally and window bin, when
    /// it kept weight-window maps (see [`yamc_tallies::origins`]); the
    /// origins number the bins of the run's windows one after another.
    #[serde(skip)]
    pub last_score_origins: Option<yamc_tallies::origins::OriginTally>,
    /// What the checks of the weight windows found in the last run, before
    /// transport and after it (see [`crate::ww_diagnose`]); empty without
    /// windows.
    #[serde(skip)]
    pub last_weight_window_findings: Vec<crate::ww_diagnose::Finding>,
    /// The model's tallies as the generation of its weight windows estimated
    /// them (the generation's `tally_estimates`): a run with windows compares
    /// its own tallies with them (`tally_disagrees_with_generation`, see
    /// [`crate::ww_diagnose::check_generation_agreement`]). Empty for windows
    /// not generated from importances.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub generation_tally_estimates: Vec<crate::ww_diagnose::TallyEstimate>,
    /// Whether this model runs one of a weight window generation's passes,
    /// whose photon scatters judge sight from their own voxel alone (see
    /// `TransportCtx::photon_sight_from_neighbours`).
    #[serde(skip)]
    pub generation_pass: bool,
    /// How far the weight windows may split one history: a density ramp's
    /// passes may split less than a run does (see [`DENSITY_RAMP_SPLIT_LIMITS`]).
    #[serde(skip)]
    pub split_limits: SplitLimits,
    #[serde(skip)]
    pub lost_particles: Vec<crate::util::lost_particle::LostParticle>,
    /// Precision-based stopping criteria. When non-empty, the transport loop
    /// stops at the first checkpoint where every convergence target is
    /// satisfied. Under MPI the check is collective: the per-tally moments are
    /// gathered to root, folded with Chen's exact parallel combine, evaluated
    /// once, and the single decision bit broadcast, so a borderline target
    /// cannot flip on summation order. Runtime config; not serialized.
    ///
    /// Honoured on the GPU as well. The GPU dispatch folds the same aggregate
    /// moments the CPU does, launch by launch, and evaluates the targets at
    /// each launch boundary with the CPU predicate (`convergence_targets_met`)
    /// on the rank-combined moments, so both backends stop on the same
    /// criterion. The GPU checks at launch boundaries rather than CPU
    /// checkpoints, so the particle count at the stop can differ.
    #[serde(skip)]
    pub convergence_targets: Vec<yamc_tallies::ConvergenceTarget>,
}

/// How an error names a material: by name, else by id, else by its slot.
pub(crate) fn material_label(material: &yamc_materials::material::Material, slot: usize) -> String {
    match (&material.name, material.get_material_id()) {
        (Some(name), _) => format!("material '{name}'"),
        (None, Some(id)) => format!("material {id}"),
        (None, None) => format!("material in slot {slot}"),
    }
}

impl Model {
    /// Whether a configured source emits neutrons.
    pub fn has_neutrons(&self) -> bool {
        self.sources
            .iter()
            .any(|source| source.particle_type() == yamc_particle::particle::ParticleType::Neutron)
    }

    /// True when photons will be in flight during the run -- either a
    /// source emits photons, or secondary-photon production is enabled.
    /// This (not the `transport_secondary_photons` flag alone) is what
    /// drives photon cross-section loading, so a pure photon source needs
    /// no flag. Mirrors the native auto-enable in `simulate_transport`.
    pub fn has_photons(&self) -> bool {
        self.transport_secondary_photons
            || self.use_decay_photons
            || self
                .sources
                .iter()
                .any(|s| s.particle_type() == yamc_particle::particle::ParticleType::Photon)
    }

    fn validate_particle_sources(
        &self,
        photons: bool,
        config: &yamc_nuclide::config::Config,
    ) -> Result<(), String> {
        let neutrons = self.has_neutrons();
        for (slot, material) in self.geometry.materials().iter().enumerate() {
            if neutrons && material.fast_xs.is_none() {
                let mut missing: Vec<&str> = material
                    .nuclides
                    .keys()
                    .filter(|name| {
                        !material.has_transport_data(name)
                            && material
                                .nuclide_data
                                .get(*name)
                                .and_then(|nuclide| nuclide.reload_source())
                                .is_none()
                            && config.get_cross_section(name).is_none()
                    })
                    .map(String::as_str)
                    .collect();
                missing.sort_unstable();
                if !missing.is_empty() {
                    return Err(format!(
                        "{}: {}",
                        material_label(material, slot),
                        config.missing_cross_sections(&missing)
                    ));
                }
            }
            if photons {
                let elements: std::collections::BTreeSet<String> = material
                    .nuclides
                    .keys()
                    .map(|name| yamc_element::element::element_symbol_from_nuclide(name))
                    .filter(|element| {
                        !material.photon_data_paths.contains_key(element)
                            && config.get_photon_cross_section(element).is_none()
                    })
                    .collect();
                if !elements.is_empty() {
                    let missing: Vec<&str> = elements.iter().map(String::as_str).collect();
                    return Err(format!(
                        "photon transport requested for {}: {}",
                        material_label(material, slot),
                        config.missing_photon_cross_sections(&missing)
                    ));
                }
            }
        }
        Ok(())
    }

    /// Resolve the model's actual sources for export without loading data.
    pub fn cross_section_sources(
        &self,
    ) -> Result<
        std::collections::BTreeMap<String, std::collections::BTreeMap<String, String>>,
        String,
    > {
        let config = yamc_nuclide::config::Config::global().clone();
        let neutrons = self.has_neutrons();
        let mut sources = std::collections::BTreeMap::from([
            ("neutron".to_string(), std::collections::BTreeMap::new()),
            ("photon".to_string(), std::collections::BTreeMap::new()),
        ]);
        let mut insert = |particle: &str, name: String, source: String| -> Result<(), String> {
            let selected = sources.get_mut(particle).expect("particle source group");
            if let Some(previous) = selected.get(&name)
                && previous != &source
            {
                return Err(format!(
                    "cannot export {particle} data for '{name}' from both '{previous}' and \
                     '{source}': one browser model needs one source per nuclide or element"
                ));
            }
            selected.insert(name, source);
            Ok(())
        };
        for material in self.geometry.materials() {
            if neutrons {
                for name in material.nuclides.keys() {
                    let source = material
                        .nuclide_data
                        .get(name)
                        .and_then(|nuclide| nuclide.reload_source())
                        .or_else(|| config.get_cross_section(name))
                        .ok_or_else(|| config.missing_cross_sections(&[name]))?;
                    insert("neutron", name.clone(), source)?;
                }
            }
            if self.has_photons() {
                let mut selected = (**material).clone();
                selected.ensure_photon_data_paths();
                for name in material.nuclides.keys() {
                    let element = yamc_element::element::element_symbol_from_nuclide(name);
                    let source = selected
                        .photon_data_paths
                        .get(&element)
                        .cloned()
                        .ok_or_else(|| config.missing_photon_cross_sections(&[&element]))?;
                    insert("photon", element, source)?;
                }
            }
        }
        Ok(sources)
    }

    /// Every nuclide name referenced by the model's materials, sorted and
    /// de-duplicated. This is what decides which `<Nuclide>.arrow/` section sets
    /// a run has to fetch.
    ///
    /// Reads the flat material store rather than walking cells, so it covers
    /// mesh-backed models as well as CSG.
    pub fn required_nuclides(&self) -> Vec<String> {
        let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for mat in self.geometry.materials() {
            names.extend(mat.nuclides.keys().cloned());
        }
        names.into_iter().collect()
    }

    /// The temperatures the model's materials load each nuclide at, keyed by
    /// nuclide.
    ///
    /// Labels are stripped of any `K`, as materials spell them. `None` means
    /// every temperature: some material holding the nuclide has no temperature
    /// set, and the loader then materialises every temperature the data
    /// carries. A nuclide two materials hold at two temperatures is loaded at
    /// both.
    ///
    /// The one answer to "which temperatures does this model read": the
    /// browser fetch ranges each nuclide's sections to it, and an exported
    /// page's embedded data is checked against it, so neither can disagree
    /// with the loads the page then makes.
    pub fn required_temperatures(
        &self,
    ) -> std::collections::BTreeMap<String, Option<std::collections::BTreeSet<String>>> {
        let mut wanted: std::collections::BTreeMap<
            String,
            Option<std::collections::BTreeSet<String>>,
        > = std::collections::BTreeMap::new();
        for material in self.geometry.materials() {
            let temperature = yamc_nuclide::temperature::strip_k(material.temperature());
            for nuclide in material.nuclides.keys() {
                let entry = wanted
                    .entry(nuclide.clone())
                    .or_insert_with(|| Some(std::collections::BTreeSet::new()));
                match entry {
                    None => {}
                    Some(_) if temperature.is_empty() => *entry = None,
                    Some(set) => {
                        set.insert(temperature.to_string());
                    }
                }
            }
        }
        wanted
    }

    /// The thermal scattering tables the model's materials use, each with the
    /// temperatures (in kelvin) of the materials that use it. Empty when no
    /// neutrons will be in flight.
    pub fn required_thermal_tables(&self) -> std::collections::BTreeMap<String, Vec<f64>> {
        let mut wanted: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
        if !self.has_neutrons() {
            return wanted;
        }
        for material in self.geometry.materials() {
            for (table, _) in material.s_alpha_beta() {
                let at = wanted.entry(table.clone()).or_default();
                if !at.contains(&material.temperature_k()) {
                    at.push(material.temperature_k());
                }
            }
        }
        wanted
    }

    /// Element symbols the model needs PHOTON data for, sorted and de-duplicated.
    /// Empty when no photons will be in flight, since photon data is only loaded
    /// when [`Self::has_photons`] holds.
    ///
    /// Photon data is per element (`Fe`, not `Fe56`).
    pub fn required_elements(&self) -> Vec<String> {
        if !self.has_photons() {
            return Vec::new();
        }
        let mut names: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        for mat in self.geometry.materials() {
            names.extend(
                mat.nuclides
                    .keys()
                    .map(|n| yamc_element::element::element_symbol_from_nuclide(n)),
            );
        }
        names.retain(|n| !n.is_empty());
        names.into_iter().collect()
    }

    /// Create a new Model with CSG geometry.
    pub fn new(geometry: Geometry, sources: Vec<ParticleSource>, tallies: Vec<Arc<Tally>>) -> Self {
        Model {
            geometry: GeometryKind::Csg(geometry),
            sources,
            free_gas_threshold: 400.0,
            transport_secondary_photons: false,
            gpu_fission_bank: true,
            photon_cutoff_energy: 1000.0,
            electron_treatment: ElectronTreatment::Ttb,
            max_lost_particles: 10,
            gpu_max_steps_per_particle: 100_000,
            use_decay_photons: false,
            tracking_mode: TrackingMode::default(),
            variance_reduction: Vec::new(),
            tallies,
            verbose: Verbose::default(),
            last_elapsed_secs: None,
            last_particles_per_second: None,
            last_data_load_secs: None,
            last_transport_secs: None,
            last_stop_reason: None,
            last_particles_run: 0,
            last_weight_window_counts: None,
            last_weight_window_coverage: Vec::new(),
            scatter_aim_cache: Default::default(),
            last_weight_window_maps: Vec::new(),
            importance_estimation: None,
            last_importance: None,
            last_score_origins: None,
            last_weight_window_findings: Vec::new(),
            generation_tally_estimates: Vec::new(),
            generation_pass: false,
            split_limits: SplitLimits::default(),
            lost_particles: Vec::new(),
            convergence_targets: Vec::new(),
        }
    }

    /// Create a new Model with mesh-based geometry.
    #[cfg(feature = "mesh")]
    pub fn new_with_mesh(
        mesh_geometry: crate::geometry::mesh::MeshGeometry,
        sources: Vec<ParticleSource>,
        tallies: Vec<Arc<Tally>>,
    ) -> Self {
        Model {
            geometry: GeometryKind::Mesh(Box::new(mesh_geometry)),
            sources,
            free_gas_threshold: 400.0,
            transport_secondary_photons: false,
            gpu_fission_bank: true,
            photon_cutoff_energy: 1000.0,
            electron_treatment: ElectronTreatment::Ttb,
            max_lost_particles: 10,
            gpu_max_steps_per_particle: 100_000,
            use_decay_photons: false,
            tracking_mode: TrackingMode::default(),
            variance_reduction: Vec::new(),
            tallies,
            verbose: Verbose::default(),
            last_elapsed_secs: None,
            last_particles_per_second: None,
            last_data_load_secs: None,
            last_transport_secs: None,
            last_stop_reason: None,
            last_particles_run: 0,
            last_weight_window_counts: None,
            last_weight_window_coverage: Vec::new(),
            scatter_aim_cache: Default::default(),
            last_weight_window_maps: Vec::new(),
            importance_estimation: None,
            last_importance: None,
            last_score_origins: None,
            last_weight_window_findings: Vec::new(),
            generation_tally_estimates: Vec::new(),
            generation_pass: false,
            split_limits: SplitLimits::default(),
            lost_particles: Vec::new(),
            convergence_targets: Vec::new(),
        }
    }

    /// The box a whole-model mesh geometry transports particles in, as
    /// `[xmin, ymin, zmin, xmax, ymax, zmax]`, or `None` for a CSG geometry
    /// (bodies included, whose host cells bound them).
    ///
    /// A mesh with a vacuum boundary (a `graveyard_offset` box or a
    /// `boundary:vacuum` group) keeps it and reports its bounding box. One
    /// without is closed at run start by a vacuum box 10 cm
    /// (`geometry::mesh::DEFAULT_GRAVEYARD_OFFSET`) outside the box holding
    /// both the mesh and the source sites `Self::source_sites` samples, so
    /// a source in front of a CAD part is inside the model; the box is
    /// reported here before it is added. That needs a void implicit
    /// complement: with a material there,
    /// where the box sits decides how much of that material surrounds the
    /// model, so the run is refused with an `Err` asking for an explicit
    /// `graveyard_offset`.
    pub fn mesh_transport_extent(&self) -> Result<Option<[f64; 6]>, String> {
        match &self.geometry {
            GeometryKind::Csg(_) => Ok(None),
            #[cfg(feature = "mesh")]
            GeometryKind::Mesh(mesh) => {
                if mesh.has_vacuum_boundary() {
                    Ok(Some(mesh.transport_extent()))
                } else if mesh.implicit_complement_has_material() {
                    Err("The mesh geometry has no vacuum boundary and its implicit \
                         complement is filled with a material, so nothing stops a particle \
                         in the complement. A vacuum box is only added automatically around \
                         a void complement: with a material there, where the box sits sets \
                         how much of that material surrounds the model and so changes the \
                         results. Pass graveyard_offset= to MeshGeometry to place one."
                        .to_string())
                } else {
                    Ok(Some(mesh.graveyard_box(
                        crate::geometry::mesh::DEFAULT_GRAVEYARD_OFFSET,
                        &self.source_site_positions(),
                    )))
                }
            }
        }
    }

    /// One message per mesh tally (regular or cylindrical mesh filter) that
    /// reaches outside [`Self::mesh_transport_extent`]: no particle gets
    /// there, so those voxels read zero. Empty for a CSG geometry or when
    /// the mesh geometry would be refused.
    pub fn mesh_tally_extent_warnings(&self) -> Vec<String> {
        let Ok(Some(ext)) = self.mesh_transport_extent() else {
            return Vec::new();
        };
        // Rounding in the box arithmetic must not warn on a tally mesh
        // drawn exactly on the boundary.
        let tol = 1e-9 * (1.0 + ext.iter().fold(0.0_f64, |m, v| m.max(v.abs())));
        let mut warnings = Vec::new();
        for (index, tally) in self.tallies.iter().enumerate() {
            for filter in &tally.filters {
                let yamc_tallies::filter::Filter::Mesh(mesh) = filter else {
                    continue;
                };
                let bb = mesh.bounding_box();
                let outside = (0..3).any(|k| bb[k] < ext[k] - tol || bb[k + 3] > ext[k + 3] + tol);
                if outside {
                    let name = tally
                        .name
                        .as_ref()
                        .map_or_else(|| format!("{index}"), |n| format!("'{n}'"));
                    warnings.push(format!(
                        "Tally {name}: its mesh, x [{:.4}, {:.4}] y [{:.4}, {:.4}] z [{:.4}, \
                         {:.4}] cm, extends beyond the vacuum boundary of the mesh geometry, \
                         x [{:.4}, {:.4}] y [{:.4}, {:.4}] z [{:.4}, {:.4}] cm. No particle \
                         reaches the voxels outside it, so they will read zero. Raise \
                         graveyard_offset on the MeshGeometry or shrink the tally mesh.",
                        bb[0],
                        bb[3],
                        bb[1],
                        bb[4],
                        bb[2],
                        bb[5],
                        ext[0],
                        ext[3],
                        ext[1],
                        ext[4],
                        ext[2],
                        ext[5]
                    ));
                }
            }
        }
        warnings
    }

    /// Close a whole-model mesh geometry that has no vacuum boundary with
    /// the vacuum box described in [`Self::mesh_transport_extent`], and say
    /// so (on `announce`, at the normal verbosity). Without it a particle in
    /// the implicit complement with nothing ahead would be lost.
    #[cfg_attr(not(feature = "mesh"), allow(unused_variables))]
    fn close_mesh_geometry(&mut self, announce: bool) -> Result<(), String> {
        #[cfg(feature = "mesh")]
        if matches!(&self.geometry, GeometryKind::Mesh(m) if !m.has_vacuum_boundary()) {
            self.mesh_transport_extent()?;
            let offset = crate::geometry::mesh::DEFAULT_GRAVEYARD_OFFSET;
            let sites = self.source_site_positions();
            if let GeometryKind::Mesh(mesh) = &mut self.geometry {
                let bb = mesh.add_graveyard(offset, &sites);
                if announce && self.verbose.summary {
                    println!(
                        "Mesh geometry has no vacuum boundary: added a vacuum box {offset} cm \
                         outside it and the source, x [{:.4}, {:.4}] y [{:.4}, {:.4}] \
                         z [{:.4}, {:.4}] cm. Pass graveyard_offset= to MeshGeometry to \
                         choose the margin.",
                        bb[0], bb[3], bb[1], bb[4], bb[2], bb[5]
                    );
                }
            }
        }
        Ok(())
    }

    /// The survival-biasing settings, if the technique is enabled. At
    /// most one entry is allowed in `variance_reduction` (validated at
    /// run start).
    pub fn survival_biasing(&self) -> Option<&SurvivalBiasing> {
        self.variance_reduction.iter().find_map(|vr| match vr {
            VarianceReduction::SurvivalBiasing(sb) => Some(sb),
            VarianceReduction::WeightWindowBounds(_) | VarianceReduction::DoseWindows(_) => None,
        })
    }

    /// The weight windows made for a shutdown dose schedule, if the model
    /// carries them (see [`VarianceReduction::DoseWindows`]).
    pub fn dose_windows(&self) -> Option<&crate::shutdown_dose_windows::DoseWindows> {
        self.variance_reduction.iter().find_map(|vr| match vr {
            VarianceReduction::DoseWindows(w) => Some(w.as_ref()),
            _ => None,
        })
    }

    /// All weight-window maps in `variance_reduction` (empty if none).
    /// Several are legal, for example one per particle type.
    pub fn weight_windows(&self) -> Vec<&crate::variance_reduction::WeightWindowBounds> {
        self.variance_reduction
            .iter()
            .filter_map(|vr| match vr {
                VarianceReduction::WeightWindowBounds(ww) => Some(ww.as_ref()),
                VarianceReduction::SurvivalBiasing(_) | VarianceReduction::DoseWindows(_) => None,
            })
            .collect()
    }

    /// Checks of the weight windows that need no transport, as findings (see
    /// [`crate::ww_diagnose`]): against 1,000 source particles sampled on a
    /// stream of their own (the transport's streams are untouched), windows far
    /// below or above the source weight where most source particles are born and
    /// energy bins that miss most source particles; and from the windows alone,
    /// a weight floor above some lower bounds, neighbouring voxels or energy
    /// groups whose windows differ by more than `max_split`, and bins without a
    /// window. Empty when there are no windows or nothing to say; `Err` with the
    /// message a run would refuse the model with.
    pub fn check_weight_windows(&self) -> Result<Vec<crate::ww_diagnose::Finding>, String> {
        if self.weight_windows().is_empty() {
            return Ok(Vec::new());
        }
        // Sampling a source that a run would refuse spins, then panics.
        self.validate_variance_reduction()?;
        self.validate_source_domains()?;
        Ok(self.checked_window_findings())
    }

    /// [`Self::check_weight_windows`] for a model a run has already validated.
    fn checked_window_findings(&self) -> Vec<crate::ww_diagnose::Finding> {
        let windows = self.weight_windows();
        if windows.is_empty() {
            return Vec::new();
        }
        let births: Vec<yamc_particle::particle::Particle> = if self.sources.is_empty() {
            Vec::new()
        } else {
            let mut rng = FastRng::new(0x5EED_3636);
            (0..1000).map(|_| self.sample_source(&mut rng)).collect()
        };
        let mut out = crate::ww_diagnose::check_windows(&windows, &births, Some(&self.geometry));
        out.extend(crate::ww_diagnose::particles_without_windows(
            &windows,
            &self.default_window_particles(),
        ));
        out
    }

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

    /// Sample a particle from the source(s), selecting by strength weight.
    pub fn sample_source<R: rand::Rng + ?Sized>(
        &self,
        rng: &mut R,
    ) -> yamc_particle::particle::Particle {
        if self.sources.len() == 1 {
            return self.sample_one(&self.sources[0], rng);
        }
        self.sample_source_with(&SourceSelector::new(&self.sources), rng)
    }

    /// Sample a particle using a [`SourceSelector`] built beforehand from
    /// this model's sources.
    ///
    /// Identical in every respect to [`Model::sample_source`] -- same RNG
    /// draws, same source for the same draw -- but the strength walk is a
    /// binary search instead of a scan, which is what makes a many-source
    /// model (a parametric plasma source is thousands of ring sources)
    /// sample in constant time per history. The selector must come from the
    /// same source list; a stale one picks the wrong source.
    pub fn sample_source_with<R: rand::Rng + ?Sized>(
        &self,
        selector: &SourceSelector,
        rng: &mut R,
    ) -> yamc_particle::particle::Particle {
        self.sample_from(&self.sources, selector, rng)
    }

    /// [`Model::sample_source_with`] over `sources` rather than the model's
    /// own (a shutdown dose pulse's, say), `selector` built from them.
    pub(crate) fn sample_from<R: rand::Rng + ?Sized>(
        &self,
        sources: &[ParticleSource],
        selector: &SourceSelector,
        rng: &mut R,
    ) -> yamc_particle::particle::Particle {
        if sources.len() == 1 {
            return self.sample_one(&sources[0], rng);
        }
        let threshold = rng.random::<f64>() * selector.total();
        self.sample_one(&sources[selector.index_for(threshold)], rng)
    }

    /// One particle from `source`, a mesh source limited to some cells or
    /// materials born only where this model's geometry has them.
    fn sample_one<R: rand::Rng + ?Sized>(
        &self,
        source: &ParticleSource,
        rng: &mut R,
    ) -> yamc_particle::particle::Particle {
        let SourceSpatialDistribution::Mesh(mesh) = &source.source().space else {
            return source.sample(rng);
        };
        let Some(domain) = mesh.domain() else {
            return source.sample(rng);
        };
        let position = mesh
            .sample_within(rng, |p| self.in_domain(domain, p))
            .unwrap_or_else(|bin| {
                panic!(
                    "mesh source element {bin}: no point in its cells or materials found in \
                     {MAX_DOMAIN_TRIES} draws (validate_source_domains should have refused it)"
                )
            });
        source.sample_at(position, rng)
    }

    /// Whether `p` lies in a cell `domain` names, or one filled with a
    /// material it names.
    fn in_domain(&self, domain: &SourceDomain, p: [f64; 3]) -> bool {
        let Some(c) = self.geometry.find_cell_index((p[0], p[1], p[2])) else {
            return false;
        };
        let cell = &self.geometry.cells()[c];
        match domain {
            SourceDomain::Cells(ids) => cell.cell_id.is_some_and(|id| ids.contains(&id)),
            SourceDomain::Materials(ids) => self
                .geometry
                .material_for(cell)
                .and_then(|m| m.get_material_id())
                .is_some_and(|id| ids.contains(&id)),
        }
    }

    /// Refuse a mesh source limited to cells or materials the geometry does
    /// not have, or with an emitting element holding none of them, whose
    /// strength could never be emitted.
    pub(crate) fn validate_source_domains(&self) -> Result<(), String> {
        let cells = self.geometry.cells();
        for (n, source) in self.sources.iter().enumerate() {
            let SourceSpatialDistribution::Mesh(mesh) = &source.source().space else {
                continue;
            };
            let Some(domain) = mesh.domain() else {
                continue;
            };
            let (kind, ids, known): (&str, &Vec<u32>, Vec<u32>) = match domain {
                SourceDomain::Cells(ids) => (
                    "cell",
                    ids,
                    cells.iter().filter_map(|c| c.cell_id).collect(),
                ),
                SourceDomain::Materials(ids) => (
                    "material",
                    ids,
                    cells
                        .iter()
                        .filter_map(|c| self.geometry.material_for(c)?.get_material_id())
                        .collect(),
                ),
            };
            if let Some(id) = ids.iter().find(|id| !known.contains(id)) {
                return Err(format!(
                    "source {n} is limited to {kind} id {id}, which no cell of the geometry \
                     has"
                ));
            }
            let mut rng = FastRng::new(0x5EED_D0A1);
            if let Some(bin) = mesh.unreachable_bin(&mut rng, |p| self.in_domain(domain, p)) {
                return Err(format!(
                    "source {n}: mesh element {bin} has a strength but no point in its \
                     {kind}s in {DOMAIN_CHECK_TRIES} draws, so it could never emit (or \
                     they fill less than about a millionth of it); give it no strength or \
                     include the {kind} it holds"
                ));
            }
        }
        Ok(())
    }

    /// Refuse a model whose source puts particles outside every cell, before
    /// any transport.
    ///
    /// A particle born outside the geometry is lost, so a source that misses
    /// the geometry used to run until `max_lost_particles` was exceeded and
    /// then stop with a message about vacuum boundaries. This samples
    /// [`SOURCE_SITE_CHECKS`] source particles by strength, as transport
    /// does, on a stream of their own (the transport's streams are
    /// untouched), and refuses the model when more of them land in no cell
    /// than `max_lost_particles` allows, naming the source, a site and the
    /// geometry's extent. A run of that many particles would have stopped
    /// on the same particles.
    pub(crate) fn check_source_in_geometry(&self) -> Result<(), String> {
        if self.sources.is_empty() {
            return Ok(());
        }
        // A mesh geometry counts every point outside its volumes as the
        // implicit complement, including points beyond its vacuum boundary,
        // so for a mesh a site outside the box it transports in (its vacuum
        // box, once `close_mesh_geometry` has added one) is outside too.
        // `None` for a CSG geometry, whose cells end at its vacuum surfaces.
        let mesh_box = self.mesh_transport_extent().ok().flatten();
        let beyond_box =
            |p: [f64; 3]| mesh_box.is_some_and(|e| (0..3).any(|i| p[i] < e[i] || p[i] > e[i + 3]));
        let mut outside = 0usize;
        let mut first: Option<(usize, [f64; 3])> = None;
        for (n, particle) in self.source_sites() {
            let [x, y, z] = particle.position;
            if beyond_box(particle.position)
                || self
                    .geometry
                    .find_cell_index_along((x, y, z), particle.direction)
                    .is_none()
            {
                outside += 1;
                first.get_or_insert((n, particle.position));
            }
        }
        let Some((n, [x, y, z])) = first else {
            return Ok(());
        };
        if outside <= self.max_lost_particles {
            return Ok(());
        }
        let bounds = mesh_box.or_else(|| {
            let bb = self.geometry.bounding_box();
            let [x0, y0, z0] = bb.lower_left;
            let [x1, y1, z1] = bb.upper_right;
            Some([x0, y0, z0, x1, y1, z1]).filter(|e| e.iter().all(|v| v.is_finite()))
        });
        let extent = bounds.map_or(String::new(), |e| {
            format!(
                ", and the geometry spans x [{:.4}, {:.4}] y [{:.4}, {:.4}] z [{:.4}, {:.4}] cm",
                e[0], e[3], e[1], e[4], e[2], e[5]
            )
        });
        let which = if self.sources.len() == 1 {
            String::new()
        } else {
            format!(" (from source {n})")
        };
        Err(format!(
            "the source is outside the geometry: {outside} of {SOURCE_SITE_CHECKS} source \
             particles sampled before transport are born in no cell, the first at \
             ({x:.4}, {y:.4}, {z:.4}) cm{which}{extent}. A particle born outside the \
             geometry is lost, and more than max_lost_particles={} lost particles stop the \
             run. Move the source inside the geometry, or extend the geometry around it{}.",
            self.max_lost_particles,
            if mesh_box.is_some() {
                " (for a mesh geometry, with a larger graveyard_offset, or none: the vacuum \
                 box added without one holds the source)"
            } else {
                ""
            }
        ))
    }

    /// Refuse a CSG model with overlapping cells, before any transport.
    ///
    /// A point in two cells is transported in whichever is found first, so
    /// the answer would depend on the order the cells are listed in. The
    /// source sites and a fixed budget of points in the cells' boxes are
    /// tested, which finds any overlap that is not small;
    /// `Geometry.check_overlaps` looks harder.
    pub(crate) fn check_cell_overlaps(&self) -> Result<(), String> {
        #[allow(irrefutable_let_patterns)]
        let GeometryKind::Csg(geometry) = &self.geometry
        else {
            return Ok(());
        };
        let mut inside = Vec::new();
        let at_a_source = self
            .source_site_positions()
            .into_iter()
            .find_map(|[x, y, z]| {
                geometry.cells_containing((x, y, z), &mut inside);
                (inside.len() > 1).then(|| (inside[0].min(inside[1]), inside[0].max(inside[1])))
            });
        let pair = at_a_source.or_else(|| {
            let bounds = geometry.bounding_box();
            if geometry.cells.len() < 2 || !bounds.is_finite() {
                return None;
            }
            let samples = (OVERLAP_CHECKS / (geometry.cells.len() as u64 + 1)).clamp(10, 1000);
            crate::overlap_check::check_overlaps(geometry, &bounds, Some(samples), None, 1)
                .overlaps
                .first()
                .map(|(pair, _)| *pair)
        });
        let Some((a, b)) = pair else {
            return Ok(());
        };
        let label = |i: usize| {
            let cell = &geometry.cells[i];
            let id = cell.cell_id.unwrap_or(i as u32);
            match &cell.name {
                Some(name) => format!("cell {id} ({name:?})"),
                None => format!("cell {id}"),
            }
        };
        Err(format!(
            "{} and {} overlap, so which one a particle is in would depend on the order of the \
             cells. Take one out of the other's region (`region & ~other_region`). \
             `geometry.check_overlaps()` lists every overlap it finds, with its volume.",
            label(a),
            label(b)
        ))
    }

    /// [`SOURCE_SITE_CHECKS`] particles sampled from the model's sources by
    /// strength, as transport does, each with the index of its source, on a
    /// fixed stream of their own (the transport's streams are untouched), so
    /// every call gives the same sites.
    fn source_sites(&self) -> Vec<(usize, yamc_particle::particle::Particle)> {
        if self.sources.is_empty() {
            return Vec::new();
        }
        let selector = SourceSelector::new(&self.sources);
        let mut rng = FastRng::new(0x5EED_50CE);
        (0..SOURCE_SITE_CHECKS)
            .map(|_| {
                let n = if self.sources.len() == 1 {
                    0
                } else {
                    selector.index_for(rng.random() * selector.total())
                };
                (n, self.sample_one(&self.sources[n], &mut rng))
            })
            .collect()
    }

    /// Where `Self::source_sites` puts its particles.
    fn source_site_positions(&self) -> Vec<[f64; 3]> {
        self.source_sites()
            .into_iter()
            .map(|(_, p)| p.position)
            .collect()
    }

    /// Build the list of MT numbers needed for transport cross section calculation.
    /// Always includes MT 1 (total), MT 301 (heating), and MT 901 (heating-local),
    /// plus any MTs required by tallies.
    pub(crate) fn transport_mt_filter(&self) -> Vec<i32> {
        let mut mt_filter = vec![1, 301, 901];

        for tally in &self.tallies {
            for score in &tally.scores {
                if let Some(mt) = score.mt() {
                    let v = mt.as_i32();
                    if !mt_filter.contains(&v) {
                        mt_filter.push(v);
                    }
                }
            }
        }

        mt_filter
    }

    /// Run the simulation without tracking (zero overhead).
    pub fn simulate_transport(&mut self, settings: &TransportSettings) -> Result<(), String> {
        self.run_internal::<NoOpTracker>(settings, None, None, false)?;
        Ok(())
    }

    /// The material slot holding the material with `material_id`.
    fn material_slot_mut(
        &mut self,
        material_id: u32,
    ) -> Result<&mut Arc<yamc_materials::Material>, String> {
        self.geometry
            .materials_mut()
            .iter_mut()
            .find(|m| m.get_material_id() == Some(material_id))
            .ok_or_else(|| format!("no material with id {material_id} in this model"))
    }

    /// Set the temperature of a material in this model, for the next run.
    ///
    /// Only that material's temperature-derived caches are dropped; geometry,
    /// tallies, weight windows and every other material's cross sections are
    /// kept. The next run resolves the new temperature against the loaded
    /// nuclear data (blending bracketing temperatures as at construction).
    pub fn set_material_temperature(
        &mut self,
        material_id: u32,
        temperature: f64,
    ) -> Result<(), String> {
        let slot = self.material_slot_mut(material_id)?;
        Arc::make_mut(slot).set_temperature_k(temperature)
    }

    /// Set the density of a material in this model, in the material's own
    /// density units, for the next run.
    ///
    /// Macroscopic cross sections are linear in density, so only the density
    /// caches are dropped and the microscopic cross sections are reused.
    pub fn set_material_density(&mut self, material_id: u32, density: f64) -> Result<(), String> {
        if !(density.is_finite() && density > 0.0) {
            return Err(format!(
                "density must be a positive finite number, got {density}"
            ));
        }
        let slot = self.material_slot_mut(material_id)?;
        if slot.density.is_none() {
            return Err(format!(
                "material {material_id} is defined by per-nuclide atom densities and has no \
                 scalar density to set"
            ));
        }
        let material = Arc::make_mut(slot);
        material.density = Some(density);
        material.invalidate_density_caches();
        Ok(())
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
        // step's budget on the full-density tokamak of #196).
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
                        // directions (#195).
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
    fn tally_label(i: usize, t: &yamc_tallies::Tally) -> String {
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
        // full-density tokamak of #196 one core took 50 s for each estimate.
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
            let p = s.particle_type();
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
    /// voxel the windows fall by decades: on the tokamak of #107, at 80% of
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

    /// Local windows for `generator.targets`: the corridor-masked density ramp
    /// of #26.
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

    /// Populate the global LINEAR-space TTB energy grids from element 0's raw
    /// data, if a cached element exposes them. The grids are set once and
    /// never mutated in place: `init_bremsstrahlung` reads the linear grid and
    /// the separate log grid is built afterwards, so a concurrent photon
    /// simulation's transport can't read a grid that's mid-reset here.
    ///
    /// Callers guard this with their own "TTB enabled" / "photon transport"
    /// condition; this helper performs the population unconditionally.
    fn ensure_global_ttb_grids() {
        if let Some(elem) = yamc_element::photon::get_element_by_index(0) {
            if !elem.ttb_electron_energy.is_empty() {
                yamc_element::photon::set_ttb_e_grid(elem.ttb_electron_energy.clone());
            }
            if !elem.ttb_photon_energy.is_empty() {
                yamc_element::photon::set_ttb_k_grid(elem.ttb_photon_energy.clone());
            }
        }
    }

    /// Shared per-material photon-data prep: `init_photon_data` (returning the
    /// upfront-presence message on failure) and, when `ttb` is set,
    /// `init_bremsstrahlung`. `slot` is the material slot index, used only in
    /// the error message.
    ///
    /// When `populate_atoms_cache` is set (the GPU path, which skips the CPU
    /// `calculate_macroscopic_xs` that would otherwise fill it), the
    /// `cached_atoms_per_barn_cm` cache that `init_bremsstrahlung` needs is
    /// populated from the composition before photon initialization.
    fn prepare_material_photon_data(
        material: &mut yamc_materials::material::Material,
        slot: usize,
        ttb: bool,
        populate_atoms_cache: bool,
    ) -> Result<(), String> {
        if populate_atoms_cache && material.cached_atoms_per_barn_cm.is_none() {
            material.cached_atoms_per_barn_cm = Some(material.get_atoms_per_barn_cm()?);
        }
        if let Err(e) = material.init_photon_data(&material.photon_data_paths.clone()) {
            return Err(format!(
                "Failed to initialize photon data for material slot {slot}: {e}"
            ));
        }
        if ttb {
            material.init_bremsstrahlung();
        }
        Ok(())
    }

    /// Walk every material and run the minimal photon prep that the
    /// GPU photon path needs -- `ensure_nuclides_loaded` +
    /// `init_photon_data` and, when `electron_treatment` is `Ttb`,
    /// `init_bremsstrahlung`. The CPU path runs this inline inside
    /// `run_internal`; the GPU dispatch (`run_on_gpu` /
    /// `run_on_gpu_photon`) skips that block and would otherwise see
    /// materials with empty `cached_elements` (and, with TTB enabled,
    /// no bremsstrahlung tables), which makes
    /// `extract_photon_material_xs` panic on the first launch of a
    /// fresh model.
    ///
    /// Idempotent: re-runs `init_photon_data` even when
    /// `cached_elements` is already populated (the method itself
    /// clears + repopulates), so it's safe to call before every GPU
    /// launch.
    ///
    /// Returns the same upfront-presence error message as the CPU path
    /// if `transport_secondary_photons=true` but any material's
    /// `photon_data_paths` is empty.
    pub fn ensure_photon_data_for_gpu(&mut self) -> Result<(), String> {
        // Gate on `has_photons()`, not `transport_secondary_photons`: a pure
        // photon source needs the same TTB / Doppler / relaxation prep as
        // the coupled mode. Gating on the coupling flag alone would leave the
        // GPU's TTB tables empty for photon-source models, silencing the entire
        // bremsstrahlung photon source the CPU emits and producing a large
        // low-energy photoelectric deficit (the CPU's low-energy photon
        // spectrum comes from TTB photons).
        if !self.has_photons() {
            return Ok(());
        }

        // Upfront presence check -- mirrors the CPU-path check at the
        // top of `run_internal`. Surfacing the missing-data error here
        // means the user sees a clean message instead of a panic
        // inside `extract_photon_material_xs`.
        self.validate_particle_sources(true, &yamc_nuclide::config::Config::global())?;

        // Serialise photon-init with any concurrent simulate_transport
        // calls -- they both touch the global TTB grids.
        let _guard = PHOTON_INIT_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let ttb_enabled = self.electron_treatment.ttb();
        let neutrons = self.has_neutrons();

        // Ensure the global TTB grids are populated from element 0's raw
        // (LINEAR-space) data if some earlier load hasn't already set
        // them. The grids are set once and never mutated in place;
        // `init_bremsstrahlung` reads the linear grid and the separate
        // log grid is built below, so concurrent simulations don't race
        // on a grid being re-cleared / re-converted under them.
        if ttb_enabled {
            Self::ensure_global_ttb_grids();
        }

        for (i, material_arc) in self.geometry.materials_mut().iter_mut().enumerate() {
            let mut material = (**material_arc).clone();
            if neutrons {
                material
                    .ensure_nuclides_loaded()
                    .map_err(|e| format!("{}: {e}", material_label(&material, i)))?;
            }
            Self::prepare_material_photon_data(&mut material, i, ttb_enabled, true)?;
            *material_arc = Arc::new(material);
        }

        if ttb_enabled {
            yamc_element::photon::ensure_ttb_e_grid_log();
        }

        Ok(())
    }

    /// Widen every material's nuclide data to cover the temperature it will be
    /// extracted at, which the GPU dispatch needs and the CPU gets for free.
    ///
    /// `read_nuclear_data` narrows the load to the material's temperature at the
    /// time it runs, so relabelling afterwards (`material.temperature = 900`
    /// from Python) leaves the label naming reactions that were never parsed in.
    /// The CPU recovers because `run_internal` calls `calculate_macroscopic_xs`,
    /// which widens on the way to building the grid. The GPU dispatch skips that
    /// block, so it reaches `extract_material_xs` with the narrow data and fails
    /// with `TemperatureNotLoaded`.
    ///
    /// An empty label is resolved rather than skipped, through the same
    /// `try_resolve_temperature` the CPU setup uses (the single available
    /// temperature, else the 294 K default). Nothing else on the GPU path
    /// resolves it, so skipping here would leave `extract_material_xs` looking
    /// up the empty string and failing in exactly the way this function exists
    /// to prevent. A temperature that cannot be resolved is returned as an
    /// error, before any dispatch.
    ///
    /// Runs before the photon prep, matching the CPU's order, and returns
    /// without cloning when nothing needs widening.
    pub fn ensure_neutron_temperatures_for_gpu(&mut self) -> Result<(), String> {
        if !self.has_neutrons() {
            return Ok(());
        }
        for (slot, material_arc) in self.geometry.materials_mut().iter_mut().enumerate() {
            if material_arc.nuclide_data.is_empty() {
                continue;
            }
            let labelled = !material_arc.temperature().is_empty();
            // An unlabelled material is resolved on a clone, since resolving
            // adopts the temperature it picks.
            let mut resolved = None;
            let temperature = if labelled {
                material_arc.temperature().to_string()
            } else {
                let mut material = (**material_arc).clone();
                let temperature = material
                    .try_resolve_temperature(None)
                    .map_err(|e| format!("Material slot {slot}: {e}"))?;
                resolved = Some(material);
                temperature
            };

            // Servable, not merely listed. The GPU cannot blend in-kernel: its
            // extractors do an exact `get_temp_idx` match and return
            // `TemperatureNotLoaded` on a miss. Because the blend is
            // materialised on the host as a real `loaded_temperatures` entry,
            // widening here is the only GPU-side change interpolation needs,
            // and both backends then read the same arrays by construction.
            let needs_widening = material_arc.nuclide_data.values().any(|n| {
                !n.loaded_temperatures.contains(&temperature)
                    && yamc_nuclide::temperature::resolve(&temperature, &n.available_temperatures)
                        .is_ok()
            });
            if !needs_widening && labelled {
                continue;
            }

            let mut material = resolved.unwrap_or_else(|| (**material_arc).clone());
            material
                .ensure_temperature_loaded(&temperature)
                .map_err(|e| {
                    format!(
                        "Material slot {slot}: could not load temperature \
                         '{temperature}' for the GPU dispatch: {e}"
                    )
                })?;
            *material_arc = Arc::new(material);
        }
        Ok(())
    }

    /// Load every material's missing nuclide data, from the source each
    /// nuclide was read from or, failing that, the global configuration
    /// (`yamc.neutron_cross_section_data`). This is the data-loading step both the CPU
    /// (`run_internal`) and the GPU dispatch run before transport, so a model
    /// whose materials never had `read_nuclear_data` called works on either.
    ///
    /// The downloads behind the loads go out together first; with `photons`
    /// that includes the photon data of each material's elements. Materials
    /// that already carry transport cross sections (`fast_xs`, e.g. from a
    /// transmutation step) keep them; missing photon paths are still resolved.
    pub fn ensure_nuclear_data_loaded(&mut self, photons: bool) -> Result<(), String> {
        let neutrons = self.has_neutrons();
        if photons {
            for material in self.geometry.materials_mut() {
                Arc::make_mut(material).ensure_photon_data_paths();
            }
        }
        self.validate_particle_sources(photons, &yamc_nuclide::config::Config::global())?;
        yamc_materials::Material::prefetch_nuclear_data(
            self.geometry
                .materials()
                .iter()
                .filter(|m| m.fast_xs.is_none())
                .map(|m| m.as_ref()),
            neutrons,
            photons,
        );
        for (i, material_arc) in self.geometry.materials_mut().iter_mut().enumerate() {
            if !neutrons || material_arc.fast_xs.is_some() {
                continue;
            }
            let mut material = (**material_arc).clone();
            material
                .ensure_nuclides_loaded_for_transport()
                .map_err(|e| format!("{}: {e}", material_label(&material, i)))?;
            *material_arc = Arc::new(material);
        }
        Ok(())
    }

    /// Run the simulation with particle tracking enabled.
    ///
    /// This captures detailed event-by-event data during transport for debugging
    /// and analysis. The tracking data is returned as a TrackStorage object.
    ///
    /// # Arguments
    /// * `settings` - Per-run execution settings (see [`TransportSettings`])
    /// * `selection` - Which global history indices to capture (see
    ///   [`HistorySelection`])
    ///
    /// # Returns
    /// TrackStorage containing all tracked particle events
    pub fn run_with_tracking(
        &mut self,
        settings: &TransportSettings,
        selection: HistorySelection,
    ) -> Result<TrackStorage, String> {
        self.run_internal::<RealTracker>(settings, Some(selection), None, true)
    }

    /// Load and prepare per-material transport data before the transport
    /// loop: validate photon-data presence, acquire the photon-init lock,
    /// set up the LINEAR-space TTB grids, compute macroscopic / per-nuclide
    /// / photon / bremsstrahlung XS per material, build the LOG-space TTB
    /// grid, release the lock, and return the data-load wall time.
    fn prepare_transport_data(
        &mut self,
        mt_filter: &[i32],
        has_nuclide_tallies: bool,
        debug: bool,
    ) -> Result<f64, String> {
        #[cfg(feature = "debug_timing")]
        let material_prep_start = std::time::Instant::now();

        let data_load_start = crate::util::timer::Timer::start();
        // Per-tet materials and temperatures take material slots of their own,
        // prepared below with the rest.
        #[cfg(feature = "mesh")]
        if let GeometryKind::Mesh(g) = &mut self.geometry {
            g.stage_tet_materials();
        }
        self.ensure_nuclear_data_loaded(self.transport_secondary_photons)?;
        self.check_source_energies()?;
        #[cfg(feature = "mesh")]
        if let GeometryKind::Mesh(g) = &mut self.geometry {
            g.resolve_tet_fields()?;
        }

        // Validate photon data presence BEFORE acquiring the photon-init lock,
        // so that an explicit user error (forgot photon_data) doesn't poison
        // the global mutex and contaminate subsequent simulations in the same
        // process. See `init_photon_data` for the per-element check.
        // Acquire the photon-init lock when photon transport is enabled.
        // The global TTB grids go through a LINEAR → LOG conversion and
        // concurrent tests would race on that shared state without this.
        let _photon_guard = if self.transport_secondary_photons {
            Some(
                PHOTON_INIT_LOCK
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            )
        } else {
            None
        };

        // Ensure global TTB grids are populated (LINEAR space) from any
        // cached element's raw data. Set once and never mutated in place:
        // init_bremsstrahlung reads the linear grid and the separate log
        // grid is built after the material loop, so a concurrent photon
        // simulation's transport can't read a grid that's mid-reset here.
        if self.transport_secondary_photons {
            Self::ensure_global_ttb_grids();
        }

        let transport_secondary_photons = self.transport_secondary_photons;
        let neutrons = self.has_neutrons();
        let ttb = self.electron_treatment.ttb();
        // `calculate_macroscopic_xs` borrows a `&Vec<i32>`; own the slice
        // once here so the per-material loop borrows it without reallocating.
        let mt_filter = mt_filter.to_vec();
        for (i, material_arc) in self.geometry.materials_mut().iter_mut().enumerate() {
            // Skip materials whose cross sections already serve this run (e.g.
            // prepared by a transmutation step). Not merely `fast_xs.is_some()`:
            // a query such as `mean_free_path_neutron` builds `fast_xs` from the
            // total alone, and skipping on that transported with no collisions.
            let prepared_neutrons =
                material_arc.transport_xs_ready(&mt_filter, has_nuclide_tallies);
            if prepared_neutrons && !transport_secondary_photons {
                if debug {
                    eprintln!("[DEBUG] Material slot {i} already has fast_xs, skipping...");
                }
                continue;
            }
            if debug {
                eprintln!("[DEBUG] Material slot {i} calculating macroscopic XS...");
            }
            let mut material = (**material_arc).clone();
            // Resolve the temperature here, where a failure can be returned,
            // rather than leaving it to `calculate_macroscopic_xs`, which can
            // only panic. This is also where an unset temperature becomes the
            // 294 K default. Photon-only materials carry no nuclide data and
            // have no neutron temperature to resolve.
            if neutrons && !prepared_neutrons && !material.nuclide_data.is_empty() {
                material
                    .try_resolve_temperature(None)
                    .map_err(|e| format!("{}: {e}", material_label(&material, i)))?;
            }
            if neutrons && !prepared_neutrons {
                material.calculate_macroscopic_xs(&mt_filter, true);
                if has_nuclide_tallies {
                    material.populate_per_nuclide_xs();
                }
                material.release_microscopic_xs();
            }
            if transport_secondary_photons {
                // The presence check is performed upfront before any locks
                // are taken; init_photon_data will surface per-element issues.
                Self::prepare_material_photon_data(&mut material, i, ttb, !neutrons)?;
            }
            *material_arc = Arc::new(material);
        }

        // After all materials are initialized, build the log-space TTB
        // energy grid for transport-time interpolation (idempotent;
        // leaves the linear grid intact).
        if self.transport_secondary_photons {
            yamc_element::photon::ensure_ttb_e_grid_log();
        }

        // Release the photon-init lock (guard dropped here)
        drop(_photon_guard);

        let data_load_secs = data_load_start.elapsed_secs();

        #[cfg(feature = "debug_timing")]
        eprintln!(
            "[TIMING] run_internal material prep: {:.3}s",
            material_prep_start.elapsed().as_secs_f64()
        );

        Ok(data_load_secs)
    }

    /// Refuse a neutron source with energies above the loaded cross sections,
    /// which would otherwise be read at their last point.
    fn check_source_energies(&self) -> Result<(), String> {
        self.sources
            .iter()
            .try_for_each(|s| s.source().energy.check())?;
        let highest = self
            .sources
            .iter()
            .filter(|s| s.particle_type() == yamc_particle::particle::ParticleType::Neutron)
            .map(|s| s.source().energy.max_energy())
            .fold(0.0, f64::max);
        let limit = self
            .geometry
            .materials()
            .iter()
            .flat_map(|m| m.nuclide_data.iter())
            .filter_map(|(name, nuclide)| {
                let last = nuclide.energy.as_ref()?.values().filter_map(|g| g.last());
                Some((name, last.copied().fold(f64::INFINITY, f64::min)))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1));
        match limit {
            Some((name, limit)) if highest > limit => Err(format!(
                "a neutron source emits up to {highest:.6e} eV, but the cross sections of {name} \
                 stop at {limit:.6e} eV"
            )),
            _ => Ok(()),
        }
    }

    /// Refuse a decay-photon (N1S) run whose transmutation sources leave out
    /// what it reads, before any data is loaded: the decay data, and the
    /// reactions that say which emitter a collision makes. There is no
    /// default library for either.
    pub(crate) fn check_decay_photon_sources(&self) -> Result<(), String> {
        if !self.use_decay_photons {
            return Ok(());
        }
        yamc_nuclide::config::Config::global()
            .transmutation_sources(ChainUse::Activation)
            .map(|_| ())
            .map_err(|why| format!("use_decay_photons: {why}"))
    }

    /// Validate the convergence targets before any expensive work: every target
    /// must apply to at least one tally. A target that matches no tally is never
    /// evaluated, so `convergence_targets_met` would count it as met and the run
    /// would stop at its first checkpoint with unconverged results.
    pub(crate) fn validate_convergence_targets(&self) -> Result<(), String> {
        use yamc_tallies::TallySelector;
        for target in &self.convergence_targets {
            if self.tallies.iter().any(|t| target.targets(t)) {
                continue;
            }
            if self.tallies.is_empty() {
                return Err(
                    "A convergence target is set but the model has no tallies, so it can \
                     never be evaluated. Add a tally or remove the convergence target."
                        .to_string(),
                );
            }
            let selector = match &target.tally {
                Some(TallySelector::Name(name)) => format!("tally='{name}'"),
                Some(TallySelector::Id(id)) => format!("tally_id={id}"),
                // A target with no selector applies to every tally, so it
                // matches whenever the model has one.
                None => continue,
            };
            let available: Vec<String> = self
                .tallies
                .iter()
                .map(|t| {
                    let name = t.name.as_deref().unwrap_or("<unnamed>");
                    match t.tally_id {
                        Some(id) => format!("'{name}' (id={id})"),
                        None => format!("'{name}'"),
                    }
                })
                .collect();
            return Err(format!(
                "Convergence target with {selector} matches no tally in the model. \
                 Available tallies: {}.",
                available.join(", ")
            ));
        }
        Ok(())
    }

    /// Validate the variance-reduction configuration before any expensive work:
    /// per-technique weight parameters, and at most one `SurvivalBiasing` entry
    /// (a second is meaningless).
    fn validate_variance_reduction(&self) -> Result<(), String> {
        let mut survival_count = 0usize;
        for vr in &self.variance_reduction {
            match vr {
                VarianceReduction::SurvivalBiasing(sb) => {
                    survival_count += 1;
                    sb.validate()?;
                }
                VarianceReduction::WeightWindowBounds(ww) => {
                    ww.validate()?;
                    // Delta tracking has no flight from face to face to stop
                    // at, and the hybrid mode delta-tracks the dense cells.
                    // Unset checks check there at collisions only; checks set
                    // to act at crossings cannot be honoured, so refuse them.
                    if ww.checks.is_some_and(|c| c.at_crossings())
                        && self.tracking_mode != TrackingMode::Surface
                    {
                        return Err(format!(
                            "weight windows set to check at voxel crossings (entry or exit) need \
                             tracking_mode='surface', but the model uses '{}': check them at \
                             collisions only (checks=[\"collision\"]), leave checks unset (delta \
                             tracking then checks at collisions only), or use surface tracking.",
                            format!("{:?}", self.tracking_mode).to_lowercase()
                        ));
                    }
                }
                // A shutdown dose run takes these off the model it runs, so
                // any run that meets them is one that cannot apply them.
                VarianceReduction::DoseWindows(_) => {
                    return Err(DOSE_WINDOWS_ELSEWHERE.into());
                }
            }
        }
        if survival_count > 1 {
            return Err(format!(
                "variance_reduction may contain at most one SurvivalBiasing entry (got {survival_count})"
            ));
        }
        Ok(())
    }

    /// Build the neutron Woodcock majorant: a global Σ_t bound over *all*
    /// materials (a per-material bound is invalid along flights that cross into
    /// a denser material). `None` for surface tracking, which needs no majorant.
    fn build_majorant(&self) -> Option<std::sync::Arc<dyn yamc_materials::Majorant>> {
        if self.tracking_mode != TrackingMode::Surface {
            let material_refs: Vec<&yamc_materials::Material> = self
                .geometry
                .materials()
                .iter()
                .map(|m| m.as_ref())
                .collect();
            Some(std::sync::Arc::new(
                yamc_materials::GlobalMajorant::with_scales(
                    &material_refs,
                    &self.geometry.material_density_scales(),
                ),
            ))
        } else {
            None
        }
    }

    /// Build the photon Woodcock majorant when photons can appear (photon
    /// sources, coupled production, or N1S decay -- all of which have set
    /// `transport_secondary_photons` by this point) and we're not surface
    /// tracking; bounds the macroscopic photon total XS across the model.
    fn build_photon_majorant(&self) -> Option<std::sync::Arc<dyn yamc_materials::Majorant>> {
        if self.tracking_mode != TrackingMode::Surface && self.transport_secondary_photons {
            let material_refs: Vec<&yamc_materials::Material> = self
                .geometry
                .materials()
                .iter()
                .map(|m| m.as_ref())
                .collect();
            Some(std::sync::Arc::new(
                yamc_materials::GlobalPhotonMajorant::with_scales(
                    &material_refs,
                    &self.geometry.material_density_scales(),
                ),
            ))
        } else {
            None
        }
    }

    /// Load the N1S chain file and precompute decay-photon data when
    /// `use_decay_photons` is set (otherwise an empty Vec). Interns nuclide
    /// names into `nuclide_registry` and re-Arcs the model's materials with
    /// `sorted_nuclide_ids` populated so the hot path avoids String lookups.
    fn prepare_decay_photon_data(
        &mut self,
        nuclide_registry: &mut yamc_nuclide::nuclide_registry::NuclideRegistry,
        is_root: bool,
    ) -> Result<
        Vec<Vec<yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData>>,
        String,
    > {
        if !self.use_decay_photons {
            return Ok(Vec::new());
        }
        // Assemble the transmutation chain from the configured per-subsection
        // sources, each resolved and downloaded independently: the decay data
        // for the photon sources and the reactions for which emitters a
        // collision makes. There is no default library for either
        // (`check_decay_photon_sources` refuses an unset one before any work).
        let chain = yani_transmute::load_configured_chain(ChainUse::Activation)
            .map_err(|e| {
                format!(
                    "Failed to load transmutation chain for decay photons: {}",
                    e
                )
            })?
            .chain;
        let mut all_nuclides: HashMap<String, Arc<yamc_nuclide::nuclide::Nuclide>> = HashMap::new();
        for mat in self.geometry.materials() {
            for (name, nuclide) in &mat.nuclide_data {
                all_nuclides
                    .entry(name.clone())
                    .or_insert_with(|| nuclide.clone());
            }
        }
        let data = yamc_physics::photon::decay_photon_production::precompute_decay_photon_data(
            &chain,
            &all_nuclides,
            nuclide_registry,
        )?;
        if is_root && self.verbose.summary {
            let n_nuclides = data.iter().filter(|v| !v.is_empty()).count();
            let n_channels: usize = data
                .iter()
                .flat_map(|v| v.iter())
                .map(|d| d.channels.len())
                .sum();
            println!(
                "N1S: precomputed photon data for {n_nuclides} nuclides ({n_channels} channels)"
            );
        }

        // Second pass over materials: clone, populate sorted_nuclide_ids
        // from the now-interned registry, and re-Arc so the hot path can read
        // NuclideIds from collision_data without a String lookup.
        for material_arc in self.geometry.materials_mut().iter_mut() {
            let mut material = (**material_arc).clone();
            material.populate_sorted_nuclide_ids(nuclide_registry);
            *material_arc = Arc::new(material);
        }

        Ok(data)
    }

    /// Prepare N1S decay-photon data for the GPU dispatch and resolve any
    /// `parent_nuclides` tally filters against the SAME freshly-built registry.
    ///
    /// This mirrors the registry setup `run_internal` does (build one registry,
    /// precompute decay data interning the chain emitters, then resolve every
    /// tally's `ParentNuclideFilter` against it). Returning the registry lets
    /// the GPU dispatch read back the channel `target_id`s and the filter bin
    /// ids from one consistent id space -- the parent-nuclide tag the GPU
    /// stamps on each decay photon then agrees with the filter `get_bin`.
    ///
    /// No-op data (empty Vec) and an empty registry are returned when
    /// `use_decay_photons` is false.
    // Only the coupled GPU dispatch (`run_on_gpu_coupled`) calls this, and that
    // path is `cfg(not(target_os = "macos"))`; gate this to match, else it is
    // dead code under `-D warnings` on the macOS gpu build.
    #[cfg(all(feature = "gpu", not(target_os = "macos")))]
    pub(crate) fn prepare_decay_photon_data_for_gpu(
        &mut self,
    ) -> Result<
        (
            Vec<Vec<yamc_physics::photon::decay_photon_production::DecayPhotonNuclideData>>,
            yamc_nuclide::nuclide_registry::NuclideRegistry,
        ),
        String,
    > {
        let mut registry = yamc_nuclide::nuclide_registry::NuclideRegistry::new();
        let data = self.prepare_decay_photon_data(&mut registry, false)?;
        for tally_arc in &self.tallies {
            if let Some(pnf) = tally_arc.get_parent_nuclide_filter() {
                pnf.resolve(&mut registry);
            }
        }
        Ok((data, registry))
    }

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
        use crate::shutdown_dose::StagedRun;
        // A run that fails must not leave the previous run's counts behind.
        self.last_weight_window_counts = None;
        self.last_weight_window_coverage.clear();
        self.last_weight_window_maps.clear();
        self.last_importance = None;
        self.last_weight_window_findings.clear();
        self.last_stop_reason = None;
        self.last_particles_run = 0;
        let (dose_plan, dose_options, mut dose_out, cell_source) = match staged {
            None => (None, None, None, None),
            Some(StagedRun::ShutdownDose { plan, options, out }) => {
                (Some(plan), Some(options), Some(out), None)
            }
            Some(StagedRun::Cells { source, out }) => (None, None, Some(out), Some(source)),
        };
        let threads = settings.threads;
        let start_time = crate::util::timer::Timer::start();
        let debug = std::env::var("YAMC_DEBUG").is_ok();

        // Validate the variance-reduction configuration before any expensive work.
        self.validate_variance_reduction()?;
        self.validate_convergence_targets()?;
        self.check_decay_photon_sources()?;
        self.validate_source_domains()?;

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

        // Auto-enable transport_secondary_photons if any source emits photons
        if self
            .sources
            .iter()
            .any(|s| s.particle_type() == yamc_particle::particle::ParticleType::Photon)
        {
            self.transport_secondary_photons = true;
        }

        // Initialize MPI context (no-op if MPI not compiled)
        let mpi_ctx = MpiContext::init();
        let mpi_rank = mpi_ctx.rank();
        let mpi_size = mpi_ctx.size();
        // Forward importances are summed over this process's threads only.
        if self.importance_estimation.is_some() && mpi_size > 1 {
            return Err(
                "forward importance estimation runs on one MPI rank: generate the windows \
                 without MPI"
                    .to_string(),
            );
        }
        let importance_request = self.importance_estimation.clone();
        let is_root = mpi_ctx.is_root();

        // Only root prints MPI info
        if is_root && mpi_size > 1 {
            println!("Running with MPI: {mpi_size} ranks");
        }

        // A whole-model mesh with no vacuum boundary gets a vacuum box, or
        // the run is refused when its implicit complement holds a material.
        self.close_mesh_geometry(is_root)?;

        // After the vacuum box, which is part of the geometry a particle can
        // be born in. A cell-source run does not sample the model's sources
        // (a shutdown dose run holds every pulse's).
        if cell_source.is_none() {
            self.check_source_in_geometry()?;
        }
        self.check_cell_overlaps()?;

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
            if transmutation_tallies.is_some() {
                return Err(
                    "transport-coupled transmutation does not yet support per-tet fields"
                        .to_string(),
                );
            }
        }

        // Nuclear-data replica weights: refuse what they do not carry yet, and
        // load covariance before the tables are prepared from the same data.
        if let Some(data) = &settings.data_uncertainty {
            self.validate_data_uncertainty(
                data,
                transmutation_tallies.is_some(),
                dose_plan.is_some() || cell_source.is_some(),
            )?;
            self.load_covariance_for_replicas()?;
        }

        // An uncapped run ends only on `max_runtime` or convergence. Under MPI
        // both now stop collectively: `max_runtime` through the OR-reduced stop
        // bit below, and convergence through the gather-fold-broadcast at the
        // chunk checkpoint. So the only combination left with no stop condition
        // at all is uncapped, untimed AND with no convergence targets set.
        // Reject that up front rather than hang.
        // With none of them set the run instead goes on until every scored
        // bin of every tally passes the statistical checks of
        // `settings.convergence` (`until_converged`).
        let until_converged = settings.total_particles.is_none()
            && settings.max_runtime.is_none()
            && self.convergence_targets.is_empty()
            && dose_plan.is_none();
        if until_converged && self.tallies.is_empty() {
            return Err(
                "A run with no stop condition stops once every tally passes its \
                        statistical checks, but the model has no tallies. Set total_particles \
                        or max_runtime."
                    .to_string(),
            );
        }
        if until_converged && mpi_size > 1 {
            return Err(
                "A run with no stop condition (stop once the statistical checks pass) is not \
                 supported under MPI yet. Set total_particles, max_runtime, or convergence \
                 targets for MPI runs."
                    .to_string(),
            );
        }

        // Derive chunk size for progress reporting (defaults to
        // total_particles/10 so the user sees ~10 progress lines).
        // Chunking doesn't affect statistics: every tally uses
        // per-history Welford.
        // Front-loaded chunk schedule: early boundaries at 100, 1_000,
        // 10_000, ... particles, then ~10 evenly-spaced boundaries to the
        // end -- so ETA/tally/progress appear almost immediately on a large
        // run, then at a steady cadence. Chunk shape never affects results
        // (per-history Welford; seeds are keyed to the global particle
        // index), and the schedule is derived from `total_particles` alone
        // so every MPI rank computes the identical one. `mpi_decompose` now
        // runs per chunk inside the loop, since chunk sizes vary.
        //
        // A capped run (`Some(total)`) splits `total` into `derive_chunk_count`
        // chunks whose sizes come lazily from `derive_chunk_size` (bounded by
        // `MAX_PARTICLES_PER_CPU_CHUNK` so a huge total never materialises a
        // giant schedule). An uncapped run (`None`) has no finite
        // count: the batch loop instead draws sizes from `uncapped_chunk_size`
        // and runs until `max_runtime`/convergence trips. `num_chunks` is 0
        // for an uncapped run.
        let num_chunks = match settings.total_particles {
            Some(total) => derive_chunk_count(total),
            None => 0,
        };

        if debug || (is_root && mpi_size > 1) {
            let (rank_particles, rank_offset) =
                mpi_decompose(settings.total_particles.unwrap_or(0), mpi_rank, mpi_size);
            eprintln!(
                "[MPI Rank {mpi_rank}] ~{rank_particles} particles \
                 (indices {rank_offset}..{}) across {num_chunks} chunks",
                rank_offset + rank_particles,
            );
        }

        // Prepare an optional local Rayon thread pool if a specific thread count is requested
        let local_pool =
            threads.and_then(|n| rayon::ThreadPoolBuilder::new().num_threads(n).build().ok());

        // Ensure all nuclear data is loaded before transport
        if debug {
            eprintln!(
                "[DEBUG] Preparing materials: {} cells in geometry",
                self.geometry.num_cells()
            );
        }
        let mt_filter = self.transport_mt_filter();

        // Check if any tally uses per-nuclide scoring
        let has_nuclide_tallies = self.tallies.iter().any(|t| !t.nuclides.is_empty());

        // Log each nuclear-data file as it loads when verbose "nuclear_data" is
        // set, for the data-load phase only: the module setting is put back
        // afterwards, even if loading errors.
        let prepared = yamc_nuclide::output::with_nuclear_data(self.verbose.nuclear_data, || {
            self.prepare_transport_data(&mt_filter, has_nuclide_tallies, debug)
        });
        let data_load_secs = prepared?;

        // The draws, tabulated per material for the transport loop. An R2S
        // source's photons carry their replicas' activation from birth, and
        // photon data moves nothing, so its run needs no draws.
        let cell_replicas = cell_source.and_then(|c| c.replicas());
        let replica_ctx = match (&settings.data_uncertainty, cell_replicas) {
            (Some(data), _) => Some(crate::transport::replica::ReplicaContext::new(
                self.geometry.materials(),
                // A transmutation's replicas are its own tally's; the model's
                // tallies are scored at nominal alongside (see
                // `validate_data_uncertainty`).
                if transmutation_tallies.is_some() {
                    &[]
                } else {
                    &self.tallies
                },
                transmutation_tallies.as_deref(),
                data.replicas,
                data.seed,
            )?),
            (None, Some(r)) => Some(crate::transport::replica::ReplicaContext::photons(r)),
            (None, None) => None,
        };

        // Clear any accumulation left over from a previous run.
        for tally_arc in &self.tallies {
            tally_arc.reset_accumulation_shared();
        }

        // Validate every tally (filter consistency, multiply_density
        // requirements, score/estimator compatibility -- see
        // `Tally::validate`). Validation is O(scores+filters) per tally
        // and only runs once here, so the cost is negligible.
        for tally_arc in &self.tallies {
            if let Err(e) = tally_arc.validate() {
                return Err(format!("Tally validation error: {e}"));
            }
        }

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
                .any(|s| s.particle_type() == yamc_particle::particle::ParticleType::Neutron);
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
                        &mt_filter,
                        &all_photon_paths,
                        model_has_neutrons
                            && allows(yamc_particle::particle::ParticleType::Neutron),
                        model_has_photons && allows(yamc_particle::particle::ParticleType::Photon),
                    )?;
                }
            }
        }

        // Load N1S chain file and precompute N1S photon data if decay photon mode is enabled.
        // Chain data replaces prompt photon yields with decay photon yields at setup time,
        // avoiding per-collision chain lookups during transport.
        // Registry for interning nuclide names used on the hot path (Particle.parent_nuclide
        // and ParentNuclideFilter). Populated during N1S precompute (which re-Arcs the
        // materials), then used to resolve any parent-nuclide filters on the tallies.
        // Runs before the `tallies`/`base_seed` reads below so its &mut self borrow
        // doesn't overlap the immutable `tallies` borrow (both are otherwise independent).
        let mut nuclide_registry = yamc_nuclide::nuclide_registry::NuclideRegistry::new();
        let decay_photon_nuclide_data =
            self.prepare_decay_photon_data(&mut nuclide_registry, is_root)?;

        // Lift Arc deref out of the per-particle tally loop below.
        let tallies: Vec<&Tally> = self.tallies.iter().map(Arc::as_ref).collect();
        let base_seed = settings.seed;

        // Resolve any parent-nuclide filters against the registry now that N1S target
        // names have been interned. Filter names that aren't N1S targets still get ids
        // (they simply won't match any particle).
        for tally_arc in &self.tallies {
            if let Some(pnf) = tally_arc.get_parent_nuclide_filter() {
                pnf.resolve(&mut nuclide_registry);
            }
        }
        // An R2S source's photons carry their parents as this run's ids,
        // interned after the filters so a parent the filters name matches them.
        let cell_source_ids: Vec<yamc_nuclide::nuclide_registry::NuclideId> = match cell_source {
            Some(c) => c
                .parents()
                .iter()
                .map(|n| nuclide_registry.intern(n))
                .collect(),
            None => Vec::new(),
        };
        // An R2S source's tallies, folded by emitter (its photons' class)
        // onto one row: the dose and each emitter's share.
        let cell_folds = match cell_source {
            Some(c) => Some(
                tallies
                    .iter()
                    .map(|t| {
                        yamc_tallies::welford::ClassFold::new(t.num_bins(), 1, c.classes())
                            .map(Arc::new)
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            None => None,
        };
        // A shutdown dose run's classes, over every radionuclide the N1S
        // data can stamp on a decay photon.
        let dose = match (dose_plan, &dose_options) {
            (Some(plan), Some(options)) => Some(plan.setup(
                &nuclide_registry,
                &decay_photon_nuclide_data,
                &tallies,
                options,
            )?),
            _ => None,
        };

        // Collect tracks from all batches
        let all_tracks: Mutex<Vec<TrackStorage>> = Mutex::new(Vec::new());
        // What the weight windows did, summed over this rank's batches.
        let mut ww_counts = WeightWindowCounts::default();
        // Which histories to capture (only consulted by RealTracker; the
        // NoOpTracker ignores it). `None` means "no explicit selection" -- the
        // tracker type alone decides whether anything is captured.
        let selection = selection.unwrap_or(HistorySelection::All);

        // Lost particle tracking (thread-safe)
        let lost_particle_count = std::sync::atomic::AtomicUsize::new(0);
        let lost_particles_collected: Mutex<Vec<crate::util::lost_particle::LostParticle>> =
            Mutex::new(Vec::new());
        let max_lost = self.max_lost_particles;

        let transport_loop_start = crate::util::timer::Timer::start();

        #[cfg(feature = "debug_diagnostics")]
        photon_diag::reset();

        // Per-tally sizing for the per-history Welford worker scratch.
        // Every tally uses per-history Welford now.
        let any_welford = !tallies.is_empty();
        let welford_tally_num_bins: Vec<usize> = tallies.iter().map(|t| t.num_bins()).collect();
        let welford_covariance: Vec<bool> = tallies.iter().map(|t| t.covariance).collect();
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

        // Per-history Welford worker state, hoisted out of the per-batch
        // rayon fold so allocation happens once per simulation instead of
        // once per batch. Slot per rayon thread; looked up inside the fold
        // body via `rayon::current_thread_index()`. The mutex is never
        // contended (each thread always locks its own slot); using
        // `parking_lot::Mutex` over `std::sync::Mutex` cuts the
        // uncontended lock+unlock from ~30 ns to ~5 ns.
        let n_rayon_threads = local_pool
            .as_ref()
            .map(|p| p.current_num_threads())
            .unwrap_or_else(rayon::current_num_threads);
        // Histories begun, one counter per rayon thread for the heartbeat to
        // sum. Each on its own cache line, as the Welford slots below are: one
        // counter shared by every thread was written at every history, and on
        // a processor of two core complexes that line crossed between them each
        // time, which cost several percent of short (photon) histories.
        let histories_begun: Arc<Vec<CachePadded<AtomicU64>>> = Arc::new(
            (0..n_rayon_threads)
                .map(|_| CachePadded::new(AtomicU64::new(0)))
                .collect(),
        );
        // Replica sums cost `(2R + 2)` doubles per bin per worker, and with
        // `K` modes `2K + 2R + 2` more. Refuse a run that would not fit rather
        // than let it fail allocating mid-setup.
        // A transmutation's replica weights are carried for its own tally
        // alone, so the model's tallies keep no replica sums.
        let replica_tallies = settings
            .data_uncertainty
            .filter(|_| transmutation_tallies.is_none())
            .or(cell_replicas.map(|replicas| TransportDataUncertainty { seed: 0, replicas }));
        if let Some(data) = &settings.data_uncertainty {
            let bins: usize = if replica_tallies.is_some() {
                welford_tally_num_bins.iter().sum()
            } else {
                0
            };
            let modes = replica_ctx.as_ref().map_or(0, |r| r.n_modes());
            let width = 2 * data.replicas
                + 2
                + if modes > 0 {
                    2 * modes + 2 * data.replicas + 2
                } else {
                    0
                };
            let bytes = bins as f64 * width as f64 * 8.0 * n_rayon_threads as f64;
            const LIMIT: f64 = 8.0 * 1024.0 * 1024.0 * 1024.0;
            let transmutation_bytes = transmutation_tallies
                .as_ref()
                .map_or(0.0, |t| t.replica_doubles(n_rayon_threads) as f64 * 8.0);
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
        }
        // A run keeping weight-window maps also traces where its scores come
        // from: the window bin in which each scoring track's weight was last
        // raised by roulette (see `yamc_tallies::origins`). A pass estimating
        // importances uses the particles' ledger entries for its own.
        let traces_origins = settings.weight_window_maps
            && self.importance_estimation.is_none()
            && !self.weight_windows().is_empty();
        let welford_workers: Vec<WelfordSlot> = (0..n_rayon_threads)
            .map(|_| {
                let state = yamc_tallies::welford::WelfordWorkerState::new(&welford_tally_num_bins)
                    .with_covariance(&welford_covariance);
                let state = match &replica_tallies {
                    Some(data) => state.with_replicas(
                        &vec![true; welford_tally_num_bins.len()],
                        data.replicas,
                        data.seed,
                        replica_ctx.as_ref().and_then(|r| r.modes.clone()),
                    ),
                    None => state,
                };
                // A shutdown dose run takes the statistics of each
                // history's time-corrected dose, by class, rather than
                // of its raw tallies.
                let state = match (&dose, &cell_folds) {
                    (Some(d), _) => state
                        .with_class_folds(&d.folds.iter().cloned().map(Some).collect::<Vec<_>>())?,
                    (None, Some(f)) => {
                        state.with_class_folds(&f.iter().cloned().map(Some).collect::<Vec<_>>())?
                    }
                    (None, None) => state,
                };
                // A run stopping on convergence at the strict level keeps
                // each bin's largest scores for its tail slope.
                let state = if until_converged && settings.convergence.needs_tail() {
                    state.with_bin_tails()
                } else {
                    state
                };
                let state = match &self.importance_estimation {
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
                        let importance = match dose.as_ref().and_then(|d| d.class_credit.clone()) {
                            Some(c) => importance.with_class_credit(c),
                            None => importance,
                        };
                        state.with_importance(importance)
                    }
                    None => state,
                };
                let state = if traces_origins {
                    state.with_origins()
                } else {
                    state
                };
                Ok(CachePadded::new(parking_lot::Mutex::new(state)))
            })
            .collect::<Result<_, String>>()?;

        // The transmutation tally's per-history statistics, when on, keep a
        // scratch vector per rayon worker the same way; size it for this pool.
        if let Some(dep_tallies) = &transmutation_tallies {
            dep_tallies.prepare_workers(n_rayon_threads)?;
        }

        // Per-tally convergence history (aggregate statistics versus number
        // of histories), recorded at each batch checkpoint from the per-worker
        // aggregate accumulators. Installed onto each tally after the loop.
        let mut convergence_history: Vec<Vec<yamc_tallies::ConvergencePoint>> =
            vec![Vec::new(); tallies.len()];

        // Pure Woodcock requires a majorant that bounds Σ_t along the entire
        // flight path (see `build_majorant`); the photon majorant covers the
        // photon channel when photons can appear.
        // With replica weights the neutron majorant also bounds every
        // replica's total, so delta tracking's virtual-collision factors stay
        // positive (`ReplicaContext::majorant`).
        let majorant = match (self.build_majorant(), replica_ctx.as_ref()) {
            (Some(m), Some(r)) => Some(r.majorant(m)),
            (m, _) => m,
        };
        let photon_majorant = self.build_photon_majorant();

        // Per-cell mean chord lengths for the Woodcock hybrid dispatch
        // (cells-per-mean-free-path decision). Computed once from each
        // cell's region bounding box; an unbounded cell yields infinity,
        // which always surface-tracks it. Only the Hybrid mode consults
        // these; pure Woodcock never falls back, so it leaves this empty.
        let cell_mean_chords: Vec<f64> = if self.tracking_mode == TrackingMode::Hybrid {
            self.geometry
                .cells()
                .iter()
                .map(|c| cell_mean_chord(&c.region.bounding_box()))
                .collect()
        } else {
            Vec::new()
        };

        // Particles actually processed. Equals `total_particles` on a normal
        // run; an early stop (`max_runtime` or `convergence_targets`) finishes
        // after fewer, and the post-loop summary / throughput report this real
        // count rather than the full request. Set from the chunk cursor once
        // the batch loop exits (whether by break or natural completion).
        let particles_run: u64;
        // Why the run stopped, set where the batch loop breaks.
        let mut stop_reason = StopReason::TotalParticles;
        // How much of the geometry each weight window covers, kept for the
        // results once the run's borrow of the windows ends.
        let window_coverage;
        // What the checks before transport found about the windows; the run's
        // own findings join them after transport.
        let mut window_findings: Vec<crate::ww_diagnose::Finding> = Vec::new();
        // Per-voxel counters of what each window does, when the run asked for
        // them; read back into `last_weight_window_maps` after transport.
        let ww_map_accumulators: Vec<crate::ww_maps::WeightWindowMapAccumulator> =
            if settings.weight_window_maps {
                let mut offset = 0u32;
                self.weight_windows()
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
            } else {
                Vec::new()
            };

        {
            // Progress reporting is in terms of total particles (not
            // batches) so it remains coherent across whatever batch
            // count tune-tallies / the user picked. Print every time
            // we cross a 10%-of-total boundary (so the user sees
            // ~10 progress lines regardless of M).
            // 0 means "unknown total" (uncapped run): the progress renderers
            // then show a running count with no percentage or ETA.
            let total_particles_for_progress = settings.total_particles.unwrap_or(0);
            let mut last_progress_bucket: i64 = -1;

            // In-place "live" status panel: on a TTY we redraw a fixed set
            // of lines (progress/ETA, plus per-tally stats when `tally` is
            // on) using ANSI cursor-up, instead of appending a line per
            // checkpoint. Non-TTY output (pipes, Jupyter, log files, CI)
            // keeps the plain append path so it stays clean and grep-able.
            // Choose the progress sink. A real terminal gets the multi-line
            // ANSI panel; a Jupyter kernel (captured stdout, not a TTY, but
            // renders `\r` in place -- detected via the JPY_PARENT_PID env
            // var the kernel sets) gets a single carriage-return-updated
            // line; everything else (pipes, files, CI) gets plain appended
            // lines. Both panel modes run the heartbeat so progress/ETA stay
            // live between chunk boundaries.
            let is_tty = std::io::stdout().is_terminal();
            let in_jupyter = !is_tty && std::env::var_os("JPY_PARENT_PID").is_some();
            let wants_progress = self.verbose.shows_progress() || self.verbose.tally_stream;
            let live_status = is_root && is_tty && wants_progress;
            let jupyter_status = is_root && in_jupyter && wants_progress;
            let panel_active = live_status || jupyter_status;

            // Heartbeat thread: re-draws progress/ETA periodically even
            // mid-chunk (read from the global particle counter), so a long
            // chunk on a large run never looks hung. Parked between wakeups
            // (~zero CPU), only reads an already-hot atomic, never touches the
            // per-particle path. Non-wasm only (no threads on wasm32).
            let live_panel = Arc::new(Mutex::new(LivePanel::default()));
            let heartbeat_stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let heartbeat_handle: Option<std::thread::JoinHandle<()>> = {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    if panel_active {
                        const HEARTBEAT_SECS: u64 = 60;
                        let panel = Arc::clone(&live_panel);
                        let counter = Arc::clone(&histories_begun);
                        let stop = Arc::clone(&heartbeat_stop);
                        // 0 = uncapped (no total to scale against or cap to).
                        let total = settings.total_particles.unwrap_or(0) as u64;
                        let ranks = mpi_size.max(1) as u64;
                        let spawn_elapsed = transport_loop_start.elapsed_secs();
                        let show_progress = self.verbose.progress;
                        let show_eta = self.verbose.eta;
                        let show_tally = self.verbose.tally_stream;
                        let jupyter = jupyter_status;
                        Some(std::thread::spawn(move || {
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
                        }))
                    } else {
                        None
                    }
                }
                #[cfg(target_arch = "wasm32")]
                {
                    None
                }
            };
            // RAII: stops + joins the heartbeat even on early return / panic.
            let hb_guard = HeartbeatGuard {
                stop: Arc::clone(&heartbeat_stop),
                handle: heartbeat_handle,
            };

            // Read-only inputs shared by every particle history across all
            // batches: gathered once here and threaded into the transport
            // entry points as a single `&TransportCtx` (see
            // `transport::TransportCtx`).
            // Survival-biasing parameters for the transport context: the
            // scalar form the hot loop consumes. Defaults are placeholders
            // when the technique is off (the bool gates all use).
            let survival = self.survival_biasing().copied().unwrap_or_default();
            // Per-tally eligibility for true track-length scoring along
            // Woodcock flight segments; surface tracking
            // never consults it, so it stays all-false there.
            let woodcock_tl_mesh_eligible: Vec<bool> =
                if self.tracking_mode == TrackingMode::Surface {
                    vec![false; tallies.len()]
                } else {
                    tallies
                        .iter()
                        .map(|t| crate::transport::woodcock_mesh_track_length_eligible(t))
                        .collect()
                };
            // Weight-window maps borrowed for the run (empty if none). Slice
            // of references, mirroring `tallies`; consumed at collisions.
            let weight_window_refs = self.weight_windows();
            // A window mesh smaller than the geometry is legal and unbiased,
            // but silent: particles outside it go analog and the only symptom
            // is that the window did not help. Said once here, where the mesh
            // and the geometry are both in hand, rather than counted per
            // collision.
            let coverage: Vec<_> = if weight_window_refs.is_empty() {
                Vec::new()
            } else {
                let bounds = self.geometry.bounding_box();
                weight_window_refs
                    .iter()
                    .map(|ww| ww.coverage_of(&bounds))
                    .collect()
            };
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
            window_coverage = coverage;
            // Said once per transmutation, before its first transport.
            if transmutation_tallies.is_none() {
                window_findings = self.checked_window_findings();
                if is_root {
                    for f in window_findings
                        .iter()
                        .filter(|f| f.severity == crate::ww_diagnose::Severity::Warning)
                    {
                        yamc_nuclide::output::warn(f.printed());
                    }
                }
            }
            // Flattened per-(nuclide, MT) inelastic kinematics tables, built
            // lazily on first use and shared across threads. Its
            // keys are nuclide addresses, so it is deliberately scoped to this
            // run: it is dropped here, well before the nuclide data it was
            // filled from.
            let inelastic_flat_cache = InelasticFlatCache::default();
            let surface_scoring =
                crate::transport::SurfaceScoring::build(&self.geometry, &tallies)?;
            // Scatter aiming for the window sets that ask for it: the run's,
            // and a shutdown dose run's photon windows per configuration (its
            // neutron walks score nothing, so have nothing to aim at). Under
            // surface tracking only: a delta-tracking collision does not end
            // the streaming an aimed outcome starts.
            let dose_windows: Vec<&crate::variance_reduction::WeightWindowBounds> = dose
                .as_ref()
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
            let [photon_aim, neutron_aim] = [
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
                        &tallies,
                        weight_window_refs
                            .iter()
                            .copied()
                            .chain(dose_windows.iter().copied()),
                        particle,
                        &aim_births,
                    )
                };
                match &local_pool {
                    Some(pool) => pool.install(setup),
                    None => setup(),
                }
            });
            let transport_ctx = TransportCtx {
                geometry: &self.geometry,
                photon_cutoff_energy: self.photon_cutoff_energy,
                transport_secondary_photons: self.transport_secondary_photons,
                use_decay_photons: self.use_decay_photons,
                free_gas_threshold: self.free_gas_threshold,
                survival_biasing: self.survival_biasing().is_some(),
                weight_cutoff: survival.weight_cutoff,
                weight_survive: survival.weight_survive,
                tallies: &tallies,
                score_urr_xs: tallies.iter().any(|t| t.reads_urr_xs()),
                woodcock_tl_mesh_eligible: &woodcock_tl_mesh_eligible,
                weight_windows: &weight_window_refs,
                ww_maps: (!ww_map_accumulators.is_empty()).then_some(&ww_map_accumulators[..]),
                window_factor: 1.0,
                transmutation_tallies: transmutation_tallies.as_deref(),
                decay_photon_nuclide_data: &decay_photon_nuclide_data,
                lost_particle_count: &lost_particle_count,
                lost_particles_collected: &lost_particles_collected,
                max_lost,
                debug,
                inelastic_flat_cache: &inelastic_flat_cache,
                replica: replica_ctx.as_ref(),
                surface_scoring: surface_scoring.as_ref(),
                importance: importance_request.as_ref().map(|r| &r.bins),
                photon_aim: photon_aim.as_deref(),
                neutron_aim: neutron_aim.as_deref(),
                photon_sight_from_neighbours: !self.generation_pass,
            };
            let transport_ctx = &transport_ctx;
            // The photon window an R2S decay photon (a cell source's) meets
            // where it is born.
            let birth_window = cell_source.and_then(|_| {
                weight_window_refs
                    .iter()
                    .copied()
                    .find(|w| w.particle == yamc_particle::particle::ParticleType::Photon)
            });
            // The same without tallies, for the walks of a shutdown dose run
            // that score nothing (its neutrons).
            let quiet_ctx = TransportCtx {
                tallies: &[],
                score_urr_xs: false,
                woodcock_tl_mesh_eligible: &[],
                surface_scoring: None,
                neutron_aim: None,
                ..*transport_ctx
            };
            // A shutdown dose run with windows per configuration: per
            // configuration, the contexts of its neutron walks (quiet, with
            // the neutron window) and of its photon copies (the photon
            // window).
            let dose_walk_windows = dose.as_ref().map(|d| d.walk_windows()).unwrap_or_default();
            let dose_ctxs: Vec<[TransportCtx; 2]> = dose_walk_windows
                .iter()
                .map(|[neutron, photon]| {
                    [
                        TransportCtx {
                            weight_windows: neutron,
                            ww_maps: None,
                            ..quiet_ctx
                        },
                        TransportCtx {
                            weight_windows: photon,
                            ww_maps: None,
                            ..*transport_ctx
                        },
                    ]
                })
                .collect();

            // Global index of the first particle in the current chunk. Per-
            // particle seeds are keyed purely to the global particle index
            // (base_seed + global_index * PARTICLE_SEED_STRIDE), so they are
            // independent of how particles are grouped into chunks -- chunk
            // shape never affects results. Advances by each chunk's size
            // (uniform for now; a non-uniform schedule advances by its size).
            let mut particles_before_chunk: u64 = 0;
            // Convergence stop state (runs with no stop condition): passing
            // checkpoints in a row, the last checkpoint's state for the
            // progress line, and when to print the next plain-mode line.
            let mut converged_streak = 0u32;
            let mut convergence_state: Option<(yamc_tallies::ConvergenceStatus, usize)> = None;
            let mut next_status = 0.0_f64;
            // A warning worth acting on while the run goes: printed at once with
            // the progress, else said with the others at the end.
            let live = self.verbose.shows_progress();
            let say_now = |message: String| {
                if live {
                    eprintln!("WARNING: {message}");
                } else {
                    yamc_nuclide::output::warn(message);
                }
            };
            let mut hard_warned = false;
            // When every scored bin's error first projected as converged,
            // and whether the run has warned that a check still holds it.
            let mut errors_met_at: Option<u64> = None;
            let mut held_warned = false;
            let mut bin_convergence =
                until_converged.then(|| yamc_tallies::BinConvergence::new(settings.convergence));
            if until_converged && is_root && self.verbose.summary {
                println!(
                    "No stop condition set: running until every scored bin passes the {} \
                     statistical checks ({}).",
                    settings.convergence.name(),
                    settings.convergence.n_checks()
                );
            }
            // Capped runs iterate `num_chunks` chunks (sizes from
            // `derive_chunk_size`) and stop when exhausted; uncapped runs
            // (`total_particles == None`) draw sizes from `uncapped_chunk_size`
            // and rely on the convergence / `max_runtime` early-stops below to
            // break. `batch` is the running chunk index in both cases.
            let mut batch = 0usize;
            // Built once for the whole run: with a many-source model (a
            // parametric plasma source is one ring source per mesh voxel per
            // reaction) rebuilding the strength table per history would cost
            // more than the transport.
            let source_selector = SourceSelector::new(&self.sources);
            loop {
                let chunk_size = match settings.total_particles {
                    Some(total) => {
                        if batch >= num_chunks {
                            break;
                        }
                        derive_chunk_size(total, num_chunks, batch)
                    }
                    None => {
                        let size = uncapped_chunk_size(particles_before_chunk, until_converged);
                        match settings.max_runtime {
                            // Each rank reads its own clock, so the root
                            // decides and every rank takes its size.
                            Some(budget) => {
                                let mut sized = [budgeted_chunk_size(
                                    size,
                                    particles_before_chunk,
                                    transport_loop_start.elapsed_secs(),
                                    budget,
                                ) as u64];
                                mpi_ctx.broadcast_u64(&mut sized, 0);
                                sized[0] as usize
                            }
                            None => size,
                        }
                    }
                };
                // Per-chunk MPI decomposition, since chunk sizes vary.
                let (local_particles, particle_offset) =
                    mpi_decompose(chunk_size, mpi_rank, mpi_size);
                let chunk_start_global = particles_before_chunk;
                particles_before_chunk = particles_before_chunk.wrapping_add(chunk_size as u64);
                #[cfg(feature = "debug_diagnostics")]
                let batch_start = std::time::Instant::now();
                #[cfg(feature = "debug_diagnostics")]
                let batch_secondary_count = std::sync::atomic::AtomicU64::new(0);
                // Zeroed per batch so the report below counts this batch alone.
                // A static rather than a local because the transport loop
                // increments it from outside this scope.
                #[cfg(feature = "debug_diagnostics")]
                crate::transport::debug::BATCH_COLLISIONS
                    .store(0, std::sync::atomic::Ordering::Relaxed);
                if is_root {
                    let particles_done = chunk_start_global as usize;
                    let bucket = if total_particles_for_progress == 0 {
                        0
                    } else {
                        ((particles_done as u128 * 10) / total_particles_for_progress as u128)
                            as i64
                    };
                    let crossed_boundary = bucket != last_progress_bucket;
                    // In live mode the progress line is redrawn in place at
                    // end-of-batch, so skip the throttled start-of-batch print.
                    // An uncapped run has no total to show a fraction of; its
                    // checkpoint lines report the count instead.
                    if crossed_boundary && !panel_active && total_particles_for_progress > 0 {
                        last_progress_bucket = bucket;
                        if self.verbose.shows_progress() {
                            if self.verbose.eta {
                                if batch == 0 {
                                    println!(
                                        "Progress: 0/{total} particles (0%)",
                                        total = total_particles_for_progress,
                                    );
                                } else {
                                    // Average wall-clock so far is over the
                                    // completed chunks.
                                    let elapsed = transport_loop_start.elapsed_secs();
                                    let frac_done =
                                        particles_done as f64 / total_particles_for_progress as f64;
                                    let eta = if frac_done > 0.0 {
                                        elapsed * (1.0 - frac_done) / frac_done
                                    } else {
                                        0.0
                                    };
                                    println!(
                                        "Progress: {particles_done}/{total} particles ({pct}%) \
                                         (elapsed {el}, ETA ~{eta_s})",
                                        total = total_particles_for_progress,
                                        pct = bucket * 10,
                                        el = format_secs(elapsed),
                                        eta_s = format_secs(eta),
                                    );
                                }
                            } else {
                                println!(
                                    "Progress: {particles_done}/{total} particles ({pct}%)",
                                    total = total_particles_for_progress,
                                    pct = bucket * 10,
                                );
                            }
                        }
                    }
                }

                // Parallel execution per batch using fold to collect tracker state.
                // Welford worker state is looked up per-thread from the outer-scoped
                // `welford_workers` pool so it persists across batches (avoids the
                // ~28 MB/worker per-batch reallocation cost that originally forced
                // the separate single-fold path).
                let welford_workers_ref = &welford_workers;
                let majorant_ref = majorant.as_deref();
                let photon_majorant_ref = photon_majorant.as_deref();
                let cell_mean_chords_ref = cell_mean_chords.as_slice();
                let tracking_mode = self.tracking_mode;
                let parallel_batch = || {
                    (0..local_particles)
                        .into_par_iter()
                        .fold(
                            || {
                                // Each thread gets its own state
                                let tracker = T::new_with_selection(selection.clone());
                                let neighbor_lists = NeighborLists::new(self.geometry.num_cells());
                                (
                                    ParticleBank::with_capacity(64)
                                        .with_split_limits(self.split_limits),
                                    FastRng::new(0),
                                    tracker,
                                    neighbor_lists,
                                    yamc_materials::PhotonXsCache::default(),
                                )
                            },
                            |(
                                mut particle_bank,
                                mut thread_rng,
                                mut thread_tracker,
                                mut thread_neighbors,
                                mut thread_photon_xs,
                            ),
                             local_particle_idx| {
                                let rng = &mut thread_rng;
                                let tracker = &mut thread_tracker;
                                let neighbor_lists = &mut thread_neighbors;
                                // Too many are lost: the run stops at the end
                                // of this chunk, so the rest of it is skipped.
                                if lost_particle_count.load(std::sync::atomic::Ordering::Relaxed)
                                    > max_lost
                                {
                                    return (
                                        particle_bank,
                                        thread_rng,
                                        thread_tracker,
                                        thread_neighbors,
                                        thread_photon_xs,
                                    );
                                }
                                // Clear the bank for reuse (preserves capacity, avoids reallocation)
                                particle_bank.clear();

                                // Map local particle index to global particle index
                                let particle_idx = particle_offset + local_particle_idx;

                                // Each particle gets a unique, reproducible seed.
                                // The stride is shared with the combine_results
                                // stream-overlap validation so they cannot drift.
                                const PARTICLE_STRIDE: u64 =
                                    yamc_tallies::combine::PARTICLE_SEED_STRIDE;
                                // Seed = base_seed + global_particle_index * STRIDE,
                                // where global index = chunk start + index within
                                // chunk. No batch term: the seed depends only on the
                                // particle's global identity, not the chunk grouping.
                                let global_particle_index =
                                    chunk_start_global.wrapping_add(particle_idx as u64);
                                let particle_seed = base_seed.wrapping_add(
                                    global_particle_index.wrapping_mul(PARTICLE_STRIDE),
                                );

                                // Reseed FastRng for this particle (avoids struct allocation)
                                rng.reseed(particle_seed);

                                // Root of this history's collision-stream tree.
                                // Built by the shared `history_seed` -- the single definition of
                                // per-history seeding, also used to build the
                                // GPU seed buffer -- so the CPU and GPU consume
                                // the identical 64-bit stream and per-history
                                // diffing is bit-exact. Keyed on the base
                                // seed as well as the global index, so
                                // re-running with a different `seed` gives an
                                // independent collision realisation, not just a
                                // re-sampled source. The source particle
                                // transports on it; each banked secondary gets
                                // its OWN seed derived from it, and the pop loop
                                // below expands whichever seed it pops.
                                let source_seed = yamc_rng::history_seed(
                                    base_seed,
                                    global_particle_index,
                                );
                                // Declared here, assigned at every pop below.
                                let mut pcg_state: u64;

                                // Start tracking this history, keyed by its
                                // global index so the captured set is the same
                                // regardless of chunking/thread scheduling.
                                tracker.start_history(batch, global_particle_index as usize);
                                // The transmutation tally's per-replica sums
                                // keep even and odd histories apart, for the
                                // Monte Carlo noise; a no-op without replicas.
                                if let Some(dep_tallies) = transport_ctx.transmutation_tallies {
                                    dep_tallies.begin_history(global_particle_index);
                                }

                                // This rayon thread's slot, in the Welford
                                // pool and the heartbeat's counters.
                                let thread_idx = rayon::current_thread_index().unwrap_or(0);
                                // Count the history (progress heartbeat).
                                histories_begun[thread_idx]
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);

                                // Start with the source particle: a shutdown
                                // dose history's first irradiation stage's.
                                {
                                    let mut particle = match (cell_source, &dose) {
                                        (Some(c), _) => c.sample(rng, &cell_source_ids),
                                        (None, Some(d)) => d.source_particle(self, 0, rng),
                                        (None, None) => {
                                            self.sample_source_with(&source_selector, rng)
                                        }
                                    };
                                    particle.alive = true;
                                    // Every replica starts at the source with
                                    // the nominal's weight, unless the source
                                    // gave it the replicas' own.
                                    if let Some(r) = replica_ctx.as_ref()
                                        && particle.replica.is_none()
                                    {
                                        particle.replica = Some(r.source_state());
                                    }
                                    match birth_window {
                                        // An R2S decay photon, emitted evenly over
                                        // directions, is aimed where it is born and
                                        // meets its window there, as a shutdown dose
                                        // run's decay-photon copies are and do.
                                        Some(ww) => {
                                            let mut aim_rng = FastRng::new(yamc_rng::expand_seed(
                                                yamc_rng::secondary_seed(
                                                    source_seed,
                                                    crate::shutdown_dose::BIRTH_AIM,
                                                ),
                                            ));
                                            crate::transport::aim_even_emission(
                                                transport_ctx,
                                                &mut particle,
                                                &mut aim_rng,
                                            );
                                            crate::shutdown_dose::check_at_birth(
                                                ww,
                                                particle,
                                                1.0,
                                                source_seed,
                                                &mut particle_bank,
                                            );
                                        }
                                        None => {
                                            particle_bank.add_source_particle(particle, source_seed)
                                        }
                                    }
                                }
                                // The shutdown dose stage whose neutron the
                                // bank holds.
                                let mut stage = 0usize;

                                // Tracked histories only: the (id, generation)
                                // of the particle that banked each entry, kept
                                // parallel to the bank. The source in the bank
                                // now is generation 0.
                                let mut lineage: Vec<Option<(u64, u32)>> = Vec::new();
                                if tracker.should_track() {
                                    lineage.resize(particle_bank.len(), None);
                                }

                                // Lock this thread's welford worker slot for the
                                // duration of this source history. No contention --
                                // each rayon thread always touches the same slot.
                                let mut welford_worker = welford_workers_ref[thread_idx].lock();

                                // Process all particles in the bank (primary + secondaries)
                                let mut particles_processed: usize = 0;
                                // Last-resort ceiling on the per-history population.
                                // Weight-window splitting is bounded by a per-history
                                // split budget (`Model::split_limits`),
                                // which stops splitting while leaving particles intact
                                // (weight conserved), so the bank drains well below this
                                // ceiling. Reaching it means the history is not draining
                                // at all, which in practice means a multiplying (near- or
                                // supercritical) chain, so it ABORTS rather than breaking
                                // out: truncating here would discard every
                                // still-queued particle's weight and bias every tally low,
                                // silently. The fission-progeny path has its own, earlier
                                // and better-diagnosed ceiling
                                // (FISSION_BANK_LIMIT_PER_HISTORY in transport::fission);
                                // this one is the backstop for a chain that grows too
                                // slowly to trip it.
                                //
                                // The allowance scales with the lineages (#36, #171):
                                // MAX_PARTICLES_PER_LINEAGE particles that do not
                                // start a lineage for the source, each weight-window
                                // split copy and each shutdown dose stage neutron and
                                // decay-photon copy, pooled over the history, so one
                                // runaway lineage can use it all. A copy carries a
                                // share of its parent's weight and starts a chain like
                                // the source's, so a fixed ceiling refused subcritical
                                // multiplying models under splitting windows as
                                // critical, and shutdown dose histories with many
                                // views as not draining. Without windows or a shutdown
                                // dose run it is the fixed ceiling; with windows it is
                                // at most MAX_PARTICLES_PER_LINEAGE x (1 + the split
                                // budget), so under splitting windows the fission-bank
                                // guard is what stops a supercritical chain promptly.

                                loop {
                                    let Some(mut particle) = particle_bank.pop_particle() else {
                                        // A shutdown dose history is one source
                                        // neutron per irradiation stage, each on
                                        // a stream of its own, run one after
                                        // another.
                                        let Some(d) = &dose else { break };
                                        stage += 1;
                                        if stage >= d.n_stages() {
                                            break;
                                        }
                                        let seed = yamc_rng::secondary_seed(
                                            source_seed,
                                            u32::MAX - stage as u32,
                                        );
                                        rng.reseed(yamc_rng::expand_seed(seed));
                                        let mut particle = d.source_particle(self, stage, rng);
                                        particle.alive = true;
                                        if let Some(r) = replica_ctx.as_ref() {
                                            particle.replica = Some(r.source_state());
                                        }
                                        particle_bank.add_source_particle(particle, seed);
                                        particle_bank.record_extra_lineages(1);
                                        if tracker.should_track() {
                                            lineage.push(None);
                                        }
                                        continue;
                                    };
                                    // Start this walk on ITS OWN stream. The seed
                                    // came from the particle's place in the
                                    // history's emission tree, not from where the
                                    // parent's state happened to be when the walk
                                    // was scheduled, so the drain order does not
                                    // select the physics and the GPU's in-thread
                                    // FIFO reproduces this LIFO stack's results.
                                    // For the source particle (always the first
                                    // pop) this is `source_seed`.
                                    pcg_state = yamc_rng::expand_seed(
                                        particle_bank.walk_seed(),
                                    );
                                    particles_processed += 1;
                                    #[cfg(feature = "debug_diagnostics")]
                                    batch_secondary_count
                                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                    if particle_bank.past_drain_ceiling(particles_processed) {
                                        let copies = particle_bank.ww_splits();
                                        let lineages = particle_bank.extra_lineages();
                                        // The particle just popped is not transported.
                                        let transported = particles_processed - 1;
                                        let queued = particle_bank.len() + 1;
                                        let progeny = particle_bank.fission_progeny();
                                        // Name the cause only when fission actually
                                        // accounts for the population. A trace-fissile
                                        // model that fails to drain for some other reason
                                        // gets the bare count instead of a wrong diagnosis.
                                        let diagnosis = if progeny * 4 >= particles_processed {
                                            format!(
                                                " {progeny} fission neutrons were produced \
                                                 along the way, so this geometry is at or \
                                                 above critical; yamc does fixed-source \
                                                 transport only and has no \
                                                 criticality/eigenvalue mode."
                                            )
                                        } else if progeny > 0 {
                                            format!(" {progeny} of them were fission neutrons.")
                                        } else {
                                            String::new()
                                        };
                                        let diagnosis = if copies > 0 {
                                            format!(
                                                "{diagnosis} The weight windows made {copies} \
                                                 split copies in this history."
                                            )
                                        } else {
                                            diagnosis
                                        };
                                        let diagnosis = if lineages > 0 {
                                            format!(
                                                "{diagnosis} The shutdown dose run started \
                                                 {lineages} more lineages in this history \
                                                 (a source neutron per later irradiation \
                                                 stage, and a copy of each decay photon per \
                                                 view it scores in)."
                                            )
                                        } else {
                                            diagnosis
                                        };
                                        panic!(
                                            "Source history {global_particle_index} did not \
                                             drain: {transported} particles \
                                             transported with {queued} still \
                                             queued.{diagnosis} The run stops here rather \
                                             than truncating the history, because dropping \
                                             the queued particles would destroy their \
                                             weight and bias every tally low without saying \
                                             so."
                                        );
                                    }

                                    // Tracked histories: who banked this particle.
                                    let parent =
                                        tracker.should_track().then(|| lineage.pop().flatten());

                                    // A shutdown dose run transports a decay
                                    // photon as its copies, one per view it
                                    // scores in, each where its emitter decays
                                    // there; other photons without a class are
                                    // not transported, as they would score
                                    // nothing (see `crate::shutdown_dose`).
                                    let unclassed = particle.decay_class
                                        == yamc_particle::NO_DECAY_CLASS;
                                    if let Some(d) = &dose
                                        && unclassed
                                        && particle.particle_type
                                            != yamc_particle::particle::ParticleType::Neutron
                                    {
                                        if let Some(parent_id) = particle.parent_nuclide {
                                            // With windows, each copy is aimed where
                                            // it is born as its view's photon walks
                                            // aim an even emission.
                                            let mut aim_at_birth =
                                                |copy: &mut yamc_particle::particle::Particle,
                                                 to: usize,
                                                 rng: &mut FastRng| {
                                                    crate::transport::aim_even_emission(
                                                        &dose_ctxs[to][1],
                                                        copy,
                                                        rng,
                                                    )
                                                };
                                            let aim: Option<
                                                crate::shutdown_dose::AimAtBirth<'_>,
                                            > = (!dose_ctxs.is_empty())
                                                .then_some(&mut aim_at_birth);
                                            d.emit_copies(
                                                &self.geometry,
                                                &particle,
                                                parent_id,
                                                stage,
                                                particle_bank.walk_seed(),
                                                &mut particle_bank,
                                                welford_worker.importance.as_deref_mut(),
                                                aim,
                                            );
                                            if let Some(p) = parent {
                                                lineage.resize(particle_bank.len(), p);
                                            }
                                        }
                                        continue;
                                    }
                                    // A class-folded tally scores under the
                                    // walk's class; a shutdown dose run's
                                    // neutrons score nothing at all.
                                    welford_worker.class = particle.decay_class;
                                    let base_ctx = match (&dose, unclassed) {
                                        (None, _) => transport_ctx,
                                        (Some(_), _) if !dose_ctxs.is_empty() => &dose_ctxs
                                            [particle.configuration as usize]
                                            [usize::from(!unclassed)],
                                        (Some(_), true) => &quiet_ctx,
                                        (Some(_), false) => transport_ctx,
                                    };
                                    // A copy's weight counts for its class's
                                    // factor against the windows and on an
                                    // importance pass's ledger.
                                    let factor = match &dose {
                                        Some(d) if !unclassed => d.factor(particle.decay_class),
                                        _ => 1.0,
                                    };
                                    let factored_ctx;
                                    let walk_ctx = if factor == 1.0 {
                                        base_ctx
                                    } else {
                                        factored_ctx = TransportCtx {
                                            window_factor: factor,
                                            ..*base_ctx
                                        };
                                        &factored_ctx
                                    };
                                    // A decay photon's copy draws its flights
                                    // from a stream of its own, as it does its
                                    // collisions, so the copies of one photon in
                                    // several views share every random number
                                    // (common random numbers), and the history's
                                    // stream is left as it was.
                                    let mut copy_rng;
                                    let walk_rng: &mut FastRng = if dose.is_some() && !unclassed {
                                        copy_rng = FastRng::new(yamc_rng::expand_seed(
                                            yamc_rng::secondary_seed(
                                                particle_bank.walk_seed(),
                                                u32::MAX,
                                            ),
                                        ));
                                        &mut copy_rng
                                    } else {
                                        &mut *rng
                                    };

                                    // Every walk opens its own track.
                                    let me = parent.map(|parent| {
                                        let id = tracker.next_particle_id();
                                        let generation = parent.map_or(0, |(_, g)| g + 1);
                                        let p = &particle;
                                        let cell = self
                                            .geometry
                                            .find_cell_index_along_in(
                                                (p.position[0], p.position[1], p.position[2]),
                                                p.direction,
                                                p.configuration as usize,
                                            )
                                            .and_then(|i| self.geometry.cells()[i].cell_id);
                                        tracker.record_birth(
                                            id,
                                            parent.map(|(pid, _)| pid),
                                            generation,
                                            p.particle_type,
                                            p.position,
                                            p.direction,
                                            p.energy,
                                            p.weight,
                                            cell,
                                            p.birth_mt,
                                        );
                                        (id, generation)
                                    });

                                    match tracking_mode {
                                        TrackingMode::Surface => {
                                            transport_particle(
                                                walk_ctx,
                                                &mut particle,
                                                walk_rng,
                                                &mut pcg_state,
                                                tracker,
                                                neighbor_lists,
                                                &mut particle_bank,
                                                particle_idx,
                                                &mut welford_worker,
                                                &mut thread_photon_xs,
                                            );
                                        }
                                        TrackingMode::Woodcock | TrackingMode::Hybrid => {
                                            // Validated at simulate_transport
                                            // start: majorant is Some here.
                                            // `photon_majorant_ref` is Some
                                            // whenever transport_secondary_photons is on.
                                            // `cell_mean_chords_ref` is only
                                            // read when `hybrid` is true.
                                            transport_particle_woodcock(
                                                walk_ctx,
                                                &mut particle,
                                                majorant_ref.expect(
                                                    "Woodcock majorant must be built for tracking_mode=Woodcock/Hybrid",
                                                ),
                                                photon_majorant_ref,
                                                cell_mean_chords_ref,
                                                tracking_mode == TrackingMode::Hybrid,
                                                walk_rng,
                                                &mut pcg_state,
                                                tracker,
                                                neighbor_lists,
                                                &mut particle_bank,
                                                particle_idx,
                                                &mut welford_worker,
                                                &mut thread_photon_xs,
                                            );
                                        }
                                    }
                                    // Whatever this walk banked descends from it.
                                    if let Some(me) = me {
                                        lineage.resize(particle_bank.len(), Some(me));
                                    }
                                } // end of particle queue processing while loop

                                // Finish tracking this history
                                tracker.finish_history();
                                particle_bank.finish_history(particles_processed as u64);
                                // No-op when no tally uses per-history Welford
                                // (zero-sized scratch ⇒ touched_bins empty).
                                welford_worker.finish_history();
                                // Same boundary for the transmutation tally's
                                // per-history statistics; a no-op when off.
                                if let Some(dep_tallies) = transport_ctx.transmutation_tallies {
                                    dep_tallies.finish_history();
                                }
                                // Lock automatically released at end of scope.

                                // Return state for the next iteration
                                (
                                    particle_bank,
                                    thread_rng,
                                    thread_tracker,
                                    thread_neighbors,
                                    thread_photon_xs,
                                )
                            },
                        )
                        .map(|(bank, _, tracker, _, _)| (tracker.into_storage(), bank.ww_counts()))
                        .reduce(
                            || (TrackStorage::new(), WeightWindowCounts::default()),
                            |(mut a, mut wa), (b, wb)| {
                                a.tracks.extend(b.tracks);
                                wa.merge(&wb);
                                (a, wa)
                            },
                        )
                };

                // Execute the parallel batch either within the local pool (if provided) or default pool
                let (batch_storage, batch_ww) = if let Some(pool) = &local_pool {
                    pool.install(parallel_batch)
                } else {
                    parallel_batch()
                };
                // Every rank stops together, so none waits for one that has.
                let lost = lost_particle_count.load(std::sync::atomic::Ordering::Relaxed);
                if mpi_ctx.any_rank_true(lost > max_lost) {
                    self.lost_particles = std::mem::take(
                        &mut lost_particles_collected
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()),
                    );
                    return Err(crate::transport::too_many_lost(lost as u64, max_lost));
                }
                ww_counts.merge(&batch_ww);

                // Collect tracking results from this batch
                all_tracks
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push(batch_storage);

                // Print per-batch diagnostics (only with debug_diagnostics feature)
                #[cfg(feature = "debug_diagnostics")]
                if is_root {
                    let batch_secs = batch_start.elapsed().as_secs_f64();
                    let n_secondary =
                        batch_secondary_count.load(std::sync::atomic::Ordering::Relaxed);
                    let n_collisions = crate::transport::debug::BATCH_COLLISIONS
                        .load(std::sync::atomic::Ordering::Relaxed);
                    let per_source = n_secondary as f64 / local_particles as f64;
                    let decay_photons =
                        photon_diag::DECAY_PHOTONS.load(std::sync::atomic::Ordering::Relaxed);
                    let fluor =
                        photon_diag::FLUORESCENCE_TOTAL.load(std::sync::atomic::Ordering::Relaxed);
                    let ttb = photon_diag::TTB_TOTAL.load(std::sync::atomic::Ordering::Relaxed);
                    let pe = photon_diag::PE_TOTAL.load(std::sync::atomic::Ordering::Relaxed);
                    println!(
                        "  Batch {} done in {:.3}s | particles: {} ({:.1}/source) | collisions: {} | N1S: {} | fluor: {} | TTB: {} | PE: {}",
                        batch + 1,
                        batch_secs,
                        n_secondary,
                        per_source,
                        n_collisions,
                        decay_photons,
                        fluor,
                        ttb,
                        pe
                    );
                }

                if let Some(dep_tallies) = &transmutation_tallies {
                    // Pass the real per-chunk source-particle count so the tally
                    // normalizes by the true total, not the CPU chunk count,
                    // and this rank's share, which its chunk sums are over.
                    dep_tallies.accumulate_batch(chunk_size, local_particles);
                }

                // --- Convergence snapshot + precision targets ---
                // Combine the per-worker aggregate moments / PDF (a handful of
                // scalars + a small histogram each -- off the per-event hot
                // path) into one point per tally, so users can watch
                // convergence and optionally stop the run early. Workers are
                // idle between batches, so these locks are uncontended.
                // Per-tally stream lines for this batch, collected for the
                // in-place live render below (printed directly in non-live mode).
                let mut stream_lines: Vec<String> = Vec::new();
                // How many times the histories so far the convergence targets
                // need, for the plain-mode progress line (root only).
                let mut targets_ratio: Option<f64> = None;
                if any_welford {
                    let elapsed = transport_loop_start.elapsed_secs();
                    // Per-tally aggregate moments for THIS rank. Under MPI they are
                    // reduced below before any convergence target is tested, so the
                    // decision is made on the true global statistics rather than a
                    // rank's own share.
                    let mut local_aggs: Vec<yamc_tallies::welford::AggMoments> =
                        Vec::with_capacity(tallies.len());
                    let mut local_pdfs: Vec<yamc_tallies::welford::ScorePdf> =
                        Vec::with_capacity(tallies.len());
                    for ti in 0..tallies.len() {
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
                    // The run's history point is all the ranks' histories:
                    // under MPI each rank's aggregate is its own share, so
                    // every rank folds them (in rank order, on root, then
                    // broadcast) and records the same point.
                    let (run_aggs, tail_slopes) =
                        fold_aggregates_across_ranks(&mpi_ctx, &local_aggs, &local_pdfs);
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
                        if is_root && self.verbose.tally_stream && !tally.has_mesh_filter() {
                            let name = tally.name.as_deref().unwrap_or("(unnamed)");
                            let line = if rel > 0.0 {
                                format!(
                                    "  {name:<24} {:.4e} ± {std:.2e}   ({:.1}% r.e.)",
                                    agg.mean,
                                    rel * 100.0
                                )
                            } else {
                                format!("  {name:<24} {:.4e}", agg.mean)
                            };
                            if panel_active {
                                stream_lines.push(line);
                            } else {
                                println!("{line}");
                            }
                        }
                    }

                    // --- Convergence targets, collectively under MPI ---
                    // Each rank transports its own share, so its aggregate is a
                    // partial view: testing a target against it would stop the run
                    // at the wrong precision, and ranks disagreeing about when to
                    // stop would desync the post-loop gather collectives. So the
                    // per-tally moments are gathered to root, folded there with
                    // Chen's exact parallel combine (the same fold the post-loop
                    // tally reduction uses), evaluated once, and the single decision
                    // bit is broadcast -- the same shape as the `max_runtime`
                    // collective stop. Evaluating on root and broadcasting, rather
                    // than each rank allreducing and deciding for itself, keeps the
                    // decision bit-identical across ranks: a borderline target must
                    // not flip on summation order.
                    //
                    // The collective runs at every checkpoint whenever targets are
                    // set (and not at all when they are not), so every rank reaches
                    // it in lockstep.
                    // Per-bin relative errors, only for tallies a bin target
                    // watches (NaN elsewhere). Under MPI root folds every
                    // rank's raw bins, so only root's values are meaningful,
                    // and only root decides below.
                    let bin_errors: Vec<f64> = tallies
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
                        .collect();
                    let all_targets_met = if self.convergence_targets.is_empty() {
                        false
                    } else if mpi_size > 1 {
                        let mut packed: Vec<f64> = Vec::with_capacity(local_aggs.len() * 5);
                        for a in &local_aggs {
                            packed.extend_from_slice(&[a.n as f64, a.mean, a.m2, a.m3, a.m4]);
                        }
                        let gathered = mpi_ctx.gather_f64(&packed, 0);
                        let mut decision = [0.0_f64];
                        if let Some(g) = gathered {
                            let n_tallies = local_aggs.len();
                            let mut folded =
                                vec![yamc_tallies::welford::AggMoments::ZERO; n_tallies];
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
                                &tallies,
                                &self.convergence_targets,
                                &bin_errors,
                            );
                            decision[0] = if convergence_targets_met(
                                &folded,
                                &tallies,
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
                            &local_aggs,
                            &tallies,
                            &self.convergence_targets,
                            &bin_errors,
                        );
                        convergence_targets_met(
                            &local_aggs,
                            &tallies,
                            &self.convergence_targets,
                            &bin_errors,
                        )
                    };
                    if all_targets_met {
                        if is_root && self.verbose.summary {
                            let done = particles_before_chunk as usize;
                            println!(
                                "Convergence targets satisfied after {done} particles; \
                                 stopping early."
                            );
                        }
                        stop_reason = StopReason::ConvergenceTargets;
                        break;
                    }

                    // --- No stop condition: run until the checks pass ---
                    // Two checkpoints in a row must pass, so a run checked over
                    // and over does not stop on one chance pass.
                    // Every scored bin of every tally is judged like a
                    // single-bin tally, all bins as one Bonferroni family.
                    if let Some(monitor) = bin_convergence.as_mut() {
                        let guards: Vec<_> = welford_workers.iter().map(|w| w.lock()).collect();
                        let done: u64 = guards.iter().map(|g| g.n_histories).sum();
                        let status = monitor.checkpoint(guards.iter().map(|g| &**g), done);
                        drop(guards);
                        let n_checks = settings.convergence.n_checks();
                        converged_streak = if status.converged {
                            converged_streak + 1
                        } else {
                            0
                        };
                        convergence_state = Some((status, n_checks));
                        if converged_streak >= 2 {
                            if is_root && self.verbose.summary {
                                println!(
                                    "Every scored bin passed the {} statistical checks ({n_checks}) \
                                     after {done} particles; stopping.",
                                    settings.convergence.name()
                                );
                            }
                            stop_reason = StopReason::StatisticalChecks;
                            break;
                        }
                        if is_root && !panel_active && self.verbose.eta && elapsed >= next_status {
                            println!(
                                "Progress: {done} particles  elapsed {}{}",
                                format_secs(elapsed),
                                convergence_eta((status, n_checks), done, elapsed)
                            );
                            next_status = (elapsed * 2.0).max(elapsed + 1.0).min(elapsed + 60.0);
                        }
                        // Warn once when the projection says the run will
                        // take ten times as long again as it has so far.
                        if let (false, Some(needed), Some((ti, bin, rel))) =
                            (hard_warned, status.needed, status.worst)
                        {
                            let eta = elapsed * needed.saturating_sub(done) as f64 / done as f64;
                            if is_root && elapsed >= 60.0 && eta > 10.0 * elapsed {
                                hard_warned = true;
                                let name = tallies[ti].name.as_deref().unwrap_or("(unnamed)");
                                say_now(format!(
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
                            errors_met_at.get_or_insert(done);
                        }
                        if let (false, Some(met), Some((ti, bin, check))) =
                            (held_warned, errors_met_at, status.holding)
                            && is_root
                            && elapsed >= 60.0
                            && done >= 4 * met
                        {
                            held_warned = true;
                            let name = tallies[ti].name.as_deref().unwrap_or("(unnamed)");
                            let what = if settings.convergence.needs_higher_moments() {
                                "relative error and variance of the variance"
                            } else {
                                "relative error"
                            };
                            say_now(format!(
                                "every scored bin's {what} reached 0.10 by {met} \
                                 particles, but after {done} tally '{name}' bin {bin} still \
                                 does not pass '{check}'. Its scores may hold rare large \
                                 values the run has not yet outgrown. Variance reduction \
                                 (weight windows) speeds this up, or set total_particles, \
                                 max_runtime or a convergence target to stop sooner."
                            ));
                        }
                    }
                }

                // --- Wall-time budget (max_runtime) early stop ---
                // Stop at the first chunk checkpoint where elapsed wall time has
                // reached the budget. The current chunk is already accumulated,
                // so post-loop finalization yields valid statistics for the
                // histories completed. Under MPI the decision is COLLECTIVE:
                // every rank checks its own elapsed time, then `any_rank_true`
                // OR-reduces across ranks (any rank over budget => all stop) and
                // broadcasts the one stop bit, so ranks break at the SAME
                // checkpoint and never desync the post-loop gather collectives.
                // `any_rank_true` returns the local value for mpi_size == 1, so
                // single-process behaviour is unchanged. Every rank must reach
                // the collective in lockstep, so it runs at every checkpoint
                // when a budget is set (and is skipped entirely when it isn't).
                if settings.max_runtime.is_some() {
                    let local_over = runtime_budget_exhausted(
                        settings.max_runtime,
                        transport_loop_start.elapsed_secs(),
                    );
                    if mpi_ctx.any_rank_true(local_over) {
                        if is_root && self.verbose.summary {
                            let done = particles_before_chunk as usize;
                            let budget = settings.max_runtime.unwrap_or(0.0);
                            println!(
                                "Max runtime ({budget:.3}s) reached after {done} particles; \
                                 stopping early."
                            );
                        }
                        stop_reason = StopReason::MaxRuntime;
                        break;
                    }
                }

                // --- Plain-mode progress for an uncapped run with a stop condition ---
                // A capped run prints a line per chunk and a run with no stop
                // condition prints from its convergence checkpoints; a run that
                // stops on max_runtime or convergence targets would otherwise
                // print nothing until it ends when stdout is not a terminal (a
                // log file, nohup, CI). Same doubling schedule as the
                // until-converged line, with the time left of max_runtime and
                // the targets' projection.
                if is_root
                    && !panel_active
                    && self.verbose.eta
                    && settings.total_particles.is_none()
                    && !until_converged
                {
                    let elapsed = transport_loop_start.elapsed_secs();
                    if elapsed >= next_status {
                        println!(
                            "Progress: {} particles  elapsed {}{}",
                            particles_before_chunk,
                            format_secs(elapsed),
                            stop_condition_eta(settings.max_runtime, targets_ratio, elapsed)
                        );
                        let _ = std::io::stdout().flush();
                        next_status = (elapsed * 2.0).max(elapsed + 1.0).min(elapsed + 60.0);
                    }
                }

                // Live in-place render at this chunk boundary. Refresh the
                // tally snapshot (the heartbeat shows its age) and redraw
                // progress/ETA + tally under the panel lock, so the boundary
                // render and the heartbeat never fight over the cursor.
                // `done` comes from the global counter for consistency with
                // the heartbeat's mid-chunk renders.
                if panel_active {
                    // 0 = uncapped: the renderer shows a count with no %/ETA.
                    let total = settings.total_particles.unwrap_or(0) as u64;
                    let elapsed = transport_loop_start.elapsed_secs();
                    // Exact global particles done through this chunk (the
                    // per-rank counter would undercount under MPI).
                    let done = if total == 0 {
                        particles_before_chunk
                    } else {
                        particles_before_chunk.min(total)
                    };
                    let mut p = live_panel.lock().unwrap_or_else(|e| e.into_inner());
                    p.convergence = convergence_state;
                    if self.verbose.tally_stream {
                        p.tally_values = std::mem::take(&mut stream_lines);
                        p.checkpoint_elapsed_secs = elapsed;
                    }
                    render_live_panel(
                        &mut p,
                        done,
                        total,
                        elapsed,
                        self.verbose.progress,
                        self.verbose.eta,
                        self.verbose.tally_stream,
                        jupyter_status,
                    );
                } else if is_root && !self.verbose.is_silent() {
                    // Plain non-TTY (pipe / CI / file): flush so the appended
                    // progress + tally lines stream out progressively instead
                    // of being block-buffered to the end of the run.
                    let _ = std::io::stdout().flush();
                }
                batch += 1;
            } // end of batch loop
            drop(hb_guard); // stop + join the heartbeat before the summary

            // The chunk cursor now holds the cumulative count through the last
            // fully-accumulated chunk: equal to `total_particles` on a normal
            // run, or the partial count when an early stop broke the loop.
            particles_run = particles_before_chunk;

            // Finalize the live panel: Jupyter's single `\r` line needs a
            // trailing newline so the summary starts on its own line; the
            // plain non-TTY path didn't print a completion line during the
            // loop (its progress lines are start-of-chunk), so emit one here.
            // Report the real count and percentage, which is below 100% after
            // an early stop.
            if jupyter_status {
                println!();
            } else if is_root && !panel_active && self.verbose.shows_progress() && num_chunks > 0 {
                // `num_chunks > 0` only for a capped run, so the total is Some.
                let total = settings.total_particles.unwrap_or(0);
                let done = (particles_run as usize).min(total);
                let pct = done.saturating_mul(100).checked_div(total).unwrap_or(100);
                println!("Progress: {done}/{total} particles ({pct}%)");
                let _ = std::io::stdout().flush();
            }
        }

        // Finalize the per-history Welford accumulator only if any tally
        // actually requested WelfordPerHistory. Combine all per-thread
        // worker states, run the lazy zero-fold, and install per-tally
        // global stats onto each WelfordPerHistory tally so its
        // `get_mean` / `get_standard_deviation` / `total_mean` / `total_std` route
        // through the per-history Welford state. Tallies using BatchedSumSq
        // or Welford are left alone -- their sum / sum_sq /
        // mean / m2 have already been populated by accumulate_batch in
        // the per-batch loop above.
        // Where the run's scores came from, when it traced them.
        let mut score_origins: Option<yamc_tallies::origins::OriginTally> = None;
        if any_welford {
            let combined: Option<yamc_tallies::welford::WelfordWorkerState> = welford_workers
                .into_iter()
                .map(|m| CachePadded::into_inner(m).into_inner())
                .reduce(|a, b| a.combine(b));
            if let Some(mut combined) = combined {
                self.last_importance = combined.importance.take().map(|state| state.tally);
                score_origins = combined.origins.take().map(|state| state.tally);
                let mut global_stats = combined.finalize();
                // A shutdown dose run hands back its folded statistics as
                // they are: the tallies' own layout is the raw one, not the
                // folded.
                // Under MPI the folded statistics fold across ranks as any
                // tally's do, and the class sums, being sums, add.
                if let Some(out) = dose_out.take() {
                    let run = match (&dose, cell_source, &cell_folds) {
                        (Some(d), _, _) => {
                            Some(d.finish(std::mem::take(&mut global_stats.per_tally)))
                        }
                        (None, Some(c), Some(f)) => {
                            Some(c.finish(std::mem::take(&mut global_stats.per_tally), f))
                        }
                        _ => None,
                    };
                    if let Some(mut run) = run {
                        fold_stats_across_ranks(&mpi_ctx, &mut run.per_tally);
                        for sums in &mut run.class_sums {
                            *sums = sum_class_sums(&mpi_ctx, std::mem::take(sums));
                        }
                        *out = Some(run);
                    }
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
                fold_stats_across_ranks(&mpi_ctx, &mut global_stats.per_tally);
                for (i, tally) in tallies.iter().enumerate() {
                    if let Some(ts) = global_stats.per_tally.get(i) {
                        tally.install_finalized(ts.clone());
                    }
                    tally.install_convergence_history(std::mem::take(&mut convergence_history[i]));
                }
            }
        }

        // Transmutation accumulators are rank-local while their normalisation
        // denominator is global, so they must be summed across ranks before any
        // rate is read; without this every inventory came out low
        // by exactly 1/n_ranks. Runs before the barrier below since it is itself
        // collective.
        if let Some(dep_tallies) = &transmutation_tallies {
            dep_tallies.reduce_across_ranks(&mpi_ctx);
        }

        // Final MPI barrier to ensure all ranks finish
        if mpi_size > 1 {
            mpi_ctx.barrier();
        }

        #[cfg(feature = "debug_timing")]
        eprintln!(
            "[TIMING] run_internal particle transport: {:.3}s",
            transport_loop_start.elapsed_secs()
        );

        let transport_secs = transport_loop_start.elapsed_secs();
        let elapsed_secs = start_time.elapsed_secs();
        // Particles actually processed (less than `settings.total_particles` when an
        // early stop fired, and simply the whole count for an uncapped run).
        // Reporting the real count keeps the summary total and the throughput /
        // `last_particles_per_second` accurate, which the figure-of-merit
        // comparison use case relies on.
        let total_particles = settings
            .total_particles
            .map_or(particles_run as usize, |cap| {
                (particles_run as usize).min(cap)
            });
        let particles_per_second = (total_particles as f64 / elapsed_secs) as u64;

        // Store timing results for programmatic access
        self.last_elapsed_secs = Some(elapsed_secs);
        self.last_particles_per_second = Some(particles_per_second);
        self.last_data_load_secs = Some(data_load_secs);
        self.last_transport_secs = Some(transport_secs);
        self.last_stop_reason = Some(stop_reason);
        self.last_particles_run = total_particles;
        // What the weight windows did, summed over ranks so every rank holds
        // the run's totals.
        let mut ww_counts = sum_weight_window_counts(&mpi_ctx, &ww_counts);
        ww_counts.split_budget = self.split_limits.held as u64;
        // A shutdown dose run's own windows count as the model's would; a
        // generation's passes run under stand-ins, which are counted (what a
        // pass's history costs) but not checked.
        let windowed = !self.weight_windows().is_empty()
            || dose_options
                .as_ref()
                .is_some_and(|o| o.windows.is_some() && !o.generation);
        let generation_pass = dose_options
            .as_ref()
            .is_some_and(|o| o.windows.is_some() && o.generation);
        self.last_weight_window_counts = (windowed || generation_pass).then_some(ww_counts);
        self.last_weight_window_coverage = window_coverage;
        let window_maps = sum_weight_window_maps(
            &mpi_ctx,
            ww_map_accumulators
                .iter()
                .zip(self.weight_windows())
                .map(|(acc, w)| acc.snapshot(w))
                .collect(),
        );
        self.last_weight_window_maps = window_maps;
        let score_origins = score_origins.map(|o| sum_score_origins(&mpi_ctx, o));
        let mut run_findings = if windowed {
            crate::ww_diagnose::check_run(
                &ww_counts,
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
        // The tallies against the windows' generation's estimates of them.
        if windowed && dose_options.is_none() && !self.generation_tally_estimates.is_empty() {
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

        // Only root rank prints the summary (or all ranks if single process),
        // and only when the `summary` verbose flag is set.
        if is_root && self.verbose.summary {
            // A shutdown dose run's statistics are folded per step and handed
            // back in its DoseResult; its tallies' own accumulators stay empty,
            // so their per-tally lines would read zero.
            self.print_run_summary(
                elapsed_secs,
                data_load_secs,
                transport_secs,
                total_particles,
                particles_per_second,
                dose_plan.is_none(),
            );
        }
        if is_root && windowed {
            self.report_weight_windows(&ww_counts, &run_findings);
        }
        window_findings.extend(run_findings);
        self.last_weight_window_findings = window_findings;

        // Collect lost particles into the model
        let total_lost = lost_particle_count.load(std::sync::atomic::Ordering::Relaxed);
        self.lost_particles = lost_particles_collected.into_inner().unwrap();
        if total_lost > 0 && is_root {
            yamc_nuclide::output::warn(format!(
                "{total_lost} lost particle(s) detected. Geometry may have gaps."
            ));
        }

        // Merge all collected tracks from all batches
        let all_storages = all_tracks.into_inner().unwrap();
        let mut merged = TrackStorage::new();
        for storage in all_storages {
            merged.tracks.extend(storage.tracks);
        }
        merged.sort();

        // Print tracking summary if enabled, with the "summary" verbosity, so
        // verbose=[] keeps a run with capture_tracks silent.
        if print_tracking_summary && is_root && self.verbose.summary && !merged.tracks.is_empty() {
            println!(
                "Tracked {} particles from {} histories with {} total events",
                merged.tracks.len(),
                merged
                    .tracks
                    .chunk_by(|a, b| a.history == b.history)
                    .count(),
                merged.total_events()
            );
        }

        Ok(merged)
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
        for f in findings
            .iter()
            .filter(|f| f.severity == crate::ww_diagnose::Severity::Warning)
        {
            yamc_nuclide::output::warn(f.printed());
        }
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

    /// Find all cells with transmutable materials, grouped by material_id.
    ///
    /// Returns: material_id -> Vec<cell_index>
    pub(crate) fn find_transmutable_cells(
        &self,
    ) -> Result<HashMap<u32, Vec<usize>>, Box<dyn std::error::Error>> {
        let mut transmutable: HashMap<u32, Vec<usize>> = HashMap::new();

        for (idx, cell) in self.geometry.cells().iter().enumerate() {
            if let Some(material_arc) = self.geometry.material_for(cell) {
                let material = material_arc.as_ref();
                if material.transmutable {
                    material.validate_for_transmutation().map_err(|e| {
                        let label =
                            |id: Option<u32>| id.map_or("without an id".into(), |i| i.to_string());
                        format!(
                            "material {} in cell {} cannot be transmuted: {e}",
                            label(material.get_material_id()),
                            label(cell.cell_id),
                        )
                    })?;
                    let mat_id = material.get_material_id().ok_or_else(|| {
                        format!(
                            "Transmutable material in cell {:?} has no material_id set",
                            cell.cell_id
                        )
                    })?;
                    transmutable.entry(mat_id).or_default().push(idx);
                }
            }
        }

        Ok(transmutable)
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
    /// given (and when reading a report written before this was recorded).
    #[serde(default)]
    pub fine_energy_bins: Vec<Option<Vec<f64>>>,
    /// Per particle, in `particles` order, the relative error of each window
    /// bin's extrapolated flux, in the windows' bin order (see
    /// `WeightWindowGeneratorDeGVR::extrapolation_relative_error`); NaN for a
    /// bin without a window. Saved windows keep their own particle's as a
    /// column of the Arrow file rather than in the JSON, so it is skipped
    /// here; empty for windows saved before it was recorded.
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
/// benchmark suite's cases reach about 30; the full-density tokamak of #107
/// (a 3 m concrete bioshield behind a blanket) about 119, where one
/// generation never reached its detector.
pub const DENSITY_RAMP_OPTICAL_DEPTH: f64 = 50.0;

/// The estimated optical depth a density ramp's first generation runs at: the
/// deepest of the benchmark suite's, whose generations reach their tallies.
pub const DENSITY_RAMP_START_OPTICAL_DEPTH: f64 = 30.0;

/// The most a density ramp raises the density in one step. On the tokamak of
/// #107, windows generated at 40% density and carried to 80% read the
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
/// histories spread over every bin, and on the tokamak of #107 13,328 voxels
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
/// tokamak (#137) mean-free-path cubes there, at the voxel limit, left the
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
/// particles split until their history's limits stopped them (#309).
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
/// heavy-tailed and biased low (#300).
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
/// almost all the importance at them (#300).
const IMPORTANCE_CREDIT_MAX_RELATIVE_ERROR: f64 = 0.5;

/// The relative error at which measuring the tally bins' means stops, within
/// [`IMPORTANCE_TALLY_MEAN_SHARE`] of the budget (95% of the scored bins, as
/// [`yamc_tallies::ConvergenceMetric::BinRelativeError`] counts them). Behind
/// the steel and water layers of the benchmark suite, stopping there cut an
/// adapted mesh's probe's measuring from 9.7 s to 2.7 s and the generation's
/// CPU time by a quarter, for the same figure of merit; a tally whose bins
/// never get there (a 3,204-bin flux map of a labyrinth) is measured for the
/// whole share as before.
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

// ============================================================================
// TESTS
// ============================================================================

// ----------------------------- Tests -----------------------------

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
    use crate::geometry::cell::Cell;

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
        // The full-density tokamak of #107: an estimated optical depth of 119.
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

    use crate::geo::{BoundaryType, Surface};
    use crate::geo::{HalfspaceType, Region};
    use crate::transport::handle_photon_collision;
    use yamc_materials::material::Material;
    use yamc_particle::particle::ParticleType;
    use yamc_source::distribution::angular::AngularDistribution;
    use yamc_source::distribution::energy::Discrete;
    use yamc_source::distribution::spatial::Point;
    use yamc_source::source::{
        ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
    };

    fn particle_source_preflight_model(photon: bool) -> Model {
        let boundary = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            1.0,
            Some(1),
            Some(BoundaryType::Vacuum),
        ));
        let material = Material::new(
            HashMap::from([("Fe56".into(), 1.0)]),
            "atom",
            "g/cm3",
            Some(7.87),
        )
        .unwrap();
        let cell = Cell::new(
            Some(1),
            Region::new_from_halfspace(HalfspaceType::Below(boundary)),
            None,
            Some(0),
        );
        let source = Source {
            space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
            angle: AngularDistribution::Isotropic,
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![1e6], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        };
        let source = if photon {
            ParticleSource::Photon(source)
        } else {
            ParticleSource::Neutron(source)
        };
        Model::new(
            Geometry::new(vec![cell], vec![Arc::new(material)]).unwrap(),
            vec![source],
            vec![],
        )
    }

    #[test]
    fn particle_source_preflight_requires_only_the_particles_in_flight() {
        let mut config = yamc_nuclide::config::Config::new();
        config.set_cross_sections("fendl-3.2d");
        let mut neutron_model = particle_source_preflight_model(false);
        assert!(neutron_model
            .validate_particle_sources(false, &config)
            .is_ok());
        neutron_model.transport_secondary_photons = true;
        let missing = neutron_model
            .validate_particle_sources(true, &config)
            .unwrap_err();
        assert!(missing.contains("photon_cross_section_data"), "{missing}");
        config.default_photon_cross_section = Some("endf-b8.1".into());
        assert!(neutron_model
            .validate_particle_sources(true, &config)
            .is_ok());
        config.default_neutron_cross_section = None;
        let missing = neutron_model
            .validate_particle_sources(true, &config)
            .unwrap_err();
        assert!(missing.contains("neutron_cross_section_data"), "{missing}");
        let photon_model = particle_source_preflight_model(true);
        assert!(photon_model
            .validate_particle_sources(true, &config)
            .is_ok());
    }

    #[test]
    fn particle_source_preflight_checks_n1s_and_each_element() {
        let mut config = yamc_nuclide::config::Config::new();
        config.set_cross_sections("fendl-3.2d");
        let mut model = particle_source_preflight_model(false);
        model.use_decay_photons = true;
        assert!(model
            .validate_particle_sources(model.has_photons(), &config)
            .is_err());
        Arc::make_mut(&mut model.geometry.materials_mut()[0])
            .nuclides
            .insert("O16".into(), 1.0);
        config
            .photon_cross_sections
            .insert("Fe".into(), "endf-b8.1".into());
        let missing = model.validate_particle_sources(true, &config).unwrap_err();
        assert!(missing.contains("'O'"), "{missing}");
        Arc::make_mut(&mut model.geometry.materials_mut()[0])
            .photon_data_paths
            .insert("O".into(), "explicit/O.arrow".into());
        assert!(model.validate_particle_sources(true, &config).is_ok());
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

    /// No nuclear data is read, so this runs anywhere.
    #[test]
    fn convergence_target_matching_no_tally_is_rejected() {
        use yamc_tallies::{ConvergenceMetric, ConvergenceTarget};
        let sphere = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            10.0,
            Some(1),
            Some(BoundaryType::Vacuum),
        ));
        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
        let cell = Cell::new(Some(1), region, None, None);
        let geometry = Geometry::new(vec![cell], vec![]).unwrap();
        let mut tally = Tally::new();
        tally.name = Some("flux".to_string());
        tally.tally_id = Some(7);
        let mut model = Model::new(geometry, vec![], vec![Arc::new(tally)]);
        let target = ConvergenceTarget::new(ConvergenceMetric::RelativeError, 0.01);

        // Matching selectors, and a target on every tally, are accepted.
        model.convergence_targets = vec![
            target.clone().for_name("flux"),
            target.clone().for_id(7),
            target.clone(),
        ];
        assert!(model.validate_convergence_targets().is_ok());

        // A misspelt name or an unknown id names the selector and the tallies.
        model.convergence_targets = vec![target.clone().for_name("flx")];
        let err = model.validate_convergence_targets().unwrap_err();
        assert!(
            err.contains("tally='flx'") && err.contains("'flux' (id=7)"),
            "{err}"
        );
        model.convergence_targets = vec![target.clone().for_id(8)];
        let err = model.validate_convergence_targets().unwrap_err();
        assert!(err.contains("tally_id=8"), "{err}");

        // With no tallies at all, even an unselected target has nothing to watch.
        model.tallies.clear();
        model.convergence_targets = vec![target];
        let err = model.validate_convergence_targets().unwrap_err();
        assert!(err.contains("no tallies"), "{err}");
    }

    /// No nuclear data is read, so this runs anywhere.
    #[test]
    fn a_decay_photon_model_reports_photons() {
        let sphere = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            10.0,
            Some(1),
            Some(BoundaryType::Vacuum),
        ));
        let mat = Material::new(
            HashMap::from([("Fe56".into(), 1.0)]),
            "atom",
            "g/cm3",
            Some(7.874),
        )
        .unwrap();
        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
        let cell = Cell::new(Some(1), region, None, Some(0));
        let geometry = Geometry::new(vec![cell], vec![Arc::new(mat)]).unwrap();
        let mut model = Model::new(geometry, vec![], vec![]);

        // Neither flag, no photon source: nothing in flight, nothing to load.
        assert!(!model.has_photons());
        assert!(model.required_elements().is_empty());

        // Decay photons alone. This is the state Python forbids and Rust
        // allows, and the one the predicate used to miss.
        model.use_decay_photons = true;
        assert!(model.has_photons());
        assert_eq!(model.required_elements(), vec!["Fe".to_string()]);
    }

    /// No nuclear data is read, so this runs anywhere.
    #[test]
    fn each_nuclide_is_wanted_at_the_temperatures_of_the_materials_holding_it() {
        let material = |nuclides: &[&str], temperature: Option<&str>| {
            let mut mat = Material::new(
                nuclides.iter().map(|n| (n.to_string(), 1.0)).collect(),
                "atom",
                "g/cm3",
                Some(1.0),
            )
            .unwrap();
            if let Some(t) = temperature {
                mat.set_temperature(t);
            }
            Arc::new(mat)
        };
        let materials = vec![
            material(&["Li6", "Fe56"], Some("294")),
            material(&["Li6"], Some("600K")),
            material(&["Fe56", "O16"], None),
        ];
        let cells = (0..materials.len())
            .map(|i| {
                let sphere = Arc::new(Surface::sphere(
                    0.0,
                    0.0,
                    0.0,
                    1.0 + i as f64,
                    Some(i + 1),
                    Some(BoundaryType::Vacuum),
                ));
                let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
                Cell::new(Some(i as u32 + 1), region, None, Some(i as u32))
            })
            .collect();
        let geometry = Geometry::new(cells, materials).unwrap();
        let model = Model::new(geometry, vec![], vec![]);

        let wanted = model.required_temperatures();
        let labels = |l: &[&str]| Some(l.iter().map(|s| s.to_string()).collect());
        // Two materials at two temperatures: both, spelled without the `K`.
        assert_eq!(wanted["Li6"], labels(&["294", "600"]));
        // A material with no temperature loads every temperature, whatever
        // another material holding the nuclide is at.
        assert_eq!(wanted["Fe56"], None);
        assert_eq!(wanted["O16"], None);
        assert_eq!(wanted.len(), 3);
    }

    /// Smoke test: run photon transport through an Fe sphere.
    /// Verifies the transport loop doesn't crash and particles are processed.
    #[test]
    fn test_transport_secondary_photons_fe_sphere() {
        // Skip if test data not available
        if !std::path::Path::new("tests/Fe.arrow").exists()
            || !std::path::Path::new("tests/Fe56.arrow").exists()
        {
            eprintln!("Skipping test_transport_secondary_photons_fe_sphere: test data not found");
            return;
        }

        // Configure global Config so ensure_nuclides_loaded() can find Fe56
        {
            let mut config = yamc_nuclide::config::Config::global();
            config.set_cross_section("Fe56", Some("tests/Fe56.arrow"));
        }

        // Create a sphere of Fe with vacuum boundary
        let sphere = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            10.0,
            Some(1),
            Some(BoundaryType::Vacuum),
        ));

        // Fe material
        let mut mat = Material::new(
            HashMap::from([("Fe56".into(), 1.0)]),
            "atom",
            "g/cm3",
            Some(7.874),
        )
        .unwrap();
        mat.set_temperature("294");
        mat.photon_data_paths
            .insert("Fe".to_string(), "tests/Fe.arrow".to_string());

        // Cell: inside sphere (Below = negative halfspace = inside)
        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere.clone()));
        let cell = Cell::new(Some(1), region, None, Some(0));

        let geometry = Geometry::new(vec![cell], vec![Arc::new(mat)]).unwrap();

        // Photon source at origin, 1 MeV
        let source = ParticleSource::Photon(Source {
            space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
            angle: AngularDistribution::Isotropic,
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![1_000_000.0], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        });

        // transport_secondary_photons is auto-enabled since source particle type is Photon
        let mut model = Model::new(geometry, vec![source], vec![]);
        model.photon_cutoff_energy = 1000.0;
        model
            .simulate_transport(&TransportSettings {
                total_particles: Some(100),
                ..Default::default()
            })
            .unwrap();

        // If we get here without panic, photon transport works
        assert!(
            model.last_elapsed_secs.is_some(),
            "Model should have run timing data"
        );
        assert!(
            model.last_particles_per_second.unwrap_or(0) > 0,
            "Should have processed particles"
        );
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

    /// Test handle_photon_collision directly with Fe photon data.
    #[test]
    fn test_handle_photon_collision_fe() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;

        if !std::path::Path::new("tests/Fe.arrow").exists() {
            eprintln!("Skipping: tests/Fe.arrow not found");
            return;
        }

        // Set up Fe material with photon data
        let mut mat = Material::new(
            HashMap::from([("Fe56".into(), 1.0)]),
            "atom",
            "g/cm3",
            Some(7.874),
        )
        .unwrap();
        mat.set_temperature("294");

        // Load nuclide data directly via read_nuclear_data (avoids global Config dependency)
        let mut nuclide_map = HashMap::new();
        nuclide_map.insert("Fe56".to_string(), "tests/Fe56.arrow".to_string());
        mat.read_nuclear_data(&nuclide_map, None).unwrap();
        mat.calculate_macroscopic_xs(&vec![1], true);

        let mut photon_paths = HashMap::new();
        photon_paths.insert("Fe".to_string(), "tests/Fe.arrow".to_string());
        mat.init_photon_data(&photon_paths).unwrap();

        let mut rng = StdRng::seed_from_u64(42);
        let n = 1000;
        let mut coherent = 0;
        let mut incoherent = 0;
        let mut photoelectric = 0;
        let mut pair_prod = 0;

        for _ in 0..n {
            let mut particle = yamc_particle::particle::Particle::new(
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0],
                1_000_000.0, // 1 MeV
            );
            particle.particle_type = ParticleType::Photon;
            particle.weight = 1.0;
            particle.alive = true;

            let mut photon_xs = yamc_materials::PhotonXsCache::default();
            let macro_xs = mat.cached_photon_xs(particle.energy, &mut photon_xs);
            let mut bank = ParticleBank::new();

            let crate::transport::PhotonCollision { mt, .. } = handle_photon_collision(
                &mut particle,
                &mat,
                &macro_xs,
                &photon_xs,
                &mut bank,
                1000.0,
                None,
                &mut rng,
            );

            match mt {
                502 => {
                    coherent += 1;
                    assert!(particle.alive, "Coherent: particle should stay alive");
                    assert!(
                        (particle.energy - 1_000_000.0).abs() < 1e-6,
                        "Coherent: no energy change"
                    );
                }
                504 => {
                    incoherent += 1;
                    assert!(particle.alive, "Incoherent: particle should stay alive");
                    assert!(
                        particle.energy < 1_000_000.0,
                        "Incoherent: energy should decrease"
                    );
                    assert!(
                        particle.energy > 0.0,
                        "Incoherent: energy should be positive"
                    );
                }
                mt if mt >= 534 => {
                    photoelectric += 1;
                    assert!(
                        !particle.alive,
                        "Photoelectric: particle should be absorbed"
                    );
                }
                515 => {
                    pair_prod += 1;
                    assert!(
                        !particle.alive,
                        "Pair production: particle should be absorbed"
                    );
                    // Should have banked 2 annihilation photons
                    assert_eq!(
                        bank.len(),
                        2,
                        "Pair production should bank 2 annihilation photons"
                    );
                }
                _ => {}
            }
        }

        // At 1 MeV for Fe, incoherent (Compton) should dominate
        assert!(
            incoherent > coherent,
            "At 1 MeV, Compton should dominate over Rayleigh: {incoherent} vs {coherent}"
        );
        // All reactions should sum to n
        let total = coherent + incoherent + photoelectric + pair_prod;
        assert_eq!(total, n, "All collisions should produce a valid reaction");
    }

    /// Test coupled n-gamma: neutron source in Fe sphere with transport_secondary_photons=true.
    /// Verifies that secondary photons are produced from neutron collisions and transported.
    #[test]
    fn test_coupled_neutron_gamma_fe_sphere() {
        if !std::path::Path::new("tests/Fe.arrow").exists()
            || !std::path::Path::new("tests/Fe56.arrow").exists()
        {
            eprintln!("Skipping test_coupled_neutron_gamma_fe_sphere: test data not found");
            return;
        }

        // Configure global Config for Fe56 nuclide data
        {
            let mut config = yamc_nuclide::config::Config::global();
            config.set_cross_section("Fe56", Some("tests/Fe56.arrow"));
        }

        // Create a sphere of Fe
        let sphere = Arc::new(Surface::sphere(
            0.0,
            0.0,
            0.0,
            10.0,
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
        mat.photon_data_paths
            .insert("Fe".to_string(), "tests/Fe.arrow".to_string());

        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere.clone()));
        let cell = Cell::new(Some(1), region, None, Some(0));
        let geometry = Geometry::new(vec![cell], vec![Arc::new(mat)]).unwrap();

        // NEUTRON source at origin, 14 MeV (high energy to ensure photon production)
        let source = ParticleSource::Neutron(Source {
            space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
            angle: AngularDistribution::Isotropic,
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![14_000_000.0], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        });

        let mut model = Model::new(geometry, vec![source], vec![]);
        model.transport_secondary_photons = true;
        model.photon_cutoff_energy = 1000.0;
        model
            .simulate_transport(&TransportSettings {
                total_particles: Some(100),
                ..Default::default()
            })
            .unwrap();

        // If we get here without panic, coupled n-gamma transport works
        assert!(
            model.last_elapsed_secs.is_some(),
            "Model should have run timing data"
        );
        assert!(
            model.last_particles_per_second.unwrap_or(0) > 0,
            "Should have processed particles"
        );
    }

    /// Test that lost particles are collected (not panicked) when geometry has a gap.
    ///
    /// Creates a void sphere (no material) with a transmission boundary and no
    /// surrounding cell. Particles cross the sphere surface and get lost.
    #[test]
    fn test_lost_particles_collected() {
        use crate::geo::SurfaceKind;

        // Inner sphere: transmission boundary (particles cross into the gap)
        let sphere = Arc::new(Surface {
            surface_id: Some(1),
            kind: SurfaceKind::Sphere {
                x0: 0.0,
                y0: 0.0,
                z0: 0.0,
                radius: 5.0,
            },
            boundary: BoundaryType::Transmission,
            name: None,
        });

        // Single cell: inside the sphere, void (no material)
        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere.clone()));
        let cell = Cell::new(Some(1), region, Some("inner_void".to_string()), None);
        let geometry = Geometry::new(vec![cell], Vec::new()).unwrap();

        // Monodirectional source: shoots particles in +z direction
        let source = ParticleSource::Neutron(Source {
            space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
            angle: AngularDistribution::new_monodirectional(0.0, 0.0, 1.0).unwrap(),
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![1_000_000.0], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        });

        let mut model = Model::new(geometry, vec![source], vec![]);
        model.max_lost_particles = 10; // Allow up to 10
        model
            .simulate_transport(&TransportSettings {
                total_particles: Some(5),
                threads: Some(1), // single thread for determinism
                ..Default::default()
            })
            .unwrap();

        // All 5 particles should be lost (they cross the sphere into nothing)
        assert_eq!(
            model.lost_particles.len(),
            5,
            "Expected 5 lost particles, got {}",
            model.lost_particles.len()
        );

        // Check diagnostic info is populated
        for lp in &model.lost_particles {
            assert_eq!(lp.particle_type, ParticleType::Neutron);
            assert_eq!(lp.last_cell_id, Some(1));
            assert_eq!(lp.last_cell_name.as_deref(), Some("inner_void"));
            assert_eq!(lp.surface_id, Some(1));
            assert!(lp.energy > 0.0);
            // Position should be near the sphere surface (r ≈ 5.0)
            let r =
                (lp.position[0].powi(2) + lp.position[1].powi(2) + lp.position[2].powi(2)).sqrt();
            assert!(
                (r - 5.0).abs() < 0.01,
                "Lost particle should be near sphere surface, got r={}",
                r
            );
        }
    }

    /// Test that exceeding max_lost_particles stops the run
    /// with an error, and keeps the particles that were lost.
    #[test]
    fn test_max_lost_particles_exceeded() {
        use crate::geo::SurfaceKind;

        let sphere = Arc::new(Surface {
            surface_id: Some(1),
            kind: SurfaceKind::Sphere {
                x0: 0.0,
                y0: 0.0,
                z0: 0.0,
                radius: 5.0,
            },
            boundary: BoundaryType::Transmission,
            name: None,
        });

        let region = Region::new_from_halfspace(HalfspaceType::Below(sphere.clone()));
        let cell = Cell::new(Some(1), region, None, None);
        let geometry = Geometry::new(vec![cell], Vec::new()).unwrap();

        let source = ParticleSource::Neutron(Source {
            space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
            angle: AngularDistribution::new_monodirectional(0.0, 0.0, 1.0).unwrap(),
            energy: SourceEnergyDistribution::Discrete(
                Discrete::new(vec![1_000_000.0], vec![1.0]).unwrap(),
            ),
            strength: 1.0,
        });

        // Allow only 3 lost particles, but run 10
        let mut model = Model::new(geometry, vec![source], vec![]);
        model.max_lost_particles = 3;
        let error = model
            .simulate_transport(&TransportSettings {
                total_particles: Some(10),
                threads: Some(1),
                ..Default::default()
            })
            .unwrap_err();
        assert!(
            error.contains("Maximum lost particles exceeded (4 > 3)"),
            "{error}"
        );
        assert_eq!(model.lost_particles.len(), 4);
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

    /// A many-source model is what a parametric plasma source builds, so the
    /// fast path must pick exactly the source the walk would have.
    #[test]
    fn selector_sampling_matches_the_linear_walk() {
        use rand::rngs::StdRng;
        use rand::SeedableRng;
        use yamc_source::source::SourceSelector;

        // Uneven strengths, including a zero-strength source that must never
        // be selected, and a repeated value so ties resolve the same way.
        let strengths = [3.0, 0.0, 1.0, 1.0, 7.5, 0.25];
        let sources: Vec<ParticleSource> = strengths
            .iter()
            .enumerate()
            .map(|(index, strength)| {
                ParticleSource::Neutron(Source {
                    space: SourceSpatialDistribution::Point(Point::new([index as f64, 0.0, 0.0])),
                    angle: AngularDistribution::Isotropic,
                    energy: SourceEnergyDistribution::Discrete(
                        Discrete::new(vec![1.0e6], vec![1.0]).unwrap(),
                    ),
                    strength: *strength,
                })
            })
            .collect();
        let model = Model::new(
            Geometry::new(
                vec![Cell::new(
                    Some(1),
                    Region::new_from_halfspace(HalfspaceType::Below(Arc::new(Surface::sphere(
                        0.0,
                        0.0,
                        0.0,
                        10.0,
                        Some(1),
                        Some(BoundaryType::Vacuum),
                    )))),
                    None,
                    None,
                )],
                vec![],
            )
            .unwrap(),
            sources,
            vec![],
        );

        let selector = SourceSelector::new(&model.sources);
        assert_eq!(selector.total(), 12.75);
        let mut walk_rng = StdRng::seed_from_u64(5);
        let mut selector_rng = StdRng::seed_from_u64(5);
        for _ in 0..2000 {
            let walked = model.sample_source(&mut walk_rng);
            let selected = model.sample_source_with(&selector, &mut selector_rng);
            assert_eq!(walked.position, selected.position);
            // The zero-strength source sits at x = 1 and must never emit.
            assert_ne!(selected.position[0], 1.0);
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
