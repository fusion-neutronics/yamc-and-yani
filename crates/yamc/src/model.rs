mod generation;
mod run;

pub(crate) use generation::{
    raise_unresolved_windows, windows_from_entered_weight, IMPORTANCE_LOBE_MIN_SCORED,
    IMPORTANCE_MIN_ENTRIES, IMPORTANCE_MIN_SCORED,
};
pub use generation::{
    DeGVRPass, DeGVRReport, GenerationPilots, LocalGeneration, PilotRun, WindowMeshAdaptation,
    DEFAULT_WINDOW_MESH_MAX_VOXELS, DEFAULT_WINDOW_MESH_MIN_VOXELS, DENSITY_RAMP_MAX_STEP,
    DENSITY_RAMP_MAX_VOXELS, DENSITY_RAMP_OPTICAL_DEPTH, DENSITY_RAMP_SPLIT_LIMITS,
    DENSITY_RAMP_START_OPTICAL_DEPTH, DENSITY_RAMP_START_SHARE, PILOT_MIN_SECS, PILOT_SHARE,
    WINDOW_MESH_EFOLDS_PER_VOXEL, WINDOW_MESH_GRADIENT_QUANTILE, WINDOW_MESH_IMPORTANCE_CAP,
    WINDOW_MESH_IMPORTANCE_FLOOR, WINDOW_MESH_IMPORTANCE_TARGET, WINDOW_MESH_MAX_ASPECT,
    WINDOW_MESH_PROBE_EXPLORE_SHARE, WINDOW_MESH_PROBE_IMPORTANCE_TARGET,
    WINDOW_MESH_PROBE_RELATIVE_ERROR, WINDOW_MESH_PROBE_SHARE, WINDOW_MESH_PROBE_VOXELS,
};
#[cfg(all(feature = "gpu", not(target_os = "macos")))]
pub(crate) use run::convergence_targets_met;
pub use run::StopReason;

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
    cell_mean_chord, transport_particle, transport_particle_woodcock, TransportCtx, Walk,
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
    /// (see [`TransportDataUncertainty`]). `None` adds no replica weights.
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
    /// Ids of surfaces to stop particles at and save them, read back from
    /// [`Model::last_surface_source`] (see [`crate::surface_source`]).
    /// Default: none.
    pub record_surfaces: Vec<usize>,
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
            record_surfaces: Vec::new(),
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
    #[serde(serialize_with = "crate::variance_reduction::serialize_sources")]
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
    /// The particles the last run stopped at `record_surfaces`; `None` when it
    /// recorded none of its surfaces.
    #[serde(skip)]
    pub last_surface_source: Option<yamc_source::surface_source::SurfaceSource>,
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
            .any(|source| source.emits(yamc_particle::particle::ParticleType::Neutron))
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
                .any(|s| s.emits(yamc_particle::particle::ParticleType::Photon))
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
        Self::with_geometry(GeometryKind::Csg(geometry), sources, tallies)
    }

    fn with_geometry(
        geometry: GeometryKind,
        sources: Vec<ParticleSource>,
        tallies: Vec<Arc<Tally>>,
    ) -> Self {
        Model {
            geometry,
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
            last_surface_source: None,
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
        Self::with_geometry(
            GeometryKind::Mesh(Box::new(mesh_geometry)),
            sources,
            tallies,
        )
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

    /// What a plot page samples source points from in the browser:
    /// `{"sources": [{strength, spatial}, ...]}`. `None` without a
    /// source given as distributions.
    ///
    /// The page cannot sample the shape of a plasma, so a flux shell's
    /// `spatial` is `{"Sampled": [[x, y, z], ...]}`, positions in cm drawn
    /// here for the page to pick from: about 20,000 over the whole plasma.
    pub fn source_distributions(&self) -> Option<serde_json::Value> {
        const POSITIONS: f64 = 20_000.0;
        let sources: Vec<_> = self.sources.iter().filter_map(|s| s.source()).collect();
        let total: f64 = sources.iter().map(|s| s.strength).sum();
        let mut rng = FastRng::new(0x5EED_3637);
        let sources: Vec<_> = sources
            .into_iter()
            .map(|s| {
                let spatial = match &s.space {
                    SourceSpatialDistribution::FluxShell(_) => {
                        let count = (POSITIONS * s.strength / total).ceil().max(1.0) as usize;
                        let positions: Vec<_> = (0..count)
                            .map(|_| {
                                s.space
                                    .sample(&mut rng)
                                    .map(|x| (100.0 * x).round() / 100.0)
                            })
                            .collect();
                        serde_json::json!({ "Sampled": positions })
                    }
                    space => serde_json::json!(space),
                };
                serde_json::json!({ "strength": s.strength, "spatial": spatial })
            })
            .collect();
        (!sources.is_empty()).then(|| serde_json::json!({ "sources": sources }))
    }

    /// Sample a particle using a [`SourceSelector`] built beforehand from
    /// this model's sources.
    ///
    /// Identical in every respect to [`Model::sample_source`] -- same RNG
    /// draws, same source for the same draw -- but the strength walk is a
    /// binary search instead of a scan, which is what makes a many-source
    /// model (a parametric plasma source is hundreds of shells)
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
        let Some(SourceSpatialDistribution::Mesh(mesh)) = source.source().map(|s| &s.space) else {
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
            let Some(SourceSpatialDistribution::Mesh(mesh)) = source.source().map(|s| &s.space)
            else {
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
    /// A particle born outside the geometry is lost, so a run whose source
    /// misses the geometry would only stop once `max_lost_particles` was
    /// exceeded, with a message about vacuum boundaries. This samples
    /// [`SOURCE_SITE_CHECKS`] source particles by strength, as transport does,
    /// on a stream of their own (the transport's streams are untouched), and
    /// refuses the model when more of them land in no cell than
    /// `max_lost_particles` allows, naming the source, a site and the
    /// geometry's extent. A run of that many particles would have stopped on
    /// the same particles.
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
            .filter_map(|s| s.source())
            .try_for_each(|s| s.energy.check())?;
        let highest = self
            .sources
            .iter()
            .filter(|s| s.emits(yamc_particle::particle::ParticleType::Neutron))
            .map(|s| match s.recorded() {
                Some(r) => crate::surface_source::highest_neutron_energy(r),
                None => s.source().map_or(0.0, |s| s.energy.max_energy()),
            })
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

// ============================================================================
// TESTS
// ============================================================================

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use crate::geometry::cell::Cell;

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

        // Decay photons alone: the state Python forbids and Rust allows, which
        // the predicate must not miss.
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
}
