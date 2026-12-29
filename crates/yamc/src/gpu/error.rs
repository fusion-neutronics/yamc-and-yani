//! Errors a GPU run returns: [`GpuTranslateError`] for a model the kernels
//! cannot represent, inside [`GpuDispatchError`] for everything else that can
//! stop one. `compute='gpu'` (or a named adapter) raises either as a Python
//! `ValueError` with its display string, except for a missing device or a
//! driver that cannot be used, which are `RuntimeError`s.

use std::fmt;

use yamc_gpu::{GpuDriverError, GpuInitError, GpuSelectError};
use yamc_particle::particle::ParticleType;

/// A feature of the model the GPU kernels have no arm for.
#[derive(Debug, Clone, PartialEq)]
pub enum GpuTranslateError {
    /// Mesh geometry isn't supported by the GPU kernel -- only CSG.
    MeshGeometryUnsupported,
    /// A CSG cell hosts a body (a CSG universe or mesh body); the kernel
    /// has no body tracking.
    BodiesUnsupported,
    /// A surface boundary condition the kernel has no arm for: it only
    /// transmits or kills (vacuum).
    BoundaryUnsupported { boundary: &'static str },
    /// A surface kind the kernel has no arm for yet: flux, offset and
    /// implicit surfaces run on the CPU only for now.
    SurfaceKindUnsupported { kind: &'static str },
    /// A cell uses a region that the GPU kernel can't represent.
    /// Examples: nested boolean operations beyond an AABB, infinite
    /// extents, regions whose bounding box can't be derived.
    CellRegionUnsupported {
        cell_id: Option<u32>,
        reason: String,
    },
    /// The run replays a recorded surface source or records one, which only
    /// the CPU does: a history there starts any number of particles.
    SurfaceSourceUnsupported,
    /// A photon source reached the NEUTRON translation. Defensive: the
    /// dispatch routes photon-source models to the photon kernel first.
    /// Coupled neutron->photon transport (`transport_secondary_photons`) and
    /// N1S decay photons both run on the GPU, so neither is rejected here.
    PhotonSourceOnNeutronPath,
    /// A material extracted XS that didn't include both elastic and
    /// absorption -- usually means the source data is missing the MT.
    MissingReactionData { material: String, mt: i32 },
    /// A nuclide carries neutron-emitting MTs the kernel has no slot for, at a
    /// cross section large enough to bias the answer. Those
    /// channels fall into the GPU's derived absorption, so it would kill
    /// neutrons the CPU scatters. Refused rather than run quietly wrong.
    UnslottedScatterMts { material: String, detail: String },
    /// The translation found no usable temperature on a nuclide.
    NoLoadedTemperature { nuclide: String, material: String },
    /// `Model.sources` is empty.
    NoSources,
    /// `n_particles == 0`.
    NoParticles,
}

impl fmt::Display for GpuTranslateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MeshGeometryUnsupported => write!(
                f,
                "mesh geometry is not supported by the GPU kernel -- use CSG geometry"
            ),
            Self::BodiesUnsupported => write!(
                f,
                "bodies (Cell(bodies=...)) are not supported by the GPU \
                 kernel -- run with compute='cpu'"
            ),
            Self::BoundaryUnsupported { boundary } => write!(
                f,
                "{boundary} boundaries are not supported by the GPU kernel yet -- run with \
                 compute='cpu'"
            ),
            Self::SurfaceKindUnsupported { kind } => write!(
                f,
                "{kind} surfaces are not supported by the GPU kernel yet -- run with compute='cpu'"
            ),
            Self::CellRegionUnsupported { cell_id, reason } => match cell_id {
                Some(id) => write!(f, "cell {id}: region not supported on GPU ({reason})"),
                None => write!(f, "cell: region not supported on GPU ({reason})"),
            },
            Self::SurfaceSourceUnsupported => write!(
                f,
                "recording or replaying a surface source is CPU only: use compute='cpu'"
            ),
            Self::PhotonSourceOnNeutronPath => write!(
                f,
                "a photon source reached the GPU neutron translation; photon sources \
                 belong to the photon kernel"
            ),
            Self::MissingReactionData { material, mt } => write!(
                f,
                "material `{material}`: nuclide is missing reaction MT={mt} \
                 (need elastic=2 and capture=102 for the GPU kernel)"
            ),
            Self::UnslottedScatterMts { material, detail } => {
                write!(f, "material `{material}`: {detail}")
            }
            Self::NoLoadedTemperature { nuclide, material } => write!(
                f,
                "material `{material}`: nuclide `{nuclide}` has no loaded temperature data"
            ),
            Self::NoSources => write!(f, "model has no sources"),
            Self::NoParticles => write!(f, "n_particles must be > 0"),
        }
    }
}

impl std::error::Error for GpuTranslateError {}

/// Errors `run_on_gpu` can return.
///
/// Wraps the lower-level `GpuInitError` (no usable GPU on this host)
/// and `GpuTranslateError` (model uses something the kernel can't
/// represent) so callers see one error type.
#[derive(Debug)]
pub enum GpuDispatchError {
    GpuUnavailable(GpuInitError),
    /// `compute='gpu <name>'` named an adapter not present on this host.
    /// Carries a message listing the valid adapter names. Distinct from
    /// `GpuUnavailable` so the Python layer can surface it as a `ValueError`
    /// (a user-input error) rather than a `RuntimeError`.
    AdapterNotFound(String),
    /// The GPU's driver would compile the neutron kernels wrongly as it is
    /// set up; the message names the environment variable to set.
    Driver(GpuDriverError),
    Translate(GpuTranslateError),
    /// Tally filters outside the supported set. Each tally must carry a
    /// spatial binner -- a `CellFilter`, a `MaterialFilter` and/or a
    /// `MeshFilter`, or a `SurfaceFilter` for a surface current -- with an
    /// optional `EnergyFilter`, `EnergyFunctionFilter` and/or a
    /// `ParticleTypeFilter` matching the pass (`particle`), and nothing else.
    UnsupportedTallyFilters {
        tally_index: usize,
        found: Vec<&'static str>,
        particle: ParticleType,
    },
    /// A surface tally names a surface id that bounds no cell of the
    /// geometry, so no crossing could ever score into it. The CPU refuses
    /// the same model.
    SurfaceNotInGeometry {
        tally_index: usize,
        surface_id: usize,
    },
    /// Tally has more than one score, or a score the kernel can't
    /// estimate (only `Flux`, `ReactionRate(total)`, and
    /// `ReactionRate(absorption)` are supported).
    UnsupportedTallyScore {
        tally_index: usize,
        reason: String,
    },
    /// `model.variance_reduction` holds a technique the kernels do not play
    /// (a shutdown dose's windows); refusing keeps the requested technique
    /// honest instead of silently ignoring it.
    VarianceReductionUnsupported,
    /// Weight windows the kernels cannot honour. `reason` names what these
    /// windows ask for and how to turn it off.
    WeightWindowsUnsupported {
        reason: String,
    },
    /// A tally asked for its covariance, which needs per-history state the
    /// GPU kernels do not keep.
    TallyCovarianceUnsupported {
        tally_index: usize,
    },
    /// Energy filter must define at least one bin (i.e. `bins.len() >=
    /// 2`). Arbitrary bin edges (VITAMIN-J,
    /// EALF, custom) are passed straight through to the kernel.
    EnergyBinsTooFew {
        tally_index: usize,
    },
    /// Cell filter references a cell ID that doesn't exist in the
    /// model's geometry.
    CellNotInGeometry {
        tally_index: usize,
        cell_id: u32,
    },
    /// `Model::ensure_photon_data_for_gpu` failed -- a photon model's
    /// materials are missing photon data (`photon_data_paths` empty). Also a
    /// N1S run whose decay-photon data cannot be prepared, an unset
    /// transmutation source among the reasons.
    PhotonDataPrep(String),
    /// A mesh source limited to cells or materials it cannot emit in.
    InvalidSource(String),
    /// Cells that overlap.
    InvalidGeometry(String),
    /// `Model::ensure_nuclear_data_loaded` or
    /// `Model::ensure_neutron_temperatures_for_gpu` failed -- a nuclide has no
    /// data source, or a material is labelled with a temperature its nuclide
    /// data cannot be widened to.
    NeutronDataPrep(String),
    /// A launch banked more particles for relaunch than its device bank holds.
    /// The ones that did not fit are lost, which would bias every tally low, so
    /// the run stops.
    BankOverflow {
        overflow: u64,
        count: u64,
        capacity: usize,
    },
    /// Banked neutrons were still waiting after the drain's last generation;
    /// dropping them would bias every tally low, so the run stops.
    BankNotDrained {
        pending: usize,
        generations: usize,
    },
    /// A mixed neutron+photon primary source combined with N1S decay photons
    /// (`use_decay_photons`). Secondary-photon production
    /// (`transport_secondary_photons`) IS supported on the mixed path: the
    /// neutron share runs through the coupled kernel and its secondary bank is
    /// transported alongside the primary photons. Only the decay-photon
    /// coupling on top of a mixed source is unimplemented.
    MixedSourceWithSecondariesUnsupported,
    /// A virtual-overlay tally (`response=`, i.e. `multiply_density == false`).
    /// The kernel scores the CELL material's macroscopic XS; the overlay regime
    /// scores a different material's response across the whole geometry, void
    /// included. The kernel has no machinery for it, so the validator has to
    /// tell it from an ordinary tally: scored as one it would silently return the
    /// plain cell-material score (11.8x off for a nuclide response).
    OverlayTallyUnsupported {
        tally_index: usize,
    },
    /// A tally binned by (element, cell) mesh parts, which only the CPU scores.
    MeshPartsUnsupported {
        tally_index: usize,
    },
    /// A tally whose energy function holds a separate curve per particle
    /// (`dose_coefficients=("neutron_photon", ...)`), which only the CPU scores.
    ParticleEnergyFunctionUnsupported {
        tally_index: usize,
    },
    /// An uncapped run (`total_particles = None`) with no `max_runtime`. The
    /// GPU launch loop has no other stop condition, so it would launch forever.
    /// Rejected up front. The Python layer's own "at least one stop condition"
    /// guard fires first, so from Python this is unreachable.
    UncappedWithoutRuntime,
    /// A convergence target matches no tally (see
    /// `Model::validate_convergence_targets`), or watches per-bin errors, which
    /// the GPU launch loop does not checkpoint. Carries the message.
    InvalidConvergenceTarget(String),
    /// Histories in a launch were still transporting when they hit
    /// `Model::gpu_max_steps_per_particle`. Their remaining track length was never
    /// scored, so every tally they touched is under-counted, by an amount
    /// nothing downstream can correct, so the run fails at the first launch
    /// that truncates, at every verbosity (a truncated flux must not pass for a
    /// converged one). The CPU never truncates (it runs every history to
    /// completion), so the remedy is a higher cap or the CPU.
    ///
    /// Under MPI this is raised rank-locally like every other launch-loop
    /// error here (`BankOverflow`, `MaxLostParticlesExceeded`): a rank
    /// that truncates returns before the collective tally reduction while the
    /// others wait in it. Making launch-loop errors collective is a separate
    /// piece of work; until then a binding cap under MPI shows up as a stuck
    /// run rather than a message, which is still not a wrong answer.
    HistoriesTruncated {
        truncated: usize,
        launched: usize,
        max_steps: u32,
    },
    /// More than `Model::max_lost_particles` histories ended in no cell, i.e.
    /// the geometry does not cover the space particles reached.
    /// The GPU twin of the CPU's `handle_lost_particle` abort: same cause, same
    /// remedy, checked at each launch boundary (so the reported count can
    /// overshoot the cap by up to one launch's losses, where the CPU stops at
    /// the exact particle). `records` carries the diagnostics, which
    /// `run_on_gpu_with_device` also copies onto `Model::lost_particles` so they
    /// stay inspectable after the failure.
    MaxLostParticlesExceeded {
        count: u64,
        max: usize,
        records: Vec<crate::util::lost_particle::LostParticle>,
    },
}

impl fmt::Display for GpuDispatchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GpuUnavailable(e) => write!(f, "GPU unavailable: {e}"),
            Self::AdapterNotFound(msg) => write!(f, "{msg}"),
            Self::Driver(e) => write!(f, "{e}"),
            Self::Translate(e) => write!(f, "{e}"),
            Self::UnsupportedTallyFilters {
                tally_index,
                found,
                particle,
            } => write!(
                f,
                "compute='gpu' tally {tally_index}: needs cells=, materials= and/or mesh=, \
                 or surfaces= for a surface current, with optional energy_bins=, \
                 energy_function= and particle= ({particle:?} in this pass); got [{}]",
                found.join(", ")
            ),
            Self::SurfaceNotInGeometry {
                tally_index,
                surface_id,
            } => write!(
                f,
                "compute='gpu' tally {tally_index}: a surface tally names surface id \
                 {surface_id}, but no cell in the geometry is bounded by it"
            ),
            Self::UnsupportedTallyScore {
                tally_index,
                reason,
            } => {
                write!(
                    f,
                    "compute='gpu' tally {tally_index}: score not supported: {reason}"
                )
            }
            Self::VarianceReductionUnsupported => write!(
                f,
                "compute='gpu' supports survival biasing and weight windows \
                 only; a shutdown dose's windows run on the CPU. Remove that \
                 variance_reduction entry or run on the CPU."
            ),
            Self::WeightWindowsUnsupported { reason } => write!(
                f,
                "compute='gpu' cannot run these weight windows: {reason}. Or run on \
                 the CPU."
            ),
            Self::TallyCovarianceUnsupported { tally_index } => write!(
                f,
                "compute='gpu' tally {tally_index}: covariance=True needs the per-history \
                 scores the GPU kernels do not keep. Run it on the CPU."
            ),
            Self::EnergyBinsTooFew { tally_index } => write!(
                f,
                "compute='gpu' tally {tally_index}: energy filter must define at least \
                 one bin (need at least 2 edge values, got fewer)"
            ),
            Self::CellNotInGeometry {
                tally_index,
                cell_id,
            } => write!(
                f,
                "compute='gpu' tally {tally_index}: CellFilter references cell_id={cell_id} \
                 which is not present in the model's geometry"
            ),
            Self::PhotonDataPrep(msg) => write!(f, "{msg}"),
            Self::InvalidSource(msg) | Self::InvalidGeometry(msg) => write!(f, "{msg}"),
            Self::NeutronDataPrep(msg) => write!(f, "{msg}"),
            Self::BankNotDrained {
                pending,
                generations,
            } => write!(
                f,
                "compute='gpu': {pending} banked neutrons were still waiting after \
                 {generations} generations of them were run; run on the CPU."
            ),
            Self::BankOverflow {
                overflow,
                count,
                capacity,
            } => write!(
                f,
                "compute='gpu': this model's collisions made {count} secondary particles in one \
                 launch, {overflow} more than the GPU's bank of {capacity} holds; run on the CPU."
            ),
            Self::MixedSourceWithSecondariesUnsupported => write!(
                f,
                "compute='gpu' does not yet support a mixed neutron+photon source combined \
                 with N1S decay photons. Set use_decay_photons=False, or run on the CPU."
            ),
            Self::OverlayTallyUnsupported { tally_index } => write!(
                f,
                "compute='gpu' tally {tally_index}: virtual-overlay tallies (response=) are \
                 not supported on the GPU -- the kernel scores the cell material's \
                 macroscopic cross section, so the requested response would be silently \
                 dropped. Run this tally with compute='cpu'."
            ),
            Self::MeshPartsUnsupported { tally_index } => write!(
                f,
                "compute='gpu' tally {tally_index}: tallies binned by mesh element parts are \
                 scored on the CPU only. Run this tally with compute='cpu'."
            ),
            Self::ParticleEnergyFunctionUnsupported { tally_index } => write!(
                f,
                "compute='gpu' tally {tally_index}: an energy function with a separate curve \
                 for each particle (dose_coefficients=(\"neutron_photon\", ...)) is scored on \
                 the CPU only. Run this tally with compute='cpu'."
            ),
            Self::UncappedWithoutRuntime => write!(
                f,
                "compute='gpu' needs total_particles or max_runtime to stop. Set one or both, \
                 or run on the CPU."
            ),
            Self::InvalidConvergenceTarget(msg) => write!(f, "{msg}"),
            Self::HistoriesTruncated {
                truncated,
                launched,
                max_steps,
            } => write!(
                f,
                "{truncated} of {launched} GPU histories in one launch ({:.2}%) were still \
                 transporting when they hit gpu_max_steps_per_particle={max_steps}. Their remaining \
                 track length was not scored, so the tallies would be under-counted by an \
                 amount that cannot be corrected afterwards. The CPU runs every history to \
                 completion. Raise gpu_max_steps_per_particle (the default is 100000), or run on \
                 the CPU.",
                100.0 * *truncated as f64 / (*launched).max(1) as f64
            ),
            Self::MaxLostParticlesExceeded { count, max, .. } => write!(
                f,
                "{} (compute='gpu' counts losses per launch, so the count can exceed the cap by \
                 up to one launch.)",
                crate::transport::too_many_lost(*count, *max)
            ),
        }
    }
}

impl std::error::Error for GpuDispatchError {}

impl From<GpuInitError> for GpuDispatchError {
    fn from(e: GpuInitError) -> Self {
        Self::GpuUnavailable(e)
    }
}

impl From<GpuDriverError> for GpuDispatchError {
    fn from(e: GpuDriverError) -> Self {
        Self::Driver(e)
    }
}

impl From<GpuSelectError> for GpuDispatchError {
    fn from(e: GpuSelectError) -> Self {
        match e {
            GpuSelectError::Unavailable => Self::GpuUnavailable(GpuInitError::NoF64Adapter),
            // A bad adapter name is user input, not "no GPU here" -- keep it a
            // distinct variant so the Python layer maps it to ValueError.
            GpuSelectError::AdapterNotFound(m) => Self::AdapterNotFound(m),
        }
    }
}

impl From<GpuTranslateError> for GpuDispatchError {
    fn from(e: GpuTranslateError) -> Self {
        Self::Translate(e)
    }
}
