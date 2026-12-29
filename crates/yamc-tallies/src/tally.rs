use crate::accumulator::TallyAccumulator;
use crate::filter::Filter;
use smallvec::SmallVec;
use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

// Re-export score types so `use yamc::tallies::tally::*` still works
pub use crate::mt::Mt;
pub use crate::score::{
    DamageEnergyScore, FluxScore, HeatingLocalScore, HeatingScore, PhotonComponent, PhotonXSScore,
    ProductionScore, ReactionRateScore, Score, ScoreKind,
};

mod bin_index;
mod build;
mod mesh_slice;
mod overlay_xs;
mod scoring;

pub use build::{DoseCoefficients, EnergyBins, EnergyFunction, Response, TallyInputs};
pub use scoring::{ScoreEvent, Track};

/// Pre-loaded microscopic cross section data for overlay tallying.
///
/// When `multiply_density = false`, the tally is decoupled from the cell material
/// and scores a virtual response across the entire geometry (including void).
/// Whether that response is microscopic or macroscopic depends on `densities`:
/// an empty map scores bare microscopic cross sections (barns) per nuclide, while
/// a populated map (a material response) weights each nuclide's microscopic XS by
/// its atom density, giving a macroscopic response (e.g. a silicon dose map).
#[derive(Debug)]
pub struct OverlayXsData {
    // --- Neutron data ---
    /// Unified energy grid for neutron cross sections
    energy_grid: Vec<f64>,
    /// Microscopic cross sections: nuclide -> MT -> xs(E) in barns
    micro_xs: HashMap<String, HashMap<i32, Vec<f64>>>,
    /// O(1) log-grid lookup table (maps a log(E) bin to a starting index in
    /// `energy_grid`). 32-bit for the same reason as
    /// `FastXSGrid::log_grid_index`: the values are grid indices,
    /// and a grid long enough to overflow `u32` would be 34 GB of `f64`. Built
    /// monotone below, so nothing to validate.
    log_grid_index: Vec<u32>,
    /// Log of minimum energy
    log_e_min: f64,
    /// Inverse of log bin width
    inv_log_delta: f64,

    // --- Photon data ---
    /// Photon interaction data per overlay nuclide's element: nuclide -> element
    photon_elements: HashMap<String, Arc<yamc_element::photon::PhotonInteraction>>,

    // --- Response weighting ---
    /// The overlay's own nuclide list, in a stable order. Iterated when
    /// collapsing a material response into one combined bin (`combine`).
    /// Distinct from `Tally::nuclides`, which for a material response is
    /// just `[Total]` and carries no per-nuclide entries.
    nuclide_names: Vec<String>,
    /// Per-nuclide number density (atoms / barn-cm). Empty for a unit-density
    /// nuclide overlay; populated from the response material's composition.
    /// Missing entries default to `1.0` via [`OverlayXsData::density`].
    densities: HashMap<String, f64>,
    /// When true, the overlay scores a single combined macroscopic bin
    /// `Σ_i N_i·σ_i` (material response). When false, one bin per nuclide at
    /// unit density (the microscopic overlay).
    combine: bool,
}

/// Number of logarithmic bins for overlay XS lookup (same as MaterialFastXS)
const OVERLAY_N_LOG_BINS: usize = 8192;

impl OverlayXsData {
    /// Build log-grid lookup table from an energy grid.
    fn build_log_grid(energy_grid: &[f64]) -> (Vec<u32>, f64, f64) {
        let n = energy_grid.len();
        if n < 2 {
            return (vec![0u32; OVERLAY_N_LOG_BINS + 1], 0.0, 1.0);
        }
        let e_min = energy_grid[0].max(1e-11);
        let e_max = energy_grid[n - 1];
        let log_e_min = e_min.ln();
        let log_e_max = e_max.ln();
        let log_delta = (log_e_max - log_e_min) / OVERLAY_N_LOG_BINS as f64;
        let inv_log_delta = 1.0 / log_delta;

        let mut log_grid_index = vec![0u32; OVERLAY_N_LOG_BINS + 1];
        let mut i_grid = 0;
        for (i_bin, slot) in log_grid_index.iter_mut().enumerate() {
            let log_e = log_e_min + (i_bin as f64) * log_delta;
            let e = log_e.exp();
            while i_grid < n - 1 && energy_grid[i_grid] < e {
                i_grid += 1;
            }
            *slot = i_grid.saturating_sub(1) as u32;
        }

        (log_grid_index, log_e_min, inv_log_delta)
    }
}

/// A nuclide bin for per-nuclide tally breakdown.
///
/// When a tally has `nuclides` set, each score is broken down by nuclide
/// contribution. `Total` uses the material macroscopic cross section (sum
/// over all nuclides), while `Specific` uses a single nuclide's macroscopic
/// cross section.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum NuclideBin {
    /// Total material macroscopic cross section (default behaviour)
    Total,
    /// Per-nuclide macroscopic cross section for the named nuclide
    Specific(String),
}

impl fmt::Display for NuclideBin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NuclideBin::Total => write!(f, "total"),
            NuclideBin::Specific(name) => write!(f, "{name}"),
        }
    }
}

/// A tally -- a scoring channel that accumulates per-bin estimates of
/// some quantity (flux, reaction rate, heating, etc.) over a Monte
/// Carlo simulation.
///
/// # Quick configuration guide
///
/// - **Score** (`scores`) -- what's being measured (`Flux`, `Heating`, …).
/// - **Filters** (`filters`) -- which events count (cell, material, energy,
///   mesh, …). The `Vec<Filter>` is the cross-product binning.
/// - **Estimator** (`estimator`) -- track-length vs collision. See
///   [`crate::Estimator`].
///
/// # Memory layout
///
/// Per bin: a 24-byte `WelfordBin` (count + mean + m2) per bin in each
/// rayon worker's welford state, plus a sparse per-history scratch
/// hash map shared across the worker's tallies.
///
/// # Serialization
///
/// Goes via [`TallySerde`] -- only the user-supplied configuration
/// (id, name, scores, nuclides, filters, units, multiply_density,
/// estimator). The accumulator is rebuilt with its `::new()` defaults
/// on deserialize; tally *results*
/// (accumulated values) are never serialized -- a tally on disk is a
/// *specification*, not a *result*.
#[derive(Debug, serde::Deserialize)]
#[serde(from = "TallySerde")]
pub struct Tally {
    // Input specification fields
    pub tally_id: Option<u32>,
    pub name: Option<String>,
    pub scores: Vec<Score>,
    pub nuclides: Vec<NuclideBin>,
    pub filters: Vec<Filter>,
    pub units: String,

    /// How particle histories turn into score contributions. The default is
    /// `Estimator::TrackLength`. Set to `Estimator::Collision` to score at
    /// collision sites instead (lower variance in optically-thick regions,
    /// fewer bins touched per history). See [`crate::estimator`].
    pub estimator: crate::Estimator,

    // --- Overlay (multiply_density=false) ---
    /// When false, the tally is decoupled from the cell material and scores a
    /// virtual response across the entire geometry (including void). This does
    /// *not* by itself mean a microscopic result: with no `overlay_material` it
    /// scores bare microscopic XS per nuclide, but a material response supplies
    /// per-nuclide densities via `overlay_material` and is therefore macroscopic.
    /// Default: true (standard macroscopic tally that scales by the cell's density).
    pub multiply_density: bool,

    /// Overlay *material* response: per-nuclide atom densities
    /// (atoms / barn-cm) of a virtual material the tally responds to. When
    /// `Some`, the overlay weights each nuclide's microscopic XS by its
    /// density and collapses the result into a single combined macroscopic
    /// bin, giving the material's response across the whole geometry
    /// (including void). `None` for a normal tally or a unit-density nuclide
    /// overlay. Only meaningful when `multiply_density == false`.
    pub overlay_material: Option<std::collections::BTreeMap<String, f64>>,

    /// Also accumulate the covariance of the bin means, history by history.
    ///
    /// Off by default. A per-bin standard deviation treats the bins as
    /// independent, and bins scored by the same histories are not, so
    /// anything summed over them (a reaction rate over a spectrum) inherits an
    /// understated error. The covariance keeps the correlations. It costs
    /// `bins^2 / 2` doubles per worker and a sparse outer product per history,
    /// so it is refused above [`MAX_COVARIANCE_BINS`]: it is meant for spectra,
    /// not meshes.
    pub covariance: bool,

    /// Score into (element, cell) parts of the mesh filter's elements rather
    /// than the elements, one bin per part. Internal (R2S's element-part
    /// spectra), CPU only, and not part of the tally's specification: never
    /// serialized.
    pub mesh_parts: Option<std::sync::Arc<crate::MeshParts>>,

    /// Internal scoring state: atomic per-bin values, finalized per-history
    /// Welford statistics, score-index caches, and the overlay XS cache. All
    /// `Tally` scoring methods delegate to this accumulator internally.
    pub(crate) accumulator: TallyAccumulator,
}

/// The first item that has come before.
fn repeated<T: Eq + std::hash::Hash>(items: &[T]) -> Option<&T> {
    let mut seen = std::collections::HashSet::with_capacity(items.len());
    items.iter().find(|&item| !seen.insert(item))
}

/// The most bins a tally may carry a covariance for. At this size the
/// per-worker products are about 17 MB; the covariance is meant for spectra
/// (a 709-group structure is 2 MB), not for meshes.
pub const MAX_COVARIANCE_BINS: usize = 2048;

/// Why a result has no error for a sum of mesh bins.
pub const MISSING_MESH_SUMS: &str = "this result has no uncertainty for sums over energy or parent bins, which GPU runs do not record; run on the CPU, select individual bins, or request only the mean";

/// On-disk shape of [`Tally`] -- only the user-supplied configuration.
#[derive(PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TallySerde {
    pub tally_id: Option<u32>,
    pub name: Option<String>,
    pub scores: Vec<Score>,
    pub nuclides: Vec<NuclideBin>,
    pub filters: Vec<Filter>,
    pub units: String,
    pub multiply_density: bool,
    /// Estimator, track-length where the file names none.
    #[serde(default)]
    pub estimator: crate::Estimator,
    /// Overlay material response, written only when there is one. `BTreeMap` keeps the JSON key order (and thus `PartialEq`)
    /// deterministic.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub overlay_material: Option<std::collections::BTreeMap<String, f64>>,
    /// Covariance of the bin means, written only when on.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub covariance: bool,
}

impl Tally {
    /// Project the user-supplied configuration into its [`TallySerde`]
    /// form. The single source of truth for what counts as a tally's
    /// *configuration*: both serialization and `PartialEq` go through
    /// this projection, so they can never drift apart -- and adding a
    /// field to `TallySerde` fails to compile here until the projection
    /// (and therefore both consumers) is updated.
    /// Public so a caller can derive a fresh tally from this one's
    /// configuration (`Tally::from(t.to_serde())`), e.g. with a filter added.
    pub fn to_serde(&self) -> TallySerde {
        TallySerde {
            tally_id: self.tally_id,
            name: self.name.clone(),
            scores: self.scores.clone(),
            nuclides: self.nuclides.clone(),
            filters: self.filters.clone(),
            units: self.units.clone(),
            multiply_density: self.multiply_density,
            estimator: self.estimator,
            overlay_material: self.overlay_material.clone(),
            covariance: self.covariance,
        }
    }
}

/// Configuration equality: two tallies are equal iff their user-supplied
/// configurations (id, name, scores, nuclides, filters, units,
/// multiply_density, estimator) are equal -- exactly the surface that
/// serializes. Runtime accumulator state is execution detail, not identity, and are deliberately excluded (which
/// is why this cannot be `#[derive]`d). Used by `combine_results` to
/// verify that same-name tallies from different runs measure the same
/// quantity.
impl PartialEq for Tally {
    fn eq(&self, other: &Self) -> bool {
        self.to_serde() == other.to_serde()
    }
}

// Manual `Serialize` impl rather than `#[serde(into = "TallySerde")]`
// because `into` requires `Tally: Clone`, which is impossible while the
// struct contains the atomic accumulator.
impl serde::Serialize for Tally {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        self.to_serde().serialize(ser)
    }
}

impl From<TallySerde> for Tally {
    fn from(s: TallySerde) -> Self {
        let mut t = Tally::new();
        t.tally_id = s.tally_id;
        t.name = s.name;
        t.scores = s.scores;
        t.nuclides = s.nuclides;
        t.filters = s.filters;
        t.units = s.units;
        t.multiply_density = s.multiply_density;
        t.estimator = s.estimator;
        t.overlay_material = s.overlay_material;
        t.covariance = s.covariance;
        // Allocate accumulator storage now that the bin layout is known.
        // `reset_accumulation_shared` (which `model.simulate_transport`
        // calls) only resets the values vec; it won't allocate it.
        t.reset_accumulation();
        t
    }
}

impl Default for Tally {
    fn default() -> Self {
        Self::new()
    }
}

impl Tally {
    /// Get the number of energy bins from the energy filter (1 if no energy filter)
    pub fn num_energy_bins(&self) -> usize {
        self.filters
            .iter()
            .find_map(|f| {
                if let Filter::Energy(ef) = f {
                    Some(ef.num_bins())
                } else {
                    None
                }
            })
            .unwrap_or(1)
    }

    /// Get the number of nuclide bins (1 if nuclides is empty, otherwise nuclides.len())
    #[inline]
    pub fn num_nuclide_bins(&self) -> usize {
        if self.nuclides.is_empty() {
            1
        } else {
            self.nuclides.len()
        }
    }

    /// Get the total number of bins
    /// (scores * cell_bins * material_bins * nuclide_bins * parent_nuclide_bins * energy_bins * mesh_bins).
    #[inline]
    pub fn num_bins(&self) -> usize {
        self.scores.len()
            * self.num_surface_bins()
            * self.num_cosine_bins()
            * self.num_cell_bins()
            * self.num_material_bins()
            * self.num_nuclide_bins()
            * self.num_parent_nuclide_bins()
            * self.num_energy_bins()
            * self.num_mesh_bins()
    }

    /// Get the number of parent nuclide bins (1 if no ParentNuclideFilter).
    ///
    /// An empty ParentNuclideFilter (a N1S dose tally on a material with no
    /// gamma-emitting activation products) collapses to a single all-zero bin
    /// rather than zero bins, so the tally keeps its energy dimension and
    /// reports a zero spectrum. This matches the GPU dispatch, which already
    /// clamps the parent dimension to `max(1, ...)`.
    pub fn num_parent_nuclide_bins(&self) -> usize {
        self.get_parent_nuclide_filter()
            .map(|f| f.num_bins())
            .unwrap_or(1)
            .max(1)
    }

    /// Get the ParentNuclideFilter if present
    pub fn get_parent_nuclide_filter(&self) -> Option<&crate::ParentNuclideFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::ParentNuclide(pnf) = f {
                Some(pnf)
            } else {
                None
            }
        })
    }

    /// Get the CellFilter if present.
    pub fn get_cell_filter(&self) -> Option<&crate::CellFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::Cell(cf) = f {
                Some(cf)
            } else {
                None
            }
        })
    }

    /// Get the SurfaceFilter if present.
    pub fn get_surface_filter(&self) -> Option<&crate::SurfaceFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::Surface(sf) = f {
                Some(sf)
            } else {
                None
            }
        })
    }

    /// Get the CosineFilter if present.
    pub fn get_cosine_filter(&self) -> Option<&crate::CosineFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::Cosine(cf) = f {
                Some(cf)
            } else {
                None
            }
        })
    }

    /// True for a surface-current tally, which scores at surface crossings.
    #[inline]
    pub fn is_surface_tally(&self) -> bool {
        self.estimator == crate::Estimator::Surface
    }

    /// Number of surface bins (1 when no SurfaceFilter or a single surface).
    #[inline]
    pub fn num_surface_bins(&self) -> usize {
        self.get_surface_filter().map(|f| f.num_bins()).unwrap_or(1)
    }

    /// Number of cosine bins (1 when no CosineFilter).
    #[inline]
    pub fn num_cosine_bins(&self) -> usize {
        self.get_cosine_filter().map(|f| f.num_bins()).unwrap_or(1)
    }

    /// Get the MaterialFilter if present.
    pub fn get_material_filter(&self) -> Option<&crate::MaterialFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::Material(mf) = f {
                Some(mf)
            } else {
                None
            }
        })
    }

    /// Number of cell bins (1 when no CellFilter is set or filter is single-cell).
    #[inline]
    pub fn num_cell_bins(&self) -> usize {
        self.get_cell_filter().map(|cf| cf.num_bins()).unwrap_or(1)
    }

    /// Number of material bins (1 when no MaterialFilter is set or filter is single-material).
    #[inline]
    pub fn num_material_bins(&self) -> usize {
        self.get_material_filter()
            .map(|mf| mf.num_bins())
            .unwrap_or(1)
    }

    /// Get the number of mesh bins (1 if no mesh filter)
    pub fn num_mesh_bins(&self) -> usize {
        if let Some(p) = &self.mesh_parts {
            return p.len().max(1);
        }
        if let Some(f) = self.get_mesh_filter() {
            return f.num_bins();
        }
        #[cfg(feature = "mesh")]
        if let Some(f) = self.get_unstructured_mesh_filter() {
            return f.num_bins();
        }
        1
    }

    /// Volume in cm3 of each mesh bin; `None` without a mesh filter.
    pub fn mesh_volumes(&self) -> Option<Vec<f64>> {
        if let Some(f) = self.get_mesh_filter() {
            return Some((0..f.num_bins()).map(|b| f.get_element_volume(b)).collect());
        }
        #[cfg(feature = "mesh")]
        if let Some(f) = self.get_unstructured_mesh_filter() {
            return Some((0..f.num_bins()).map(|b| f.get_element_volume(b)).collect());
        }
        None
    }

    /// Get the energy-function filter if present (`energy_function=` /
    /// `dose_coefficients=`).
    ///
    /// Unlike the other filter accessors this one reaches a filter that binds
    /// no bins: it multiplies the score by a tabulated curve and drops events
    /// whose energy falls off the table. `validate()` allows at most one per
    /// tally, so the first match is the only match.
    pub fn get_energy_function_filter(&self) -> Option<&crate::EnergyFunctionFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::EnergyFunction(ef) = f {
                Some(ef)
            } else {
                None
            }
        })
    }

    /// Get the mesh filter if present
    pub fn get_mesh_filter(&self) -> Option<&crate::MeshFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::Mesh(mf) = f {
                Some(mf)
            } else {
                None
            }
        })
    }

    /// Get the unstructured mesh filter if present
    #[cfg(feature = "mesh")]
    pub fn get_unstructured_mesh_filter(&self) -> Option<&crate::UnstructuredMeshFilter> {
        self.filters.iter().find_map(|f| {
            if let Filter::UnstructuredMesh(umf) = f {
                Some(umf)
            } else {
                None
            }
        })
    }

    /// True if this tally has any spatial-mesh filter (regular or unstructured).
    pub fn has_mesh_filter(&self) -> bool {
        self.filters.iter().any(|f| {
            matches!(f, Filter::Mesh(_)) || {
                #[cfg(feature = "mesh")]
                {
                    matches!(f, Filter::UnstructuredMesh(_))
                }
                #[cfg(not(feature = "mesh"))]
                {
                    false
                }
            }
        })
    }

    /// True if scoring this tally can read the URR-perturbed macroscopic
    /// cross sections the transport loop hands it as `urr_xs`. A collision
    /// estimator divides by the perturbed total whatever it scores; a
    /// track-length estimator reads them only for a reaction rate on an MT
    /// [`yamc_materials::UrrMacroXs::covers_mt`] covers.
    ///
    /// The transport loop computes them only when some tally answers true,
    /// because on a flux-only model they were most of the cost of a step. Both
    /// matches are exhaustive so that a new estimator or score does not
    /// compile until it is classified here: answer true unless it provably
    /// never reads `urr_xs`, or it is handed `None` and silently falls back to
    /// the smooth cross sections.
    pub fn reads_urr_xs(&self) -> bool {
        match self.estimator {
            crate::Estimator::Collision => true,
            crate::Estimator::Surface => false,
            crate::Estimator::TrackLength => self.scores.iter().any(|score| match score {
                Score::ReactionRate(r) => yamc_materials::UrrMacroXs::covers_mt(r.mt.as_i32()),
                Score::Flux(_)
                | Score::Heating(_)
                | Score::HeatingLocal(_)
                | Score::Production(_)
                | Score::DamageEnergy(_)
                | Score::PhotonXS(_)
                | Score::Current(_)
                | Score::Leakage(_) => false,
            }),
        }
    }

    /// Create a new tally specification
    pub fn new() -> Self {
        Self {
            tally_id: None,
            name: None,
            scores: Vec::new(),
            nuclides: Vec::new(),
            filters: Vec::new(),
            units: String::new(),
            multiply_density: true,
            overlay_material: None,
            covariance: false,
            mesh_parts: None,
            estimator: crate::Estimator::default(),
            accumulator: TallyAccumulator::new(),
        }
    }

    /// Prepare the tally for a fresh run (mutable version).
    /// The per-history Welford state lives in the `simulate_transport`-side
    /// worker pool; here we only (re)allocate the small per-bin `values`
    /// atomic vector used by the GPU writeback path, and zero the history
    /// counter.
    pub fn reset_accumulation(&mut self) {
        let num_bins = self.num_bins();
        self.accumulator.values = (0..num_bins).map(|_| AtomicU64::new(0)).collect();
        self.accumulator.n_realizations.store(0, Ordering::Relaxed);
    }

    /// Reset through a shared reference (for use with `Arc<Tally>`). Zeroes
    /// the existing per-bin `values` without reallocating them.
    pub fn reset_accumulation_shared(&self) {
        let num_bins = self.num_bins();
        for value in self.accumulator.values.iter().take(num_bins) {
            value.store(0, Ordering::Relaxed);
        }
        self.accumulator.n_realizations.store(0, Ordering::Relaxed);
    }

    /// Install the finalized per-history Welford global stats for this
    /// tally. Called once by the simulation loop after the rayon
    /// fold/reduce completes and the worker state has been finalized. The
    /// read accessors (`get_mean`, `get_standard_deviation`, `total_mean`,
    /// `total_std`) route through this state.
    pub fn install_finalized(&self, stats: crate::welford::WelfordTallyStats) {
        // n_realizations is the variance estimator's sample count;
        // for per-history Welford this is the total source-history
        // count.
        self.accumulator
            .n_realizations
            // Saturate rather than wrap: the MPI rank fold (and very
            // large runs) can push the u64 history count past u32::MAX.
            // The exact count stays available via `get_n_histories`.
            .store(
                stats.n_histories.min(u32::MAX as u64) as u32,
                Ordering::Relaxed,
            );
        *self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(stats);
    }

    /// Install the per-tally convergence history (aggregate statistics versus
    /// number of histories) recorded by the run loop at each checkpoint.
    /// Read back by [`finalize`](Self::finalize) into the `TallyResult`.
    pub fn install_convergence_history(&self, history: Vec<crate::result::ConvergencePoint>) {
        *self
            .accumulator
            .convergence_history
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = history;
    }

    /// The recorded convergence history (empty if the run did not record one).
    pub fn get_convergence_history(&self) -> Vec<crate::result::ConvergencePoint> {
        self.accumulator
            .convergence_history
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Per-bin mean. Reads from the per-history Welford state
    /// installed at the end of `simulate_transport`.
    pub fn get_mean(&self) -> Vec<f64> {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            return stats.mean.clone();
        }
        vec![0.0; self.num_bins()]
    }

    /// Per-bin standard error of the mean.
    /// `sqrt(m2 / ((n-1) × n))` from the per-history Welford state.
    pub fn get_standard_deviation(&self) -> Vec<f64> {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            return stats.std_err();
        }
        vec![0.0; self.num_bins()]
    }

    /// Sum-of-bin-means as a single number, computed in place without
    /// allocating a `Vec<f64>`.
    pub fn total_mean(&self) -> f64 {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            return stats.mean.iter().sum();
        }
        0.0
    }

    /// Standard deviation of the summed bin total, assuming bin scores
    /// are independent across histories (true for the score patterns used
    /// here -- each particle contributes to one bin at a time, so per-
    /// history bin scores are uncorrelated). Computed in place without
    /// allocating the per-bin std vector -- for huge meshes this is the
    /// difference between ~ms and ~tens-of-ms per call.
    ///
    /// Returns 0.0 when fewer than 2 histories have been folded in
    /// (Bessel's correction divides by n-1).
    pub fn total_std(&self) -> f64 {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            let n = stats.n_histories as f64;
            if n <= 1.0 {
                return if n == 1.0 { f64::NAN } else { 0.0 };
            }
            let mut var_total = 0.0;
            for &m in stats.m2.iter() {
                var_total += (m / ((n - 1.0) * n)).max(0.0);
            }
            return var_total.sqrt();
        }
        0.0
    }

    /// Raw per-bin Welford sum of squared deviations from the finalized
    /// state. Empty if no Welford state was installed (e.g. GPU runs).
    /// This is the exact merge state `combine_results` consumes;
    /// `get_standard_deviation` is derived from it.
    /// Raw per-history products of the bin scores, packed upper triangle,
    /// when the tally asked for its covariance and a run installed them.
    /// The nuclear-data replica sums from the last run, when it carried
    /// replica weights.
    pub fn get_replica_sums(&self) -> Option<crate::welford::ReplicaSums> {
        self.accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .and_then(|stats| stats.replicas.clone())
    }

    pub fn get_comoment(&self) -> Option<Vec<f64>> {
        self.accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .and_then(|stats| stats.comoment.clone())
    }

    /// The spread of each voxel's sums over energy and parent bins, when the
    /// finished run recorded it.
    pub fn get_mesh_sums(&self) -> Option<crate::mesh_sums::MeshSums> {
        self.accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .and_then(|stats| stats.mesh_sums.clone())
    }

    /// The axes each voxel of a mesh tally is summed over; `None` without a
    /// mesh, or with one parent and one energy bin.
    pub fn mesh_sum_axes(&self) -> Option<crate::mesh_sums::MeshSumAxes> {
        if !self.has_mesh_filter() {
            return None;
        }
        crate::mesh_sums::MeshSumAxes::new(
            self.num_parent_nuclide_bins(),
            self.num_energy_bins(),
            self.num_mesh_bins(),
        )
    }

    /// Covariance of the bin means, `num_bins x num_bins` row-major, when the
    /// tally asked for it ([`Tally::covariance`]) and a run has finished.
    pub fn get_covariance(&self) -> Option<Vec<f64>> {
        self.accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .and_then(|stats| stats.covariance_of_mean())
    }

    pub fn get_m2(&self) -> Vec<f64> {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            return stats.m2.clone();
        }
        Vec::new()
    }

    /// A per-bin higher moment sum (`m3` or `m4`) of the finalized Welford
    /// state; empty when none was installed or kept (GPU runs).
    fn get_higher(
        &self,
        pick: impl Fn(&crate::welford::WelfordTallyStats) -> &Vec<f64>,
    ) -> Vec<f64> {
        self.accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
            .map(|stats| pick(stats).clone())
            .unwrap_or_default()
    }

    /// Moments of the per-history total score from the finalized Welford
    /// state. `AggMoments::ZERO` if none was installed (e.g. GPU runs).
    pub fn get_agg(&self) -> crate::welford::AggMoments {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            return stats.agg;
        }
        crate::welford::AggMoments::ZERO
    }

    /// Raw empirical PDF of the per-history total score from the finalized
    /// Welford state. Empty if none was installed.
    pub fn get_score_pdf(&self) -> crate::welford::ScorePdf {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            return stats.score_pdf.clone();
        }
        crate::welford::ScorePdf::default()
    }

    /// Exact total source-history count from the finalized Welford
    /// state. `get_n_realizations` is the legacy u32 mirror and
    /// saturates at ~4.29e9 histories; this does not. Returns 0 if no
    /// Welford state was installed.
    pub fn get_n_histories(&self) -> u64 {
        if let Some(stats) = self
            .accumulator
            .welford_finalized
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .as_ref()
        {
            return stats.n_histories;
        }
        0
    }

    /// Get relative error for each bin
    pub fn get_rel_error(&self) -> Vec<f64> {
        crate::result::relative_errors(&self.get_mean(), &self.get_standard_deviation())
    }

    /// Signed total score per bin (`mean * n_histories`), not an event count.
    pub fn total_count(&self) -> Vec<f64> {
        let means = self.get_mean();
        // Prefer the exact u64 history count: the u32 `n_realizations`
        // mirror saturates above ~4.29e9 (reachable via the MPI rank
        // fold) and would corrupt the counts here.
        let n_histories = self.get_n_histories();
        let n = if n_histories > 0 {
            n_histories as f64
        } else {
            self.accumulator.n_realizations.load(Ordering::Relaxed) as f64
        };

        // mean is per source history, so the total is mean * n_histories
        means.into_iter().map(|m| m * n).collect()
    }

    /// Snapshot the currently-accumulated statistics into a `TallyResult`.
    ///
    /// Produces an immutable result value from the current accumulated state
    /// without disturbing any existing scoring machinery. A set of these is
    /// wrapped into `TransportResults`, which `model.simulate_transport()`
    /// returns.
    ///
    /// Requires the `Tally` to be shared through an `Arc` so that the result
    /// can hold a back-reference to the config without copying.
    pub fn finalize(self: &Arc<Self>) -> crate::TallyResult {
        let (shape, dim_labels) = crate::result::compute_shape_and_dims(self);
        let mean = self.get_mean();
        let standard_deviation = self.get_standard_deviation();
        crate::TallyResult {
            tally: Arc::clone(self),
            relative_error: crate::result::relative_errors(&mean, &standard_deviation),
            mean,
            standard_deviation,
            m2: self.get_m2(),
            m3: self.get_higher(|s| &s.m3),
            m4: self.get_higher(|s| &s.m4),
            n_histories: self.get_n_histories(),
            total_count: self.total_count(),
            // Figure of merit is populated by `TallyResult::with_fom` --
            // requires the simulation's elapsed wall-clock time, which
            // `finalize` doesn't have. `TransportResults::from_tallies`
            // chains `.with_fom(elapsed_secs)` after this.
            figure_of_merit: Vec::new(),
            aggregate_figure_of_merit: 0.0,
            agg: self.get_agg(),
            score_pdf: self.get_score_pdf(),
            comoment: self.get_comoment(),
            mesh_sums: self.get_mesh_sums(),
            replicas: self.get_replica_sums(),
            convergence_history: self.get_convergence_history(),
            shape,
            dim_labels,
            // Provenance fields are filled by `with_fom` (elapsed) and
            // `TransportResults::from_tallies_with_run` (run_indices).
            elapsed_secs: 0.0,
            run_indices: Vec::new(),
            normalisation: Default::default(),
        }
    }

    /// Set scores from a mix of integers and score names
    pub fn set_scores_mixed(&mut self, scores: Vec<Score>) {
        self.scores = scores;
    }

    /// Validate that the tally configuration is valid
    /// A per-nuclide axis folds a nuclide's cross section into the score, so it
    /// cannot apply to a score that has no cross section.
    ///
    /// Split out of [`Self::validate`] so the Python constructor can enforce it
    /// at construction, where the user can still fix the call, rather than at
    /// the start of a run. One implementation, both entry points.
    pub fn validate_nuclide_axis(&self) -> Result<(), String> {
        // A per-nuclide axis folds a nuclide's cross section into the score,
        // so it cannot apply to a score that has no cross section. `flux` is
        // the only such score today (`Score::mt()` is `None` for it, and for
        // nothing else). Both axes are affected: `response=` (the virtual
        // overlay, `multiply_density == false`) and `nuclides=` (the real
        // in-material breakdown).
        //
        // Accepting it would silently do nothing, in three flavours:
        // `flux` + `response=` returns plain flux with the response dropped;
        // `['flux', 'heating']` + `response=` returns response-weighted
        // heating next to plain flux in one array with no marker; and
        // `flux` + `nuclides=['Fe56', 'total']` duplicates the same
        // flux into every nuclide bin, which reads as a per-nuclide breakdown
        // that does not exist.
        //
        // The whole tally is refused rather than the axis being applied only
        // where it means something: a tally is the unit of "what am I
        // measuring", and one whose axis applies to some of its scores but not
        // others hands back an array with two meanings in it. Scoring flux in
        // its own tally is one extra line and says what the user meant.
        let axis = if !self.multiply_density {
            Some("a response (response=)")
        } else if self
            .nuclides
            .iter()
            .any(|n| matches!(n, NuclideBin::Specific(_)))
        {
            Some("a per-nuclide breakdown (nuclides=)")
        } else {
            None
        };
        if let Some(axis) = axis
            && let Some(score) = self.scores.iter().find(|s| s.mt().is_none())
        {
            return Err(format!(
                    "Tally '{}': {axis} cannot apply to the '{}' score, which has no cross section to fold it into -- the axis would be silently ignored (and with several scores, applied to some of them and not others). Score '{}' in its own tally.",
                    self.display_name(),
                    score.name(),
                    score.name(),
                ));
        }
        Ok(())
    }

    /// A leakage tally scores where a particle leaves the geometry, so it
    /// takes only what an exit has: the cell and material left, the energy,
    /// the particle type and an energy function.
    fn validate_leakage_tally(&self) -> Result<(), String> {
        let name = self.display_name();
        let leakage = |s: &Score| matches!(s, Score::Leakage(_));
        if !self.scores.iter().any(leakage) {
            return Ok(());
        }
        if let Some(other) = self.scores.iter().find(|s| !leakage(s)) {
            return Err(format!(
                "Tally '{name}': 'leakage' is scored at vacuum exits; put '{}' in another tally",
                other.name()
            ));
        }
        for filter in &self.filters {
            let refused = match filter {
                Filter::Mesh(_) => Some("mesh"),
                #[cfg(feature = "mesh")]
                Filter::UnstructuredMesh(_) => Some("unstructured_mesh"),
                Filter::ParentNuclide(_) => Some("parent_nuclides"),
                Filter::Surface(_) => Some("surfaces"),
                Filter::Cosine(_) => Some("cosine_bins"),
                Filter::Cell(_)
                | Filter::Material(_)
                | Filter::Energy(_)
                | Filter::EnergyFunction(_)
                | Filter::ParticleType(_) => None,
            };
            if let Some(arg) = refused {
                return Err(format!(
                    "Tally '{name}': a leakage tally cannot also take {arg}="
                ));
            }
        }
        if !self.nuclides.is_empty() || !self.multiply_density {
            return Err(format!(
                "Tally '{name}': a leakage tally takes no nuclides= or response="
            ));
        }
        Ok(())
    }

    /// A surface-current tally scores at surface crossings, so it takes
    /// only what a crossing has: the surfaces, a cosine, an energy, the
    /// particle type and an energy function. The `current` score, the
    /// surface filter and the surface estimator come together or not at all.
    fn validate_surface_tally(&self) -> Result<(), String> {
        let name = self.display_name();
        let has_surfaces = self.get_surface_filter().is_some();
        let has_current = self.scores.iter().any(|s| matches!(s, Score::Current(_)));
        if !has_surfaces {
            if has_current {
                return Err(format!(
                    "Tally '{name}': surface current scores are scored on surfaces; pass surfaces="
                ));
            }
            if self.get_cosine_filter().is_some() {
                return Err(format!(
                    "Tally '{name}': cosine_bins bin surface crossings; pass surfaces= too"
                ));
            }
            if self.estimator == crate::Estimator::Surface {
                return Err(format!(
                    "Tally '{name}': the surface estimator needs a surface filter"
                ));
            }
            return Ok(());
        }
        if self.estimator != crate::Estimator::Surface {
            return Err(format!(
                "Tally '{name}': a surface tally scores at surface crossings; it takes no estimator"
            ));
        }
        if let Some(other) = self.scores.iter().find(|s| !matches!(s, Score::Current(_))) {
            return Err(format!(
                "Tally '{name}': a surface tally scores 'current-net', 'current-above' and \
                 'current-below' only, not '{}'",
                other.name()
            ));
        }
        for filter in &self.filters {
            let refused = match filter {
                Filter::Cell(_) => Some("cells"),
                Filter::Material(_) => Some("materials"),
                Filter::Mesh(_) => Some("mesh"),
                #[cfg(feature = "mesh")]
                Filter::UnstructuredMesh(_) => Some("unstructured_mesh"),
                Filter::ParentNuclide(_) => Some("parent_nuclides"),
                Filter::Surface(_)
                | Filter::Cosine(_)
                | Filter::Energy(_)
                | Filter::EnergyFunction(_)
                | Filter::ParticleType(_) => None,
            };
            if let Some(arg) = refused {
                return Err(format!(
                    "Tally '{name}': a surface tally cannot also take {arg}="
                ));
            }
        }
        if !self.nuclides.is_empty() || !self.multiply_density {
            return Err(format!(
                "Tally '{name}': a surface tally takes no nuclides= or response="
            ));
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), String> {
        let mut filter_type_counts: HashMap<&str, u32> = HashMap::new();

        for filter in &self.filters {
            let type_name = filter.type_name();
            *filter_type_counts.entry(type_name).or_insert(0) += 1;
        }

        for (filter_type, count) in filter_type_counts {
            if count > 1 {
                return Err(format!(
                    "Tally '{}' has {} filters of type {}. Multiple filters of the same type are not allowed.",
                    self.display_name(),
                    count,
                    filter_type
                ));
            }
        }

        // A bin is found by its id, so a second bin with the same one would
        // read zero.
        for filter in &self.filters {
            let twice = match filter {
                Filter::Cell(f) => repeated(&f.cell_ids).map(|id| format!("cell {id}")),
                Filter::Material(f) => repeated(&f.material_ids).map(|id| format!("material {id}")),
                Filter::Surface(f) => repeated(&f.surface_ids).map(|id| format!("surface {id}")),
                Filter::ParentNuclide(f) => {
                    repeated(&f.nuclides).map(|name| format!("parent nuclide {name}"))
                }
                _ => None,
            };
            if let Some(twice) = twice {
                return Err(format!(
                    "Tally '{}': {twice} is given twice, and its second bin would never score",
                    self.display_name()
                ));
            }
        }

        // Overlay tallies (multiply_density=false) need a response target:
        // either >=1 specific nuclide (unit-density nuclide overlay) or a
        // non-empty material response. The two are mutually
        // exclusive -- a material response collapses to one combined bin
        // (`nuclides == [Total]`) and carries its own nuclide list + densities.
        if !self.multiply_density {
            let has_specific = self
                .nuclides
                .iter()
                .any(|n| matches!(n, NuclideBin::Specific(_)));
            let has_material = self
                .overlay_material
                .as_ref()
                .is_some_and(|m| !m.is_empty());
            if has_specific && has_material {
                return Err(format!(
                    "Tally '{}': a material response and specific nuclides are mutually exclusive",
                    self.display_name()
                ));
            }
            if !has_specific && !has_material {
                return Err(format!(
                    "Tally '{}': multiply_density=false requires a response target -- at least one specific nuclide or a non-empty material",
                    self.display_name()
                ));
            }
        }

        self.validate_nuclide_axis()?;
        self.validate_surface_tally()?;
        self.validate_leakage_tally()?;

        // Validate score/estimator compatibility. Heating-family scores
        // require the collision estimator; everything else is permissive.
        for score in &self.scores {
            if let Some(required) = score.required_estimator()
                && required != self.estimator
            {
                return Err(format!(
                    "Tally '{}' uses estimator {} but score {:?} requires {}",
                    self.display_name(),
                    self.estimator,
                    score.name(),
                    required,
                ));
            }
        }

        Ok(())
    }

    /// Pre-load microscopic cross section data for overlay tallying.
    ///
    /// Called before transport when `multiply_density = false`. Loads:
    /// - Neutron: microscopic XS on a unified energy grid for each overlay nuclide
    /// - Photon: `PhotonInteraction` data for each overlay nuclide's element
    ///
    /// # Arguments
    /// * `mt_filter` - List of MT numbers needed by all tallies
    /// * `photon_data_paths` - Map of element symbol → Arrow path for photon data
    /// * `needs_neutron` / `needs_photon` - which data set is load-bearing for
    ///   this run. The caller knows which species will actually score the tally
    ///   (its `ParticleType` filter combined with what the model transports).
    ///   Missing data for a species that WILL score is an error: warning and
    ///   then scoring the plain, un-responded quantity (or a flat zero) would
    ///   be a wrong answer behind a stderr line.
    ///   Missing data for a species that cannot score stays a warning.
    pub fn prepare_overlay_xs(
        &self,
        mt_filter: &[i32],
        photon_data_paths: &HashMap<String, String>,
        needs_neutron: bool,
        needs_photon: bool,
    ) -> Result<(), String> {
        if self.multiply_density {
            return Ok(());
        }

        let mut fatal: Option<String> = None;

        self.accumulator.cached_overlay_xs.get_or_init(|| {
            // Determine the overlay's nuclide list, per-nuclide densities, and
            // whether to collapse them into one combined macroscopic bin:
            //
            // - Material response: the nuclide list and the real
            //   atom densities (atoms/barn-cm) come from `overlay_material`,
            //   and `combine = true` → one combined bin `Σ_i N_i·σ_i`.
            // - Nuclide overlay: the nuclides come from the `Specific`
            //   bins, scored at unit density (no `densities` entries →
            //   `density()` returns 1.0), `combine = false` → one bin per
            //   nuclide.
            let (overlay_nuclides, densities, combine): (Vec<String>, HashMap<String, f64>, bool) =
                if let Some(mat) = &self.overlay_material {
                    let names: Vec<String> = mat.keys().cloned().collect();
                    let dens: HashMap<String, f64> =
                        mat.iter().map(|(k, v)| (k.clone(), *v)).collect();
                    (names, dens, true)
                } else {
                    let names: Vec<String> = self
                        .nuclides
                        .iter()
                        .filter_map(|n| match n {
                            NuclideBin::Specific(name) => Some(name.clone()),
                            NuclideBin::Total => None,
                        })
                        .collect();
                    (names, HashMap::new(), false)
                };

            if overlay_nuclides.is_empty() {
                return None;
            }

            // --- Neutron overlay ---
            // Create a temporary material with the overlay nuclides to get microscopic XS.
            // We use atom fraction = 1.0 for each nuclide: `calculate_microscopic_xs_neutron`
            // returns per-nuclide microscopic XS (barns), which is independent of the fraction.
            // Any real atom-density weighting (material response) is applied at scoring time.
            let nuclides: std::collections::HashMap<String, f64> = overlay_nuclides
                .iter()
                .map(|nuc| (nuc.clone(), 1.0))
                .collect();
            let mut temp_mat =
                yamc_materials::Material::new(nuclides, "atom", "sum", None).unwrap();
            // Default to 294 K for overlay nuclides when data has multiple temperatures
            temp_mat.set_temperature("294");

            // Load nuclear data for the overlay nuclides (from global config).
            // This may fail if the global config doesn't have paths for overlay nuclides.
            let mut neutron_loaded = false;
            let mut neutron_problem: Option<String> = None;
            match temp_mat.ensure_nuclides_loaded() {
                Ok(()) if !temp_mat.nuclide_data.is_empty() => {
                    neutron_loaded = true;
                }
                Ok(()) => {
                    neutron_problem =
                        Some("no neutron data available for the overlay nuclides".to_string());
                }
                Err(e) => {
                    neutron_problem = Some(format!("failed to load neutron data: {e}"));
                }
            }
            if let Some(problem) = neutron_problem {
                let message = format!(
                    "overlay tally '{}': {problem}. A response (response=) needs the \
                     overlay nuclides' own data, which is loaded from the global \
                     configuration (`yamc.neutron_cross_section_data`), not from the cell materials. \
                     Without it the tally would silently score the plain, un-responded \
                     quantity.",
                    self.display_name()
                );
                if needs_neutron {
                    fatal = Some(message);
                } else {
                    // No neutron will score this tally in this run.
                    yamc_nuclide::output::warn(message);
                }
            }

            // Get microscopic XS on unified grid (only if neutron data was loaded)
            let (micro_xs, energy_grid) = if neutron_loaded {
                let micro = temp_mat.calculate_microscopic_xs_neutron(Some(&mt_filter.to_vec()));
                let grid = temp_mat.unified_energy_grid_neutron();
                (micro, grid)
            } else {
                (HashMap::new(), Vec::new())
            };

            // Build log-grid lookup
            let (log_grid_index, log_e_min, inv_log_delta) =
                OverlayXsData::build_log_grid(&energy_grid);

            // --- Photon overlay ---
            let mut photon_elements: HashMap<String, Arc<yamc_element::photon::PhotonInteraction>> =
                HashMap::new();

            for nuc in &overlay_nuclides {
                let elem_sym = yamc_element::element::element_symbol_from_nuclide(nuc);

                // Skip if we already loaded this element for a different nuclide
                if photon_elements.contains_key(nuc) {
                    continue;
                }

                // Try global cache first
                if let Some(arc) = yamc_element::photon::get_element_by_name(&elem_sym) {
                    photon_elements.insert(nuc.clone(), arc);
                    continue;
                }

                // The geometry's materials' photon data, else the global
                // photon selection (`yamc.photon_cross_section_data`), as an
                // overlay element need not be in any material.
                let source = photon_data_paths.get(&elem_sym).cloned().or_else(|| {
                    yamc_nuclide::config::Config::global().get_photon_cross_section(&elem_sym)
                });
                if let Some(path) = source.as_ref() {
                    match yamc_element::photon::get_or_load_element(&elem_sym, path) {
                        Ok(arc) => {
                            photon_elements.insert(nuc.clone(), arc);
                        }
                        Err(e) => {
                            let message = format!(
                                "overlay tally '{}': failed to load photon data for {}: {e}",
                                self.display_name(),
                                elem_sym
                            );
                            if needs_photon {
                                fatal = Some(message);
                            } else {
                                yamc_nuclide::output::warn(message);
                            }
                        }
                    }
                } else if needs_photon {
                    // A photon-scoring overlay with no element data would score a
                    // flat zero, which reads as "no response here" rather than
                    // "no data".
                    fatal = Some(format!(
                        "overlay tally '{}': no photon data for element {} -- a photon \
                         response needs per-element photon data (set \
                         `yamc.photon_cross_section_data`, or load it on a material), \
                         else the tally scores zero everywhere",
                        self.display_name(),
                        elem_sym
                    ));
                }
            }

            Some(OverlayXsData {
                energy_grid,
                micro_xs,
                log_grid_index,
                log_e_min,
                inv_log_delta,
                photon_elements,
                nuclide_names: overlay_nuclides,
                densities,
                combine,
            })
        });

        match fatal {
            Some(message) => Err(message),
            None => Ok(()),
        }
    }

    /// Get the overlay XS data, if initialized.
    #[inline]
    fn overlay_xs(&self) -> Option<&OverlayXsData> {
        self.accumulator
            .cached_overlay_xs
            .get()
            .and_then(|opt| opt.as_ref())
    }

    /// Get the display name of the tally
    pub fn display_name(&self) -> String {
        self.name
            .clone()
            .unwrap_or_else(|| "Unnamed Tally".to_string())
    }

    /// Number of source histories behind the variance estimate, as a u32
    /// that saturates at ~4.29e9. Prefer `get_n_histories` for the exact
    /// count.
    pub fn get_n_realizations(&self) -> u32 {
        self.accumulator.n_realizations.load(Ordering::Relaxed)
    }

    /// Per score, the unit of the tally's results per source particle: the
    /// score's own (flux in cm, heating in eV, reactions as a count) times
    /// the units of any `energy_function` filter. Mesh tallies are not
    /// divided by element volume; `TallyResult::to_units` does that.
    pub fn derive_units(&self) -> Vec<String> {
        crate::units::result_units(self, None)
    }
}

impl fmt::Display for Tally {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "Tally name: {}", self.display_name())?;
        let means = self.get_mean();
        let standard_deviations = self.get_standard_deviation();
        let rel_errors = self.get_rel_error();
        let total_counts = self.total_count();
        let units = self.derive_units();

        for (i, score) in self.scores.iter().enumerate() {
            let score_name = match score {
                Score::ReactionRate(r) if r.display_name.is_none() => {
                    format!("MT {}", r.mt)
                }
                _ => {
                    // Capitalize the first character of the name
                    let name = score.name();
                    let mut chars = name.chars();
                    match chars.next() {
                        None => String::new(),
                        Some(c) => c.to_uppercase().collect::<String>() + chars.as_str(),
                    }
                }
            };
            writeln!(f, "  Score {score_name}:")?;
            let mean = means.get(i).copied().unwrap_or(0.0);
            let standard_deviation = standard_deviations.get(i).copied().unwrap_or(0.0);
            let rel_error = rel_errors.get(i).copied().unwrap_or(0.0);
            let total = total_counts.get(i).copied().unwrap_or(0.0);
            let unit = units.get(i).map(|u| u.as_str()).unwrap_or("per particle");

            writeln!(f, "    Mean: {mean:.6e} [{unit}]")?;
            writeln!(f, "    Std Dev: {standard_deviation:.6e} [{unit}]")?;
            writeln!(
                f,
                "    Rel Error: {:.4} ({:.2}%)",
                rel_error,
                rel_error * 100.0
            )?;
            writeln!(f, "    Total count: {}", total)?;
        }
        writeln!(f, "    Particles: {}", self.get_n_histories())
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::filter::mesh::MeshFilter;
    use crate::mesh::RegularRectangularMesh;
    use crate::EnergyFilter;

    fn make_mesh_tally() -> Tally {
        // 3x4x5 mesh from (0,0,0) to (3,4,5). 60 bins total. Set each
        // bin to its index value so the slice-extraction tests can
        // verify which bin landed where.
        let mesh = RegularRectangularMesh::new([0.0, 0.0, 0.0], [3.0, 4.0, 5.0], [3, 4, 5]);
        let mesh_filter = MeshFilter::new(mesh);

        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = vec![Filter::Mesh(mesh_filter)];
        let arc = std::sync::Arc::new(tally);
        let stats = crate::welford::WelfordTallyStats {
            mean: (0..60).map(|i| i as f64).collect(),
            m2: vec![0.0; 60],
            m3: Vec::new(),
            m4: Vec::new(),
            n_histories: 1,
            agg: crate::welford::AggMoments::ZERO,
            score_pdf: crate::welford::ScorePdf::default(),
            comoment: None,
            mesh_sums: None,
            replicas: None,
        };
        arc.install_finalized(stats);
        // Unwrap the Arc back -- tests want owned Tally to mutate filters etc.
        std::sync::Arc::try_unwrap(arc).ok().unwrap()
    }

    /// The slice reads through the full bin layout, so a tally with nuclide
    /// and energy bins between score and mesh still gets the requested score.
    #[test]
    fn test_extract_mesh_slice_with_nuclide_bins() {
        let mesh = RegularRectangularMesh::new([0.0, 0.0, 0.0], [2.0, 1.0, 1.0], [2, 1, 1]);
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore), Score::Flux(FluxScore)];
        tally.nuclides = vec![NuclideBin::Specific("Fe56".to_string()), NuclideBin::Total];
        tally.filters = vec![
            Filter::Energy(EnergyFilter::new(vec![0.0, 1.0, 2.0])),
            Filter::Mesh(MeshFilter::new(mesh)),
        ];
        // 2 scores x 2 nuclides x 2 energies x 2 mesh bins, each bin set to
        // its flat index.
        let n = tally.num_bins();
        assert_eq!(n, 16);
        let arc = std::sync::Arc::new(tally);
        arc.install_finalized(crate::welford::WelfordTallyStats {
            mean: (0..n).map(|i| i as f64).collect(),
            m2: vec![0.0; n],
            m3: Vec::new(),
            m4: Vec::new(),
            n_histories: 1,
            agg: crate::welford::AggMoments::ZERO,
            score_pdf: crate::welford::ScorePdf::default(),
            comoment: None,
            mesh_sums: None,
            replicas: None,
        });

        // Score 1, nuclide 0, energy 1: flat index 8 + 2 + mesh bin.
        let values = arc
            .extract_mesh_slice("xy", Some(0.5), 1, Some(1), "mean")
            .unwrap();
        assert_eq!(values, vec![vec![10.0, 11.0]]);

        // Summed over energy: (8 + mesh bin) + (10 + mesh bin).
        let values = arc
            .extract_mesh_slice("xy", Some(0.5), 1, None, "mean")
            .unwrap();
        assert_eq!(values, vec![vec![18.0, 20.0]]);
    }

    #[test]
    fn test_extract_mesh_slice_xy() {
        let tally = make_mesh_tally();

        // XY slice at z=0.5 -> iz=0
        let values = tally
            .extract_mesh_slice("xy", Some(0.5), 0, None, "mean")
            .unwrap();

        // Should be 4 rows (ny) x 3 cols (nx)
        assert_eq!(values.len(), 4);
        assert_eq!(values[0].len(), 3);

        // iz=0: mesh_bin = (0 * 4 + iy) * 3 + ix
        // values[iy][ix] should equal (0*4 + iy)*3 + ix = iy*3 + ix
        for (iy, row) in values.iter().enumerate() {
            for (ix, &v) in row.iter().enumerate() {
                assert_eq!(v, (iy * 3 + ix) as f64);
            }
        }
    }

    #[test]
    fn test_extract_mesh_slice_xz() {
        let tally = make_mesh_tally();

        // XZ slice at y=1.5 -> iy=1
        let values = tally
            .extract_mesh_slice("xz", Some(1.5), 0, None, "mean")
            .unwrap();

        // Should be 5 rows (nz) x 3 cols (nx)
        assert_eq!(values.len(), 5);
        assert_eq!(values[0].len(), 3);

        // iy=1: mesh_bin = (iz * 4 + 1) * 3 + ix
        for (iz, row) in values.iter().enumerate() {
            for (ix, &v) in row.iter().enumerate() {
                let expected = (iz * 4 + 1) * 3 + ix;
                assert_eq!(v, expected as f64);
            }
        }
    }

    #[test]
    fn test_extract_mesh_slice_yz() {
        let tally = make_mesh_tally();

        // YZ slice at x=2.5 -> ix=2
        let values = tally
            .extract_mesh_slice("yz", Some(2.5), 0, None, "mean")
            .unwrap();

        // Should be 5 rows (nz) x 4 cols (ny)
        assert_eq!(values.len(), 5);
        assert_eq!(values[0].len(), 4);

        // ix=2: mesh_bin = (iz * 4 + iy) * 3 + 2
        for (iz, row) in values.iter().enumerate() {
            for (iy, &v) in row.iter().enumerate() {
                let expected = (iz * 4 + iy) * 3 + 2;
                assert_eq!(v, expected as f64);
            }
        }
    }

    #[test]
    fn test_extract_mesh_slice_default_center() {
        let tally = make_mesh_tally();

        // No slice_coord -> uses center (z=2.5 -> iz=2)
        let values = tally
            .extract_mesh_slice("xy", None, 0, None, "mean")
            .unwrap();

        // iz=2: mesh_bin = (2 * 4 + iy) * 3 + ix
        for (iy, row) in values.iter().enumerate() {
            for (ix, &v) in row.iter().enumerate() {
                let expected = (2 * 4 + iy) * 3 + ix;
                assert_eq!(v, expected as f64);
            }
        }
    }

    #[test]
    fn test_extract_mesh_slice_out_of_bounds() {
        let tally = make_mesh_tally();

        let result = tally.extract_mesh_slice("xy", Some(10.0), 0, None, "mean");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("outside mesh bounds"));
    }

    #[test]
    fn test_extract_mesh_slice_no_mesh_filter() {
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];

        let result = tally.extract_mesh_slice("xy", None, 0, None, "mean");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("no MeshFilter"));
    }

    #[test]
    fn test_extract_mesh_slice_invalid_basis() {
        let tally = make_mesh_tally();

        let result = tally.extract_mesh_slice("ab", None, 0, None, "mean");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid basis"));
    }

    #[test]
    fn test_extract_mesh_slice_invalid_value_type() {
        let tally = make_mesh_tally();

        let result = tally.extract_mesh_slice("xy", None, 0, None, "invalid");
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("Invalid value_type"));
    }

    /// Test that all scores with both string and MT integer representations
    /// parse to the same Score variant via FromStr.
    #[test]
    fn test_score_string_and_int_parse_equivalence() {
        // (string_name, mt_int_string, expected_variant_name)
        let cases: Vec<(&str, &str, &str)> = vec![
            ("total", "1", "total"),
            ("elastic", "2", "elastic"),
            ("inelastic", "4", "inelastic"),
            ("fission", "18", "fission"),
            ("absorption", "27", "absorption"),
            ("heating", "301", "heating"),
            ("heating-local", "901", "heating-local"),
            ("damage-energy", "444", "damage-energy"),
            ("H1-production", "203", "H1-production"),
            ("H2-production", "204", "H2-production"),
            ("H3-production", "205", "H3-production"),
            ("He3-production", "206", "He3-production"),
            ("He4-production", "207", "He4-production"),
        ];

        for (string_name, mt_str, expected_name) in &cases {
            let from_string: Score = string_name
                .parse()
                .unwrap_or_else(|e| panic!("Failed to parse string score '{string_name}': {e}"));
            let from_int: Score = mt_str
                .parse()
                .unwrap_or_else(|e| panic!("Failed to parse int score '{mt_str}': {e}"));

            assert_eq!(
                from_string.name(),
                *expected_name,
                "String '{string_name}' should produce name '{expected_name}', got '{}'",
                from_string.name()
            );
            assert_eq!(
                from_int.name(),
                *expected_name,
                "Int '{mt_str}' should produce name '{expected_name}', got '{}'",
                from_int.name()
            );
            assert_eq!(
                from_string.name(),
                from_int.name(),
                "String '{string_name}' and int '{mt_str}' should produce same Score variant"
            );
        }
    }

    /// Test that Score::to_i32() returns correct MT numbers and round-trips via FromStr.
    #[test]
    fn test_score_to_i32_roundtrip() {
        // (Score variant, expected MT, MT that FromStr maps back to this variant)
        let scores: Vec<(Score, i32, i32)> = vec![
            (Score::Heating(HeatingScore), 301, 301),
            (Score::HeatingLocal(HeatingLocalScore), 901, 901),
            (Score::DamageEnergy(DamageEnergyScore), 444, 444),
            (Score::Production(ProductionScore::H1), 203, 203),
            (Score::Production(ProductionScore::H2), 204, 204),
            (Score::Production(ProductionScore::H3), 205, 205),
            (Score::Production(ProductionScore::HE3), 206, 206),
            (Score::Production(ProductionScore::HE4), 207, 207),
            (Score::ReactionRate(ReactionRateScore::total()), 1, 1),
            (Score::ReactionRate(ReactionRateScore::elastic()), 2, 2),
            (Score::ReactionRate(ReactionRateScore::inelastic()), 4, 4),
            (Score::ReactionRate(ReactionRateScore::fission()), 18, 18),
            (Score::ReactionRate(ReactionRateScore::absorption()), 27, 27),
        ];

        for (score, expected_mt, fromstr_mt) in &scores {
            assert_eq!(
                score.to_i32(),
                *expected_mt,
                "{} should have MT {}",
                score.name(),
                expected_mt
            );

            // Parsing the fromstr_mt should give back the same variant
            let reparsed: Score = fromstr_mt.to_string().parse().unwrap();
            assert_eq!(
                reparsed.name(),
                score.name(),
                "Reparsing MT {fromstr_mt} should give '{}', got '{}'",
                score.name(),
                reparsed.name()
            );
        }
    }

    /// Test that unknown MT numbers stay as unnamed ReactionRate.
    #[test]
    fn test_score_unknown_mt_stays_as_reaction_rate() {
        let score: Score = "102".parse().unwrap();
        assert!(matches!(score, Score::ReactionRate(ref r) if r.display_name.is_none()));
        assert_eq!(score.to_i32(), 102);
        assert_eq!(score.name(), "102");

        let score2: Score = "16".parse().unwrap();
        assert!(matches!(score2, Score::ReactionRate(ref r) if r.display_name.is_none()));
    }

    #[test]
    fn test_base_units_flux() {
        assert_eq!(Score::Flux(FluxScore).base_units(), "cm");
    }

    #[test]
    fn test_base_units_heating() {
        assert_eq!(Score::Heating(HeatingScore).base_units(), "eV");
        assert_eq!(Score::HeatingLocal(HeatingLocalScore).base_units(), "eV");
        assert_eq!(Score::DamageEnergy(DamageEnergyScore).base_units(), "eV");
    }

    #[test]
    fn test_base_units_production() {
        assert_eq!(
            Score::Production(ProductionScore::H1).base_units(),
            "particles"
        );
        assert_eq!(
            Score::Production(ProductionScore::HE4).base_units(),
            "particles"
        );
    }

    #[test]
    fn test_base_units_reactions() {
        assert_eq!(
            Score::ReactionRate(ReactionRateScore::total()).base_units(),
            "reactions"
        );
        assert_eq!(
            Score::ReactionRate(ReactionRateScore::absorption()).base_units(),
            "reactions"
        );
        assert_eq!(
            Score::ReactionRate(ReactionRateScore::fission()).base_units(),
            "reactions"
        );
        assert_eq!(
            Score::ReactionRate(ReactionRateScore::from_mt(Mt::new(102))).base_units(),
            "reactions"
        );
    }

    #[test]
    fn test_derive_units_simple_flux() {
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        let units = tally.derive_units();
        assert_eq!(units, vec!["cm/source-particle"]);
    }

    #[test]
    fn test_derive_units_with_mesh() {
        let mesh = RegularRectangularMesh::new([0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2, 2, 2]);
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = vec![Filter::Mesh(MeshFilter::new(mesh))];
        let units = tally.derive_units();
        assert_eq!(units, vec!["cm/source-particle"]);
    }

    #[test]
    fn test_derive_units_mixed_scores() {
        let mut tally = Tally::new();
        tally.scores = vec![
            Score::Flux(FluxScore),
            Score::Heating(HeatingScore),
            Score::ReactionRate(ReactionRateScore::absorption()),
        ];
        let units = tally.derive_units();
        assert_eq!(
            units,
            vec![
                "cm/source-particle",
                "eV/source-particle",
                "reactions/source-particle",
            ]
        );
    }

    #[test]
    fn test_derive_units_energy_function_filter_with_units() {
        use crate::EnergyFunctionFilter;
        let ef = EnergyFunctionFilter::with_units(
            vec![1.0, 10.0, 100.0, 1000.0],
            vec![1.0, 2.0, 3.0, 4.0],
            crate::Interpolation::Cubic,
            "pSv·cm²",
        );
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = vec![Filter::EnergyFunction(ef)];
        let units = tally.derive_units();
        assert_eq!(units, vec!["pSv·cm²·cm/source-particle"]);
    }

    #[test]
    fn test_derive_units_energy_function_filter_without_units() {
        use crate::EnergyFunctionFilter;
        let ef = EnergyFunctionFilter::new(
            vec![1.0, 10.0, 100.0, 1000.0],
            vec![1.0, 2.0, 3.0, 4.0],
            crate::Interpolation::Cubic,
        );
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = vec![Filter::EnergyFunction(ef)];
        let units = tally.derive_units();
        assert_eq!(units, vec!["(energy_function)·cm/source-particle"]);
    }

    // ---- Per-nuclide tally tests ----

    #[test]
    fn test_nuclide_bin_default_empty() {
        let tally = Tally::new();
        assert!(tally.nuclides.is_empty());
        assert_eq!(tally.num_nuclide_bins(), 1);
    }

    #[test]
    fn test_nuclide_bin_count() {
        let mut tally = Tally::new();
        tally.nuclides = vec![
            NuclideBin::Specific("Li6".to_string()),
            NuclideBin::Specific("Li7".to_string()),
            NuclideBin::Total,
        ];
        assert_eq!(tally.num_nuclide_bins(), 3);
    }

    #[test]
    fn test_5d_indexing() {
        // 2 scores, 3 nuclide bins, 1 parent, 2 energy bins, 1 mesh
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore), Score::Flux(FluxScore)];
        tally.nuclides = vec![
            NuclideBin::Specific("A".to_string()),
            NuclideBin::Specific("B".to_string()),
            NuclideBin::Total,
        ];
        // No energy filter = 1 energy bin, no mesh = 1 mesh bin
        // Total bins = 2 * 3 * 1 * 1 * 1 = 6
        assert_eq!(tally.num_bins(), 6);

        // score=0, nuc=0 → 0
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 0, 0, 0, 0), Some(0));
        // score=0, nuc=1 → 1
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 1, 0, 0, 0), Some(1));
        // score=0, nuc=2 → 2
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 2, 0, 0, 0), Some(2));
        // score=1, nuc=0 → 3
        assert_eq!(tally.get_bin_index_7d(1, 0, 0, 0, 0, 0, 0), Some(3));
        // score=1, nuc=2 → 5
        assert_eq!(tally.get_bin_index_7d(1, 0, 0, 2, 0, 0, 0), Some(5));
        // Out of range
        assert_eq!(tally.get_bin_index_7d(2, 0, 0, 0, 0, 0, 0), None);
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 3, 0, 0, 0), None);
    }

    #[test]
    fn test_5d_layout() {
        // When nuclides is empty, 5D indexing with nuclide_bin=0 should
        // produce the same index as a 4D scheme without the nuclide
        // dimension.
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore), Score::Flux(FluxScore)];
        // No nuclides → num_nuclide_bins = 1

        // 2 scores × 1 nuclide × 1 parent × 1 energy × 1 mesh = 2 bins
        assert_eq!(tally.num_bins(), 2);
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 0, 0, 0, 0), Some(0));
        assert_eq!(tally.get_bin_index_7d(1, 0, 0, 0, 0, 0, 0), Some(1));
        // 4D-style call (zero cell/material/nuclide) should give same result
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 0, 0, 0, 0), Some(0));
        assert_eq!(tally.get_bin_index_7d(1, 0, 0, 0, 0, 0, 0), Some(1));
        // 3D-style call (zero cell/material/nuclide/parent) should give same result
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 0, 0, 0, 0), Some(0));
        assert_eq!(tally.get_bin_index_7d(1, 0, 0, 0, 0, 0, 0), Some(1));
    }

    #[test]
    fn test_nuclide_bin_display() {
        assert_eq!(NuclideBin::Total.to_string(), "total");
        assert_eq!(NuclideBin::Specific("Li6".to_string()).to_string(), "Li6");
    }

    #[test]
    fn test_num_bins_with_nuclides_and_energy() {
        use crate::EnergyFilter;

        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.nuclides = vec![
            NuclideBin::Specific("Li6".to_string()),
            NuclideBin::Specific("Li7".to_string()),
        ];
        let ef = EnergyFilter::new(vec![0.0, 1e6, 20e6]);
        tally.filters = vec![Filter::Energy(ef)];
        // 1 score * 2 nuclides * 1 parent * 2 energy * 1 mesh = 4
        assert_eq!(tally.num_bins(), 4);
    }

    #[test]
    fn test_empty_parent_nuclide_filter_collapses_to_one_bin() {
        use crate::{EnergyFilter, ParentNuclideFilter};

        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        let ef = EnergyFilter::new(vec![0.0, 1e6, 20e6]);
        // An empty parent filter (material with no gamma-emitting activation
        // products) must collapse to one all-zero parent bin, preserving the
        // energy dimension rather than zeroing out the whole tally.
        tally.filters = vec![
            Filter::Energy(ef),
            Filter::ParentNuclide(ParentNuclideFilter::new(vec![])),
        ];
        assert_eq!(tally.num_parent_nuclide_bins(), 1);
        // 1 score * 1 cell * 1 material * 1 nuclide * 1 parent * 2 energy * 1 mesh = 2
        assert_eq!(tally.num_bins(), 2);
    }

    #[test]
    fn test_num_bins_with_multi_cell_filter() {
        use crate::CellFilter;

        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore), Score::Flux(FluxScore)];
        tally.filters = vec![Filter::Cell(CellFilter {
            cell_ids: vec![1, 2, 3],
        })];
        // 2 scores * 3 cells * 1 material * 1 nuclide * 1 parent * 1 energy * 1 mesh = 6
        assert_eq!(tally.num_bins(), 6);
        assert_eq!(tally.num_cell_bins(), 3);
    }

    #[test]
    fn test_num_bins_with_multi_material_filter() {
        use crate::MaterialFilter;

        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = vec![Filter::Material(MaterialFilter {
            material_ids: vec![10, 20],
        })];
        // 1 score * 1 cell * 2 materials * 1 nuclide * 1 parent * 1 energy * 1 mesh = 2
        assert_eq!(tally.num_bins(), 2);
        assert_eq!(tally.num_material_bins(), 2);
    }

    #[test]
    fn test_7d_indexing_layout() {
        // score → cell → material → nuclide → parent → energy → mesh
        // Choose a shape that makes the stride arithmetic easy to eyeball:
        // 2 scores × 3 cells × 2 materials × 1 × 1 × 1 × 1 = 12 bins.
        use crate::{CellFilter, MaterialFilter};

        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore), Score::Flux(FluxScore)];
        tally.filters = vec![
            Filter::Cell(CellFilter {
                cell_ids: vec![1, 2, 3],
            }),
            Filter::Material(MaterialFilter {
                material_ids: vec![10, 20],
            }),
        ];
        assert_eq!(tally.num_bins(), 12);

        // (score, cell, material, nuclide=0, parent=0, energy=0, mesh=0)
        // stride_mat = 1; stride_cell = 2 * 1 = 2; stride_score = 3 * 2 = 6
        assert_eq!(tally.get_bin_index_7d(0, 0, 0, 0, 0, 0, 0), Some(0));
        assert_eq!(tally.get_bin_index_7d(0, 0, 1, 0, 0, 0, 0), Some(1));
        assert_eq!(tally.get_bin_index_7d(0, 1, 0, 0, 0, 0, 0), Some(2));
        assert_eq!(tally.get_bin_index_7d(0, 2, 1, 0, 0, 0, 0), Some(5));
        assert_eq!(tally.get_bin_index_7d(1, 0, 0, 0, 0, 0, 0), Some(6));
        assert_eq!(tally.get_bin_index_7d(1, 2, 1, 0, 0, 0, 0), Some(11));
        // Out of range
        assert_eq!(tally.get_bin_index_7d(0, 3, 0, 0, 0, 0, 0), None);
        assert_eq!(tally.get_bin_index_7d(0, 0, 2, 0, 0, 0, 0), None);
    }

    #[test]
    fn test_7d_indexing_collapses_when_single_cell_and_material() {
        // When cell_bin and material_bin are 0 (and the filters are 1-bin,
        // or absent), the 7D index must collapse to the plain
        // (score, nuclide) layout: index = score * num_nuclides + nuclide.
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore), Score::Flux(FluxScore)];
        tally.nuclides = vec![NuclideBin::Specific("A".to_string()), NuclideBin::Total];
        let num_nuclides = 2;
        for score in 0..2 {
            for nuclide in 0..2 {
                assert_eq!(
                    tally.get_bin_index_7d(score, 0, 0, nuclide, 0, 0, 0),
                    Some(score * num_nuclides + nuclide),
                );
            }
        }
    }

    /// A per-nuclide axis cannot apply to `flux`, which has no cross section
    /// to fold it into. All three shapes must be refused rather than
    /// silently do nothing.
    #[test]
    fn validate_rejects_a_nuclide_axis_on_flux() {
        // 1. response= (virtual overlay) on flux alone.
        let mut t = Tally::new();
        t.scores = vec![Score::Flux(FluxScore)];
        t.multiply_density = false;
        t.nuclides = vec![NuclideBin::Specific("Fe56".to_string())];
        let err = t.validate().expect_err("flux + response must be refused");
        assert!(err.contains("response="), "{err}");
        assert!(err.contains("flux"), "{err}");

        // 2. response= on a tally that also carries a score the overlay DOES
        // apply to: the array would mix response-weighted heating with plain
        // flux, so the whole tally is refused.
        let mut mixed = Tally::new();
        mixed.scores = vec![Score::Flux(FluxScore), Score::Heating(HeatingScore)];
        mixed.estimator = crate::Estimator::Collision;
        mixed.multiply_density = false;
        mixed.nuclides = vec![NuclideBin::Specific("Fe56".to_string())];
        assert!(
            mixed.validate().is_err(),
            "a mixed-score overlay tally must be refused, not partly applied"
        );

        // 3. nuclides= (the real in-material breakdown) on flux: scoring it
        // would duplicate the same flux into every nuclide bin.
        let mut per_nuclide = Tally::new();
        per_nuclide.scores = vec![Score::Flux(FluxScore)];
        per_nuclide.nuclides = vec![NuclideBin::Specific("Fe56".to_string()), NuclideBin::Total];
        let err = per_nuclide
            .validate()
            .expect_err("flux + nuclides must be refused");
        assert!(err.contains("nuclides="), "{err}");
    }

    /// The rule is about scores with no cross section, so everything that has
    /// one keeps working, and so does plain flux.
    #[test]
    fn validate_still_accepts_a_nuclide_axis_on_scored_reactions() {
        let mut overlay = Tally::new();
        overlay.scores = vec![Score::Heating(HeatingScore)];
        overlay.estimator = crate::Estimator::Collision;
        overlay.multiply_density = false;
        overlay.nuclides = vec![NuclideBin::Specific("Fe56".to_string())];
        overlay
            .validate()
            .expect("heating + response is the feature");

        let mut breakdown = Tally::new();
        breakdown.scores = vec![Score::ReactionRate(ReactionRateScore {
            mt: Mt::new(102),
            display_name: None,
        })];
        breakdown.nuclides = vec![NuclideBin::Specific("Fe56".to_string())];
        breakdown
            .validate()
            .expect("(n,gamma) + nuclides is the feature");

        let mut plain_flux = Tally::new();
        plain_flux.scores = vec![Score::Flux(FluxScore)];
        plain_flux
            .validate()
            .expect("flux with no nuclide axis is fine");

        // `nuclides=['total']` is a single aggregate bin, not a per-nuclide
        // breakdown, so it stays accepted on flux (one bin, plain flux).
        let mut total_only = Tally::new();
        total_only.scores = vec![Score::Flux(FluxScore)];
        total_only.nuclides = vec![NuclideBin::Total];
        total_only
            .validate()
            .expect("nuclides=['total'] is not a per-nuclide axis");
    }

    #[cfg(feature = "mesh")]
    #[test]
    fn validate_accepts_both_estimators_on_unstructured_mesh() {
        // The collision path resolves the containing tet with yamt's
        // point query, so both estimators are valid.
        let mesh = std::sync::Arc::new(
            yamt::MeshGeometry::from_arrow(std::path::Path::new("../yamt/tests/data/cube.arrow"))
                .unwrap(),
        );
        let umf = crate::UnstructuredMeshFilter::new(mesh, 0);

        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        tally.filters = vec![Filter::UnstructuredMesh(umf)];

        tally.estimator = crate::Estimator::TrackLength;
        assert!(tally.validate().is_ok());
        tally.estimator = crate::Estimator::Collision;
        assert!(tally.validate().is_ok());
    }

    #[cfg(feature = "mesh")]
    #[test]
    fn unstructured_get_bin_resolves_containing_tet() {
        // get_bin agrees with the crossing walk: the tet containing the
        // midpoint of a short segment is among the crossed bins.
        let mesh = std::sync::Arc::new(
            yamt::MeshGeometry::from_arrow(std::path::Path::new("../yamt/tests/data/cube.arrow"))
                .unwrap(),
        );
        let umf = crate::UnstructuredMeshFilter::new(mesh, 0);

        let mid = [0.5, 0.5, 0.5];
        let bin = umf.get_bin(mid).expect("cube centre must be inside");
        assert!(bin < umf.num_bins());
        let crossings = umf.get_bins_crossed([0.45, 0.5, 0.5], [0.55, 0.5, 0.5], [1.0, 0.0, 0.0]);
        assert!(
            crossings.iter().any(|c| c.bin == bin),
            "containing tet {bin} not among crossed bins"
        );
        assert_eq!(umf.get_bin([5.0, 5.0, 5.0]), None, "outside must be None");
    }

    #[test]
    fn overlay_material_serde_roundtrip() {
        use std::collections::BTreeMap;
        let mut tally = Tally::new();
        tally.scores = vec![Score::Heating(HeatingScore)];
        tally.multiply_density = false;
        // Material response: single combined bin backed by per-nuclide densities.
        tally.nuclides = vec![NuclideBin::Total];
        tally.overlay_material = Some(BTreeMap::from([
            ("Fe54".to_string(), 4.9e-3),
            ("Fe56".to_string(), 7.7e-2),
        ]));

        let json = serde_json::to_string(&tally).unwrap();
        assert!(json.contains("overlay_material"));
        assert!(json.contains("Fe56"));

        let restored: Tally = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.overlay_material, tally.overlay_material);
        // The field is part of tally identity (PartialEq routes via to_serde).
        assert_eq!(restored, tally);

        // A unit-density nuclide overlay (no material) is a different tally.
        let mut nuclide_overlay = Tally::new();
        nuclide_overlay.scores = vec![Score::Heating(HeatingScore)];
        nuclide_overlay.multiply_density = false;
        nuclide_overlay.nuclides = vec![NuclideBin::Specific("Fe56".to_string())];
        assert_ne!(nuclide_overlay, tally);
    }

    #[test]
    fn overlay_material_absent_field_is_none() {
        // Tallies that predate the field (no `overlay_material` key) must
        // deserialize as None -- `skip_serializing_if` also keeps it out of
        // the JSON for ordinary tallies.
        let mut tally = Tally::new();
        tally.scores = vec![Score::Flux(FluxScore)];
        let json = serde_json::to_string(&tally).unwrap();
        assert!(!json.contains("overlay_material"));
        let restored: Tally = serde_json::from_str(&json).unwrap();
        assert_eq!(restored.overlay_material, None);
    }

    /// The transport loop skips the URR-perturbed cross sections unless a
    /// tally reads them, so a tally that does and answers false would quietly
    /// score smooth cross sections inside every probability-table band.
    #[test]
    fn reads_urr_xs_exactly_when_a_score_can_read_them() {
        let tally = |scores: &[&str], estimator: crate::Estimator| {
            let mut t = Tally::new();
            t.scores = scores.iter().map(|s| s.parse().unwrap()).collect();
            t.estimator = estimator;
            t
        };
        let track = crate::Estimator::TrackLength;
        let collision = crate::Estimator::Collision;

        // Track length: only a reaction rate on an MT the URR values cover.
        for score in ["total", "elastic", "fission", "absorption", "(n,gamma)"] {
            assert!(tally(&[score], track).reads_urr_xs(), "{score}");
        }
        for score in [
            "flux",
            "heating",
            "heating-local",
            "H3-production",
            "inelastic",
            "(n,2n)",
        ] {
            assert!(!tally(&[score], track).reads_urr_xs(), "{score}");
        }
        assert!(tally(&["flux", "(n,gamma)"], track).reads_urr_xs());

        // A collision estimator divides by the perturbed total, even for flux.
        assert!(tally(&["flux"], collision).reads_urr_xs());
        assert!(tally(&["heating"], collision).reads_urr_xs());
    }
}
