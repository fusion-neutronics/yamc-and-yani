//! Neutron transport on the GPU, one history to a thread.
//!
//! `kernel` is the loop: find the cell, read the cross sections, fly to the
//! next collision or surface, score, then collide or cross. Its stages are the
//! `#[cube]` functions of the modules beside it. `host` uploads the inputs,
//! launches the kernel and reads its outputs back, and `twin` is the same
//! transport in plain Rust, which the tests hold the kernel to.

use crate::common::scoring::PERHIST_K;
use crate::common::tallies::TalliesPack;
use crate::GpuContext;

mod collision;
mod cross_sections;
mod decay_photon_emission;
mod elastic;
mod emission;
mod fission;
mod host;
mod inelastic;
mod kernel;
mod pending;
mod photon_emission;
pub(crate) mod roulette;
mod scoring;
mod tables;
mod twin;
mod urr_perturb;
mod validate;
pub(crate) mod windows;

pub(super) use kernel::multi_cell_transport_kernel;
/// Exact per-history global-spill capacity for the batch-free variance path.
///
/// A history touches at most ONE flat tally bin per tally per transport step: it
/// is at a single cell and single energy each step, and the track-length and
/// same-step collision estimators score that same flat bin. So across at most
/// `max_steps` steps it touches at most `min(max_steps * n_tallies,
/// total_out_len)` distinct flat bins. The first `PERHIST_K` live in the
/// register touched-list; the global spill holds the remainder, so it needs at
/// most this many entries per history. This is a PROVEN upper bound (never
/// exceeded), so the spill never overflows and no bin is silently dropped from
/// the variance.
///
/// INVARIANT: assumes each estimator scores at most one distinct flat bin per
/// tally per step. This holds for the CSG track-length and collision estimators
/// (single cell + single energy per step); a track-length MESH tally crossing
/// multiple voxels in one step would violate it and need a larger bound.
///
/// `n_tallies` MUST be the PACK tally count ([`crate::common::tallies::TalliesPack::n_tallies`],
/// one entry per scored tally), not any coarser user-tally count. When
/// `max_steps` is effectively unbounded the product saturates and the bound
/// degrades gracefully to `total_out_len - PERHIST_K` (the previous cap).
pub fn per_history_spill_cap(total_out_len: usize, max_steps: u32, n_tallies: usize) -> usize {
    (max_steps as usize)
        .saturating_mul(n_tallies)
        .min(total_out_len)
        .saturating_sub(PERHIST_K as usize)
}

pub use crate::neutron::fission_bank_inputs::FissionBankInputs;
pub use crate::neutron::nuclide_select_inputs::{
    NuclideSelectInputs, CHI_SLAB_CHANNEL_XS_BASE, CHI_SLAB_DELAYED_ROW, CHI_SLAB_META_COLS,
    CHI_SLAB_N_CHANNELS, CHI_SLAB_PROMPT_ROW, NUC_PARTIAL_ABSORPTION, NUC_PARTIAL_COLS,
    NUC_PARTIAL_ELASTIC, NUC_PARTIAL_FISSION, NUC_PARTIAL_INELASTIC, NUC_YIELD_BETA,
    NUC_YIELD_COLS, NUC_YIELD_NU_BAR,
};
pub use crate::neutron::transport_inputs::TransportInputs;
pub use crate::neutron::variance_reduction::VarianceReductionInputs;
// The `permt_meta` layout constants live in the always-built
// `neutron::xs::constants` so the yamc translate layer can use them on the
// macOS stub build; re-exported here for the kernel-side users.
pub use crate::neutron::xs::{
    COL_PERMT_I_START, COL_PERMT_N_STORED, COL_PERMT_VALUE_OFFSET, PERMT_META_COLS,
};
pub use decay_photon_emission::{
    decay_spectrum_span, DecayPhotonInputs, MaterialDecayTable, DECAY_COUNT_MASK, DECAY_META_COLS,
    DECAY_SPECTRUM_HISTOGRAM, DECAY_SPECTRUM_LINEAR_LINEAR, DECAY_SPECTRUM_LINES,
    DECAY_SPECTRUM_SHIFT,
};
pub use host::run_multi_cell_transport;
pub use photon_emission::{CoupledPhotonInputs, PhotonBankResult};
pub use twin::{
    run_multi_cell_transport_cpu, CollisionRecord, PendDrain, PEND_SLOTS, PEND_SLOTS_U32,
};

/// A vacuum surface's boundary discriminant, transmission being 0. Matches the yamc-geo
/// `BoundaryType` enum order so callers can `as u32` straight from
/// the public type. Transmission lets the particle continue (the
/// existing kernel behaviour); vacuum kills the particle on the
/// step where the surface is crossed.
pub const BOUNDARY_VACUUM: u32 = 1;

/// Maximum allowed particle weight before the kernel terminates the
/// tracer. Cap exists because the GPU transport doesn't have a
/// particle bank -- multi-neutron-out reactions (MT 16/17) and fission
/// scale weight by the slot's yield (`weight × ν̄`) instead of cloning
/// the particle. For non-fissionable nuclides the compounding is
/// bounded (n,2n thresholds slow neutrons below the (n,2n) threshold
/// after a few generations); for fissile actinides the chain has no
/// threshold, so weight can grow as ν̄^N for N fission events.
/// Without a cap, `weight × track_length × XS × 2^30` (the fixed-
/// point scale) overflows the i64 atomic-add buffer for histories
/// with ~15+ fission events, producing negative tally values.
///
/// `1000.0` allows up to ~6 fission generations at ν̄≈3 (3^6 = 729)
/// before terminating -- well clear of the i64 overflow threshold
/// while keeping the bias to a few percent on actinides at fast
/// energies. Histories above the cap are killed (alive=0); this is a
/// **biased-low** terminator (the truncated tail's expected
/// contribution is dropped). For fixed-source simulations with small
/// fissile content the bias is negligible; for systems where chain-
/// length matters (criticality, breeding) a particle bank would be
/// the principled fix.
pub const FISSION_WEIGHT_CAP: f64 = 1000.0;

/// Epsilon nudge applied along the direction after a transmission surface
/// crossing, so the point-in-region cell test (strict `<`/`>` on the
/// surface value) lands strictly inside the cell being entered rather than
/// exactly on the shared surface (where the point is in neither cell).
/// Matches the `eps = 1e-8` the CPU `Cell::distance_to_surface` /
/// `Region::is_exit_surface` use for the cell handoff.
pub const REGION_CROSS_EPS: f64 = 1e-8;

/// Compile-time cap on the number of secondary photons banked per neutron
/// collision (coupled neutron->photon production). cubecl needs a bounded
/// loop, so the per-collision emission loop runs at most this many iterations.
///
/// The physical yield `y_t = photon_prod / sigma_t` is typically well below 1
/// for the structural materials we care about (Fe56 at fast energies emits a
/// fraction of a photon per collision on average), so 16 is far above any
/// realistic per-collision photon count -- it exists only to bound the loop,
/// never to clip a physically-plausible draw. The photon COUNT sampler
/// (`sample_photon_count`) returns `floor(y_t) + Bernoulli(frac)`, which the
/// loop honours up to this cap.
pub const MAX_PHOTONS_PER_COLLISION: u32 = 16;

/// Column count for `mt_slot_u32_meta` -- the packed buffer that
/// holds one u32 per `(material, MT slot)` for every per-MT-slot
/// flag/length the kernel reads (eout discriminator, eout/corr/km/
/// evap n_energies, scatter-in-CM flag, n-body count). Packing
/// these into a single buffer instead of 7 separate `&[u32]`
/// parameters frees up 6 storage-buffer descriptor bindings, which
/// is what the kernel needs to keep adding distribution samplers
/// (Watt-inelastic, Tabulated equiprobable, URR) without tripping
/// the per-stage descriptor budget. Layout is row-major
/// `[n_mat × MT_INELASTIC_COUNT × MT_SLOT_U32_COLS]`, indexed as
/// `meta[(mat * MT_INELASTIC_COUNT + slot) * MT_SLOT_U32_COLS + col]`.
pub const MT_SLOT_U32_COLS: u32 = 11;
pub const COL_EOUT_KIND: u32 = 0;
pub const COL_EOUT_N_ENERGIES: u32 = 1;
pub const COL_CORR_N_ENERGIES: u32 = 2;
pub const COL_SCATTER_IN_CM: u32 = 3;
pub const COL_KM_N_ENERGIES: u32 = 4;
pub const COL_EVAP_N_ENERGIES: u32 = 5;
pub const COL_NBPS_N_BODIES: u32 = 6;
pub const COL_MAXWELL_N_ENERGIES: u32 = 7;
pub const COL_WATT_N_ENERGIES: u32 = 8;
/// Number of Evaporation sub-distribution components for this MT slot.
/// `>= 2` makes the kernel draw one uniform per collision to pick a
/// component (mirroring the CPU's per-collision applicability sampling);
/// `0`/`1` mean a single curve and no selector draw.
pub const COL_EVAP_N_COMPONENTS: u32 = 9;
/// Number of correlated angle-energy sub-distribution components for this
/// MT slot. A neutron product may carry several equally-weighted
/// `CorrelatedAngleEnergy` laws gated by applicability (e.g. F19 MT16 n,2n
/// has two with 0.5/0.5 weights). `>= 2` makes the kernel draw one uniform
/// per collision to pick a component (mirroring the CPU
/// `ReactionProduct::sample_distribution_index` for equal applicability);
/// `0`/`1` mean a single distribution and no selector draw. The `corr_*`
/// rows are component-major: component `c` occupies the `n_per_comp =
/// COL_CORR_N_ENERGIES / COL_CORR_N_COMPONENTS` rows starting at
/// `corr_ae_offset[slot] + c * n_per_comp`.
pub const COL_CORR_N_COMPONENTS: u32 = 10;

/// Column count for `mt_slot_f64_meta` -- packed `[n_mat ×
/// MT_INELASTIC_COUNT × MT_SLOT_F64_COLS]` buffer holding the
/// per-MT-slot f64 scalars the kernel reads (the Maxwell/Watt
/// restriction energies `maxwell_u` / `watt_u`, plus
/// `nbps_total_mass`). Evaporation's `evap_u` is incident-energy
/// dependent and lives in its own per-grid buffer, so it is not
/// packed here. Same packing motivation as
/// `mt_slot_u32_meta` -- collapses 3 separate `[n_mat ×
/// MT_INELASTIC_COUNT]` f64 bindings into one, freeing 2
/// storage-buffer descriptor bindings. Without this the kernel
/// hits the per-stage descriptor budget on some drivers (silent
/// aliasing past the limit, ratio 0.37 in the free-gas regression
/// test).
pub const MT_SLOT_F64_COLS: u32 = 4;
pub const COL_MAXWELL_U: u32 = 1;
pub const COL_WATT_U: u32 = 2;
pub const COL_NBPS_TOTAL_MASS: u32 = 3;

/// Column count for `mat_f64_meta` -- packed `[n_mat × MAT_F64_COLS]`
/// buffer of per-material f64s the kernel reads in the elastic /
/// fission / free-gas branches. Same packing motivation as
/// `mt_slot_u32_meta`: collapses 4 separate `&[f64]` parameters
/// (target mass, temperature, Watt-spectrum a + b) into one upload,
/// freeing 3 storage-buffer descriptor bindings.
pub const MAT_F64_COLS: u32 = 5;
pub const COL_TARGET_MASS: u32 = 0;
pub const COL_TEMPERATURE_K: u32 = 1;
pub const COL_FISSION_A: u32 = 2;
pub const COL_FISSION_B: u32 = 3;
/// Atom density (atoms/barn-cm) of the dominant URR-bearing
/// nuclide in this material. Used to scale URR-perturbed micro
/// XS up to a macroscopic contribution; the existing aggregated
/// `xs_*_per_material` carries the smooth macro for the rest of
/// the material. Zero when no nuclide in the material has URR
/// data -- the kernel falls back to smooth XS in that case.
pub const COL_URR_ATOM_DENSITY: u32 = 4;

/// Column count for `coarse_meta` -- the packed per-material buffer that
/// describes each material's own COARSE energy grid. Every
/// material carries its own coarse grid (its finest single per-nuclide grid),
/// concatenated tight into `coarse_log_energy_grid`; the per-MT inelastic
/// buffers (`xs_inelastic_per_mt` / `yield_per_mt`) are tight-CSR keyed per
/// slab off that same per-material grid. Sharing one coarse grid across
/// materials would smear non-first materials' inelastic thresholds (a ~2% flux
/// deficit below 1 MeV on multi-material problems); a full union grid avoids
/// that but costs multi-GB. The per-material coarse grid avoids it while keeping
/// the buffers bounded to one material's grid. Layout is row-major `[n_mat ×
/// COARSE_META_COLS]`, indexed as `coarse_meta[mat * COARSE_META_COLS + COL_*]`.
/// For a single-material problem the one row is `[0, coarse_len, 0]`, so the
/// kernel indexes the coarse grid at base 0 with the full length and the per-MT
/// stride is the material's coarse length.
pub const COARSE_META_COLS: u32 = 3;
/// Base of this material's coarse grid inside the concatenated
/// `coarse_log_energy_grid` (the coarse bracket binary-search offset).
pub const COL_COARSE_GRID_OFFSET: u32 = 0;
/// This material's coarse grid length (the per-MT inelastic buffer stride and
/// the coarse-bracket clamp bound).
pub const COL_COARSE_N: u32 = 1;
/// Base into `permt_meta` ROWS for this material's FIRST slab (sparse per-MT
/// storage). Equals `nuc_off * MT_INELASTIC_COUNT` (the material's
/// first slab's global (slab, slot) row base). The kernel derives (slab `s`,
/// slot) 's permt row as
/// `COL_COARSE_MT_BASE + (s - nuc_off) * MT_INELASTIC_COUNT + slot`, which
/// reduces to the global `s * MT_INELASTIC_COUNT + slot` (the same ordering as
/// `q_inelastic_per_mt`). The per-MT XS / yield are sparse (see
/// `PERMT_META_COLS`), keyed off `permt_meta`, not off a per-material element
/// base.
pub const COL_COARSE_MT_BASE: u32 = 2;

/// Column count for `fine_meta` -- the packed per-material buffer that
/// describes each material's own FINE energy grid. Where the
/// COARSE grid backs the memory-bounded per-MT inelastic buffers, the FINE grid
/// is resonance-critical: it backs the per-material aggregate macro XS
/// (`xs_elastic_per_material` etc.) and the per-(material, nuclide)
/// `nuc_macro_total` / `nuc_partial_xs` that drive Sigma_t, the per-collision
/// nuclide selection, and the URR smooth baseline. Each material carries its OWN
/// fine grid (its union grid), concatenated tight into `fine_log_energy_grid`;
/// the aggregate XS are tight-CSR keyed per material and the nuc buffers per
/// slab off that same per-material grid. Linear interpolation along a material's
/// own grid is invariant to which other materials' points are present, so this
/// reduces RAM (per-material-bounded fine buffers, vs the global-union `n_slab ×
/// n_grid_global × 4` nuc_partial_xs) while holding accuracy. The GLOBAL
/// `log_energy_grid` is retained for the grid-shared score / photon / decay
/// lookups. Layout is row-major `[n_mat × FINE_META_COLS]`, indexed as
/// `fine_meta[mat * FINE_META_COLS + COL_*]`. For a single-material problem the
/// one row is `[0, fine_len, 0]` (its union == the global union), so all
/// indexing reduces to `mat_idx × n_grid` / `slab × n_grid`.
pub const FINE_META_COLS: u32 = 3;
/// Base of this material's fine grid inside the concatenated
/// `fine_log_energy_grid`; ALSO the base into the per-material aggregate macro
/// XS buffers (`xs_elastic_per_material` etc.), since those are `[n_mat × fine_n]`
/// concatenated in the same per-material order and length as the grid.
pub const COL_FINE_GRID_OFFSET: u32 = 0;
/// This material's fine grid length (the aggregate-XS row length, the per-slab
/// `nuc_macro_total` / `nuc_partial_xs` stride, and the fine-bracket clamp bound).
pub const COL_FINE_N: u32 = 1;
/// Base into `nuc_macro_total` (element units) for this material's FIRST slab.
/// The kernel derives slab `s`'s row base as
/// `COL_FINE_NUC_BASE + (s - nuc_off) * COL_FINE_N`; `nuc_partial_xs` reuses the
/// same element index times `NUC_PARTIAL_COLS`. Every slab of a material shares
/// that material's fine length.
pub const COL_FINE_NUC_BASE: u32 = 2;

/// Per-particle + per-tally outputs from a multi-cell transport launch.
pub struct MultiCellResult {
    pub alive: Vec<u32>,
    pub n_steps: Vec<u32>,
    pub final_energies: Vec<f64>,
    /// Per-tally outputs in the same order as the input
    /// `TalliesPack`. Tally `t` has shape
    /// `[n_cells_per_tally[t] × n_bins_per_tally[t]]`, cell-major
    /// (`bin_cell * n_bins + bin_e`). When the run used per-history
    /// variance ([`tally_sum_sq`](Self::tally_sum_sq) non-empty) this
    /// is the per-bin `sum` (Σ_h x_h); otherwise it is the raw per-step
    /// accumulation.
    pub tally_outputs: Vec<Vec<f64>>,
    /// Per-tally per-bin sum-of-squares (Σ_h x_h², physical units), in the same
    /// shape/order as [`tally_outputs`](Self::tally_outputs). Non-empty only
    /// for a batch-free per-history-variance run; empty for the per-step path
    /// and the CPU mirrors. Combined with `tally_outputs` (the sum) and the
    /// history count it gives the exact per-history variance
    /// `m2 = sum_sq − sum²/N`.
    pub tally_sum_sq: Vec<Vec<f64>>,
    /// Per-(history, tally entry) total score, flat `[n_histories x n_tallies]`
    /// row-major by history, in physical units: each history's per-bin totals
    /// summed over the entry's bins. This is the per-history sample the
    /// convergence targets' aggregate moments (`AggMoments`) are built from.
    /// Non-empty only for `PerHistory`; the per-source paths derive the same
    /// totals from `src_acc`, and the CPU mirrors leave it empty.
    pub hist_tally_total: Vec<f64>,
    /// Raw per-source accumulator (`PerSource` mode only):
    /// flat `chunk_sources * total_out_len` fixed-point words, row-major by
    /// source index, holding this launch's per-`(source, flat_bin)` sum (per-tally
    /// scale). The dispatch accumulates it across the source + generation launches
    /// and, per source, adds the total into `sum` and its square into `sum_sq`.
    /// Empty for `PerStep` / `PerHistory` and the CPU mirrors.
    pub src_acc: Vec<u64>,
    /// Originating source index of each banked fission progeny, indexed by bank
    /// slot. The dispatch reads it alongside the bank to build the next
    /// generation launch's `source_idx`. Empty unless `PerSource`.
    pub bank_source_idx: Vec<u32>,
    /// Number of energy bins per tally -- copied from the input pack
    /// so callers can index `tally_outputs[t]` without re-threading
    /// the pack.
    pub n_bins_per_tally: Vec<u32>,
    pub n_cells: usize,
    /// Coupled neutron->photon production bank. Empty / zero counters when
    /// the run was coupled-OFF; otherwise the secondary photons emitted at
    /// collisions, ready for `photon::from_bank` to drain and transport.
    pub photon_bank: PhotonBankResult,
    /// Histories that ended in no cell, i.e. lost particles.
    /// `count` is every loss this launch saw; `records` carries diagnostics for
    /// the first [`crate::common::lost_particles::LOST_RECORD_CAPACITY`] of
    /// them. The dispatch enforces `max_lost_particles` from `count`, matching
    /// the CPU's abort.
    pub lost: crate::common::lost_particles::LostParticleResult,
    /// (n,xn) secondaries produced while the thread already held
    /// [`PEND_SLOTS`] of them. On the kernel these
    /// are appended to the device particle bank as `PTYPE_NEUTRON` records for
    /// the host to drain in a later pass; on the CPU mirrors they are
    /// transported in-thread and this is a pure diagnostic. Either way nothing
    /// is dropped, and a zero here means the in-thread stack held the whole
    /// history.
    pub n_spilled_secondaries: u64,
    /// Deepest the in-thread pending-secondary stack got across this launch's
    /// histories, i.e. how many of the [`PEND_SLOTS`] register slots
    /// were actually used. CPU mirrors only (the kernel does not report it);
    /// zero from the GPU host path.
    pub max_pend_depth: u32,
    /// Histogram of the UNCAPPED peak depth per history: `pend_depth_hist[d]`
    /// is how many histories would have needed `d` in-thread slots to hold
    /// every secondary they queued, counting the pushes past
    /// [`PEND_SLOTS`] that the kernel spills. So the bins above
    /// `PEND_SLOTS` are exactly the histories that spill, and by how much,
    /// while `max_pend_depth` above is the capped register-slot figure. The
    /// rate alone cannot say whether a deeper stack or the bank drain is the
    /// right answer for a material; the distribution can.
    /// CPU mirrors only; empty from the GPU host
    /// path.
    pub pend_depth_hist: Vec<u64>,
}

impl MultiCellResult {
    /// Tally `t`'s output flattened over energy bins -- one value
    /// per cell-bin. Useful when the caller wants total counts and
    /// doesn't care about the energy resolution.
    pub fn tally_per_cell(&self, t: usize) -> Vec<f64> {
        let flat = &self.tally_outputs[t];
        let n_bins = self.n_bins_per_tally[t] as usize;
        let n_cell_bins = flat.len() / n_bins.max(1);
        sum_bins(flat, n_cell_bins, n_bins)
    }

    /// Convenience accessor for the kernel test fixtures, which
    /// build the standard 2-tally `flux_abs_pack`: tally 0 is
    /// per-cell flux, tally 1 is per-cell absorption.
    pub fn flux_per_cell_energy(&self) -> &[f64] {
        &self.tally_outputs[0]
    }

    /// Same fixture convention as `flux_per_cell_energy`.
    pub fn absorption_per_cell_energy(&self) -> &[f64] {
        &self.tally_outputs[1]
    }

    /// Per-cell flux summed over energy bins (test-fixture pack).
    pub fn flux_per_cell(&self) -> Vec<f64> {
        self.tally_per_cell(0)
    }

    /// Per-cell absorption summed over energy bins (test-fixture pack).
    pub fn absorption_per_cell(&self) -> Vec<f64> {
        self.tally_per_cell(1)
    }
}

fn sum_bins(flat: &[f64], n_cells: usize, n_bins: usize) -> Vec<f64> {
    (0..n_cells)
        .map(|c| {
            let off = c * n_bins;
            flat[off..off + n_bins].iter().sum()
        })
        .collect()
}

/// Slice the flat fixed-point `tally_out` buffer back into per-tally
/// f64 outputs. Each tally `t` gets a `Vec<f64>` of length
/// `n_cells_per_tally[t] * n_bins_per_tally[t]`. The fixed-point
/// scale is per-tally (`fixed_point_scales[t]`) so KERMA-shape
/// tallies that use a smaller scale to avoid u64 overflow are
/// unpacked at the same scale they were packed with.
pub(crate) fn unpack_tally_outputs(bits: &[u64], tallies: &TalliesPack) -> Vec<Vec<f64>> {
    let n_tallies = tallies.n_tallies() as usize;
    let mut out = Vec::with_capacity(n_tallies);
    for t in 0..n_tallies {
        let start = tallies.out_offsets[t] as usize;
        let end = tallies.out_offsets[t + 1] as usize;
        let slice = &bits[start..end];
        let inv_scale = 1.0 / tallies.fixed_point_scales[t];
        let f: Vec<f64> = slice
            .iter()
            .map(|&b| (b as i64 as f64) * inv_scale)
            .collect();
        out.push(f);
    }
    out
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests;
