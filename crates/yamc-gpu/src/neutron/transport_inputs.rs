//! The one description of a neutron transport problem that the GPU kernel's
//! host launcher and its CPU twin both read.

use crate::neutron::nuclide_select_inputs::NuclideSelectInputs;
use crate::neutron::xs::{MT_INELASTIC_COUNT, PERMT_META_COLS, URR_META_COLS};

/// Particles, geometry and cross sections, flattened for
/// [`run_multi_cell_transport`](crate::neutron::transport::run_multi_cell_transport)
/// and its CPU twin. `yamc`'s `translate_for_gpu` builds it from a model. What
/// a run does with it (tallies, step cap, variance reduction) is passed next
/// to it.
#[derive(Debug, Clone, Default)]
pub struct TransportInputs {
    /// Per-particle PCG seed.
    pub seeds: Vec<u32>,
    /// Per-particle initial energy (eV).
    pub energies: Vec<f64>,
    /// Per-particle initial position, stride 3.
    pub positions: Vec<f64>,
    /// Per-particle initial direction, stride 3 (unit vectors).
    pub directions: Vec<f64>,
    /// Per-particle initial weight: 1.0 for a source neutron, the banked
    /// weight for a relaunched bank record.
    pub weights: Vec<f64>,
    pub geometry: GeometryInputs,
    /// `ln(energy)` GLOBAL fine grid -- the union of every material's union grid. Retained ONLY for
    /// the grid-shared score / photon / decay lookups (`xs_score_per_mt`, `photon_prod`,
    /// `decay_*`), which stay on this one grid. The resonance-critical aggregate macro XS + nuc
    /// buffers moved to the per-material `fine_log_energy_grid` below.
    pub log_energy_grid: Vec<f64>,
    /// `ln(energy)` FINE grids, one PER MATERIAL, concatenated tight. Each
    /// material owns its fine grid (its union grid); `fine_meta`
    /// records each material's base + length here. Backs the per-material
    /// aggregate macro XS (`xs_elastic_per_material` etc.) and the
    /// per-(material, nuclide) `nuc_macro_total` / `nuc_partial_xs`. Linear
    /// interpolation along a material's own grid is invariant to the other
    /// materials' points, so this holds accuracy while bounding those buffers to
    /// one material's grid (RAM). A single-material problem has one grid at
    /// base 0 (its union == the global union).
    pub fine_log_energy_grid: Vec<f64>,
    /// Packed `[n_materials × FINE_META_COLS]` per-material fine-grid descriptor. Columns (see
    /// `COL_FINE_*`): base into `fine_log_energy_grid` (== per-material aggregate-XS row base),
    /// fine length, and first-slab element base into `nuc_macro_total`. Includes the synthetic void
    /// slot.
    pub fine_meta: Vec<u32>,
    /// `ln(energy)` COARSE grids, one PER MATERIAL, concatenated tight. Each
    /// material owns its coarse grid (its finest single per-nuclide
    /// grid); `coarse_meta` records each material's base + length here. Backs the
    /// SPARSE per-MT inelastic buffers (`xs_inelastic_per_mt_sparse`,
    /// `yield_per_mt_sparse`, keyed by `permt_meta`) only.
    /// A single-material problem has one grid at base 0, byte-identical to the
    /// old single shared coarse grid.
    pub coarse_log_energy_grid: Vec<f64>,
    /// Packed `[n_materials × COARSE_META_COLS]` per-material coarse-grid
    /// descriptor. Columns (see `COL_COARSE_*`): base into
    /// `coarse_log_energy_grid`, coarse length, and per-MT-buffer first-slab
    /// base. Includes the synthetic void material slot when present.
    pub coarse_meta: Vec<u32>,
    /// Macroscopic elastic XS per material, flat `[n_materials × n_grid]` on the
    /// FINE grid.
    pub xs_elastic_per_material: Vec<f64>,
    /// Macroscopic absorption (capture) XS per material, same shape.
    pub xs_absorption_per_material: Vec<f64>,
    /// Macroscopic inelastic XS per material, same shape -- aggregated
    /// across MT 51..=91 (discrete levels + continuum). Used to pick
    /// the inelastic *branch* in collision sampling.
    pub xs_inelastic_per_material: Vec<f64>,
    /// SPARSE per-MT inelastic xs values. Concatenated tight in
    /// (slab, MT slot) order: each slot contributes only its nonzero
    /// (above-threshold) coarse-grid range, located by `permt_meta`. The dense
    /// `[n_slab × MT_INELASTIC_COUNT × coarse_n]` buffer was 90-99.9% zeros and
    /// overran the GPU's ~4 GB `maxStorageBufferRange` on a multi-material union
    /// grid; this shrinks it 10-1700x, f64-exact.
    pub xs_inelastic_per_mt_sparse: Vec<f64>,
    /// Packed `[n_slab × MT_INELASTIC_COUNT × PERMT_META_COLS]` per-(slab, MT
    /// slot) descriptor: `[value_offset, i_start, n_stored]` (see
    /// `COL_PERMT_*`). `value_offset` is the base into
    /// `xs_inelastic_per_mt_sparse` / `yield_per_mt_sparse` (both share it),
    /// `i_start` the first nonzero coarse-grid index (relative to the material's
    /// coarse grid), `n_stored` the stored-point count (`0` = absent slot).
    /// Indexed `permt_meta[(slab * MT_INELASTIC_COUNT + slot) * PERMT_META_COLS +
    /// col]`, the same (slab, slot) ordering as `q_inelastic_per_mt`.
    pub permt_meta: Vec<u32>,
    /// Total fission macroscopic xs per material on the master grid,
    /// flat `[n_materials × n_grid]`. Drives the fission branch in the
    /// kernel's collision sampling.
    pub xs_fission_per_material: Vec<f64>,
    /// ν̄(E) per material on the master grid, flat `[n_materials ×
    /// n_grid]`. Used as the surviving-neutron weight multiplier when
    /// the kernel samples a fission collision.
    pub nu_bar_per_material: Vec<f64>,
    /// Delayed-neutron fraction `beta(E) = nu_d(E) / nu_t(E)`, same tight
    /// per-material fine-grid CSR shape as `nu_bar_per_material`.
    pub beta_delayed_per_material: Vec<f64>,
    /// Per-material Watt-spectrum `a` parameter (eV) for the fission
    /// χ-spectrum sampler. Length `n_materials`.
    pub fission_a_per_material: Vec<f64>,
    /// Per-material Watt-spectrum `b` parameter (1/eV).
    pub fission_b_per_material: Vec<f64>,
    pub fission_eout: FissionEoutInputs,
    /// Number-density-weighted average atomic-weight ratio per material.
    pub target_mass_per_material: Vec<f64>,
    /// Per-MT Q-values, flat layout `[n_materials × MT_INELASTIC_COUNT]`.
    /// Slot `k` is MT `MT_INELASTIC_FIRST + k`'s Q-value, used by the
    /// kernel's level-inelastic kinematics formula.
    pub q_inelastic_per_mt: Vec<f64>,
    /// SPARSE per-MT outgoing-neutron yield ν(E) values.
    /// Concatenated tight in (slab, MT slot) order, parallel to
    /// `xs_inelastic_per_mt_sparse` and located by the SAME `permt_meta`
    /// row (identical `value_offset` / `i_start` / `n_stored`). Stored over each
    /// slot's nonzero-XS range; outside that range the kernel uses the dense
    /// default `1.0`, so the yield interpolation is bit-identical to a dense
    /// table's even at a threshold bracket where one endpoint is below
    /// threshold.
    pub yield_per_mt_sparse: Vec<f64>,
    /// Inelastic angular distributions, one table per (slab, MT) slot.
    pub angle: AngleInputs,
    /// Tabulated outgoing energies, and the law each (slab, MT) slot uses.
    pub eout: EoutInputs,
    pub corr: CorrelatedInputs,
    /// Per-MT scatter-frame flag, flat `[n_materials × MT_INELASTIC_COUNT]`.
    /// `1` = the angular table is in CM frame (kernel applies the
    /// two-body CM→lab conversion); `0` = lab frame.
    pub scatter_in_cm_per_mt: Vec<u32>,
    /// Temperature in Kelvin for each material, length `n_materials`.
    /// Used by the kernel's free-gas thermal scattering branch:
    /// when a neutron's energy drops below `free_gas_threshold · k_B · T`
    /// (and the target is heavier than the neutron) the kernel samples
    /// a target velocity from the CXS Maxwell distribution
    /// instead of treating the target as stationary.
    pub temperature_k_per_material: Vec<f64>,
    /// Free-gas resonance/thermal cutoff multiplier (`model.free_gas_threshold`,
    /// default `400.0`). The free-gas regime boundary is
    /// `free_gas_threshold · k_B · T`. Uploaded to the kernel as a 1-element
    /// f64 buffer; the CPU path and CPU twin pass the same value.
    pub free_gas_threshold: f64,
    /// Elastic (MT 2) angular distributions, one table per slab.
    pub elastic_angle: AngleInputs,
    pub km: KalbachMannInputs,
    pub evap: EvaporationInputs,
    pub nbps: NBodyInputs,
    pub maxwell: MaxwellInputs,
    pub watt: WattInputs,
    pub urr: UrrInputs,
    /// Per-collision nuclide-selection inputs: per-
    /// (material, nuclide) macroscopic totals + AWRs + slab offset table.
    /// Multi-nuclide materials select the struck nuclide per collision and use
    /// its exact AWR for elastic kinematics; single-nuclide materials are a
    /// no-op (no extra RNG draw).
    pub nuclide_select: NuclideSelectInputs,
}

/// Cells and surfaces.
#[derive(Debug, Clone, Default)]
pub struct GeometryInputs {
    /// Cell AABBs, stride 6: `[min_x, min_y, min_z, max_x, max_y, max_z]`.
    pub cell_aabbs: Vec<f64>,
    /// Material index per cell.
    pub cell_to_material: Vec<u32>,
    /// Surface kind discriminant per surface (`SURFACE_*` constants).
    pub surface_types: Vec<u32>,
    /// Surface params per surface, stride `SURFACE_PARAM_STRIDE`.
    pub surface_params: Vec<f64>,
    /// Surface boundary discriminant per surface (matches the kernel's
    /// `BOUNDARY_TRANSMISSION = 0` / `BOUNDARY_VACUUM = 1` and yamc-geo's
    /// `BoundaryType` enum order).
    pub surface_boundaries: Vec<u32>,
    /// Flat per-cell CSG region program for point-in-region cell finding.
    /// The first `n_cells + 1` words are prefix offsets into the op stream
    /// that follows; each op word packs `(opcode << 28) | surface_idx`. See
    /// `crate::common::geometry::region_eval` for the full layout. The
    /// kernel evaluates this so nested / overlapping cells resolve to the
    /// same cell the CPU picks, not just the first matching AABB.
    pub region_program: Vec<u32>,
}

/// Tabulated fission spectra, one chi row per (slab, fission channel) and one
/// delayed row per slab, concatenated tight.
#[derive(Debug, Clone, Default)]
pub struct FissionEoutInputs {
    /// Per-chi-row fission outgoing-energy sampler discriminant.
    /// `EOUT_KIND_CONTINUOUS_TABULAR` (1) selects the tabulated sampler;
    /// `EOUT_KIND_WATT` (7) keeps the Watt-rejection fallback. Chi rows are
    /// laid out per (nuclide slab, fission channel) plus one delayed row per
    /// slab; the row table is
    /// `nuclide_select.chi_slab_meta`. One entry per chi row.
    pub kind: Vec<u32>,
    /// Per-chi-row count of populated E_in points in
    /// `energy_grid`. One entry per chi row.
    pub n_energies: Vec<u32>,
    /// CSR base: global ae-row where each chi row's
    /// incident-energy rows start in the tight
    /// `energy_grid` / `n_x`.
    /// One entry per chi row; the row's count is
    /// `n_energies[chi_row]`.
    pub ae_offset: Vec<u32>,
    /// Per-material fission incident-energy grid, tight CSR:
    /// rows concatenated across materials, length `sum(n_energies)`.
    pub energy_grid: Vec<f64>,
    /// Per-material E_out-point count per E_in slice, tight CSR: length `sum(n_energies)` (one
    /// entry per ae-row).
    pub n_x: Vec<u32>,
    /// CSR base: index into the tight
    /// `x` / `cdf` where
    /// each ae-row's `(x, cdf)` points start. Length = total ae-rows
    /// (`sum(n_energies)`); row length is `n_x[ae]`.
    pub x_offset: Vec<u32>,
    /// Per-material tabulated E_out values, tight CSR: rows
    /// concatenated back-to-back, length `sum(n_x)`.
    pub x: Vec<f64>,
    /// Per-material CDF for `x`, same shape.
    pub cdf: Vec<f64>,
    /// Per-material PDF for `x`, same shape,
    /// normalized like `cdf`. Zero-filled for
    /// rows without a usable PDF (sampler falls back to linear-in-c).
    pub p: Vec<f64>,
    /// Per-ae-row interpolation discriminant for the fission E_out
    /// inversion, tight CSR: length `sum(n_energies)` (one
    /// entry per ae-row, like `n_x`). `0` =
    /// histogram, `1` = lin-lin.
    pub interp: Vec<u32>,
}

/// Tabulated angular distributions, one table per (slab, MT) slot for the
/// inelastic levels or one per slab for elastic, concatenated tight.
#[derive(Debug, Clone, Default)]
pub struct AngleInputs {
    /// Incident-energy count per table. `0` means no tabulated data: the kernel
    /// falls back to isotropic `mu_cm = 1 - 2·xi3`.
    pub n_energies: Vec<u32>,
    /// CSR base: global ae-row where each table's incident-energy rows start
    /// in the tight `energy_grid` / `n_mu` / `interp` arrays. One entry per
    /// table; table `t` spans `ae_offset[t] .. ae_offset[t] + n_energies[t]`.
    pub ae_offset: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub n_mu: Vec<u32>,
    /// CSR base: index into the tight `mu` / `cdf` / `pdf` arrays where
    /// ae-row's `(mu, cdf, pdf)` points start. Length = total
    /// ae-rows; row length is `n_mu[ae]`.
    pub mu_offset: Vec<u32>,
    pub mu: Vec<f64>,
    pub cdf: Vec<f64>,
    /// Per-point PDF values matching `mu` / `cdf`,
    /// concatenated tight across all mu-points (no fixed per-axis stride). Read
    /// by the quadratic LinLin CDF inversion that mirrors
    /// `reaction_product::TabulatedAngleDistribution::sample`.
    pub pdf: Vec<f64>,
    pub interp: Vec<u32>,
}

/// Per-MT outgoing-energy distribution buffers. See
/// `crate::neutron::xs::GpuNuclideXs` for the per-material
/// shapes; this struct concatenates them across materials.
/// `kind` selects between the closed-form Q-value formula
/// and CDF inversion sampling per (material × MT slot).
#[derive(Debug, Clone, Default)]
pub struct EoutInputs {
    pub kind: Vec<u32>,
    pub n_energies: Vec<u32>,
    /// CSR base: global ae-row where (slab, MT) slot's incident-energy rows
    /// start in the tight `energy_grid` / `n_x` / `interp` /
    /// `n_discrete` arrays. Length `n_slabs *
    /// MT_INELASTIC_COUNT`; slot count is `n_energies[mat_slot]`.
    pub ae_offset: Vec<u32>,
    pub histogram_interp: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub n_x: Vec<u32>,
    /// CSR base: index into the tight `x` / `cdf` / `p` arrays where
    /// ae-row's `(x, cdf, p)` points start. Length = total
    /// ae-rows; row length is `n_x[ae]`.
    pub x_offset: Vec<u32>,
    pub x: Vec<f64>,
    pub p: Vec<f64>,
    pub cdf: Vec<f64>,
    pub interp: Vec<u32>,
    pub n_discrete: Vec<u32>,
}

/// Per-MT correlated angle-energy buffers. Used when
/// `eout.kind == EOUT_KIND_CORRELATED` for that slot. See
/// `crate::neutron::xs::GpuNuclideXs` for the per-material
/// shapes; this struct concatenates them across materials.
#[derive(Debug, Clone, Default)]
pub struct CorrelatedInputs {
    pub n_energies: Vec<u32>,
    /// Per-MT count of equally-weighted correlated components,
    /// length `n_slabs * MT_INELASTIC_COUNT`. `>= 2` triggers a per-collision
    /// component pick; component `c` occupies the `n_energies /
    /// n_components` rows at `ae_offset[slot] + c * n_per_comp`.
    pub n_components: Vec<u32>,
    /// CSR base: global ae-row where (slab, MT) slot's incident-energy rows
    /// start in the tight `energy_grid` / `n_x` / `interp` /
    /// `n_discrete` arrays. Length `n_slabs *
    /// MT_INELASTIC_COUNT`; slot count is `n_energies[mat_slot]`.
    pub ae_offset: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub n_x: Vec<u32>,
    /// CSR base: global x-point where ae-row's `(x, cdf, p)` / `n_mu` /
    /// `mu_interp` entries start. Length = total ae-rows; row
    /// length is `n_x[ae]`.
    pub x_offset: Vec<u32>,
    pub x: Vec<f64>,
    pub cdf: Vec<f64>,
    pub p: Vec<f64>,
    pub interp: Vec<u32>,
    pub n_discrete: Vec<u32>,
    pub n_mu: Vec<u32>,
    /// CSR base: global mu-point where the x-point's `(mu, cdf, pdf)`
    /// sub-table starts. Length = total x-points; indexed by the
    /// global x-point index (`x_offset[ae] + j`).
    pub mu_offset: Vec<u32>,
    pub mu: Vec<f64>,
    pub mu_cdf: Vec<f64>,
    pub mu_pdf: Vec<f64>,
    pub mu_interp: Vec<u32>,
}

/// Per-MT Kalbach-Mann tables, concatenated across materials.
/// Same shape pattern as the per-MT corr buffers; populated
/// by `KalbachSlot::from_reaction` per material × MT slot.
/// The kernel routes to these buffers when
/// `eout.kind[mat_slot] == EOUT_KIND_KALBACH_MANN`.
#[derive(Debug, Clone, Default)]
pub struct KalbachMannInputs {
    pub n_energies: Vec<u32>,
    /// CSR base: global ae-row where (slab, MT) slot's incident-energy rows
    /// start in the tight `energy_grid` / `n_x` / `interp` /
    /// `n_discrete` arrays. Length `n_slabs *
    /// MT_INELASTIC_COUNT`; slot count is `n_energies[mat_slot]`.
    pub ae_offset: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub interp: Vec<u32>,
    pub n_discrete: Vec<u32>,
    pub n_x: Vec<u32>,
    /// CSR base: index into the tight `x` / `p` / `c` / `r` /
    /// `a` arrays where ae-row's `(x, p, c, r, a)` points start.
    /// Length = total ae-rows; row length is `n_x[ae]`.
    pub x_offset: Vec<u32>,
    pub x: Vec<f64>,
    pub p: Vec<f64>,
    pub c: Vec<f64>,
    pub r: Vec<f64>,
    pub a: Vec<f64>,
}

/// Per-MT Evaporation E_out parameters, concatenated across
/// materials. The kernel routes to these buffers when
/// `eout.kind[mat_slot] == EOUT_KIND_EVAPORATION`.
#[derive(Debug, Clone, Default)]
pub struct EvaporationInputs {
    pub n_energies: Vec<u32>,
    /// Per-MT Evaporation component count, concatenated across materials
    /// (`[n_materials × MT_INELASTIC_COUNT]`). `>= 2` selects the
    /// multi-component evaporation mixture sampler.
    pub n_components: Vec<u32>,
    /// Tight CSR bases. `ae_offset` is the per-(slab,MT)
    /// global E_in-row base into `energy_grid` / `u` (slot row count
    /// is `n_energies[mat_slot]`); `theta_offset` is the per-(slab,MT)
    /// global base into the component-major `theta`, where component `c`'s
    /// row starts at `theta_offset[mat_slot] + c * n_energies[mat_slot]`.
    pub ae_offset: Vec<u32>,
    pub theta_offset: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub theta: Vec<f64>,
    pub u: Vec<f64>,
}

/// Per-MT N-body phase-space buffers, concatenated across
/// materials. Routed to when `eout.kind == EOUT_KIND_NBODY_PHASE_SPACE`.
#[derive(Debug, Clone, Default)]
pub struct NBodyInputs {
    pub n_bodies: Vec<u32>,
    pub total_mass: Vec<f64>,
}

/// Per-MT Maxwell E_out parameters, concatenated across
/// materials. The kernel routes to these buffers when
/// `eout.kind[mat_slot] == EOUT_KIND_MAXWELL`.
#[derive(Debug, Clone, Default)]
pub struct MaxwellInputs {
    pub n_energies: Vec<u32>,
    /// Tight CSR base: the per-(slab,MT) global E_in-row base into
    /// `energy_grid` / `theta`; slot row count is
    /// `n_energies[mat_slot]`.
    pub ae_offset: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub theta: Vec<f64>,
    pub u: Vec<f64>,
}

/// Per-MT Watt-inelastic E_out parameters, concatenated across
/// materials. The kernel routes to these buffers when
/// `eout.kind[mat_slot] == EOUT_KIND_WATT`. Both `a(E_in)` and
/// `b(E_in)` are tabulated on a shared incident-energy grid;
/// `u` is the per-slot restriction energy.
#[derive(Debug, Clone, Default)]
pub struct WattInputs {
    pub n_energies: Vec<u32>,
    /// Tight CSR base: the per-(slab,MT) global E_in-row base into
    /// `energy_grid` / `a` / `b`; slot row count is
    /// `n_energies[mat_slot]`.
    pub ae_offset: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub a: Vec<f64>,
    pub b: Vec<f64>,
    pub u: Vec<f64>,
}

/// Per-(material, nuclide) URR (unresolved resonance region) probability
/// table data, concatenated across the global slab index (URR is
/// applied to every in-range URR nuclide, so it is slab-keyed, one row per
/// (material, nuclide), including the void slab). See
/// `crate::neutron::xs::URR_META_*` / `URR_XS_*` for the packings.
/// Non-URR slabs have `meta[.., PRESENT] = 0` and a zero-length table;
/// the kernel keeps their smooth XS.
#[derive(Debug, Clone, Default)]
pub struct UrrInputs {
    pub meta: Vec<u32>,
    /// Tight CSR bases, one entry per slab.
    /// `ae_offset[slab]` is the global base into `energy_grid`
    /// (sum of prior slabs' `n_energies`); `cdf_offset[slab]` is
    /// the global base into `cdf` (sum of prior slabs'
    /// `n_energies × n_cdf`). The `xs` base is derived from
    /// `cdf_offset` (same cdf cell index × `URR_XS_COLS`), so no
    /// separate `xs_offset` is needed.
    pub ae_offset: Vec<u32>,
    pub cdf_offset: Vec<u32>,
    pub energy_grid: Vec<f64>,
    pub cdf: Vec<f64>,
    pub xs: Vec<f64>,
    /// Per-slab atom density (atoms/barn-cm), one entry per slab (0 for
    /// non-URR slabs). Scales a URR nuclide's perturbed micro XS to a
    /// macroscopic contribution.
    pub atom_density: Vec<f64>,
}

impl GeometryInputs {
    pub fn n_cells(&self) -> usize {
        self.cell_aabbs.len() / 6
    }

    /// Cells that are their bounding boxes, with no region program to narrow
    /// them, behind surfaces that all transmit.
    pub fn boxes(
        cell_aabbs: Vec<f64>,
        cell_to_material: Vec<u32>,
        surface_types: Vec<u32>,
        surface_params: Vec<f64>,
    ) -> Self {
        Self {
            surface_boundaries: vec![0; surface_types.len()],
            region_program: vec![0; cell_to_material.len() + 1],
            cell_aabbs,
            cell_to_material,
            surface_types,
            surface_params,
        }
    }
}

impl TransportInputs {
    /// One nuclide per material, every material on the one energy grid, and no
    /// reaction: all cross sections are zero and every distribution table is
    /// empty. Particles and geometry are empty too. A caller sets the fields
    /// its problem has and takes the rest from here.
    pub fn single_nuclide(log_energy_grid: &[f64], target_mass_per_material: &[f64]) -> Self {
        let n_grid = log_energy_grid.len();
        let n_mat = target_mass_per_material.len();
        let n_slot = n_mat * MT_INELASTIC_COUNT;
        let per_mat = |row: &dyn Fn(usize) -> [usize; 3]| -> Vec<u32> {
            (0..n_mat).flat_map(row).map(|x| x as u32).collect()
        };
        let none = || vec![0; n_slot];
        Self {
            log_energy_grid: log_energy_grid.to_vec(),
            fine_log_energy_grid: log_energy_grid.repeat(n_mat),
            fine_meta: per_mat(&|m| [m * n_grid, n_grid, m * n_grid]),
            coarse_log_energy_grid: log_energy_grid.to_vec(),
            coarse_meta: per_mat(&|m| [0, n_grid, m * MT_INELASTIC_COUNT]),
            xs_elastic_per_material: vec![0.0; n_mat * n_grid],
            xs_absorption_per_material: vec![0.0; n_mat * n_grid],
            xs_inelastic_per_material: vec![0.0; n_mat * n_grid],
            permt_meta: vec![0; n_slot * PERMT_META_COLS as usize],
            xs_fission_per_material: vec![0.0; n_mat * n_grid],
            nu_bar_per_material: vec![0.0; n_mat * n_grid],
            beta_delayed_per_material: vec![0.0; n_mat * n_grid],
            fission_a_per_material: vec![0.988e6; n_mat],
            fission_b_per_material: vec![2.249e-6; n_mat],
            fission_eout: FissionEoutInputs {
                kind: vec![0; 2 * n_mat],
                n_energies: vec![0; 2 * n_mat],
                ae_offset: vec![0; 2 * n_mat],
                ..Default::default()
            },
            target_mass_per_material: target_mass_per_material.to_vec(),
            q_inelastic_per_mt: vec![0.0; n_slot],
            angle: AngleInputs {
                n_energies: none(),
                ae_offset: none(),
                ..Default::default()
            },
            eout: EoutInputs {
                kind: none(),
                n_energies: none(),
                ae_offset: none(),
                histogram_interp: none(),
                ..Default::default()
            },
            corr: CorrelatedInputs {
                n_energies: none(),
                n_components: none(),
                ae_offset: none(),
                ..Default::default()
            },
            scatter_in_cm_per_mt: none(),
            temperature_k_per_material: vec![0.0; n_mat],
            free_gas_threshold: 400.0,
            elastic_angle: AngleInputs {
                n_energies: vec![0; n_mat],
                ae_offset: vec![0; n_mat],
                ..Default::default()
            },
            km: KalbachMannInputs {
                n_energies: none(),
                ae_offset: none(),
                ..Default::default()
            },
            evap: EvaporationInputs {
                n_energies: none(),
                n_components: none(),
                ae_offset: none(),
                theta_offset: none(),
                ..Default::default()
            },
            nbps: NBodyInputs {
                n_bodies: none(),
                total_mass: vec![0.0; n_slot],
            },
            maxwell: MaxwellInputs {
                n_energies: none(),
                ae_offset: none(),
                u: vec![0.0; n_slot],
                ..Default::default()
            },
            watt: WattInputs {
                n_energies: none(),
                ae_offset: none(),
                u: vec![0.0; n_slot],
                ..Default::default()
            },
            urr: UrrInputs {
                meta: vec![0; n_mat * URR_META_COLS],
                ae_offset: vec![0; n_mat],
                cdf_offset: vec![0; n_mat],
                atom_density: vec![0.0; n_mat],
                ..Default::default()
            },
            nuclide_select: NuclideSelectInputs::single_nuclide(target_mass_per_material, n_grid),
            ..Default::default()
        }
    }
}
