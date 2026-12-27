//! The one description of a neutron transport problem that the GPU kernel's
//! host launcher and its CPU twin both read.

use crate::neutron::nuclide_select_inputs::NuclideSelectInputs;
use crate::neutron::xs::{MT_INELASTIC_COUNT, PERMT_META_COLS, URR_META_COLS};

/// Particles, geometry and cross sections, flattened for
/// [`run_multi_cell_transport`](crate::neutron::transport::run_multi_cell_transport)
/// and its CPU twin. `yamc`'s `translate_for_gpu` builds it from a model. What
/// a run does with it (tallies, step cap, variance reduction) is passed next
/// to it.
#[derive(Debug, Clone)]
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
    /// Per-chi-row fission outgoing-energy sampler discriminant.
    /// `EOUT_KIND_CONTINUOUS_TABULAR` (1) selects the tabulated sampler;
    /// `EOUT_KIND_WATT` (7) keeps the Watt-rejection fallback. Chi rows are
    /// laid out per (nuclide slab, fission channel) plus one delayed row per
    /// slab; the row table is
    /// `nuclide_select.chi_slab_meta`. One entry per chi row.
    pub fission_eout_kind_per_material: Vec<u32>,
    /// Per-chi-row count of populated E_in points in
    /// `fission_eout_energy_grid`. One entry per chi row.
    pub fission_eout_n_energies_per_material: Vec<u32>,
    /// CSR base: global ae-row where each chi row's
    /// incident-energy rows start in the tight
    /// `fission_eout_energy_grid_per_material` / `fission_eout_n_x_per_material`.
    /// One entry per chi row; the row's count is
    /// `fission_eout_n_energies_per_material[chi_row]`.
    pub fission_eout_ae_offset: Vec<u32>,
    /// Per-material fission incident-energy grid, tight CSR:
    /// rows concatenated across materials, length `sum(n_energies)`.
    pub fission_eout_energy_grid_per_material: Vec<f64>,
    /// Per-material E_out-point count per E_in slice, tight CSR: length `sum(n_energies)` (one
    /// entry per ae-row).
    pub fission_eout_n_x_per_material: Vec<u32>,
    /// CSR base: index into the tight
    /// `fission_eout_x_per_material` / `fission_eout_cdf_per_material` where
    /// each ae-row's `(x, cdf)` points start. Length = total ae-rows
    /// (`sum(n_energies)`); row length is `fission_eout_n_x_per_material[ae]`.
    pub fission_eout_x_offset: Vec<u32>,
    /// Per-material tabulated E_out values, tight CSR: rows
    /// concatenated back-to-back, length `sum(fission_eout_n_x)`.
    pub fission_eout_x_per_material: Vec<f64>,
    /// Per-material CDF for `fission_eout_x_per_material`, same shape.
    pub fission_eout_cdf_per_material: Vec<f64>,
    /// Per-material PDF for `fission_eout_x_per_material`, same shape,
    /// normalized like `fission_eout_cdf_per_material`. Zero-filled for
    /// rows without a usable PDF (sampler falls back to linear-in-c).
    pub fission_eout_p_per_material: Vec<f64>,
    /// Per-ae-row interpolation discriminant for the fission E_out
    /// inversion, tight CSR: length `sum(n_energies)` (one
    /// entry per ae-row, like `fission_eout_n_x_per_material`). `0` =
    /// histogram, `1` = lin-lin.
    pub fission_eout_interp_per_material: Vec<u32>,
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
    /// Per-MT tabulated angular distribution buffers, all flat
    /// across `[n_materials × MT_INELASTIC_COUNT × ...]`. See
    /// `crate::neutron::xs::GpuNuclideXs` for the per-material
    /// shapes; this struct concatenates them across materials in
    /// `cell_to_material` order. Used by the kernel's inelastic angular
    /// sampling.
    pub angle_n_energies: Vec<u32>,
    /// CSR base: global ae-row where (slab, MT) slot's incident-energy rows
    /// start in the tight `angle_energy_grid` / `n_mu` / `interp` arrays. Length `n_slabs *
    /// MT_INELASTIC_COUNT`; slot count is `angle_n_energies[mat_slot]`.
    pub angle_ae_offset: Vec<u32>,
    pub angle_energy_grid: Vec<f64>,
    pub angle_n_mu: Vec<u32>,
    /// CSR base: index into the tight `angle_mu` / `cdf` / `pdf` arrays where
    /// ae-row's `(mu, cdf, pdf)` points start. Length = total
    /// ae-rows; row length is `angle_n_mu[ae]`.
    pub angle_mu_offset: Vec<u32>,
    pub angle_mu: Vec<f64>,
    pub angle_cdf: Vec<f64>,
    /// Per-point PDF values matching `angle_mu` / `angle_cdf`,
    /// concatenated tight across all mu-points (no fixed per-axis stride). Read
    /// by the quadratic LinLin CDF inversion that mirrors
    /// `reaction_product::TabulatedAngleDistribution::sample`.
    pub angle_pdf: Vec<f64>,
    pub angle_interp: Vec<u32>,
    /// Per-MT outgoing-energy distribution buffers. See
    /// `crate::neutron::xs::GpuNuclideXs` for the per-material
    /// shapes; this struct concatenates them across materials.
    /// `eout_kind` selects between the closed-form Q-value formula
    /// and CDF inversion sampling per (material × MT slot).
    pub eout_kind: Vec<u32>,
    pub eout_n_energies: Vec<u32>,
    /// CSR base: global ae-row where (slab, MT) slot's incident-energy rows
    /// start in the tight `eout_energy_grid` / `n_x` / `interp` /
    /// `n_discrete` arrays. Length `n_slabs *
    /// MT_INELASTIC_COUNT`; slot count is `eout_n_energies[mat_slot]`.
    pub eout_ae_offset: Vec<u32>,
    pub eout_histogram_interp: Vec<u32>,
    pub eout_energy_grid: Vec<f64>,
    pub eout_n_x: Vec<u32>,
    /// CSR base: index into the tight `eout_x` / `cdf` / `p` arrays where
    /// ae-row's `(x, cdf, p)` points start. Length = total
    /// ae-rows; row length is `eout_n_x[ae]`.
    pub eout_x_offset: Vec<u32>,
    pub eout_x: Vec<f64>,
    pub eout_p: Vec<f64>,
    pub eout_cdf: Vec<f64>,
    pub eout_interp: Vec<u32>,
    pub eout_n_discrete: Vec<u32>,
    /// Per-MT correlated angle-energy buffers. Used when
    /// `eout_kind == EOUT_KIND_CORRELATED` for that slot. See
    /// `crate::neutron::xs::GpuNuclideXs` for the per-material
    /// shapes; this struct concatenates them across materials.
    pub corr_n_energies: Vec<u32>,
    /// Per-MT count of equally-weighted correlated components,
    /// length `n_slabs * MT_INELASTIC_COUNT`. `>= 2` triggers a per-collision
    /// component pick; component `c` occupies the `corr_n_energies /
    /// corr_n_components` rows at `corr_ae_offset[slot] + c * n_per_comp`.
    pub corr_n_components: Vec<u32>,
    /// CSR base: global ae-row where (slab, MT) slot's incident-energy rows
    /// start in the tight `corr_energy_grid` / `corr_n_x` / `corr_interp` /
    /// `corr_n_discrete` arrays. Length `n_slabs *
    /// MT_INELASTIC_COUNT`; slot count is `corr_n_energies[mat_slot]`.
    pub corr_ae_offset: Vec<u32>,
    pub corr_energy_grid: Vec<f64>,
    pub corr_n_x: Vec<u32>,
    /// CSR base: global x-point where ae-row's `(x, cdf, p)` / `n_mu` /
    /// `mu_interp` entries start. Length = total ae-rows; row
    /// length is `corr_n_x[ae]`.
    pub corr_x_offset: Vec<u32>,
    pub corr_x: Vec<f64>,
    pub corr_cdf: Vec<f64>,
    pub corr_p: Vec<f64>,
    pub corr_interp: Vec<u32>,
    pub corr_n_discrete: Vec<u32>,
    pub corr_n_mu: Vec<u32>,
    /// CSR base: global mu-point where the x-point's `(mu, cdf, pdf)`
    /// sub-table starts. Length = total x-points; indexed by the
    /// global x-point index (`corr_x_offset[ae] + j`).
    pub corr_mu_offset: Vec<u32>,
    pub corr_mu: Vec<f64>,
    pub corr_mu_cdf: Vec<f64>,
    pub corr_mu_pdf: Vec<f64>,
    pub corr_mu_interp: Vec<u32>,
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
    /// Elastic (MT 2) angular distribution, concatenated across
    /// materials. Same tight CSR layout as the per-MT inelastic angular
    /// buffers but for a single MT (no slot dimension): `n_energies` is
    /// per-material `[n_materials]`; the per-ae-row arrays
    /// (`energy_grid` / `n_mu` / `interp`) have length = total ae-rows;
    /// the per-mu-point arrays (`mu` / `cdf` / `pdf`) have length =
    /// total mu-points; the CSR base offsets (`ae_offset` / `mu_offset`)
    /// index into them.
    /// `n_energies[m] == 0` means no tabulated data -- kernel falls
    /// back to isotropic `mu_cm = 1 - 2·xi3` for that material.
    /// Per-slab incident-energy count, length `n_slabs`. 0 means "no
    /// tabulated data -> isotropic `mu_cm = 1 - 2·xi3`".
    pub elastic_angle_n_energies: Vec<u32>,
    /// CSR base: global ae-row index where slab `s`'s rows start in the
    /// tight `elastic_angle_energy_grid` / `n_mu` / `interp` arrays.
    /// Length `n_slabs`; slab `s` spans `ae_offset[s] ..
    /// ae_offset[s] + n_energies[s]`.
    pub elastic_angle_ae_offset: Vec<u32>,
    pub elastic_angle_energy_grid: Vec<f64>,
    pub elastic_angle_n_mu: Vec<u32>,
    /// CSR base: index into the tight `elastic_angle_mu` / `cdf` / `pdf`
    /// arrays where ae-row `ae`'s `(mu, cdf, pdf)` points start.
    /// Length = total ae-rows; row length is `elastic_angle_n_mu[ae]`.
    pub elastic_angle_mu_offset: Vec<u32>,
    pub elastic_angle_mu: Vec<f64>,
    pub elastic_angle_cdf: Vec<f64>,
    /// Per-point PDF for `elastic_angle_mu` / `elastic_angle_cdf`,
    /// same tight shape. Same purpose as `angle_pdf` but for elastic (MT 2).
    pub elastic_angle_pdf: Vec<f64>,
    pub elastic_angle_interp: Vec<u32>,
    /// Per-MT Kalbach-Mann tables, concatenated across materials.
    /// Same shape pattern as the per-MT corr buffers; populated
    /// by `KalbachSlot::from_reaction` per material × MT slot.
    /// The kernel routes to these buffers when
    /// `eout_kind[mat_slot] == EOUT_KIND_KALBACH_MANN`.
    pub km_n_energies: Vec<u32>,
    /// CSR base: global ae-row where (slab, MT) slot's incident-energy rows
    /// start in the tight `km_energy_grid` / `km_n_x` / `km_interp` /
    /// `km_n_discrete` arrays. Length `n_slabs *
    /// MT_INELASTIC_COUNT`; slot count is `km_n_energies[mat_slot]`.
    pub km_ae_offset: Vec<u32>,
    pub km_energy_grid: Vec<f64>,
    pub km_interp: Vec<u32>,
    pub km_n_discrete: Vec<u32>,
    pub km_n_x: Vec<u32>,
    /// CSR base: index into the tight `km_x` / `km_p` / `km_c` / `km_r` /
    /// `km_a` arrays where ae-row's `(x, p, c, r, a)` points start.
    /// Length = total ae-rows; row length is `km_n_x[ae]`.
    pub km_x_offset: Vec<u32>,
    pub km_x: Vec<f64>,
    pub km_p: Vec<f64>,
    pub km_c: Vec<f64>,
    pub km_r: Vec<f64>,
    pub km_a: Vec<f64>,
    /// Per-MT Evaporation E_out parameters, concatenated across
    /// materials. The kernel routes to these buffers when
    /// `eout_kind[mat_slot] == EOUT_KIND_EVAPORATION`.
    pub evap_n_energies: Vec<u32>,
    /// Per-MT Evaporation component count, concatenated across materials
    /// (`[n_materials × MT_INELASTIC_COUNT]`). `>= 2` selects the
    /// multi-component evaporation mixture sampler.
    pub evap_n_components: Vec<u32>,
    /// Tight CSR bases. `evap_ae_offset` is the per-(slab,MT)
    /// global E_in-row base into `evap_energy_grid` / `evap_u` (slot row count
    /// is `evap_n_energies[mat_slot]`); `evap_theta_offset` is the per-(slab,MT)
    /// global base into the component-major `evap_theta`, where component `c`'s
    /// row starts at `evap_theta_offset[mat_slot] + c * evap_n_energies[mat_slot]`.
    pub evap_ae_offset: Vec<u32>,
    pub evap_theta_offset: Vec<u32>,
    pub evap_energy_grid: Vec<f64>,
    pub evap_theta: Vec<f64>,
    pub evap_u: Vec<f64>,
    /// Per-MT N-body phase-space buffers, concatenated across
    /// materials. Routed to when `eout_kind == EOUT_KIND_NBODY_PHASE_SPACE`.
    pub nbps_n_bodies: Vec<u32>,
    pub nbps_total_mass: Vec<f64>,
    /// Per-MT Maxwell E_out parameters, concatenated across
    /// materials. The kernel routes to these buffers when
    /// `eout_kind[mat_slot] == EOUT_KIND_MAXWELL`.
    pub maxwell_n_energies: Vec<u32>,
    /// Tight CSR base: the per-(slab,MT) global E_in-row base into
    /// `maxwell_energy_grid` / `maxwell_theta`; slot row count is
    /// `maxwell_n_energies[mat_slot]`.
    pub maxwell_ae_offset: Vec<u32>,
    pub maxwell_energy_grid: Vec<f64>,
    pub maxwell_theta: Vec<f64>,
    pub maxwell_u: Vec<f64>,
    /// Per-MT Watt-inelastic E_out parameters, concatenated across
    /// materials. The kernel routes to these buffers when
    /// `eout_kind[mat_slot] == EOUT_KIND_WATT`. Both `a(E_in)` and
    /// `b(E_in)` are tabulated on a shared incident-energy grid;
    /// `u` is the per-slot restriction energy.
    pub watt_n_energies: Vec<u32>,
    /// Tight CSR base: the per-(slab,MT) global E_in-row base into
    /// `watt_energy_grid` / `watt_a` / `watt_b`; slot row count is
    /// `watt_n_energies[mat_slot]`.
    pub watt_ae_offset: Vec<u32>,
    pub watt_energy_grid: Vec<f64>,
    pub watt_a: Vec<f64>,
    pub watt_b: Vec<f64>,
    pub watt_u: Vec<f64>,
    /// Per-(material, nuclide) URR (unresolved resonance region) probability
    /// table data, concatenated across the global slab index (URR is
    /// applied to every in-range URR nuclide, so it is slab-keyed, one row per
    /// (material, nuclide), including the void slab). See
    /// `crate::neutron::xs::URR_META_*` / `URR_XS_*` for the packings.
    /// Non-URR slabs have `urr_meta[.., PRESENT] = 0` and a zero-length table;
    /// the kernel keeps their smooth XS.
    pub urr_meta: Vec<u32>,
    /// Tight CSR bases, one entry per slab.
    /// `urr_ae_offset[slab]` is the global base into `urr_energy_grid`
    /// (sum of prior slabs' `n_energies`); `urr_cdf_offset[slab]` is
    /// the global base into `urr_cdf` (sum of prior slabs'
    /// `n_energies × n_cdf`). The `urr_xs` base is derived from
    /// `urr_cdf_offset` (same cdf cell index × `URR_XS_COLS`), so no
    /// separate `urr_xs_offset` is needed.
    pub urr_ae_offset: Vec<u32>,
    pub urr_cdf_offset: Vec<u32>,
    pub urr_energy_grid: Vec<f64>,
    pub urr_cdf: Vec<f64>,
    pub urr_xs: Vec<f64>,
    /// Per-slab atom density (atoms/barn-cm), one entry per slab (0 for
    /// non-URR slabs). Scales a URR nuclide's perturbed micro XS to a
    /// macroscopic contribution.
    pub urr_atom_density: Vec<f64>,
    /// Per-collision nuclide-selection inputs: per-
    /// (material, nuclide) macroscopic totals + AWRs + slab offset table.
    /// Multi-nuclide materials select the struck nuclide per collision and use
    /// its exact AWR for elastic kinematics; single-nuclide materials are a
    /// no-op (no extra RNG draw).
    pub nuclide_select: NuclideSelectInputs,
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
        Self {
            seeds: Vec::new(),
            energies: Vec::new(),
            positions: Vec::new(),
            directions: Vec::new(),
            weights: Vec::new(),
            cell_aabbs: Vec::new(),
            cell_to_material: Vec::new(),
            surface_types: Vec::new(),
            surface_params: Vec::new(),
            surface_boundaries: Vec::new(),
            region_program: Vec::new(),
            log_energy_grid: log_energy_grid.to_vec(),
            fine_log_energy_grid: log_energy_grid.repeat(n_mat),
            fine_meta: per_mat(&|m| [m * n_grid, n_grid, m * n_grid]),
            coarse_log_energy_grid: log_energy_grid.to_vec(),
            coarse_meta: per_mat(&|m| [0, n_grid, m * MT_INELASTIC_COUNT]),
            xs_elastic_per_material: vec![0.0; n_mat * n_grid],
            xs_absorption_per_material: vec![0.0; n_mat * n_grid],
            xs_inelastic_per_material: vec![0.0; n_mat * n_grid],
            xs_inelastic_per_mt_sparse: Vec::new(),
            permt_meta: vec![0; n_slot * PERMT_META_COLS as usize],
            xs_fission_per_material: vec![0.0; n_mat * n_grid],
            nu_bar_per_material: vec![0.0; n_mat * n_grid],
            beta_delayed_per_material: vec![0.0; n_mat * n_grid],
            fission_a_per_material: vec![0.988e6; n_mat],
            fission_b_per_material: vec![2.249e-6; n_mat],
            fission_eout_kind_per_material: vec![0; 2 * n_mat],
            fission_eout_n_energies_per_material: vec![0; 2 * n_mat],
            fission_eout_ae_offset: vec![0; 2 * n_mat],
            fission_eout_energy_grid_per_material: Vec::new(),
            fission_eout_n_x_per_material: Vec::new(),
            fission_eout_x_offset: Vec::new(),
            fission_eout_x_per_material: Vec::new(),
            fission_eout_cdf_per_material: Vec::new(),
            fission_eout_p_per_material: Vec::new(),
            fission_eout_interp_per_material: Vec::new(),
            target_mass_per_material: target_mass_per_material.to_vec(),
            q_inelastic_per_mt: vec![0.0; n_slot],
            yield_per_mt_sparse: Vec::new(),
            angle_n_energies: vec![0; n_slot],
            angle_ae_offset: vec![0; n_slot],
            angle_energy_grid: Vec::new(),
            angle_n_mu: Vec::new(),
            angle_mu_offset: Vec::new(),
            angle_mu: Vec::new(),
            angle_cdf: Vec::new(),
            angle_pdf: Vec::new(),
            angle_interp: Vec::new(),
            eout_kind: vec![0; n_slot],
            eout_n_energies: vec![0; n_slot],
            eout_ae_offset: vec![0; n_slot],
            eout_histogram_interp: vec![0; n_slot],
            eout_energy_grid: Vec::new(),
            eout_n_x: Vec::new(),
            eout_x_offset: Vec::new(),
            eout_x: Vec::new(),
            eout_p: Vec::new(),
            eout_cdf: Vec::new(),
            eout_interp: Vec::new(),
            eout_n_discrete: Vec::new(),
            corr_n_energies: vec![0; n_slot],
            corr_n_components: vec![0; n_slot],
            corr_ae_offset: vec![0; n_slot],
            corr_energy_grid: Vec::new(),
            corr_n_x: Vec::new(),
            corr_x_offset: Vec::new(),
            corr_x: Vec::new(),
            corr_cdf: Vec::new(),
            corr_p: Vec::new(),
            corr_interp: Vec::new(),
            corr_n_discrete: Vec::new(),
            corr_n_mu: Vec::new(),
            corr_mu_offset: Vec::new(),
            corr_mu: Vec::new(),
            corr_mu_cdf: Vec::new(),
            corr_mu_pdf: Vec::new(),
            corr_mu_interp: Vec::new(),
            scatter_in_cm_per_mt: vec![0; n_slot],
            temperature_k_per_material: vec![0.0; n_mat],
            free_gas_threshold: 400.0,
            elastic_angle_n_energies: vec![0; n_mat],
            elastic_angle_ae_offset: vec![0; n_mat],
            elastic_angle_energy_grid: Vec::new(),
            elastic_angle_n_mu: Vec::new(),
            elastic_angle_mu_offset: Vec::new(),
            elastic_angle_mu: Vec::new(),
            elastic_angle_cdf: Vec::new(),
            elastic_angle_pdf: Vec::new(),
            elastic_angle_interp: Vec::new(),
            km_n_energies: vec![0; n_slot],
            km_ae_offset: vec![0; n_slot],
            km_energy_grid: Vec::new(),
            km_interp: Vec::new(),
            km_n_discrete: Vec::new(),
            km_n_x: Vec::new(),
            km_x_offset: Vec::new(),
            km_x: Vec::new(),
            km_p: Vec::new(),
            km_c: Vec::new(),
            km_r: Vec::new(),
            km_a: Vec::new(),
            evap_n_energies: vec![0; n_slot],
            evap_n_components: vec![0; n_slot],
            evap_ae_offset: vec![0; n_slot],
            evap_theta_offset: vec![0; n_slot],
            evap_energy_grid: Vec::new(),
            evap_theta: Vec::new(),
            evap_u: Vec::new(),
            nbps_n_bodies: vec![0; n_slot],
            nbps_total_mass: vec![0.0; n_slot],
            maxwell_n_energies: vec![0; n_slot],
            maxwell_ae_offset: vec![0; n_slot],
            maxwell_energy_grid: Vec::new(),
            maxwell_theta: Vec::new(),
            maxwell_u: vec![0.0; n_slot],
            watt_n_energies: vec![0; n_slot],
            watt_ae_offset: vec![0; n_slot],
            watt_energy_grid: Vec::new(),
            watt_a: Vec::new(),
            watt_b: Vec::new(),
            watt_u: vec![0.0; n_slot],
            urr_meta: vec![0; n_mat * URR_META_COLS],
            urr_ae_offset: vec![0; n_mat],
            urr_cdf_offset: vec![0; n_mat],
            urr_energy_grid: Vec::new(),
            urr_cdf: Vec::new(),
            urr_xs: Vec::new(),
            urr_atom_density: vec![0.0; n_mat],
            nuclide_select: NuclideSelectInputs::single_nuclide(target_mass_per_material, n_grid),
        }
    }
}
