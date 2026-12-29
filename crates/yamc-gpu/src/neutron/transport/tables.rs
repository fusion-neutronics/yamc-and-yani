//! What the neutron kernel reads and writes besides what both kernels do: its
//! arguments, each a group of buffers, with the host tables they are uploaded
//! from.

use cubecl::prelude::*;

use super::*;
use crate::common::launch::kernel_tables;
use crate::neutron::nuclide_select_inputs::NuclideSelectInputs;
use crate::neutron::thermal_inputs::ThermalInputs;
use crate::neutron::transport_inputs::*;

kernel_tables! {
    /// The histories' starting state.
    pub struct Source(inputs: &TransportInputs) {
        seeds: [u32] = inputs.seeds,
        energies: [f64] = inputs.energies,
        positions: [f64] = inputs.positions,
        directions: [f64] = inputs.directions,
        weights: [f64] = inputs.weights,
    }
}

kernel_tables! {
    /// Per-material cross sections and the energy grids they are on.
    pub struct Materials(inputs: &TransportInputs) {
        log_energy_grid: [f64] = inputs.log_energy_grid,
        // COARSE grid backing the sparse per-MT inelastic buffers
        // (reactions.xs, reactions.yields). Every
        // material carries its OWN coarse grid (its finest single per-nuclide grid),
        // concatenated tight here; the coarse bracket is keyed per material via
        // `coarse_meta`, so no material's inelastic thresholds are smeared onto
        // another's grid. Equal to `log_energy_grid` for a single-nuclide
        // single-material problem.
        coarse_log_energy_grid: [f64] = inputs.coarse_log_energy_grid,
        // Packed `[n_mat × COARSE_META_COLS]` (stride 3u32) per-material coarse-grid
        // descriptor. Columns: 0 = base into `coarse_log_energy_grid`,
        // 1 = this material's coarse length, 2 = base into `reactions.sparse_meta` ROWS for the
        // material's first slab (= nuc_off * MT_INELASTIC_COUNT). Single-material
        // problems have `[0, coarse_len, 0]`, so indexing is byte-identical.
        coarse_meta: [u32] = inputs.coarse_meta,
        // FINE grid backing the resonance-critical buffers: the per-material
        // aggregate macro XS below (`elastic` etc.) and the
        // per-(material, nuclide) `nuclides.macro_total` / `nuclides.partial_xs`.
        // Every material carries its OWN fine grid (its union grid), concatenated
        // tight here; the fine bracket and the aggregate-XS / nuc-buffer strides are
        // keyed per material via `fine_meta`, so no material's resonance structure is
        // smeared onto another's grid. Distinct from the GLOBAL `log_energy_grid`
        // above, which is retained for the grid-shared score / photon / decay
        // lookups. Equal to `log_energy_grid` for a single-material problem.
        fine_log_energy_grid: [f64] = inputs.fine_log_energy_grid,
        // Packed `[n_mat × FINE_META_COLS]` (stride 3u32) per-material fine-grid
        // descriptor. Columns: 0 = base into `fine_log_energy_grid`
        // (ALSO the per-material aggregate-XS row base), 1 = this material's fine
        // length, 2 = base into `nuclides.macro_total` (element units) for the material's
        // first slab. Single-material problems have `[0, fine_len, 0]`, so indexing
        // needs no special case.
        fine_meta: [u32] = inputs.fine_meta,
        // Aggregate macro XS below are flat TIGHT CSR `[sum_m fine_n_m]` on the FINE
        // grid: material `m`'s row starts at `fine_meta[m][COL_FINE_GRID_OFFSET]` and
        // is `fine_meta[m][COL_FINE_N]` wide.
        elastic: [f64] = inputs.xs_elastic_per_material,
        absorption: [f64] = inputs.xs_absorption_per_material,
        // Aggregated inelastic xs, flat `[n_materials × n_grid]` (sum
        // across MT slots in `xs_inelastic_per_mt`). Used to pick the
        // inelastic branch vs elastic / absorption.
        inelastic: [f64] = inputs.xs_inelastic_per_material,
        // Total fission xs (sum across MT 18 / 19 / 20 / 21 / 38), flat
        // `[n_materials × n_grid]`. Pulls fission out of the absorption
        // branch into its own collision sample. Zero everywhere for
        // non-fissionable materials -- kernel never selects the branch.
        fission: [f64] = inputs.xs_fission_per_material,
        // Average prompt neutrons per fission ν̄(E), flat `[n_materials ×
        // n_grid]`. The kernel multiplies the surviving neutron's weight
        // by this when sampling fission -- variance-reduction equivalent
        // of emitting `nu_bar` independent particles.
        nu_bar: [f64] = inputs.nu_bar_per_material,
        // Delayed-neutron fraction beta(E) = nu_d(E) / nu_t(E), same flat
        // `[n_materials x n_grid]` shape and fine-grid indexing as
        // `nu_bar`. Per fission progeny the kernel draws one
        // uniform against this and takes the outgoing energy from the DELAYED chi row
        // instead of the prompt one when it lands below beta. Zero everywhere for a
        // material with no delayed data, which costs no draw and leaves the stream
        // unchanged.
        beta_delayed: [f64] = inputs.beta_delayed_per_material,
        // Packed `[n_mat × MAT_F64_COLS]` buffer of per-material f64s.
        // Layout: `f64_meta[mat_idx * MAT_F64_COLS + col]`.
        //   COL_TARGET_MASS    : neutron-mass-units target mass (used in
        //                        elastic kinematics + free-gas threshold)
        //   COL_TEMPERATURE_K  : material temperature in Kelvin (drives
        //                        free-gas thermal scattering branch)
        //   COL_FISSION_A      : Watt-spectrum `a` (eV) for fission
        //                        χ-spectrum sampling -- non-fissionable
        //                        materials carry a default that's never
        //                        read (σ_f = 0)
        //   COL_FISSION_B      : Watt-spectrum `b` (1/eV)
        // Pre-pack each was its own per-material f64 binding; the pack
        // saves 3 storage-buffer descriptor bindings.
        f64_meta: [f64] = pack_material_scalars(inputs),
    }
}

kernel_tables! {
    /// Per-(material, nuclide) slab tables, the global slab index running over
    /// each material's nuclides in turn ([`NuclideSelectInputs`] has the layout).
    pub struct Nuclides(nuclides: &NuclideSelectInputs) {
        macro_total: [f64] = nuclides.nuc_macro_total,
        awr: [f64] = nuclides.nuc_awr,
        meta: [u32] = nuclides.mat_nuclide_meta,
        partial_xs: [f64] = nuclides.nuc_partial_xs,
        chi_slab_meta: [u32] = nuclides.chi_slab_meta,
        fission_channel_xs: [f64] = nuclides.fission_channel_xs,
        fission_yield: [f64] = nuclides.nuc_fission_yield,
    }
}

kernel_tables! {
    /// Thermal scattering ([`ThermalInputs`] has the layout).
    pub struct ThermalTables(thermal: &ThermalInputs) {
        u32s: [u32] = thermal.sab_u32,
        f64s: [f64] = thermal.sab_f64,
        mu: [f32] = thermal.sab_mu,
    }
}

kernel_tables! {
    /// Per-(slab, MT slot) inelastic tables.
    pub struct Reactions(inputs: &TransportInputs) {
        // SPARSE per-MT inelastic xs values. Concatenated tight in
        // (slab, MT slot) order: each (slab, MT slot) stores only its nonzero
        // (above-threshold) coarse-grid range, located by `sparse_meta`. The dense
        // `[n_slab × MT_INELASTIC_COUNT × coarse_n]` buffer was 90-99.9% zeros and
        // overran the ~4 GB `maxStorageBufferRange`; the sparse lookup returns 0
        // outside the stored range, matching the dense zeros exactly.
        xs: [f64] = inputs.xs_inelastic_per_mt_sparse,
        // Per-MT Q-value, flat `[n_slab × MT_INELASTIC_COUNT]`. Slot
        // `k` is MT `MT_INELASTIC_FIRST + k`'s Q-value, used in the
        // closed-form inelastic energy formula.
        q: [f64] = inputs.q_inelastic_per_mt,
        // SPARSE per-MT outgoing-neutron yield ν(E) values. Parallel to
        // `xs`, located by the SAME `sparse_meta` row. Stored
        // over each slot's nonzero-XS range; the kernel uses 1.0 outside that range
        // (the dense default, since the dense `yield_per_mt` was 1.0 wherever XS was
        // 0), so the yield interpolation stays bit-identical.
        yields: [f64] = inputs.yield_per_mt_sparse,
        // Packed `[n_slab × MT_INELASTIC_COUNT × PERMT_META_COLS]` (stride 3u32)
        // per-(slab, MT slot) sparse descriptor: col 0 = value_offset
        // (base into `xs` / `yields`), col 1 =
        // i_start (first nonzero coarse-grid index, relative to the material's coarse
        // grid), col 2 = n_stored (contiguous stored-point count; 0 = absent slot).
        // Indexed `sparse_meta[(slab * MT_INELASTIC_COUNT + slot) * 3 + col]`.
        sparse_meta: [u32] = inputs.permt_meta,
        // Packed `[n_mat × MT_INELASTIC_COUNT × MT_SLOT_U32_COLS]` buffer
        // holding every per-MT-slot u32 the kernel reads (eout
        // discriminator, eout/corr/km/evap n_energies, scatter-in-CM
        // flag, n-body count). Indexed as
        // `u32_meta[(mat_slot) * MT_SLOT_U32_COLS + COL_*]`.
        // Packing them saves 6 storage-buffer descriptor bindings over one
        // binding each, head-room the
        // kernel needs to keep adding distribution samplers without
        // tripping the per-stage descriptor budget.
        //
        // Per-MT outgoing-energy distribution. `COL_EOUT_KIND`
        // dispatches between the closed-form Q-value energy
        // (`EOUT_KIND_LEVEL_INELASTIC = 0`) and CDF-inversion sampling
        // from a tabulated `(E_out, cdf)` grid
        // (`EOUT_KIND_CONTINUOUS_TABULAR = 1`). When the table is
        // present and selected, the kernel does stochastic
        // incident-energy bracket interpolation + CDF inversion and
        // produces an `E_out` in the same frame as the angular table --
        // `COL_SCATTER_IN_CM` then drives the optional CM→lab
        // conversion.
        //
        // Tight CSR layout for the eout buffers:
        //   mat_slot    = mat_idx * 41 + slot          [n_mat × 41]
        //   eg_off_e    = eout.ae_offset[mat_slot]      (slot's first ae-row)
        //   x_off       = eout.x_offset[eg_off_e + bin] (row's first x-point)
        // No fixed per-axis stride.
        u32_meta: [u32] = pack_slot_counts(inputs),
        // Packed `[n_mat × MT_INELASTIC_COUNT × MT_SLOT_F64_COLS]`
        // buffer of per-MT-slot f64 scalars. Layout:
        // `f64_meta[(mat_slot) * MT_SLOT_F64_COLS + col]`.
        // Replaces 4 separate per-slot bindings (`evap.u`, `maxwell_u`,
        // `watt_u`, `nbps_total_mass`) with one, freeing 3 descriptor
        // bindings -- without the consolidation the kernel hits the
        // per-stage descriptor budget on some drivers (silent aliasing
        // past the limit corrupts adjacent buffers).
        //
        // Per-MT NBodyPhaseSpace data lives in:
        //   COL_NBPS_N_BODIES   (in u32_meta) : 0 (not NBPS) or 3/4/5
        //   COL_NBPS_TOTAL_MASS (in f64_meta) : sum of product AWRs (Ap)
        // Sampler computes
        //   E_max = (Ap-1)/Ap · (A/(A+1)·E_in + Q),
        //   x = -ln(r1) - ln(r2)·cos(π/2·r3)²   (Maxwell sample)
        //   y = depends on n_bodies (3/4/5 cases)
        //   v = x/(x+y);  E_out = E_max·v
        // Mu is isotropic in CM (1 - 2·xi). H2 MT 16 is the canonical
        // example.
        f64_meta: [f64] = pack_slot_scalars(inputs),
    }
}

kernel_tables! {
    /// Fission chi rows ([`FissionEoutInputs`] has the layout).
    pub struct FissionSpectra(chi: &FissionEoutInputs) {
        kind: [u32] = chi.kind,
        n_energies: [u32] = chi.n_energies,
        ae_offset: [u32] = chi.ae_offset,
        energy_grid: [f64] = chi.energy_grid,
        n_x: [u32] = chi.n_x,
        x_offset: [u32] = chi.x_offset,
        x: [f64] = chi.x,
        cdf: [f64] = chi.cdf,
        p: [f64] = chi.p,
        interp: [u32] = chi.interp,
    }
}

kernel_tables! {
    /// Tabulated cosines ([`AngleInputs`] has the layout). No energies means no
    /// table: the kernel samples isotropic in the CM frame.
    pub struct AngleTables(angle: &AngleInputs) {
        n_energies: [u32] = angle.n_energies,
        ae_offset: [u32] = angle.ae_offset,
        energy_grid: [f64] = angle.energy_grid,
        n_mu: [u32] = angle.n_mu,
        mu_offset: [u32] = angle.mu_offset,
        mu: [f64] = angle.mu,
        cdf: [f64] = angle.cdf,
        pdf: [f64] = angle.pdf,
        interp: [u32] = angle.interp,
    }
}

kernel_tables! {
    /// Tabulated outgoing energies ([`EoutInputs`] has the layout).
    pub struct OutgoingEnergies(eout: &EoutInputs) {
        ae_offset: [u32] = eout.ae_offset,
        energy_grid: [f64] = eout.energy_grid,
        n_x: [u32] = eout.n_x,
        x_offset: [u32] = eout.x_offset,
        x: [f64] = eout.x,
        cdf: [f64] = eout.cdf,
        histogram_interp: [u32] = eout.histogram_interp,
        p: [f64] = eout.p,
        interp: [u32] = eout.interp,
        n_discrete: [u32] = eout.n_discrete,
    }
}

kernel_tables! {
    /// Outgoing energies with a cosine table at each ([`CorrelatedInputs`] has the
    /// layout).
    pub struct CorrelatedTables(corr: &CorrelatedInputs) {
        ae_offset: [u32] = corr.ae_offset,
        energy_grid: [f64] = corr.energy_grid,
        n_x: [u32] = corr.n_x,
        x_offset: [u32] = corr.x_offset,
        x: [f64] = corr.x,
        cdf: [f64] = corr.cdf,
        p: [f64] = corr.p,
        interp: [u32] = corr.interp,
        n_discrete: [u32] = corr.n_discrete,
        n_mu: [u32] = corr.n_mu,
        mu_offset: [u32] = corr.mu_offset,
        mu: [f64] = corr.mu,
        mu_cdf: [f64] = corr.mu_cdf,
        mu_pdf: [f64] = corr.mu_pdf,
        mu_interp: [u32] = corr.mu_interp,
    }
}

kernel_tables! {
    /// Kalbach-Mann outgoing energies and slopes ([`KalbachMannInputs`] has the
    /// layout).
    pub struct KalbachMann(km: &KalbachMannInputs) {
        ae_offset: [u32] = km.ae_offset,
        energy_grid: [f64] = km.energy_grid,
        interp: [u32] = km.interp,
        n_discrete: [u32] = km.n_discrete,
        n_x: [u32] = km.n_x,
        x_offset: [u32] = km.x_offset,
        x: [f64] = km.x,
        p: [f64] = km.p,
        c: [f64] = km.c,
        r: [f64] = km.r,
        a: [f64] = km.a,
    }
}

kernel_tables! {
    /// Evaporation spectra ([`EvaporationInputs`] has the layout).
    pub struct Evaporation(evap: &EvaporationInputs) {
        ae_offset: [u32] = evap.ae_offset,
        theta_offset: [u32] = evap.theta_offset,
        energy_grid: [f64] = evap.energy_grid,
        theta: [f64] = evap.theta,
        u: [f64] = evap.u,
    }
}

kernel_tables! {
    /// Maxwell spectra ([`MaxwellInputs`] has the layout).
    pub struct Maxwell(maxwell: &MaxwellInputs) {
        ae_offset: [u32] = maxwell.ae_offset,
        energy_grid: [f64] = maxwell.energy_grid,
        theta: [f64] = maxwell.theta,
    }
}

kernel_tables! {
    /// Watt spectra ([`WattInputs`] has the layout), `a` and `b` interleaved.
    pub struct Watt(watt: &WattInputs) {
        ae_offset: [u32] = watt.ae_offset,
        energy_grid: [f64] = watt.energy_grid,
        ab: [f64] = interleave(2, &[(0, &watt.a), (1, &watt.b)]),
    }
}

kernel_tables! {
    /// Unresolved-resonance probability tables ([`UrrInputs`] has the layout).
    pub struct ProbabilityTables(urr: &UrrInputs) {
        meta: [u32] = urr.meta,
        ae_offset: [u32] = urr.ae_offset,
        cdf_offset: [u32] = urr.cdf_offset,
        energy_grid: [f64] = urr.energy_grid,
        cdf: [f64] = urr.cdf,
        xs: [f64] = urr.xs,
        atom_density: [f64] = urr.atom_density,
    }
}

kernel_tables! {
    /// What the reaction-rate scores read besides [`Tallies`].
    pub struct ReactionRates(xs: &[f64], tallies: &TalliesPack) {
        // Macroscopic XS for `SCORE_PER_MT` lookups, flat
        // `[n_materials × n_score_mts × n_grid]`. Padded to a single
        // all-zero slot when no tally requires per-MT scoring (cubecl
        // rejects zero-length buffers).
        xs: [f64] = xs,
        // Per-tally ENDF MT for `SCORE_PER_MT` tallies (`0` otherwise),
        // length `n_tallies`. Inside the URR window the smooth
        // `xs` value loses the per-collision resonance
        // self-shielding the transport step sampled, biasing capture
        // high. When `urr_fired` and this MT is 102 (n,gamma) the kernel
        // corrects the smooth value by `urr_capture_delta`, what the bands
        // the step sampled moved the material's capture by; for MT 27
        // (absorption) it scores `sigma_a + sigma_f` (the already-
        // perturbed absorption macro). The CPU twin has no URR block, so
        // `urr_fired` is always false there and the substitution is a
        // no-op (matched-stream bit-equivalence preserved).
        mt: [u32] = tallies.score_mt,
        // Per-tally `urr_stream_key` of a specific nuclide's entry, `0` for a
        // whole-material entry (`TalliesPack::score_urr_key`). A nuclide entry
        // adds the change its own sampled band made to its MT, from
        // `urr_nuclide_score_delta`, instead of taking the material's macro.
        urr_key: [u32] = tallies.score_urr_key,
    }
}

kernel_tables! {
    /// Photons made promptly in collisions ([`CoupledPhotonInputs`] has the layout).
    pub struct PhotonProduction(coupled: &CoupledPhotonInputs) {
        enabled: [u32] = coupled.coupled_enabled,
        total: [f64] = coupled.photon_prod,
        rxn_xs: [f64] = coupled.rxn_xs,
        rxn_idx: [u32] = coupled.prod_rxn_idx,
        channel_key: [u32] = coupled.prod_channel_key,
        yield_grid: [f64] = coupled.prod_yield_grid,
        eout_kind: [u32] = coupled.prod_eout_kind,
        line_energy: [f64] = coupled.prod_line_energy,
        primary_flag: [i32] = coupled.prod_primary_flag,
        awr: [f64] = coupled.prod_awr,
        dist_slot: [u32] = coupled.prod_dist_slot,
        n_products: [u32] = coupled.n_product_per_material,
        product_base: [u32] = coupled.prod_base_per_material,
        total_base: [u32] = coupled.pp_base_per_material,
    }
}

kernel_tables! {
    /// Tabulated energies of the photons made in collisions.
    pub struct PhotonSpectra(coupled: &CoupledPhotonInputs) {
        ae_offset: [u32] = coupled.ct_ae_offset,
        x_offset: [u32] = coupled.ct_x_offset,
        energy_grid: [f64] = coupled.ct_energy_grid,
        n_x: [u32] = coupled.ct_n_x,
        x: [f64] = coupled.ct_x,
        cdf: [f64] = coupled.ct_cdf,
        p: [f64] = coupled.ct_p,
        interp: [u32] = coupled.ct_interp,
        n_discrete: [u32] = coupled.ct_n_discrete,
        n_eout: [u32] = coupled.ct_n_eout,
        hist: [u32] = coupled.ct_hist,
    }
}

kernel_tables! {
    /// Decay photons made in collisions, the one-step (N1S) method
    /// ([`DecayPhotonInputs`] has the layout).
    pub struct DecayProduction(decay: &DecayPhotonInputs) {
        enabled: [u32] = decay.decay_enabled,
        photon_prod: [f64] = decay.photon_prod,
        ch_xs: [f64] = decay.ch_xs,
        ch_parent_id: [u32] = decay.ch_parent_id,
        ch_channel_key: [u32] = decay.ch_channel_key,
        ch_e_meta: [u32] = decay.ch_e_meta,
        ch_energies: [f64] = decay.ch_energies,
        ch_intensity_cdf: [f64] = decay.ch_intensity_cdf,
        meta: [u32] = decay.meta,
    }
}

/// The device particle bank (`crate::common::particle_bank` has the layout),
/// with the source index of each record beside it.
#[derive(CubeType, CubeLaunch)]
pub struct Bank {
    // Device particle bank (append-only SoA, see common::particle_bank). The
    // emission site inlines the atomic fetch-add slot-reservation + record
    // write; `count` / `overflow` are single-element u64 atomics.
    pub f64s: Box<[f64]>,
    pub u32s: Box<[u32]>,
    pub count: Box<[Atomic<u64>]>,
    pub overflow: Box<[Atomic<u64>]>,
    pub source_idx: Box<[u32]>,
}

/// Lay equally long `columns` out as the `[rows x stride]` table a kernel
/// binds as one buffer, each at its column's offset; a column not given stays
/// zero. One buffer for several arrays keeps the kernel within the descriptor
/// limit.
fn interleave<T: bytemuck::Pod>(stride: u32, columns: &[(u32, &[T])]) -> Vec<T> {
    let stride = stride as usize;
    let mut table = vec![T::zeroed(); columns[0].1.len() * stride];
    for &(column, values) in columns {
        assert_eq!(values.len(), columns[0].1.len(), "columns of one table");
        for (row, &value) in table.chunks_exact_mut(stride).zip(values) {
            row[column as usize] = value;
        }
    }
    table
}

/// The kernel's per-material scalars.
fn pack_material_scalars(inputs: &TransportInputs) -> Vec<f64> {
    interleave(
        MAT_F64_COLS,
        &[
            (COL_TARGET_MASS, &inputs.target_mass_per_material),
            (COL_TEMPERATURE_K, &inputs.temperature_k_per_material),
            (COL_FISSION_A, &inputs.fission_a_per_material),
            (COL_FISSION_B, &inputs.fission_b_per_material),
        ],
    )
}

/// The kernel's per-reaction kinds and table lengths.
fn pack_slot_counts(inputs: &TransportInputs) -> Vec<u32> {
    interleave(
        MT_SLOT_U32_COLS,
        &[
            (COL_EOUT_KIND, &inputs.eout.kind),
            (COL_EOUT_N_ENERGIES, &inputs.eout.n_energies),
            (COL_CORR_N_ENERGIES, &inputs.corr.n_energies),
            (COL_CORR_N_COMPONENTS, &inputs.corr.n_components),
            (COL_SCATTER_IN_CM, &inputs.scatter_in_cm_per_mt),
            (COL_KM_N_ENERGIES, &inputs.km.n_energies),
            (COL_EVAP_N_ENERGIES, &inputs.evap.n_energies),
            (COL_EVAP_N_COMPONENTS, &inputs.evap.n_components),
            (COL_NBPS_N_BODIES, &inputs.nbps.n_bodies),
            (COL_MAXWELL_N_ENERGIES, &inputs.maxwell.n_energies),
            (COL_WATT_N_ENERGIES, &inputs.watt.n_energies),
        ],
    )
}

/// The kernel's per-reaction scalars. Evaporation's restriction energy is not
/// one: it depends on the incident energy.
fn pack_slot_scalars(inputs: &TransportInputs) -> Vec<f64> {
    interleave(
        MT_SLOT_F64_COLS,
        &[
            (COL_MAXWELL_U, &inputs.maxwell.u),
            (COL_WATT_U, &inputs.watt.u),
            (COL_NBPS_TOTAL_MASS, &inputs.nbps.total_mass),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_places_each_column_and_leaves_the_rest_zero() {
        let table = interleave(3, &[(2, &[1.0, 2.0]), (0, &[10.0, 20.0])]);
        assert_eq!(table, [10.0, 0.0, 1.0, 20.0, 0.0, 2.0]);
    }
}
