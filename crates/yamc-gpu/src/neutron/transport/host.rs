//! Launching the neutron transport kernel: check the inputs, upload them,
//! dispatch the histories, read the result back. The kernel itself is
//! `super::kernel`.

use cubecl::prelude::*;

// The packed tables' column layout, the kernel's launcher and its descriptor
// count come from the parent, which this driver is one half of.
use super::kernel::{BANK_SLOTS_PER_STEP, PAUSED_LAYOUT};
use super::shared::validate_transport_inputs;
use super::*;
use crate::common::dispatch_slices::{Relay, NEUTRON_SLICE};
use crate::common::launch::{
    check_surface_map, device_tables, idle_client, Buffer, Dispatches, GeometryBuffers,
    LaunchResult, OutputBuffers, TallyBuffers,
};
use crate::common::particle_bank::{count_nxn_spills, BANK_F64_STRIDE, BANK_U32_STRIDE};
use crate::common::tallies::TallyVarianceMode;
use crate::neutron::variance_reduction::VR_WW_ON;
use crate::Client;

const WORKGROUP_SIZE: u32 = 64;

/// Transport `inputs`' particles through the kernel, scoring into `tallies`.
///
/// `VarianceReductionInputs::off`, `CoupledPhotonInputs::coupled_off`,
/// `DecayPhotonInputs::decay_off` and `FissionBankInputs::off` each leave the
/// transport byte-identical to a run without them; at most one of `coupled` and
/// `decay` may be on. `xs_score_per_mt` holds the cross sections of the
/// reaction-rate scores and is empty when there are none.
///
/// `bank_capacity` is how many particles the device bank takes. Photons made in
/// collisions, fission progeny and any (n,xn) secondary that overflows a
/// thread's own stack share it, so every neutron run needs some.
#[allow(clippy::too_many_arguments)]
pub fn run_multi_cell_transport(
    ctx: &GpuContext,
    inputs: &TransportInputs,
    tallies: &TalliesPack,
    xs_score_per_mt: &[f64],
    vr: &VarianceReductionInputs,
    coupled: &CoupledPhotonInputs,
    decay: &DecayPhotonInputs,
    fission_bank: &FissionBankInputs,
    bank_capacity: usize,
    max_steps: u32,
    variance: TallyVarianceMode,
) -> MultiCellResult {
    // Serialize multi-cell GPU dispatches during this crate's own test runs.
    // All `GpuContext::new()` calls share one cached device, so several heavy
    // multi-cell launches issued concurrently by parallel test threads can
    // contend on it and read back empty results (mean steps = 0).
    #[cfg(test)]
    let _gpu_dispatch_guard = {
        static GPU_DISPATCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        GPU_DISPATCH_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    };

    validate_transport_inputs(inputs, tallies);
    check_surface_map(tallies, inputs.geometry.surface_types.len());
    let n = inputs.seeds.len();
    let client = &idle_client(
        ctx,
        "multi_cell_transport_kernel",
        KERNEL_STORAGE_BUFFER_COUNT,
    );
    let geometry = GeometryBuffers::new(client, &inputs.geometry);
    let tally = TallyBuffers::upload(client, tallies);
    let tables = NeutronTables::upload(
        client,
        inputs,
        tallies,
        xs_score_per_mt,
        vr,
        coupled,
        decay,
        fission_bank,
    );
    let out = OutputBuffers::new(client, n, tallies, max_steps, variance);
    let resumable = vr.params[VR_WW_ON] != 0.0;
    // Under weight windows a history's split copies bank for themselves, with
    // no bound per source neutron worth allocating. There the histories pause
    // when the bank is nearly full and it is emptied between dispatches, so it
    // need only hold what the threads bank from one dispatch to the next.
    let drains = resumable
        && (coupled.coupled_enabled[0] != 0
            || decay.decay_enabled[0] != 0
            || fission_bank.enabled[0] != 0);
    let bank_reserve = if drains {
        Relay::new(n).threads() * BANK_SLOTS_PER_STEP as usize
    } else {
        0
    };
    let mut bank = BankBuffers::new(client, bank_capacity.max(2 * bank_reserve));
    let mut banked = Banked::default();

    let mut dispatches = Dispatches::new(client, &NEUTRON_SLICE, &PAUSED_LAYOUT, n, resumable);
    while let Some(dispatch) = dispatches.next() {
        launch!(
                    multi_cell_transport_kernel,
                    client,
                    dispatch.groups(WORKGROUP_SIZE),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    [tables.seeds,
        dispatch.range,
        tables.energies,
        tables.positions,
        tables.directions,
        tables.weights,
        geometry.cell_aabbs,
        geometry.cell_to_material,
        geometry.bvh_aabbs,
        geometry.bvh_meta,
        geometry.bvh_prim_indices,
        geometry.bvh_unbounded,
        geometry.surface_types,
        geometry.surface_params,
        geometry.surface_boundaries,
        geometry.region_program,
        geometry.cell_surfaces,
        tables.log_energy_grid,
        tables.coarse_log_energy_grid,
        tables.coarse_meta,
        tables.fine_log_energy_grid,
        tables.fine_meta,
        tables.xs_elastic_per_material,
        tables.xs_absorption_per_material,
        tables.xs_inelastic_per_material,
        tables.xs_fission_per_material,
        tables.nu_bar_per_material,
        tables.beta_delayed_per_material,
        tables.fission_eout_kind_per_material,
        tables.fission_eout_n_energies_per_material,
        tables.fission_eout_ae_offset,
        tables.fission_eout_energy_grid_per_material,
        tables.fission_eout_n_x_per_material,
        tables.fission_eout_x_offset,
        tables.fission_eout_x_per_material,
        tables.fission_eout_cdf_per_material,
        tables.fission_eout_p_per_material,
        tables.fission_eout_interp_per_material,
        tables.mat_f64_meta,
        tables.xs_inelastic_per_mt_sparse,
        tables.q_inelastic_per_mt,
        tables.yield_per_mt_sparse,
        tables.permt_meta,
        tables.angle_n_energies,
        tables.angle_ae_offset,
        tables.angle_energy_grid,
        tables.angle_n_mu,
        tables.angle_mu_offset,
        tables.angle_mu,
        tables.angle_cdf,
        tables.angle_pdf,
        tables.angle_interp,
        tables.mt_slot_u32_meta,
        tables.eout_ae_offset,
        tables.eout_energy_grid,
        tables.eout_n_x,
        tables.eout_x_offset,
        tables.eout_x,
        tables.eout_cdf,
        tables.eout_histogram_interp,
        tables.eout_p,
        tables.eout_interp,
        tables.eout_n_discrete,
        tables.corr_ae_offset,
        tables.corr_energy_grid,
        tables.corr_n_x,
        tables.corr_x_offset,
        tables.corr_x,
        tables.corr_cdf,
        tables.corr_p,
        tables.corr_interp,
        tables.corr_n_discrete,
        tables.corr_n_mu,
        tables.corr_mu_offset,
        tables.corr_mu,
        tables.corr_mu_cdf,
        tables.corr_mu_pdf,
        tables.corr_mu_interp,
        tables.elastic_angle_n_energies,
        tables.elastic_angle_ae_offset,
        tables.elastic_angle_energy_grid,
        tables.elastic_angle_n_mu,
        tables.elastic_angle_mu_offset,
        tables.elastic_angle_mu,
        tables.elastic_angle_cdf,
        tables.elastic_angle_pdf,
        tables.elastic_angle_interp,
        tables.km_ae_offset,
        tables.km_energy_grid,
        tables.km_interp,
        tables.km_n_discrete,
        tables.km_n_x,
        tables.km_x_offset,
        tables.km_x,
        tables.km_p,
        tables.km_c,
        tables.km_r,
        tables.km_a,
        tables.evap_ae_offset,
        tables.evap_theta_offset,
        tables.evap_energy_grid,
        tables.evap_theta,
        tables.evap_u,
        tables.maxwell_ae_offset,
        tables.maxwell_energy_grid,
        tables.maxwell_theta,
        tables.watt_ae_offset,
        tables.watt_energy_grid,
        tables.watt_ab,
        tables.mt_slot_f64_meta,
        tables.urr_meta,
        tables.urr_ae_offset,
        tables.urr_cdf_offset,
        tables.urr_energy_grid,
        tables.urr_cdf,
        tables.urr_xs,
        tables.urr_atom_density,
        tally.score_kinds,
        tally.cell_to_bin,
        tally.n_cells,
        tally.edges_offsets,
        tally.n_bins,
        tally.log_edges,
        tally.out_offsets,
        tally.score_data,
        tables.xs_score_per_mt,
        tally.fixed_point_scales,
        tally.is_collision,
        tables.tally_score_mt,
        tables.tally_score_urr_key,
        tally.n_mesh,
        tally.mesh_kind,
        tally.mesh_params_offsets,
        tally.mesh_params,
        tally.efunc_offsets,
        tally.efunc_params,
        tally.surface_to_bin,
        tables.vr_params,
        tables.free_gas_threshold,
        tables.coupled_enabled,
        tables.photon_prod,
        tables.photon_rxn_xs,
        tables.photon_prod_rxn_idx,
        tables.photon_prod_channel_key,
        tables.photon_prod_yield_grid,
        tables.photon_prod_eout_kind,
        tables.photon_prod_line_energy,
        tables.photon_prod_primary_flag,
        tables.photon_prod_awr,
        tables.photon_prod_dist_slot,
        tables.photon_pa_n_energies,
        tables.photon_pa_ae_offset,
        tables.photon_pa_mu_offset,
        tables.photon_pa_energy_grid,
        tables.photon_pa_n_mu,
        tables.photon_pa_mu,
        tables.photon_pa_cdf,
        tables.photon_pa_pdf,
        tables.photon_pa_interp,
        tables.photon_ct_ae_offset,
        tables.photon_ct_x_offset,
        tables.photon_ct_energy_grid,
        tables.photon_ct_n_x,
        tables.photon_ct_x,
        tables.photon_ct_cdf,
        tables.photon_ct_p,
        tables.photon_ct_interp,
        tables.photon_ct_n_discrete,
        tables.photon_ct_n_eout,
        tables.photon_ct_hist,
        tables.photon_n_product_per_material,
        tables.photon_prod_base_per_material,
        tables.photon_pp_base_per_material,
        tables.decay_enabled,
        tables.decay_photon_prod,
        tables.decay_ch_xs,
        tables.decay_ch_parent_id,
        tables.decay_ch_channel_key,
        tables.decay_ch_e_meta,
        tables.decay_ch_energies,
        tables.decay_ch_intensity_cdf,
        tables.decay_meta,
        tables.nuc_macro_total,
        tables.nuc_awr,
        tables.mat_nuclide_meta,
        tables.nuc_partial_xs,
        tables.sab_u32,
        tables.sab_f64,
        tables.sab_mu,
        tables.chi_slab_meta,
        tables.fission_channel_xs,
        tables.nuc_fission_yield,
        tables.fission_bank_enabled,
        bank.f64s,
        bank.u32s,
        bank.count,
        bank.overflow,
        out.alive,
        out.n_steps,
        out.final_energy,
        out.tally_out,
        out.hist_total,
        out.spill_bin,
        out.spill_val,
        out.source_idx,
        out.src_acc,
        bank.source_idx,
        out.lost_count,
        out.lost_f64,
        dispatches.paused.f64s,
        dispatches.paused.u32s];
                    max_steps,
                    variance.per_history(),
                    out.spill_cap,
                    variance.per_source(),
                    variance.total_bins(),
                    variance.mesh_direct(),
                    tallies.has_surface_tallies(),
                    resumable,
                );
        dispatches.finish(&dispatch);
        // Half way to the fill at which the histories pause.
        if drains && 2 * bank.live(client) > bank.capacity - bank_reserve {
            bank.read(client, variance, &mut banked);
            bank.empty(client);
        }
    }
    bank.read(client, variance, &mut banked);

    let LaunchResult {
        alive,
        n_steps,
        final_energies,
        tally_outputs,
        tally_sum_sq,
        hist_tally_total,
        src_acc,
        lost,
    } = out.read(client, tallies, variance);
    MultiCellResult {
        alive,
        n_steps,
        final_energies,
        tally_outputs,
        tally_sum_sq,
        hist_tally_total,
        src_acc,
        bank_source_idx: banked.source_idx,
        n_bins_per_tally: tallies.n_bins_per_tally.clone(),
        n_cells: inputs.geometry.n_cells(),
        // A banked photon's `gen` is its parent nuclide, so this reads it from
        // the neutron records alone.
        n_spilled_secondaries: count_nxn_spills(&banked.particles.bank_u32, banked.particles.count),
        photon_bank: banked.particles,
        lost,
        // CPU-mirror diagnostics only; the kernel does not report stack depth.
        max_pend_depth: 0,
        pend_depth_hist: Vec::new(),
    }
}

device_tables! {
    /// What the neutron kernel reads besides the geometry and the tallies both
    /// kernels take, each under its name in the kernel's signature.
    struct NeutronTables(
        inputs: &TransportInputs,
        tallies: &TalliesPack,
        xs_score_per_mt: &[f64],
        vr: &VarianceReductionInputs,
        coupled: &CoupledPhotonInputs,
        decay: &DecayPhotonInputs,
        fission_bank: &FissionBankInputs,
    ) {
        seeds: inputs.seeds,
        energies: inputs.energies,
        positions: inputs.positions,
        directions: inputs.directions,
        weights: inputs.weights,
        log_energy_grid: inputs.log_energy_grid,
        coarse_log_energy_grid: inputs.coarse_log_energy_grid,
        coarse_meta: inputs.coarse_meta,
        fine_log_energy_grid: inputs.fine_log_energy_grid,
        fine_meta: inputs.fine_meta,
        xs_elastic_per_material: inputs.xs_elastic_per_material,
        xs_absorption_per_material: inputs.xs_absorption_per_material,
        xs_inelastic_per_material: inputs.xs_inelastic_per_material,
        xs_fission_per_material: inputs.xs_fission_per_material,
        nu_bar_per_material: inputs.nu_bar_per_material,
        beta_delayed_per_material: inputs.beta_delayed_per_material,
        fission_eout_kind_per_material: inputs.fission_eout.kind,
        fission_eout_n_energies_per_material: inputs.fission_eout.n_energies,
        fission_eout_ae_offset: inputs.fission_eout.ae_offset,
        fission_eout_energy_grid_per_material: inputs.fission_eout.energy_grid,
        fission_eout_n_x_per_material: inputs.fission_eout.n_x,
        fission_eout_x_offset: inputs.fission_eout.x_offset,
        fission_eout_x_per_material: inputs.fission_eout.x,
        fission_eout_cdf_per_material: inputs.fission_eout.cdf,
        fission_eout_p_per_material: inputs.fission_eout.p,
        fission_eout_interp_per_material: inputs.fission_eout.interp,
        mat_f64_meta: pack_material_scalars(inputs),
        xs_inelastic_per_mt_sparse: inputs.xs_inelastic_per_mt_sparse,
        q_inelastic_per_mt: inputs.q_inelastic_per_mt,
        yield_per_mt_sparse: inputs.yield_per_mt_sparse,
        permt_meta: inputs.permt_meta,
        angle_n_energies: inputs.angle.n_energies,
        angle_ae_offset: inputs.angle.ae_offset,
        angle_energy_grid: inputs.angle.energy_grid,
        angle_n_mu: inputs.angle.n_mu,
        angle_mu_offset: inputs.angle.mu_offset,
        angle_mu: inputs.angle.mu,
        angle_cdf: inputs.angle.cdf,
        angle_pdf: inputs.angle.pdf,
        angle_interp: inputs.angle.interp,
        mt_slot_u32_meta: pack_slot_counts(inputs),
        eout_ae_offset: inputs.eout.ae_offset,
        eout_energy_grid: inputs.eout.energy_grid,
        eout_n_x: inputs.eout.n_x,
        eout_x_offset: inputs.eout.x_offset,
        eout_x: inputs.eout.x,
        eout_cdf: inputs.eout.cdf,
        eout_histogram_interp: inputs.eout.histogram_interp,
        eout_p: inputs.eout.p,
        eout_interp: inputs.eout.interp,
        eout_n_discrete: inputs.eout.n_discrete,
        corr_ae_offset: inputs.corr.ae_offset,
        corr_energy_grid: inputs.corr.energy_grid,
        corr_n_x: inputs.corr.n_x,
        corr_x_offset: inputs.corr.x_offset,
        corr_x: inputs.corr.x,
        corr_cdf: inputs.corr.cdf,
        corr_p: inputs.corr.p,
        corr_interp: inputs.corr.interp,
        corr_n_discrete: inputs.corr.n_discrete,
        corr_n_mu: inputs.corr.n_mu,
        corr_mu_offset: inputs.corr.mu_offset,
        corr_mu: inputs.corr.mu,
        corr_mu_cdf: inputs.corr.mu_cdf,
        corr_mu_pdf: inputs.corr.mu_pdf,
        corr_mu_interp: inputs.corr.mu_interp,
        elastic_angle_n_energies: inputs.elastic_angle.n_energies,
        elastic_angle_ae_offset: inputs.elastic_angle.ae_offset,
        elastic_angle_energy_grid: inputs.elastic_angle.energy_grid,
        elastic_angle_n_mu: inputs.elastic_angle.n_mu,
        elastic_angle_mu_offset: inputs.elastic_angle.mu_offset,
        elastic_angle_mu: inputs.elastic_angle.mu,
        elastic_angle_cdf: inputs.elastic_angle.cdf,
        elastic_angle_pdf: inputs.elastic_angle.pdf,
        elastic_angle_interp: inputs.elastic_angle.interp,
        km_ae_offset: inputs.km.ae_offset,
        km_energy_grid: inputs.km.energy_grid,
        km_interp: inputs.km.interp,
        km_n_discrete: inputs.km.n_discrete,
        km_n_x: inputs.km.n_x,
        km_x_offset: inputs.km.x_offset,
        km_x: inputs.km.x,
        km_p: inputs.km.p,
        km_c: inputs.km.c,
        km_r: inputs.km.r,
        km_a: inputs.km.a,
        evap_ae_offset: inputs.evap.ae_offset,
        evap_theta_offset: inputs.evap.theta_offset,
        evap_energy_grid: inputs.evap.energy_grid,
        evap_theta: inputs.evap.theta,
        evap_u: inputs.evap.u,
        maxwell_ae_offset: inputs.maxwell.ae_offset,
        maxwell_energy_grid: inputs.maxwell.energy_grid,
        maxwell_theta: inputs.maxwell.theta,
        watt_ae_offset: inputs.watt.ae_offset,
        watt_energy_grid: inputs.watt.energy_grid,
        watt_ab: interleave(2, &[(0, &inputs.watt.a), (1, &inputs.watt.b)]),
        mt_slot_f64_meta: pack_slot_scalars(inputs),
        urr_meta: inputs.urr.meta,
        urr_ae_offset: inputs.urr.ae_offset,
        urr_cdf_offset: inputs.urr.cdf_offset,
        urr_energy_grid: inputs.urr.energy_grid,
        urr_cdf: inputs.urr.cdf,
        urr_xs: inputs.urr.xs,
        urr_atom_density: inputs.urr.atom_density,
        xs_score_per_mt: xs_score_per_mt,
        tally_score_mt: tallies.score_mt,
        tally_score_urr_key: tallies.score_urr_key,
        vr_params: vr.params,
        free_gas_threshold: [inputs.free_gas_threshold],
        coupled_enabled: coupled.coupled_enabled,
        photon_prod: coupled.photon_prod,
        photon_rxn_xs: coupled.rxn_xs,
        photon_prod_rxn_idx: coupled.prod_rxn_idx,
        photon_prod_channel_key: coupled.prod_channel_key,
        photon_prod_yield_grid: coupled.prod_yield_grid,
        photon_prod_eout_kind: coupled.prod_eout_kind,
        photon_prod_line_energy: coupled.prod_line_energy,
        photon_prod_primary_flag: coupled.prod_primary_flag,
        photon_prod_awr: coupled.prod_awr,
        photon_prod_dist_slot: coupled.prod_dist_slot,
        photon_pa_n_energies: coupled.pa_n_energies,
        photon_pa_ae_offset: coupled.pa_ae_offset,
        photon_pa_mu_offset: coupled.pa_mu_offset,
        photon_pa_energy_grid: coupled.pa_energy_grid,
        photon_pa_n_mu: coupled.pa_n_mu,
        photon_pa_mu: coupled.pa_mu,
        photon_pa_cdf: coupled.pa_cdf,
        photon_pa_pdf: coupled.pa_pdf,
        photon_pa_interp: coupled.pa_interp,
        photon_ct_ae_offset: coupled.ct_ae_offset,
        photon_ct_x_offset: coupled.ct_x_offset,
        photon_ct_energy_grid: coupled.ct_energy_grid,
        photon_ct_n_x: coupled.ct_n_x,
        photon_ct_x: coupled.ct_x,
        photon_ct_cdf: coupled.ct_cdf,
        photon_ct_p: coupled.ct_p,
        photon_ct_interp: coupled.ct_interp,
        photon_ct_n_discrete: coupled.ct_n_discrete,
        photon_ct_n_eout: coupled.ct_n_eout,
        photon_ct_hist: coupled.ct_hist,
        photon_n_product_per_material: coupled.n_product_per_material,
        photon_prod_base_per_material: coupled.prod_base_per_material,
        photon_pp_base_per_material: coupled.pp_base_per_material,
        decay_enabled: decay.decay_enabled,
        decay_photon_prod: decay.photon_prod,
        decay_ch_xs: decay.ch_xs,
        decay_ch_parent_id: decay.ch_parent_id,
        decay_ch_channel_key: decay.ch_channel_key,
        decay_ch_e_meta: decay.ch_e_meta,
        decay_ch_energies: decay.ch_energies,
        decay_ch_intensity_cdf: decay.ch_intensity_cdf,
        decay_meta: decay.meta,
        nuc_macro_total: inputs.nuclide_select.nuc_macro_total,
        nuc_awr: inputs.nuclide_select.nuc_awr,
        mat_nuclide_meta: inputs.nuclide_select.mat_nuclide_meta,
        nuc_partial_xs: inputs.nuclide_select.nuc_partial_xs,
        sab_u32: inputs.nuclide_select.thermal.sab_u32,
        sab_f64: inputs.nuclide_select.thermal.sab_f64,
        sab_mu: inputs.nuclide_select.thermal.sab_mu,
        chi_slab_meta: inputs.nuclide_select.chi_slab_meta,
        fission_channel_xs: inputs.nuclide_select.fission_channel_xs,
        nuc_fission_yield: inputs.nuclide_select.nuc_fission_yield,
        fission_bank_enabled: fission_bank.enabled,
    }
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

/// The device particle bank (`crate::common::particle_bank` has the layout),
/// with the source index of each record beside it.
struct BankBuffers {
    f64s: Buffer,
    u32s: Buffer,
    source_idx: Buffer,
    count: Buffer,
    overflow: Buffer,
    capacity: usize,
}

/// What the bank held each time it was emptied, and the source index of each
/// record, which only the per-source modes keep.
#[derive(Default)]
struct Banked {
    particles: PhotonBankResult,
    source_idx: Vec<u32>,
}

impl BankBuffers {
    fn new(client: &Client, capacity: usize) -> Self {
        let capacity = capacity.max(1);
        BankBuffers {
            f64s: Buffer::zeroed::<f64>(client, capacity * BANK_F64_STRIDE),
            u32s: Buffer::zeroed::<u32>(client, capacity * BANK_U32_STRIDE),
            source_idx: Buffer::zeroed::<u32>(client, capacity),
            count: Buffer::zeroed::<u64>(client, 1),
            overflow: Buffer::zeroed::<u64>(client, 1),
            capacity,
        }
    }

    fn live(&self, client: &Client) -> usize {
        self.count.read::<u64>(client)[0] as usize
    }

    fn empty(&mut self, client: &Client) {
        self.count = Buffer::zeroed::<u64>(client, 1);
    }

    /// Append what the bank holds to `banked`, and count what did not fit.
    ///
    /// The records are only fetched when something was banked: copying the
    /// whole capacity back every launch would cost more than the spill it is
    /// there to catch.
    fn read(&self, client: &Client, variance: TallyVarianceMode, banked: &mut Banked) {
        // Every reservation is counted, the ones past the end too.
        let live = self.live(client).min(self.capacity);
        banked.particles.overflow += self.overflow.read::<u64>(client)[0];
        if live == 0 {
            return;
        }
        let particles = &mut banked.particles;
        particles
            .bank_f64
            .extend_from_slice(&self.f64s.read(client)[..live * BANK_F64_STRIDE]);
        particles
            .bank_u32
            .extend_from_slice(&self.u32s.read(client)[..live * BANK_U32_STRIDE]);
        particles.count += live as u64;
        if variance.uses_src_acc() {
            banked
                .source_idx
                .extend_from_slice(&self.source_idx.read(client)[..live]);
        }
    }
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
