//! GPU host driver: pack the input buffers, launch the cubecl
//! kernel, read back the result. The kernel itself lives in the
//! parent `mod.rs` (the `#[cube]` macro generates the
//! `multi_cell_transport_kernel` launcher there); this submodule
//! holds the host-side dispatch logic and its small helper
//! `sum_bins`.

use cubecl::prelude::*;

// Glob-import the parent so layout constants (`COL_*`, `MT_SLOT_*`,
// `MAT_F64_COLS`, `KERNEL_STORAGE_BUFFER_COUNT`, `MAX_*`), the
// cubecl-generated `multi_cell_transport_kernel` launcher, and the
// shared `unpack_tally_outputs` helper are in scope. The full
// explicit list would be ~40 imports; the glob matches the close
// coupling between the host driver and the kernel it launches.
use super::kernel::{BANK_SLOTS_PER_STEP, PAUSE_F64S, PAUSE_U32S};
use super::shared::validate_transport_inputs;
use super::*;
use crate::common::geometry::bvh_cell_finding::build_and_flatten_bvh;
use crate::common::tallies::TallyVarianceMode;

/// Run the multi-cell multi-step transport kernel over `inputs`, scoring into
/// `tallies`. The struct is unpacked here, once: the kernel binds every array as
/// its own storage buffer.
#[allow(clippy::too_many_arguments)]
pub fn run_multi_cell_transport(
    ctx: &GpuContext,
    inputs: &TransportInputs,
    tallies: &TalliesPack,
    xs_score_per_mt: &[f64],
    // Survival biasing and weight windows. Pass `VarianceReductionInputs::off()`
    // (both gate flags 0.0) to keep the neutron transport byte-identical to
    // the analog kernel; `VarianceReductionInputs::survival(..)` enables
    // implicit capture (never terminate on capture, discount weight by the
    // scatter+fission fraction), and `.with_weight_windows(..)` windows
    // checked at collisions.
    vr: &VarianceReductionInputs,
    // Coupled neutron->photon production (S4b). Pass
    // `CoupledPhotonInputs::coupled_off(n_materials, n_grid)` to keep the
    // neutron path byte-identical to a neutron-only run; pass
    // `CoupledPhotonInputs::from_materials(..)` (gate flag 1) to emit secondary
    // photons into the device bank. `photon_bank_capacity` slots are allocated
    // for the bank (ignored / size-1 when coupled-off).
    coupled: &CoupledPhotonInputs,
    // N1S decay-photon production. Pass `DecayPhotonInputs::decay_off(..)` (gate
    // 0) to keep the neutron path byte-identical; pass
    // `DecayPhotonInputs::from_materials(..)` (gate 1) to emit decay photons
    // into the device bank. Mutually exclusive with `coupled` (at most one gate
    // is 1).
    decay: &DecayPhotonInputs,
    // Device fission bank. Pass `FissionBankInputs::off()` (gate 0)
    // to keep the fission branch on the `weight *= nu_bar` + cap
    // terminator; pass
    // `FissionBankInputs::on()` (gate 1) to branch the fission chain into the
    // device bank. When on, `photon_bank_capacity` slots back the SHARED bank
    // that also serves coupled photons.
    fission_bank: &FissionBankInputs,
    photon_bank_capacity: usize,
    max_steps: u32,
    // Tally variance accumulation mode. `PerStep` is the mean-only path;
    // `PerHistory` (non-fissile) flushes per-history sum + sum_sq into a
    // tripled `tally_out` (sum, then sum_sq in two words); `PerSource` (fissile) flushes per-history sums into
    // the per-source `src_acc` for cross-launch fission-progeny grouping.
    variance: TallyVarianceMode,
) -> MultiCellResult {
    // Serialize multi-cell GPU dispatches during this crate's own test runs.
    // All `GpuContext::new()` calls share one cached device, so several heavy
    // multi-cell launches issued concurrently by parallel test threads can
    // contend on it and read back empty results (mean steps = 0). One large
    // dispatch at a time keeps the suite reliable on GPU hosts. This guard is
    // compiled only under `cfg(test)` of this crate, so it has zero effect on
    // production runs or on downstream crates that call this function.
    #[cfg(test)]
    let _gpu_dispatch_guard = {
        static GPU_DISPATCH_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
        GPU_DISPATCH_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    };

    validate_transport_inputs(inputs, tallies);
    let n = inputs.seeds.len();
    let n_cells = inputs.cell_aabbs.len() / 6;
    // GPU descriptor-budget guard. The kernel binds
    // `KERNEL_STORAGE_BUFFER_COUNT` storage buffers in a single
    // descriptor set; if the host's adapter limit is below that,
    // bindings past the limit get silently aliased or zeroed --
    // tallies look fine but report wrong values. Panic loudly
    // here instead: the cost of a misleading-success failure
    // mode is much higher than a clear startup error.
    assert!(
        ctx.max_storage_buffers_per_stage >= KERNEL_STORAGE_BUFFER_COUNT,
        "GPU adapter supports {} storage buffers per stage, but \
         multi_cell_transport_kernel needs {}. Bindings past the \
         limit are silently aliased -- the kernel would produce \
         numerically-plausible but wrong tally results. Adapter: \
         {:?}",
        ctx.max_storage_buffers_per_stage,
        KERNEL_STORAGE_BUFFER_COUNT,
        ctx.adapter_info(),
    );

    let (bvh_aabbs, bvh_meta, bvh_prim_indices, bvh_unbounded) =
        build_and_flatten_bvh(&inputs.cell_aabbs);

    let client = ctx.client();
    // EXPERIMENT: start each launch from a fully-idle, cleaned client. The
    // shared cubecl client is a process-global singleton, so back-to-back
    // launches (test suite, or repeated model.simulate_transport('gpu'))
    // otherwise accumulate state that intermittently corrupts results.
    let _ = pollster::block_on(client.sync());
    let _ = client.memory_cleanup();
    let seeds_h = client.create_from_slice(bytemuck::cast_slice(&inputs.seeds));
    let energies_h = client.create_from_slice(bytemuck::cast_slice(&inputs.energies));
    let positions_h = client.create_from_slice(bytemuck::cast_slice(&inputs.positions));
    let dirs_h = client.create_from_slice(bytemuck::cast_slice(&inputs.directions));
    let weights_h = client.create_from_slice(bytemuck::cast_slice(&inputs.weights));
    let aabbs_h = client.create_from_slice(bytemuck::cast_slice(&inputs.cell_aabbs));
    let cell_mat_h = client.create_from_slice(bytemuck::cast_slice(&inputs.cell_to_material));
    // cubecl rejects zero-sized buffers; fall back to single-slot
    // padding when there are no nodes / unbounded prims. Kernel
    // guards on `n_bvh_nodes > 0` and `n_bvh_unbounded > 0` so the
    // padding is never read.
    let bvh_aabbs_data: &[f64] = if bvh_aabbs.is_empty() {
        &[0.0; 6]
    } else {
        &bvh_aabbs
    };
    let bvh_meta_data: &[u32] = if bvh_meta.is_empty() {
        &[0u32; 3]
    } else {
        &bvh_meta
    };
    let bvh_prim_data: &[u32] = if bvh_prim_indices.is_empty() {
        &[0u32]
    } else {
        &bvh_prim_indices
    };
    let bvh_unb_data: &[u32] = if bvh_unbounded.is_empty() {
        &[0u32]
    } else {
        &bvh_unbounded
    };
    let bvh_aabbs_h = client.create_from_slice(bytemuck::cast_slice(bvh_aabbs_data));
    let bvh_meta_h = client.create_from_slice(bytemuck::cast_slice(bvh_meta_data));
    let bvh_prim_h = client.create_from_slice(bytemuck::cast_slice(bvh_prim_data));
    let bvh_unb_h = client.create_from_slice(bytemuck::cast_slice(bvh_unb_data));
    let stypes_h = client.create_from_slice(bytemuck::cast_slice(&inputs.surface_types));
    let sparams_h = client.create_from_slice(bytemuck::cast_slice(&inputs.surface_params));
    let sboundaries_h = client.create_from_slice(bytemuck::cast_slice(&inputs.surface_boundaries));
    // cubecl rejects zero-sized buffers; a geometry with no cells has an
    // empty program. Pad a single sentinel u32 -- the kernel only reads
    // the program when `n_cells > 0`, so the padding is never touched.
    let region_program_data: &[u32] = if inputs.region_program.is_empty() {
        &[0u32]
    } else {
        &inputs.region_program
    };
    let region_program_h = client.create_from_slice(bytemuck::cast_slice(region_program_data));
    let cell_surfaces = crate::common::geometry::cell_surfaces::cell_surface_lists(
        region_program_data,
        inputs.cell_aabbs.len() / 6,
        inputs.surface_types.len(),
    );
    let cell_surfaces_h = client.create_from_slice(bytemuck::cast_slice(&cell_surfaces));
    let log_grid_h = client.create_from_slice(bytemuck::cast_slice(&inputs.log_energy_grid));
    let coarse_log_grid_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.coarse_log_energy_grid));
    let coarse_meta_h = client.create_from_slice(bytemuck::cast_slice(&inputs.coarse_meta));
    let fine_log_grid_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.fine_log_energy_grid));
    let fine_meta_h = client.create_from_slice(bytemuck::cast_slice(&inputs.fine_meta));
    let xs_e_h = client.create_from_slice(bytemuck::cast_slice(&inputs.xs_elastic_per_material));
    let xs_a_h = client.create_from_slice(bytemuck::cast_slice(&inputs.xs_absorption_per_material));
    let xs_i_h = client.create_from_slice(bytemuck::cast_slice(&inputs.xs_inelastic_per_material));
    let xs_i_mt_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.xs_inelastic_per_mt_sparse));
    let permt_meta_h = client.create_from_slice(bytemuck::cast_slice(&inputs.permt_meta));
    let xs_f_h = client.create_from_slice(bytemuck::cast_slice(&inputs.xs_fission_per_material));
    let nu_h = client.create_from_slice(bytemuck::cast_slice(&inputs.nu_bar_per_material));
    let beta_h = client.create_from_slice(bytemuck::cast_slice(&inputs.beta_delayed_per_material));
    let fission_eout_kind_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.fission_eout_kind_per_material));
    let fission_eout_nae_h = client.create_from_slice(bytemuck::cast_slice(
        &inputs.fission_eout_n_energies_per_material,
    ));
    let fission_eout_ae_off_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.fission_eout_ae_offset));
    // Tight CSR: for a model with no fissile material every
    // fission-eout data array is empty (zero ae-rows, zero points). wgpu
    // cannot allocate a zero-length storage buffer, so pad a single sentinel
    // element -- the kernel only reads these when
    // `fission_eout_n_energies > 0`, so the padding is never touched.
    let fission_eout_eg_pad: Vec<f64>;
    let fission_eout_eg_slice: &[f64] = if inputs.fission_eout_energy_grid_per_material.is_empty() {
        fission_eout_eg_pad = vec![0.0];
        &fission_eout_eg_pad
    } else {
        &inputs.fission_eout_energy_grid_per_material
    };
    let fission_eout_n_x_pad: Vec<u32>;
    let fission_eout_n_x_slice: &[u32] = if inputs.fission_eout_n_x_per_material.is_empty() {
        fission_eout_n_x_pad = vec![0u32];
        &fission_eout_n_x_pad
    } else {
        &inputs.fission_eout_n_x_per_material
    };
    let fission_eout_x_off_pad: Vec<u32>;
    let fission_eout_x_off_slice: &[u32] = if inputs.fission_eout_x_offset.is_empty() {
        fission_eout_x_off_pad = vec![0u32];
        &fission_eout_x_off_pad
    } else {
        &inputs.fission_eout_x_offset
    };
    let fission_eout_x_pad: Vec<f64>;
    let fission_eout_x_slice: &[f64] = if inputs.fission_eout_x_per_material.is_empty() {
        fission_eout_x_pad = vec![0.0];
        &fission_eout_x_pad
    } else {
        &inputs.fission_eout_x_per_material
    };
    let fission_eout_cdf_pad: Vec<f64>;
    let fission_eout_cdf_slice: &[f64] = if inputs.fission_eout_cdf_per_material.is_empty() {
        fission_eout_cdf_pad = vec![0.0];
        &fission_eout_cdf_pad
    } else {
        &inputs.fission_eout_cdf_per_material
    };
    let fission_eout_p_pad: Vec<f64>;
    let fission_eout_p_slice: &[f64] = if inputs.fission_eout_p_per_material.is_empty() {
        fission_eout_p_pad = vec![0.0];
        &fission_eout_p_pad
    } else {
        &inputs.fission_eout_p_per_material
    };
    let fission_eout_interp_pad: Vec<u32>;
    let fission_eout_interp_slice: &[u32] = if inputs.fission_eout_interp_per_material.is_empty() {
        fission_eout_interp_pad = vec![0u32];
        &fission_eout_interp_pad
    } else {
        &inputs.fission_eout_interp_per_material
    };
    let fission_eout_eg_h = client.create_from_slice(bytemuck::cast_slice(fission_eout_eg_slice));
    let fission_eout_n_x_h = client.create_from_slice(bytemuck::cast_slice(fission_eout_n_x_slice));
    let fission_eout_x_off_h =
        client.create_from_slice(bytemuck::cast_slice(fission_eout_x_off_slice));
    let fission_eout_x_h = client.create_from_slice(bytemuck::cast_slice(fission_eout_x_slice));
    let fission_eout_cdf_h = client.create_from_slice(bytemuck::cast_slice(fission_eout_cdf_slice));
    let fission_eout_p_h = client.create_from_slice(bytemuck::cast_slice(fission_eout_p_slice));
    let fission_eout_interp_h =
        client.create_from_slice(bytemuck::cast_slice(fission_eout_interp_slice));
    // Pack the per-material f64 scalars (target mass, temperature, Watt a, Watt
    // b) into a single `[n_mat × MAT_F64_COLS]` upload. Same packing motivation
    // as `mt_slot_u32_meta`: collapses what would otherwise be separate scalar
    // bindings into one. The URR-atom-density column (`COL_URR_ATOM_DENSITY`)
    // is left dead (URR atom density lives in its own per-slab
    // `urr_atom_density` binding); the stride stays 5 so the kernel's hardcoded
    // `mat_f64_meta.len() / 5` material count and the other columns' offsets
    // are untouched.
    let mat_f64_meta = pack_mat_f64_meta(
        &inputs.target_mass_per_material,
        &inputs.temperature_k_per_material,
        &inputs.fission_a_per_material,
        &inputs.fission_b_per_material,
    );
    let mat_f64_meta_h = client.create_from_slice(bytemuck::cast_slice(&mat_f64_meta));
    let q_inel_mt_h = client.create_from_slice(bytemuck::cast_slice(&inputs.q_inelastic_per_mt));
    let yield_mt_h = client.create_from_slice(bytemuck::cast_slice(&inputs.yield_per_mt_sparse));
    let ang_n_e_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_n_energies));
    let ang_ae_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_ae_offset));
    let ang_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_energy_grid));
    let ang_n_mu_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_n_mu));
    let ang_mu_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_mu_offset));
    let ang_mu_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_mu));
    let ang_cdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_cdf));
    let ang_pdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_pdf));
    let ang_interp_h = client.create_from_slice(bytemuck::cast_slice(&inputs.angle_interp));
    // Pack the 7 per-MT-slot u32 metadata buffers (eout_kind,
    // eout_n_energies, corr_n_energies, scatter_in_cm_per_mt,
    // km_n_energies, evap_n_energies, nbps_n_bodies) into a single
    // `[n_mat × MT_INELASTIC_COUNT × MT_SLOT_U32_COLS]` upload. The
    // kernel reads from this buffer at column offsets matching the
    // `COL_*` constants. Saves 6 storage-buffer descriptor bindings,
    // head-room the kernel needs for follow-on distribution samplers
    // (Watt-inelastic, Tabulated, URR) without tripping the
    // per-stage descriptor budget.
    let mt_slot_u32_meta = pack_mt_slot_u32_meta(
        &inputs.eout_kind,
        &inputs.eout_n_energies,
        &inputs.corr_n_energies,
        &inputs.corr_n_components,
        &inputs.scatter_in_cm_per_mt,
        &inputs.km_n_energies,
        &inputs.evap_n_energies,
        &inputs.evap_n_components,
        &inputs.nbps_n_bodies,
        &inputs.maxwell_n_energies,
        &inputs.watt_n_energies,
    );
    let mt_slot_meta_h = client.create_from_slice(bytemuck::cast_slice(&mt_slot_u32_meta));
    let eout_ae_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_ae_offset));
    let eout_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_energy_grid));
    let eout_n_x_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_n_x));
    let eout_x_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_x_offset));
    let eout_x_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_x));
    let eout_cdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_cdf));
    let eout_hist_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_histogram_interp));
    let eout_p_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_p));
    let eout_interp_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_interp));
    let eout_n_discrete_h = client.create_from_slice(bytemuck::cast_slice(&inputs.eout_n_discrete));
    let corr_ae_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_ae_offset));
    let corr_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_energy_grid));
    let corr_n_x_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_n_x));
    let corr_x_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_x_offset));
    let corr_x_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_x));
    let corr_cdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_cdf));
    let corr_p_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_p));
    let corr_interp_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_interp));
    let corr_n_discrete_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_n_discrete));
    let corr_n_mu_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_n_mu));
    let corr_mu_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_mu_offset));
    let corr_mu_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_mu));
    let corr_mu_cdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_mu_cdf));
    let corr_mu_pdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_mu_pdf));
    let corr_mu_interp_h = client.create_from_slice(bytemuck::cast_slice(&inputs.corr_mu_interp));
    let el_ae_h = client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_n_energies));
    let el_ae_off_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_ae_offset));
    let el_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_energy_grid));
    let el_n_mu_h = client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_n_mu));
    let el_mu_off_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_mu_offset));
    let el_mu_h = client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_mu));
    let el_cdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_cdf));
    let el_pdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_pdf));
    let el_interp_h = client.create_from_slice(bytemuck::cast_slice(&inputs.elastic_angle_interp));
    let km_ae_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_ae_offset));
    let km_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_energy_grid));
    let km_interp_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_interp));
    let km_n_disc_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_n_discrete));
    let km_n_x_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_n_x));
    let km_x_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_x_offset));
    let km_x_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_x));
    let km_p_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_p));
    let km_c_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_c));
    let km_r_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_r));
    let km_a_h = client.create_from_slice(bytemuck::cast_slice(&inputs.km_a));
    let evap_ae_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.evap_ae_offset));
    let evap_theta_off_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.evap_theta_offset));
    let evap_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.evap_energy_grid));
    let evap_theta_h = client.create_from_slice(bytemuck::cast_slice(&inputs.evap_theta));
    let evap_u_h = client.create_from_slice(bytemuck::cast_slice(&inputs.evap_u));
    let maxwell_ae_off_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.maxwell_ae_offset));
    let maxwell_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.maxwell_energy_grid));
    let maxwell_theta_h = client.create_from_slice(bytemuck::cast_slice(&inputs.maxwell_theta));
    let watt_ae_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.watt_ae_offset));
    let watt_eg_h = client.create_from_slice(bytemuck::cast_slice(&inputs.watt_energy_grid));
    // Pack the 3 per-MT-slot f64 scalars (maxwell_u, watt_u,
    // nbps_total_mass) into a single packed buffer of
    // stride MT_SLOT_F64_COLS. (evap_u is incident-energy dependent
    // and lives in its own per-grid buffer, created above.)
    // Saves 3 storage-buffer descriptor
    // bindings -- without this consolidation the kernel hits the
    // per-stage descriptor budget on some drivers (silent aliasing
    // past the limit corrupts adjacent buffers; caught by the
    // free-gas thermal regression test).
    let mt_slot_f64_meta =
        pack_mt_slot_f64_meta(&inputs.maxwell_u, &inputs.watt_u, &inputs.nbps_total_mass);
    let mt_slot_f64_h = client.create_from_slice(bytemuck::cast_slice(&mt_slot_f64_meta));
    // Interleave Watt's `a` and `b` parameters into a single stride-2 buffer to
    // keep one fewer storage-buffer descriptor binding. Element-parallel to the
    // tight `watt_energy_grid`:
    // `watt_ab[(watt_ae_offset[mat_slot] + i) * 2 + 0]` is a, `+ 1` is b. Same
    // ordering otherwise.
    let watt_ab = pack_watt_ab_interleaved(&inputs.watt_a, &inputs.watt_b);
    let watt_ab_h = client.create_from_slice(bytemuck::cast_slice(&watt_ab));
    let urr_meta_h = client.create_from_slice(bytemuck::cast_slice(&inputs.urr_meta));
    let urr_ae_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.urr_ae_offset));
    let urr_cdf_off_h = client.create_from_slice(bytemuck::cast_slice(&inputs.urr_cdf_offset));
    let urr_energy_grid_h = client.create_from_slice(bytemuck::cast_slice(&inputs.urr_energy_grid));
    let urr_cdf_h = client.create_from_slice(bytemuck::cast_slice(&inputs.urr_cdf));
    let urr_xs_h = client.create_from_slice(bytemuck::cast_slice(&inputs.urr_xs));
    let urr_atom_density_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.urr_atom_density));
    let tally_score_kinds_h = client.create_from_slice(bytemuck::cast_slice(&tallies.score_kinds));
    let tally_cell_to_bin_h = client.create_from_slice(bytemuck::cast_slice(&tallies.cell_to_bin));
    let tally_n_cells_h =
        client.create_from_slice(bytemuck::cast_slice(&tallies.n_cells_per_tally));
    let tally_edges_offsets_h =
        client.create_from_slice(bytemuck::cast_slice(&tallies.edges_offsets));
    let tally_n_bins_h = client.create_from_slice(bytemuck::cast_slice(&tallies.n_bins_per_tally));
    let tally_log_edges_h = client.create_from_slice(bytemuck::cast_slice(&tallies.log_edges));
    let tally_out_offsets_h = client.create_from_slice(bytemuck::cast_slice(&tallies.out_offsets));
    let tally_score_data_h = client.create_from_slice(bytemuck::cast_slice(&tallies.score_data));
    let tally_fixed_point_scales_h =
        client.create_from_slice(bytemuck::cast_slice(&tallies.fixed_point_scales));
    let tally_is_collision_h =
        client.create_from_slice(bytemuck::cast_slice(&tallies.is_collision));
    let tally_score_mt_h = client.create_from_slice(bytemuck::cast_slice(&tallies.score_mt));
    let tally_score_urr_key_h =
        client.create_from_slice(bytemuck::cast_slice(&tallies.score_urr_key));
    // Mesh (voxel) tally buffers. `mesh_params` is padded to a
    // single dummy slot when no tally carries a mesh (cubecl rejects zero-length
    // buffers; the kernel only reads it when `mesh_direct` and the tally's kind
    // is non-`MESH_NONE`).
    let tally_n_mesh_h = client.create_from_slice(bytemuck::cast_slice(&tallies.n_mesh_per_tally));
    let tally_mesh_kind_h = client.create_from_slice(bytemuck::cast_slice(&tallies.mesh_kind));
    let tally_mesh_params_offsets_h =
        client.create_from_slice(bytemuck::cast_slice(&tallies.mesh_params_offsets));
    let mesh_params_padded: Vec<f64> = if tallies.mesh_params.is_empty() {
        vec![0.0]
    } else {
        tallies.mesh_params.clone()
    };
    let tally_mesh_params_h = client.create_from_slice(bytemuck::cast_slice(&mesh_params_padded));
    // Energy-function tally buffers. Padded the same way: with no
    // `energy_function=` / `dose_coefficients=` tally the params buffer would be
    // zero-length, which cubecl rejects. The offsets stay all-equal so every
    // tally's range is empty and the kernel never reads the pad.
    let tally_efunc_offsets_h =
        client.create_from_slice(bytemuck::cast_slice(&tallies.efunc_offsets));
    let efunc_params_padded: Vec<f64> = if tallies.efunc_params.is_empty() {
        vec![0.0]
    } else {
        tallies.efunc_params.clone()
    };
    let tally_efunc_params_h = client.create_from_slice(bytemuck::cast_slice(&efunc_params_padded));
    // Surface-current map: full `[n_tallies × n_surfaces]` when some entry is
    // a surface current, else empty and padded to one slot the kernel never
    // reads (it is compiled out with `surface_tallies` off).
    let surface_tallies = tallies.has_surface_tallies();
    if surface_tallies {
        assert_eq!(
            tallies.surface_to_bin.len(),
            tallies.n_tallies() as usize * inputs.surface_types.len(),
            "surface_to_bin must be flat [n_tallies × n_surfaces]"
        );
    }
    let surface_to_bin_padded: Vec<u32> = if tallies.surface_to_bin.is_empty() {
        vec![crate::common::tallies::NOT_IN_TALLY]
    } else {
        tallies.surface_to_bin.clone()
    };
    let tally_surface_to_bin_h =
        client.create_from_slice(bytemuck::cast_slice(&surface_to_bin_padded));
    // Pad an all-zero slot when the model has no per-MT score tallies
    // -- cubecl rejects zero-length buffers and the kernel only reads
    // this when SCORE_PER_MT fires.
    let n_materials_count = inputs.target_mass_per_material.len();
    let n_grid_count = inputs.log_energy_grid.len();
    let xs_score_pad: Vec<f64>;
    let xs_score_slice: &[f64] = if xs_score_per_mt.is_empty() {
        xs_score_pad = vec![0.0; n_materials_count.max(1) * n_grid_count.max(1)];
        &xs_score_pad
    } else {
        xs_score_per_mt
    };
    let xs_score_h = client.create_from_slice(bytemuck::cast_slice(xs_score_slice));

    // Survival biasing and weight windows: one f64 buffer, its gate flags
    // (slots 0 and 3) 0.0 when off, keeping the kernel byte-identical to the
    // analog run (layout in `neutron::variance_reduction`).
    let vr_h = client.create_from_slice(bytemuck::cast_slice(&vr.params));

    // Free-gas resonance/thermal cutoff multiplier: a single-
    // element f64 buffer mirroring `vr_h`. The kernel reads
    // `free_gas_threshold[0]` for its free-gas regime boundary. A buffer (not a
    // comptime arg) because cubecl comptime values must be `Hash` and `f64` is
    // not. The default is 400.0.
    let free_gas_threshold_slice = [inputs.free_gas_threshold];
    let free_gas_threshold_h =
        client.create_from_slice(bytemuck::cast_slice(&free_gas_threshold_slice));

    // ----------------------- coupled neutron->photon (S4b) -----------------
    // Upload the (possibly coupled-off) photon-production tables and allocate
    // the device particle bank. When coupled-off the gate flag is 0 so the
    // kernel never reads the tables nor writes the bank; a size-1 bank keeps
    // cubecl happy (it rejects zero-length buffers).
    // Three producers append here: coupled/decay secondary photons, fission
    // progeny, and any (n,xn) secondary that overflows a thread's
    // pending stack. The last one is live on EVERY neutron
    // run, so the requested capacity is always honoured -- collapsing to a
    // size-1 bank when the first two are off would turn a rare spill into a
    // hard overflow error. A caller whose path cannot use banked neutrons still
    // asks for 1 and pays nothing.
    //
    // Under weight windows a history's split copies bank for themselves, with no
    // bound per source neutron worth allocating. There the histories pause when
    // the bank is nearly full and it is emptied between dispatches, so it need
    // only hold what the threads bank from one dispatch to the next.
    let resumable = vr.params[crate::neutron::variance_reduction::VR_WW_ON] != 0.0;
    let drains = resumable && (coupled.coupled_enabled[0] != 0 || fission_bank.enabled[0] != 0);
    let mut bank_capacity = photon_bank_capacity.max(1);
    let mut bank_reserve = 0;
    if drains {
        let threads = crate::common::dispatch_slices::Relay::new(n).threads();
        bank_reserve = threads * BANK_SLOTS_PER_STEP as usize;
        bank_capacity = bank_capacity.max(2 * bank_reserve);
    }
    let coupled_enabled_h =
        client.create_from_slice(bytemuck::cast_slice(&coupled.coupled_enabled));
    let fission_bank_enabled_h =
        client.create_from_slice(bytemuck::cast_slice(&fission_bank.enabled));
    let ph_prod_h = client.create_from_slice(bytemuck::cast_slice(&coupled.photon_prod));
    let ph_rxn_xs_h = client.create_from_slice(bytemuck::cast_slice(&coupled.rxn_xs));
    let ph_prod_rxn_idx_h = client.create_from_slice(bytemuck::cast_slice(&coupled.prod_rxn_idx));
    let ph_prod_channel_key_h =
        client.create_from_slice(bytemuck::cast_slice(&coupled.prod_channel_key));
    let ph_prod_yield_h = client.create_from_slice(bytemuck::cast_slice(&coupled.prod_yield_grid));
    let ph_prod_kind_h = client.create_from_slice(bytemuck::cast_slice(&coupled.prod_eout_kind));
    let ph_prod_line_h = client.create_from_slice(bytemuck::cast_slice(&coupled.prod_line_energy));
    let ph_prod_pflag_h =
        client.create_from_slice(bytemuck::cast_slice(&coupled.prod_primary_flag));
    let ph_prod_awr_h = client.create_from_slice(bytemuck::cast_slice(&coupled.prod_awr));
    let ph_prod_slot_h = client.create_from_slice(bytemuck::cast_slice(&coupled.prod_dist_slot));
    // Tight CSR: for a coupled-OFF / no-photon-production model the
    // per-row (`pa_energy_grid` / `pa_n_mu` / `pa_interp` / `pa_mu_offset`) and
    // per-point (`pa_mu` / `pa_cdf` / `pa_pdf`) angle arrays are empty. wgpu
    // cannot allocate a zero-length storage buffer, so pad a single sentinel
    // element -- the kernel only reads these when `pa_n_energies > 0` (and
    // only when emission is gated on), so the padding is never touched. The
    // per-product `pa_n_energies` / `pa_ae_offset` always carry >= 1 product.
    let ph_pa_ne_h = client.create_from_slice(bytemuck::cast_slice(&coupled.pa_n_energies));
    let ph_pa_aeoff_h = client.create_from_slice(bytemuck::cast_slice(&coupled.pa_ae_offset));
    let pa_mu_off_pad: Vec<u32>;
    let pa_mu_off_slice: &[u32] = if coupled.pa_mu_offset.is_empty() {
        pa_mu_off_pad = vec![0u32];
        &pa_mu_off_pad
    } else {
        &coupled.pa_mu_offset
    };
    let pa_eg_pad: Vec<f64>;
    let pa_eg_slice: &[f64] = if coupled.pa_energy_grid.is_empty() {
        pa_eg_pad = vec![0.0];
        &pa_eg_pad
    } else {
        &coupled.pa_energy_grid
    };
    let pa_nmu_pad: Vec<u32>;
    let pa_nmu_slice: &[u32] = if coupled.pa_n_mu.is_empty() {
        pa_nmu_pad = vec![0u32];
        &pa_nmu_pad
    } else {
        &coupled.pa_n_mu
    };
    let pa_mu_pad: Vec<f64>;
    let pa_mu_slice: &[f64] = if coupled.pa_mu.is_empty() {
        pa_mu_pad = vec![0.0];
        &pa_mu_pad
    } else {
        &coupled.pa_mu
    };
    let pa_cdf_pad: Vec<f64>;
    let pa_cdf_slice: &[f64] = if coupled.pa_cdf.is_empty() {
        pa_cdf_pad = vec![0.0];
        &pa_cdf_pad
    } else {
        &coupled.pa_cdf
    };
    let pa_pdf_pad: Vec<f64>;
    let pa_pdf_slice: &[f64] = if coupled.pa_pdf.is_empty() {
        pa_pdf_pad = vec![0.0];
        &pa_pdf_pad
    } else {
        &coupled.pa_pdf
    };
    let pa_interp_pad: Vec<u32>;
    let pa_interp_slice: &[u32] = if coupled.pa_interp.is_empty() {
        pa_interp_pad = vec![0u32];
        &pa_interp_pad
    } else {
        &coupled.pa_interp
    };
    let ph_pa_muoff_h = client.create_from_slice(bytemuck::cast_slice(pa_mu_off_slice));
    let ph_pa_eg_h = client.create_from_slice(bytemuck::cast_slice(pa_eg_slice));
    let ph_pa_nmu_h = client.create_from_slice(bytemuck::cast_slice(pa_nmu_slice));
    let ph_pa_mu_h = client.create_from_slice(bytemuck::cast_slice(pa_mu_slice));
    let ph_pa_cdf_h = client.create_from_slice(bytemuck::cast_slice(pa_cdf_slice));
    let ph_pa_pdf_h = client.create_from_slice(bytemuck::cast_slice(pa_pdf_slice));
    let ph_pa_interp_h = client.create_from_slice(bytemuck::cast_slice(pa_interp_slice));
    let ph_ct_aeoff_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_ae_offset));
    let ph_ct_xoff_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_x_offset));
    let ph_ct_eg_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_energy_grid));
    let ph_ct_nx_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_n_x));
    let ph_ct_x_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_x));
    let ph_ct_cdf_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_cdf));
    let ph_ct_p_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_p));
    let ph_ct_interp_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_interp));
    let ph_ct_ndisc_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_n_discrete));
    let ph_ct_neout_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_n_eout));
    let ph_ct_hist_h = client.create_from_slice(bytemuck::cast_slice(&coupled.ct_hist));
    let ph_np_h = client.create_from_slice(bytemuck::cast_slice(&coupled.n_product_per_material));
    let ph_prod_base_h =
        client.create_from_slice(bytemuck::cast_slice(&coupled.prod_base_per_material));
    let ph_pp_base_h =
        client.create_from_slice(bytemuck::cast_slice(&coupled.pp_base_per_material));
    // N1S decay-photon buffers (decay_off keeps them size-1 / gate 0).
    let decay_enabled_h = client.create_from_slice(bytemuck::cast_slice(&decay.decay_enabled));
    let decay_pp_h = client.create_from_slice(bytemuck::cast_slice(&decay.photon_prod));
    let decay_ch_xs_h = client.create_from_slice(bytemuck::cast_slice(&decay.ch_xs));
    let decay_ch_pid_h = client.create_from_slice(bytemuck::cast_slice(&decay.ch_parent_id));
    let decay_ch_key_h = client.create_from_slice(bytemuck::cast_slice(&decay.ch_channel_key));
    let decay_ch_emeta_h = client.create_from_slice(bytemuck::cast_slice(&decay.ch_e_meta));
    let decay_ch_e_h = client.create_from_slice(bytemuck::cast_slice(&decay.ch_energies));
    let decay_ch_cdf_h = client.create_from_slice(bytemuck::cast_slice(&decay.ch_intensity_cdf));
    let decay_meta_h = client.create_from_slice(bytemuck::cast_slice(&decay.meta));
    // Per-collision nuclide-selection buffers.
    let nuc_macro_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.nuclide_select.nuc_macro_total));
    let nuc_awr_h = client.create_from_slice(bytemuck::cast_slice(&inputs.nuclide_select.nuc_awr));
    let nuc_meta_h = client.create_from_slice(bytemuck::cast_slice(
        &inputs.nuclide_select.mat_nuclide_meta,
    ));
    let nuc_partial_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.nuclide_select.nuc_partial_xs));
    let sab = &inputs.nuclide_select.thermal;
    let sab_u32_h = client.create_from_slice(bytemuck::cast_slice(&sab.sab_u32));
    let sab_f64_h = client.create_from_slice(bytemuck::cast_slice(&sab.sab_f64));
    let sab_mu_h = client.create_from_slice(bytemuck::cast_slice(&sab.sab_mu));
    // Per-slab fission chi row table and per-channel fission cross sections.
    let chi_slab_meta_h =
        client.create_from_slice(bytemuck::cast_slice(&inputs.nuclide_select.chi_slab_meta));
    let fission_channel_xs_h = client.create_from_slice(bytemuck::cast_slice(
        &inputs.nuclide_select.fission_channel_xs,
    ));
    let nuc_fission_yield_h = client.create_from_slice(bytemuck::cast_slice(
        &inputs.nuclide_select.nuc_fission_yield,
    ));
    let bank_f64_z = vec![0.0_f64; bank_capacity * crate::common::particle_bank::BANK_F64_STRIDE];
    let bank_u32_z = vec![0u32; bank_capacity * crate::common::particle_bank::BANK_U32_STRIDE];
    let bank_f64_h = client.create_from_slice(bytemuck::cast_slice(&bank_f64_z));
    let bank_u32_h = client.create_from_slice(bytemuck::cast_slice(&bank_u32_z));
    // Per-source index of each banked fission progeny, one
    // u32 per bank slot (parallel to `bank_u32`), so we never change the shared
    // bank stride. Written by the kernel at each fission reservation.
    let bank_source_idx_z = vec![0u32; bank_capacity];
    let bank_source_idx_h = client.create_from_slice(bytemuck::cast_slice(&bank_source_idx_z));
    let mut bank_count_h = client.create_from_slice(bytemuck::cast_slice(&[0u64]));
    let bank_overflow_h = client.create_from_slice(bytemuck::cast_slice(&[0u64]));
    // Lost-particle diagnostics: one u64 atomic counter plus a
    // small stride-packed record buffer. Both are zero-initialised per launch,
    // and the dispatch accumulates the counts across launches.
    let lost_count_h = client.create_from_slice(bytemuck::cast_slice(&[0u64]));
    let lost_records_z = vec![
        0.0_f64;
        crate::common::lost_particles::LOST_RECORD_CAPACITY
            * crate::common::lost_particles::LOST_F64_STRIDE
    ];
    let lost_f64_h = client.create_from_slice(bytemuck::cast_slice(&lost_records_z));

    let out_alive_h = client.empty(std::mem::size_of_val(&inputs.seeds));
    let out_steps_h = client.empty(std::mem::size_of_val(&inputs.seeds));
    let out_e_h = client.empty(std::mem::size_of_val(&inputs.energies));
    let total_out_len = tallies.total_out_len() as usize;
    // Tally-variance buffers. `PerHistory` doubles `tally_out` (2nd half =
    // sum_sq); `PerSource` writes the per-source `src_acc` instead, so
    // `tally_out` is an unused size-1 dummy. Both per-history modes share the
    // thread-private touched-list + spill. `spill_cap` is the PROVEN worst-case
    // distinct bins a single history can touch beyond the register list (at most
    // one flat bin per tally per step, over `max_steps` steps; `0` -> size-1
    // dummy). This is the value the kernel indexes
    // `spill_base = ABSOLUTE_POS * spill_cap` with, and the dispatch chunk-sizer
    // uses the same `per_history_spill_cap` so the two never drift.
    let per_history = variance.per_history();
    let per_source = variance.per_source();
    // The mesh path accumulates straight into `src_acc` (no
    // touched-list), so it allocates NO per-history spill (`spill_cap == 0`).
    let mesh_direct = variance.mesh_direct();
    let spill_cap = if mesh_direct {
        0
    } else {
        per_history_spill_cap(total_out_len, max_steps, tallies.n_tallies() as usize)
    };
    let alloc_out_len = match variance {
        TallyVarianceMode::PerHistory => total_out_len * crate::common::tallies::PER_HISTORY_WORDS,
        TallyVarianceMode::PerSource { .. } | TallyVarianceMode::PerSourceDirect { .. } => 1,
        TallyVarianceMode::PerStep => total_out_len,
    };
    let initial_tally: Vec<u64> = vec![0u64; alloc_out_len.max(1)];
    let tally_out_h = client.create_from_slice(bytemuck::cast_slice(&initial_tally));
    let spill_len = if per_history {
        n.saturating_mul(spill_cap).max(1)
    } else {
        1
    };
    // Uninitialized device memory: the kernel writes every spill slot (each read
    // guarded by the per-history `spill_count`) before reading it, so the spill
    // needs no zero-init and no host->device upload (unlike the accumulating
    // `tally_out` / `src_acc`). Removes an ~n*spill_cap-word host zero + copy per
    // launch, which dominated large-tally throughput.
    let spill_bin_h = client.empty(spill_len * std::mem::size_of::<u32>());
    let spill_val_h = client.empty(spill_len * std::mem::size_of::<f64>());
    // Per-(history, tally) totals: one f64 row per
    // history in `PerHistory` mode, accumulated by the history-end flush, so it
    // is zero-initialised; a size-1 dummy otherwise.
    let hist_total_len = if matches!(variance, TallyVarianceMode::PerHistory) {
        n.saturating_mul(tallies.n_tallies() as usize).max(1)
    } else {
        1
    };
    let hist_total_zeros = vec![0.0f64; hist_total_len];
    let hist_total_h = client.create_from_slice(bytemuck::cast_slice(&hist_total_zeros));
    // Per-source accumulator: `chunk_sources * total_bins` fixed-point
    // words scatter-written by `source_idx`. Size-1 dummy off the fissile path.
    let total_bins = variance.total_bins() as usize;
    let src_acc_len = match variance {
        TallyVarianceMode::PerSource { chunk_sources, .. }
        | TallyVarianceMode::PerSourceDirect { chunk_sources, .. } => {
            (chunk_sources as usize).saturating_mul(total_bins).max(1)
        }
        _ => 1,
    };
    let src_acc_h = client.create_from_slice(bytemuck::cast_slice(&vec![0u64; src_acc_len]));
    // Per-particle source index: a fission-generation launch uploads
    // the drained progeny's banked indices; a source launch uses identity
    // `[0..n)`; off the fissile path a size-1 dummy the kernel never reads.
    let source_idx_vec: Vec<u32> = match variance {
        TallyVarianceMode::PerSource {
            source_idx: Some(si),
            ..
        }
        | TallyVarianceMode::PerSourceDirect {
            source_idx: Some(si),
            ..
        } => si.to_vec(),
        TallyVarianceMode::PerSource {
            source_idx: None, ..
        }
        | TallyVarianceMode::PerSourceDirect {
            source_idx: None, ..
        } => (0..n as u32).collect(),
        _ => vec![0u32; 1],
    };
    let source_idx_len = source_idx_vec.len();
    let source_idx_h = client.create_from_slice(bytemuck::cast_slice(&source_idx_vec));

    const WORKGROUP_SIZE: u32 = 64;

    // The launch goes to the GPU in slices of its histories, each sized to
    // finish well inside the driver's watchdog (see
    // `crate::common::dispatch_slices`). Every history runs exactly as it would
    // in one dispatch, so the slicing does not change the result.
    //
    // Under weight windows no slice is small enough: one history alone may fly
    // for longer than the watchdog allows. There each dispatch is limited in
    // steps instead, and `Relay` hands its paused histories to the next.
    let mut slices = crate::common::dispatch_slices::DispatchSlices::new(
        &crate::common::dispatch_slices::NEUTRON_SLICE,
        n,
    );
    let mut relay = crate::common::dispatch_slices::Relay::new(n);
    let threads = if resumable { relay.threads() } else { 0 };
    let paused_f_len = (threads * PAUSE_F64S).max(1);
    let paused_u_len = (threads * PAUSE_U32S).max(1);
    let paused_f_h = client.empty(paused_f_len * std::mem::size_of::<f64>());
    let paused_u_h = client.empty(paused_u_len * std::mem::size_of::<u32>());
    // What the bank held each time it was emptied, and which source each
    // record came from.
    let mut photon_bank = PhotonBankResult::default();
    let mut bank_source_idx: Vec<u32> = Vec::new();
    let mut read_bank = |count_h: &cubecl::server::Handle| {
        read_particle_bank(
            &client,
            count_h,
            &bank_overflow_h,
            &bank_f64_h,
            &bank_u32_h,
            variance.uses_src_acc().then_some(&bank_source_idx_h),
            bank_capacity,
            &mut photon_bank,
            &mut bank_source_idx,
        );
    };
    loop {
        let (range, len) = if resumable {
            match relay.next_dispatch() {
                Some(list) => (list, threads),
                None => break,
            }
        } else {
            match slices.next_range() {
                Some((start, end)) => (vec![start as u32, end as u32], end - start),
                None => break,
            }
        };
        let range_h = client.create_from_slice(bytemuck::cast_slice(&range));
        let groups = (len as u32).div_ceil(WORKGROUP_SIZE);
        let dispatched = std::time::Instant::now();
        launch!(
            multi_cell_transport_kernel,
            &client,
            CubeCount::Static(groups, 1, 1),
            CubeDim::new_1d(WORKGROUP_SIZE),
            BufferArg::from_raw_parts(seeds_h.clone(), n),
            BufferArg::from_raw_parts(range_h, range.len()),
            BufferArg::from_raw_parts(energies_h.clone(), n),
            BufferArg::from_raw_parts(positions_h.clone(), inputs.positions.len()),
            BufferArg::from_raw_parts(dirs_h.clone(), inputs.directions.len()),
            BufferArg::from_raw_parts(weights_h.clone(), n),
            BufferArg::from_raw_parts(aabbs_h.clone(), inputs.cell_aabbs.len()),
            BufferArg::from_raw_parts(cell_mat_h.clone(), inputs.cell_to_material.len()),
            BufferArg::from_raw_parts(bvh_aabbs_h.clone(), bvh_aabbs_data.len()),
            BufferArg::from_raw_parts(bvh_meta_h.clone(), bvh_meta_data.len()),
            BufferArg::from_raw_parts(bvh_prim_h.clone(), bvh_prim_data.len()),
            BufferArg::from_raw_parts(bvh_unb_h.clone(), bvh_unb_data.len()),
            BufferArg::from_raw_parts(stypes_h.clone(), inputs.surface_types.len()),
            BufferArg::from_raw_parts(sparams_h.clone(), inputs.surface_params.len()),
            BufferArg::from_raw_parts(sboundaries_h.clone(), inputs.surface_boundaries.len()),
            BufferArg::from_raw_parts(region_program_h.clone(), region_program_data.len()),
            BufferArg::from_raw_parts(cell_surfaces_h.clone(), cell_surfaces.len()),
            BufferArg::from_raw_parts(log_grid_h.clone(), inputs.log_energy_grid.len()),
            BufferArg::from_raw_parts(
                coarse_log_grid_h.clone(),
                inputs.coarse_log_energy_grid.len()
            ),
            BufferArg::from_raw_parts(coarse_meta_h.clone(), inputs.coarse_meta.len()),
            BufferArg::from_raw_parts(fine_log_grid_h.clone(), inputs.fine_log_energy_grid.len()),
            BufferArg::from_raw_parts(fine_meta_h.clone(), inputs.fine_meta.len()),
            BufferArg::from_raw_parts(xs_e_h.clone(), inputs.xs_elastic_per_material.len()),
            BufferArg::from_raw_parts(xs_a_h.clone(), inputs.xs_absorption_per_material.len()),
            BufferArg::from_raw_parts(xs_i_h.clone(), inputs.xs_inelastic_per_material.len()),
            BufferArg::from_raw_parts(xs_f_h.clone(), inputs.xs_fission_per_material.len()),
            BufferArg::from_raw_parts(nu_h.clone(), inputs.nu_bar_per_material.len()),
            BufferArg::from_raw_parts(beta_h.clone(), inputs.beta_delayed_per_material.len()),
            BufferArg::from_raw_parts(
                fission_eout_kind_h.clone(),
                inputs.fission_eout_kind_per_material.len(),
            ),
            BufferArg::from_raw_parts(
                fission_eout_nae_h.clone(),
                inputs.fission_eout_n_energies_per_material.len(),
            ),
            BufferArg::from_raw_parts(
                fission_eout_ae_off_h.clone(),
                inputs.fission_eout_ae_offset.len(),
            ),
            // Lengths reflect the padded slices (>= 1) so they match the
            // allocated buffers when the tight arrays are empty.
            BufferArg::from_raw_parts(fission_eout_eg_h.clone(), fission_eout_eg_slice.len()),
            BufferArg::from_raw_parts(fission_eout_n_x_h.clone(), fission_eout_n_x_slice.len()),
            BufferArg::from_raw_parts(fission_eout_x_off_h.clone(), fission_eout_x_off_slice.len(),),
            BufferArg::from_raw_parts(fission_eout_x_h.clone(), fission_eout_x_slice.len()),
            BufferArg::from_raw_parts(fission_eout_cdf_h.clone(), fission_eout_cdf_slice.len()),
            BufferArg::from_raw_parts(fission_eout_p_h.clone(), fission_eout_p_slice.len()),
            BufferArg::from_raw_parts(
                fission_eout_interp_h.clone(),
                fission_eout_interp_slice.len(),
            ),
            BufferArg::from_raw_parts(mat_f64_meta_h.clone(), mat_f64_meta.len()),
            BufferArg::from_raw_parts(xs_i_mt_h.clone(), inputs.xs_inelastic_per_mt_sparse.len()),
            BufferArg::from_raw_parts(q_inel_mt_h.clone(), inputs.q_inelastic_per_mt.len()),
            BufferArg::from_raw_parts(yield_mt_h.clone(), inputs.yield_per_mt_sparse.len()),
            BufferArg::from_raw_parts(permt_meta_h.clone(), inputs.permt_meta.len()),
            BufferArg::from_raw_parts(ang_n_e_h.clone(), inputs.angle_n_energies.len()),
            BufferArg::from_raw_parts(ang_ae_off_h.clone(), inputs.angle_ae_offset.len()),
            BufferArg::from_raw_parts(ang_eg_h.clone(), inputs.angle_energy_grid.len()),
            BufferArg::from_raw_parts(ang_n_mu_h.clone(), inputs.angle_n_mu.len()),
            BufferArg::from_raw_parts(ang_mu_off_h.clone(), inputs.angle_mu_offset.len()),
            BufferArg::from_raw_parts(ang_mu_h.clone(), inputs.angle_mu.len()),
            BufferArg::from_raw_parts(ang_cdf_h.clone(), inputs.angle_cdf.len()),
            BufferArg::from_raw_parts(ang_pdf_h.clone(), inputs.angle_pdf.len()),
            BufferArg::from_raw_parts(ang_interp_h.clone(), inputs.angle_interp.len()),
            BufferArg::from_raw_parts(mt_slot_meta_h.clone(), mt_slot_u32_meta.len()),
            BufferArg::from_raw_parts(eout_ae_off_h.clone(), inputs.eout_ae_offset.len()),
            BufferArg::from_raw_parts(eout_eg_h.clone(), inputs.eout_energy_grid.len()),
            BufferArg::from_raw_parts(eout_n_x_h.clone(), inputs.eout_n_x.len()),
            BufferArg::from_raw_parts(eout_x_off_h.clone(), inputs.eout_x_offset.len()),
            BufferArg::from_raw_parts(eout_x_h.clone(), inputs.eout_x.len()),
            BufferArg::from_raw_parts(eout_cdf_h.clone(), inputs.eout_cdf.len()),
            BufferArg::from_raw_parts(eout_hist_h.clone(), inputs.eout_histogram_interp.len()),
            BufferArg::from_raw_parts(eout_p_h.clone(), inputs.eout_p.len()),
            BufferArg::from_raw_parts(eout_interp_h.clone(), inputs.eout_interp.len()),
            BufferArg::from_raw_parts(eout_n_discrete_h.clone(), inputs.eout_n_discrete.len()),
            BufferArg::from_raw_parts(corr_ae_off_h.clone(), inputs.corr_ae_offset.len()),
            BufferArg::from_raw_parts(corr_eg_h.clone(), inputs.corr_energy_grid.len()),
            BufferArg::from_raw_parts(corr_n_x_h.clone(), inputs.corr_n_x.len()),
            BufferArg::from_raw_parts(corr_x_off_h.clone(), inputs.corr_x_offset.len()),
            BufferArg::from_raw_parts(corr_x_h.clone(), inputs.corr_x.len()),
            BufferArg::from_raw_parts(corr_cdf_h.clone(), inputs.corr_cdf.len()),
            BufferArg::from_raw_parts(corr_p_h.clone(), inputs.corr_p.len()),
            BufferArg::from_raw_parts(corr_interp_h.clone(), inputs.corr_interp.len()),
            BufferArg::from_raw_parts(corr_n_discrete_h.clone(), inputs.corr_n_discrete.len()),
            BufferArg::from_raw_parts(corr_n_mu_h.clone(), inputs.corr_n_mu.len()),
            BufferArg::from_raw_parts(corr_mu_off_h.clone(), inputs.corr_mu_offset.len()),
            BufferArg::from_raw_parts(corr_mu_h.clone(), inputs.corr_mu.len()),
            BufferArg::from_raw_parts(corr_mu_cdf_h.clone(), inputs.corr_mu_cdf.len()),
            BufferArg::from_raw_parts(corr_mu_pdf_h.clone(), inputs.corr_mu_pdf.len()),
            BufferArg::from_raw_parts(corr_mu_interp_h.clone(), inputs.corr_mu_interp.len()),
            BufferArg::from_raw_parts(el_ae_h.clone(), inputs.elastic_angle_n_energies.len()),
            BufferArg::from_raw_parts(el_ae_off_h.clone(), inputs.elastic_angle_ae_offset.len()),
            BufferArg::from_raw_parts(el_eg_h.clone(), inputs.elastic_angle_energy_grid.len()),
            BufferArg::from_raw_parts(el_n_mu_h.clone(), inputs.elastic_angle_n_mu.len()),
            BufferArg::from_raw_parts(el_mu_off_h.clone(), inputs.elastic_angle_mu_offset.len()),
            BufferArg::from_raw_parts(el_mu_h.clone(), inputs.elastic_angle_mu.len()),
            BufferArg::from_raw_parts(el_cdf_h.clone(), inputs.elastic_angle_cdf.len()),
            BufferArg::from_raw_parts(el_pdf_h.clone(), inputs.elastic_angle_pdf.len()),
            BufferArg::from_raw_parts(el_interp_h.clone(), inputs.elastic_angle_interp.len()),
            BufferArg::from_raw_parts(km_ae_off_h.clone(), inputs.km_ae_offset.len()),
            BufferArg::from_raw_parts(km_eg_h.clone(), inputs.km_energy_grid.len()),
            BufferArg::from_raw_parts(km_interp_h.clone(), inputs.km_interp.len()),
            BufferArg::from_raw_parts(km_n_disc_h.clone(), inputs.km_n_discrete.len()),
            BufferArg::from_raw_parts(km_n_x_h.clone(), inputs.km_n_x.len()),
            BufferArg::from_raw_parts(km_x_off_h.clone(), inputs.km_x_offset.len()),
            BufferArg::from_raw_parts(km_x_h.clone(), inputs.km_x.len()),
            BufferArg::from_raw_parts(km_p_h.clone(), inputs.km_p.len()),
            BufferArg::from_raw_parts(km_c_h.clone(), inputs.km_c.len()),
            BufferArg::from_raw_parts(km_r_h.clone(), inputs.km_r.len()),
            BufferArg::from_raw_parts(km_a_h.clone(), inputs.km_a.len()),
            BufferArg::from_raw_parts(evap_ae_off_h.clone(), inputs.evap_ae_offset.len()),
            BufferArg::from_raw_parts(evap_theta_off_h.clone(), inputs.evap_theta_offset.len()),
            BufferArg::from_raw_parts(evap_eg_h.clone(), inputs.evap_energy_grid.len()),
            BufferArg::from_raw_parts(evap_theta_h.clone(), inputs.evap_theta.len()),
            BufferArg::from_raw_parts(evap_u_h.clone(), inputs.evap_u.len()),
            BufferArg::from_raw_parts(maxwell_ae_off_h.clone(), inputs.maxwell_ae_offset.len()),
            BufferArg::from_raw_parts(maxwell_eg_h.clone(), inputs.maxwell_energy_grid.len()),
            BufferArg::from_raw_parts(maxwell_theta_h.clone(), inputs.maxwell_theta.len()),
            BufferArg::from_raw_parts(watt_ae_off_h.clone(), inputs.watt_ae_offset.len()),
            BufferArg::from_raw_parts(watt_eg_h.clone(), inputs.watt_energy_grid.len()),
            BufferArg::from_raw_parts(watt_ab_h.clone(), watt_ab.len()),
            BufferArg::from_raw_parts(mt_slot_f64_h.clone(), mt_slot_f64_meta.len()),
            BufferArg::from_raw_parts(urr_meta_h.clone(), inputs.urr_meta.len()),
            BufferArg::from_raw_parts(urr_ae_off_h.clone(), inputs.urr_ae_offset.len()),
            BufferArg::from_raw_parts(urr_cdf_off_h.clone(), inputs.urr_cdf_offset.len()),
            BufferArg::from_raw_parts(urr_energy_grid_h.clone(), inputs.urr_energy_grid.len()),
            BufferArg::from_raw_parts(urr_cdf_h.clone(), inputs.urr_cdf.len()),
            BufferArg::from_raw_parts(urr_xs_h.clone(), inputs.urr_xs.len()),
            BufferArg::from_raw_parts(urr_atom_density_h.clone(), inputs.urr_atom_density.len()),
            BufferArg::from_raw_parts(tally_score_kinds_h.clone(), tallies.score_kinds.len()),
            BufferArg::from_raw_parts(tally_cell_to_bin_h.clone(), tallies.cell_to_bin.len()),
            BufferArg::from_raw_parts(tally_n_cells_h.clone(), tallies.n_cells_per_tally.len()),
            BufferArg::from_raw_parts(tally_edges_offsets_h.clone(), tallies.edges_offsets.len(),),
            BufferArg::from_raw_parts(tally_n_bins_h.clone(), tallies.n_bins_per_tally.len()),
            BufferArg::from_raw_parts(tally_log_edges_h.clone(), tallies.log_edges.len()),
            BufferArg::from_raw_parts(tally_out_offsets_h.clone(), tallies.out_offsets.len()),
            BufferArg::from_raw_parts(tally_score_data_h.clone(), tallies.score_data.len()),
            BufferArg::from_raw_parts(xs_score_h.clone(), xs_score_slice.len()),
            BufferArg::from_raw_parts(
                tally_fixed_point_scales_h.clone(),
                tallies.fixed_point_scales.len(),
            ),
            BufferArg::from_raw_parts(tally_is_collision_h.clone(), tallies.is_collision.len()),
            BufferArg::from_raw_parts(tally_score_mt_h.clone(), tallies.score_mt.len()),
            BufferArg::from_raw_parts(tally_score_urr_key_h.clone(), tallies.score_urr_key.len(),),
            // ---- mesh (voxel) tally binning ----
            BufferArg::from_raw_parts(tally_n_mesh_h.clone(), tallies.n_mesh_per_tally.len()),
            BufferArg::from_raw_parts(tally_mesh_kind_h.clone(), tallies.mesh_kind.len()),
            BufferArg::from_raw_parts(
                tally_mesh_params_offsets_h.clone(),
                tallies.mesh_params_offsets.len(),
            ),
            BufferArg::from_raw_parts(tally_mesh_params_h.clone(), mesh_params_padded.len()),
            // ---- energy-function weighting ----
            BufferArg::from_raw_parts(tally_efunc_offsets_h.clone(), tallies.efunc_offsets.len(),),
            BufferArg::from_raw_parts(tally_efunc_params_h.clone(), efunc_params_padded.len()),
            // ---- surface currents ----
            BufferArg::from_raw_parts(tally_surface_to_bin_h.clone(), surface_to_bin_padded.len()),
            // ---- survival biasing and weight windows ----
            BufferArg::from_raw_parts(vr_h.clone(), vr.params.len()),
            // ---- free-gas threshold ----
            BufferArg::from_raw_parts(free_gas_threshold_h.clone(), free_gas_threshold_slice.len(),),
            // ---- coupled neutron->photon (S4b) ----
            BufferArg::from_raw_parts(coupled_enabled_h.clone(), coupled.coupled_enabled.len()),
            BufferArg::from_raw_parts(ph_prod_h.clone(), coupled.photon_prod.len()),
            BufferArg::from_raw_parts(ph_rxn_xs_h.clone(), coupled.rxn_xs.len()),
            BufferArg::from_raw_parts(ph_prod_rxn_idx_h.clone(), coupled.prod_rxn_idx.len()),
            BufferArg::from_raw_parts(
                ph_prod_channel_key_h.clone(),
                coupled.prod_channel_key.len(),
            ),
            BufferArg::from_raw_parts(ph_prod_yield_h.clone(), coupled.prod_yield_grid.len()),
            BufferArg::from_raw_parts(ph_prod_kind_h.clone(), coupled.prod_eout_kind.len()),
            BufferArg::from_raw_parts(ph_prod_line_h.clone(), coupled.prod_line_energy.len()),
            BufferArg::from_raw_parts(ph_prod_pflag_h.clone(), coupled.prod_primary_flag.len()),
            BufferArg::from_raw_parts(ph_prod_awr_h.clone(), coupled.prod_awr.len()),
            BufferArg::from_raw_parts(ph_prod_slot_h.clone(), coupled.prod_dist_slot.len()),
            BufferArg::from_raw_parts(ph_pa_ne_h.clone(), coupled.pa_n_energies.len()),
            BufferArg::from_raw_parts(ph_pa_aeoff_h.clone(), coupled.pa_ae_offset.len()),
            BufferArg::from_raw_parts(ph_pa_muoff_h.clone(), pa_mu_off_slice.len()),
            BufferArg::from_raw_parts(ph_pa_eg_h.clone(), pa_eg_slice.len()),
            BufferArg::from_raw_parts(ph_pa_nmu_h.clone(), pa_nmu_slice.len()),
            BufferArg::from_raw_parts(ph_pa_mu_h.clone(), pa_mu_slice.len()),
            BufferArg::from_raw_parts(ph_pa_cdf_h.clone(), pa_cdf_slice.len()),
            BufferArg::from_raw_parts(ph_pa_pdf_h.clone(), pa_pdf_slice.len()),
            BufferArg::from_raw_parts(ph_pa_interp_h.clone(), pa_interp_slice.len()),
            BufferArg::from_raw_parts(ph_ct_aeoff_h.clone(), coupled.ct_ae_offset.len()),
            BufferArg::from_raw_parts(ph_ct_xoff_h.clone(), coupled.ct_x_offset.len()),
            BufferArg::from_raw_parts(ph_ct_eg_h.clone(), coupled.ct_energy_grid.len()),
            BufferArg::from_raw_parts(ph_ct_nx_h.clone(), coupled.ct_n_x.len()),
            BufferArg::from_raw_parts(ph_ct_x_h.clone(), coupled.ct_x.len()),
            BufferArg::from_raw_parts(ph_ct_cdf_h.clone(), coupled.ct_cdf.len()),
            BufferArg::from_raw_parts(ph_ct_p_h.clone(), coupled.ct_p.len()),
            BufferArg::from_raw_parts(ph_ct_interp_h.clone(), coupled.ct_interp.len()),
            BufferArg::from_raw_parts(ph_ct_ndisc_h.clone(), coupled.ct_n_discrete.len()),
            BufferArg::from_raw_parts(ph_ct_neout_h.clone(), coupled.ct_n_eout.len()),
            BufferArg::from_raw_parts(ph_ct_hist_h.clone(), coupled.ct_hist.len()),
            BufferArg::from_raw_parts(ph_np_h.clone(), coupled.n_product_per_material.len()),
            BufferArg::from_raw_parts(ph_prod_base_h.clone(), coupled.prod_base_per_material.len(),),
            BufferArg::from_raw_parts(ph_pp_base_h.clone(), coupled.pp_base_per_material.len()),
            BufferArg::from_raw_parts(decay_enabled_h.clone(), decay.decay_enabled.len()),
            BufferArg::from_raw_parts(decay_pp_h.clone(), decay.photon_prod.len()),
            BufferArg::from_raw_parts(decay_ch_xs_h.clone(), decay.ch_xs.len()),
            BufferArg::from_raw_parts(decay_ch_pid_h.clone(), decay.ch_parent_id.len()),
            BufferArg::from_raw_parts(decay_ch_key_h.clone(), decay.ch_channel_key.len()),
            BufferArg::from_raw_parts(decay_ch_emeta_h.clone(), decay.ch_e_meta.len()),
            BufferArg::from_raw_parts(decay_ch_e_h.clone(), decay.ch_energies.len()),
            BufferArg::from_raw_parts(decay_ch_cdf_h.clone(), decay.ch_intensity_cdf.len()),
            BufferArg::from_raw_parts(decay_meta_h.clone(), decay.meta.len()),
            BufferArg::from_raw_parts(
                nuc_macro_h.clone(),
                inputs.nuclide_select.nuc_macro_total.len(),
            ),
            BufferArg::from_raw_parts(nuc_awr_h.clone(), inputs.nuclide_select.nuc_awr.len()),
            BufferArg::from_raw_parts(
                nuc_meta_h.clone(),
                inputs.nuclide_select.mat_nuclide_meta.len(),
            ),
            BufferArg::from_raw_parts(
                nuc_partial_h.clone(),
                inputs.nuclide_select.nuc_partial_xs.len(),
            ),
            BufferArg::from_raw_parts(sab_u32_h.clone(), sab.sab_u32.len()),
            BufferArg::from_raw_parts(sab_f64_h.clone(), sab.sab_f64.len()),
            BufferArg::from_raw_parts(sab_mu_h.clone(), sab.sab_mu.len()),
            BufferArg::from_raw_parts(
                chi_slab_meta_h.clone(),
                inputs.nuclide_select.chi_slab_meta.len(),
            ),
            BufferArg::from_raw_parts(
                fission_channel_xs_h.clone(),
                inputs.nuclide_select.fission_channel_xs.len(),
            ),
            BufferArg::from_raw_parts(
                nuc_fission_yield_h.clone(),
                inputs.nuclide_select.nuc_fission_yield.len(),
            ),
            BufferArg::from_raw_parts(fission_bank_enabled_h.clone(), fission_bank.enabled.len(),),
            BufferArg::from_raw_parts(
                bank_f64_h.clone(),
                bank_capacity * crate::common::particle_bank::BANK_F64_STRIDE,
            ),
            BufferArg::from_raw_parts(
                bank_u32_h.clone(),
                bank_capacity * crate::common::particle_bank::BANK_U32_STRIDE,
            ),
            BufferArg::from_raw_parts(bank_count_h.clone(), 1),
            BufferArg::from_raw_parts(bank_overflow_h.clone(), 1),
            BufferArg::from_raw_parts(out_alive_h.clone(), n),
            BufferArg::from_raw_parts(out_steps_h.clone(), n),
            BufferArg::from_raw_parts(out_e_h.clone(), n),
            BufferArg::from_raw_parts(tally_out_h.clone(), alloc_out_len.max(1)),
            BufferArg::from_raw_parts(hist_total_h.clone(), hist_total_len),
            BufferArg::from_raw_parts(spill_bin_h.clone(), spill_len),
            BufferArg::from_raw_parts(spill_val_h.clone(), spill_len),
            BufferArg::from_raw_parts(source_idx_h.clone(), source_idx_len),
            BufferArg::from_raw_parts(src_acc_h.clone(), src_acc_len),
            BufferArg::from_raw_parts(bank_source_idx_h.clone(), bank_capacity),
            BufferArg::from_raw_parts(lost_count_h.clone(), 1),
            BufferArg::from_raw_parts(lost_f64_h.clone(), lost_records_z.len()),
            BufferArg::from_raw_parts(paused_f_h.clone(), paused_f_len),
            BufferArg::from_raw_parts(paused_u_h.clone(), paused_u_len),
            max_steps,
            per_history,
            spill_cap as u32,
            per_source,
            total_bins as u32,
            mesh_direct,
            surface_tallies,
            resumable,
        );
        let _ = pollster::block_on(client.sync());
        let elapsed = dispatched.elapsed();
        if resumable {
            let status = client.read_one(out_alive_h.clone()).unwrap();
            let status: &[u32] = bytemuck::cast_slice(&status);
            relay.record(elapsed, |history| {
                status[history] == crate::neutron::variance_reduction::HISTORY_PAUSED
            });
            if drains {
                let count = client.read_one(bank_count_h.clone()).unwrap();
                let count = bytemuck::cast_slice::<u8, u64>(&count)[0] as usize;
                // Half way to the fill at which the histories pause.
                if 2 * count > bank_capacity - bank_reserve {
                    read_bank(&bank_count_h);
                    bank_count_h = client.create_from_slice(bytemuck::cast_slice(&[0u64]));
                }
            }
        } else {
            slices.record(len, elapsed);
        }
    }

    let alive: Vec<u32> = bytemuck::cast_slice(&client.read_one(out_alive_h).unwrap()).to_vec();
    let n_steps: Vec<u32> = bytemuck::cast_slice(&client.read_one(out_steps_h).unwrap()).to_vec();
    let final_energies: Vec<f64> =
        bytemuck::cast_slice(&client.read_one(out_e_h).unwrap()).to_vec();
    // Tally results. `PerStep` / `PerHistory` read `tally_out`
    // (first `total_out_len` words = sum; the next two blocks = sum_sq in two
    // words for PerHistory).
    // `PerSource` (fissile) and `PerSourceDirect` (mesh) write no
    // `tally_out`; the dispatch reconstructs the tally from the per-source
    // accumulator (`src_acc`) instead.
    let uses_src_acc = variance.uses_src_acc();
    let (tally_outputs, tally_sum_sq, src_acc) = if uses_src_acc {
        let src_acc_bits: Vec<u64> =
            bytemuck::cast_slice(&client.read_one(src_acc_h).unwrap()).to_vec();
        (Vec::new(), Vec::new(), src_acc_bits)
    } else {
        let tally_out_bits: Vec<u64> =
            bytemuck::cast_slice(&client.read_one(tally_out_h).unwrap()).to_vec();
        let sum_len = total_out_len.max(1);
        let outputs = unpack_tally_outputs(&tally_out_bits[..sum_len], tallies);
        let sum_sq = if per_history {
            crate::common::tallies::unpack_sum_sq(
                &tally_out_bits[total_out_len..total_out_len * 2],
                &tally_out_bits[total_out_len * 2..total_out_len * 3],
                tallies,
            )
        } else {
            Vec::new()
        };
        (outputs, sum_sq, Vec::new())
    };
    let hist_tally_total: Vec<f64> = if matches!(variance, TallyVarianceMode::PerHistory) {
        bytemuck::cast_slice(&client.read_one(hist_total_h).unwrap()).to_vec()
    } else {
        Vec::new()
    };
    read_bank(&bank_count_h);

    let lost = {
        let count = bytemuck::cast_slice::<u8, u64>(&client.read_one(lost_count_h).unwrap())[0];
        let records =
            bytemuck::cast_slice::<u8, f64>(&client.read_one(lost_f64_h).unwrap()).to_vec();
        crate::common::lost_particles::LostParticleResult::from_device(count, &records)
    };

    // (n,xn) secondaries that overflowed the kernel's thread-private pending
    // stack and were handed to the bank. Counted from the
    // `gen` provenance tag rather than a second device counter; the scan is
    // over the banked records only, which is empty on a run that banks nothing.
    //
    // The `ptype` test is load-bearing, not defensive: `gen` only means
    // "provenance" on a banked NEUTRON. On a banked PHOTON the N1S emission site
    // reuses the same slot for the parent-nuclide id, so a decay photon whose
    // parent id happens to be `BANK_GEN_NXN_SPILL` (2, i.e. the third entry in
    // the N1S parent registry) is indistinguishable from a spilled neutron
    // without it. Reading `gen` unqualified reported thousands of phantom spills
    // on every N1S run and made the coupled dispatch refuse to run at all.
    let n_spilled_secondaries =
        crate::common::particle_bank::count_nxn_spills(&photon_bank.bank_u32, photon_bank.count);

    MultiCellResult {
        alive,
        n_steps,
        final_energies,
        tally_outputs,
        tally_sum_sq,
        hist_tally_total,
        src_acc,
        bank_source_idx,
        n_bins_per_tally: tallies.n_bins_per_tally.clone(),
        n_cells,
        photon_bank,
        lost,
        n_spilled_secondaries,
        // CPU-mirror diagnostics only; the kernel does not report stack depth.
        max_pend_depth: 0,
        pend_depth_hist: Vec::new(),
    }
}

/// Pack the per-material f64 scalars (target mass, temperature, Watt `a`,
/// Watt `b`) into one `[n_mat × MAT_F64_COLS]` buffer at the kernel's `COL_*`
/// offsets, collapsing the scalar bindings into one. The
/// `COL_URR_ATOM_DENSITY` column is intentionally left at zero: URR atom
/// density moved to its own per-slab `urr_atom_density` binding,
/// but the stride stays `MAT_F64_COLS = 5` so the kernel's hardcoded
/// `mat_f64_meta.len() / 5` material-count derivation and the other columns'
/// offsets are unchanged.
fn pack_mat_f64_meta(
    target_mass: &[f64],
    temperature_k: &[f64],
    fission_a: &[f64],
    fission_b: &[f64],
) -> Vec<f64> {
    let cols = MAT_F64_COLS as usize;
    let n = target_mass.len();
    let mut meta = vec![0.0f64; n * cols];
    for m in 0..n {
        let off = m * cols;
        meta[off + COL_TARGET_MASS as usize] = target_mass[m];
        meta[off + COL_TEMPERATURE_K as usize] = temperature_k[m];
        meta[off + COL_FISSION_A as usize] = fission_a[m];
        meta[off + COL_FISSION_B as usize] = fission_b[m];
        // COL_URR_ATOM_DENSITY intentionally left 0 (dead slot).
    }
    meta
}

/// Pack the per-MT-slot u32 metadata arrays into one
/// `[n_slots × MT_SLOT_U32_COLS]` buffer at the kernel's `COL_*` offsets.
/// Collapses the scalar bindings into one, keeping the kernel under the
/// per-stage storage-buffer descriptor budget.
#[allow(clippy::too_many_arguments)]
fn pack_mt_slot_u32_meta(
    eout_kind: &[u32],
    eout_n_energies: &[u32],
    corr_n_energies: &[u32],
    corr_n_components: &[u32],
    scatter_in_cm: &[u32],
    km_n_energies: &[u32],
    evap_n_energies: &[u32],
    evap_n_components: &[u32],
    nbps_n_bodies: &[u32],
    maxwell_n_energies: &[u32],
    watt_n_energies: &[u32],
) -> Vec<u32> {
    let cols = MT_SLOT_U32_COLS as usize;
    let n = eout_kind.len();
    let mut meta = vec![0u32; n * cols];
    for slot in 0..n {
        let off = slot * cols;
        meta[off + COL_EOUT_KIND as usize] = eout_kind[slot];
        meta[off + COL_EOUT_N_ENERGIES as usize] = eout_n_energies[slot];
        meta[off + COL_CORR_N_ENERGIES as usize] = corr_n_energies[slot];
        meta[off + COL_CORR_N_COMPONENTS as usize] = corr_n_components[slot];
        meta[off + COL_SCATTER_IN_CM as usize] = scatter_in_cm[slot];
        meta[off + COL_KM_N_ENERGIES as usize] = km_n_energies[slot];
        meta[off + COL_EVAP_N_ENERGIES as usize] = evap_n_energies[slot];
        meta[off + COL_EVAP_N_COMPONENTS as usize] = evap_n_components[slot];
        meta[off + COL_NBPS_N_BODIES as usize] = nbps_n_bodies[slot];
        meta[off + COL_MAXWELL_N_ENERGIES as usize] = maxwell_n_energies[slot];
        meta[off + COL_WATT_N_ENERGIES as usize] = watt_n_energies[slot];
    }
    meta
}

/// Pack the per-MT-slot f64 scalars (maxwell_u, watt_u, nbps_total_mass)
/// into one `[n_slots × MT_SLOT_F64_COLS]` buffer. Evaporation's
/// restriction energy `u` is NOT packed here -- it is incident-energy
/// dependent (multi-law applicability) and lives in its own per-grid
/// `evap_u` storage buffer; column 0 stays zero.
fn pack_mt_slot_f64_meta(maxwell_u: &[f64], watt_u: &[f64], nbps_total_mass: &[f64]) -> Vec<f64> {
    let cols = MT_SLOT_F64_COLS as usize;
    let n = nbps_total_mass.len();
    let mut meta = vec![0.0_f64; n * cols];
    for slot in 0..n {
        let off = slot * cols;
        meta[off + COL_MAXWELL_U as usize] = maxwell_u[slot];
        meta[off + COL_WATT_U as usize] = watt_u[slot];
        meta[off + COL_NBPS_TOTAL_MASS as usize] = nbps_total_mass[slot];
    }
    meta
}

/// Interleave Watt's `a` and `b` parameters into one stride-2 buffer
/// (`ab[i*2] = a[i]`, `ab[i*2 + 1] = b[i]`) to save a descriptor binding.
fn pack_watt_ab_interleaved(watt_a: &[f64], watt_b: &[f64]) -> Vec<f64> {
    let n = watt_a.len();
    let mut ab = vec![0.0_f64; n * 2];
    for i in 0..n {
        ab[i * 2] = watt_a[i];
        ab[i * 2 + 1] = watt_b[i];
    }
    ab
}

// ----------------------------- Tests -----------------------------

/// Append what the device particle bank holds to `bank` and `source_idx`:
/// coupled photons, fission progeny and (n,xn) spills share it. An overflow is
/// a hard error, never a silent drop.
///
/// The records are only fetched when something was banked. Every neutron run
/// allocates a real bank (an (n,xn) spill can happen on any of them), and
/// copying a `capacity`-sized pair of arrays back per launch would cost more
/// than the spill it is there to catch. `source_idx_h` is given when the launch
/// keeps per-source tallies, the only ones that read it.
#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
fn read_particle_bank(
    client: &crate::Client,
    count_h: &cubecl::server::Handle,
    overflow_h: &cubecl::server::Handle,
    f64_h: &cubecl::server::Handle,
    u32_h: &cubecl::server::Handle,
    source_idx_h: Option<&cubecl::server::Handle>,
    capacity: usize,
    bank: &mut PhotonBankResult,
    source_idx: &mut Vec<u32>,
) {
    use crate::common::particle_bank::{BANK_F64_STRIDE, BANK_U32_STRIDE};
    let word = |h: &cubecl::server::Handle| {
        bytemuck::cast_slice::<u8, u64>(&client.read_one(h.clone()).unwrap())[0]
    };
    let (count, overflow) = (word(count_h), word(overflow_h));
    assert_eq!(
        overflow, 0,
        "device particle bank overflowed by {overflow} (capacity {capacity}, \
         {count} reservations) -- raise the bank capacity. Silent drop is \
         forbidden by the particle_bank contract."
    );
    if count == 0 {
        return;
    }
    let n = count as usize;
    let f64s = client.read_one(f64_h.clone()).unwrap();
    bank.bank_f64
        .extend_from_slice(&bytemuck::cast_slice(&f64s)[..n * BANK_F64_STRIDE]);
    let u32s = client.read_one(u32_h.clone()).unwrap();
    bank.bank_u32
        .extend_from_slice(&bytemuck::cast_slice(&u32s)[..n * BANK_U32_STRIDE]);
    if let Some(h) = source_idx_h {
        let idx = client.read_one(h.clone()).unwrap();
        source_idx.extend_from_slice(&bytemuck::cast_slice(&idx)[..n]);
    }
    bank.count += count;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_watt_ab_interleaves_pairs() {
        let ab = pack_watt_ab_interleaved(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]);
        assert_eq!(ab, vec![1.0, 10.0, 2.0, 20.0, 3.0, 30.0]);
    }

    #[test]
    fn pack_mat_f64_meta_places_each_scalar_at_its_column() {
        // Two materials; verify stride and that each scalar lands at its
        // COL_* offset (robust to the actual column numbering).
        let meta = pack_mat_f64_meta(&[1.0, 2.0], &[300.0, 600.0], &[0.1, 0.2], &[0.3, 0.4]);
        let cols = MAT_F64_COLS as usize;
        assert_eq!(meta.len(), 2 * cols);
        assert_eq!(meta[COL_TARGET_MASS as usize], 1.0);
        assert_eq!(meta[COL_TEMPERATURE_K as usize], 300.0);
        assert_eq!(meta[COL_FISSION_A as usize], 0.1);
        assert_eq!(meta[COL_FISSION_B as usize], 0.3);
        // The URR-atom-density column is a dead slot: it must
        // stay zero so the kernel never reads a stale per-material value.
        assert_eq!(meta[COL_URR_ATOM_DENSITY as usize], 0.0);
        assert_eq!(meta[cols + COL_TARGET_MASS as usize], 2.0);
        assert_eq!(meta[cols + COL_URR_ATOM_DENSITY as usize], 0.0);
    }

    #[test]
    fn pack_mt_slot_u32_meta_strides_and_places_columns() {
        let z = [0u32, 0u32];
        let meta = pack_mt_slot_u32_meta(&[7, 8], &z, &z, &z, &z, &z, &z, &z, &z, &z, &[3, 4]);
        let cols = MT_SLOT_U32_COLS as usize;
        assert_eq!(meta.len(), 2 * cols);
        assert_eq!(meta[COL_EOUT_KIND as usize], 7);
        assert_eq!(meta[COL_WATT_N_ENERGIES as usize], 3);
        assert_eq!(meta[cols + COL_EOUT_KIND as usize], 8);
        assert_eq!(meta[cols + COL_WATT_N_ENERGIES as usize], 4);
    }
}
