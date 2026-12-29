//! Launching the photon transport kernel: check the inputs, upload them,
//! dispatch the histories, read the result back.

use cubecl::prelude::*;

use super::kernel::*;
use crate::common::dispatch_slices::PHOTON_SLICE;
use crate::common::launch::{
    check_surface_map, device_tables, idle_client, Dispatches, GeometryBuffers, LaunchResult,
    OutputBuffers, TallyBuffers,
};
use crate::common::tallies::{TalliesPack, TallyVarianceMode};
use crate::neutron::variance_reduction::{VarianceReductionInputs, VR_WW_ON};
use crate::photon::transport_inputs::{PhotonSource, PhotonTransportInputs};
use crate::photon::xs::photon_xs::MAX_RAYLEIGH_FF;
use crate::GpuContext;

/// Keeps `groups = n / 128` under Vulkan's per-dimension limit (65535) up to
/// 8.4M histories a launch.
const WORKGROUP_SIZE: u32 = 128;

/// Transport `source` through the photon kernel, scoring into `tallies`.
///
/// `windows_at_birth` is for photons born in neutrons' collisions: each plays
/// its weight window at birth, as the CPU's `Walk::neutron_collision` does,
/// since it carries its neutron's weight, which may be far outside the band
/// there.
#[allow(clippy::too_many_arguments)]
pub fn run_multi_cell_photon_transport(
    ctx: &GpuContext,
    source: &PhotonSource,
    inputs: &PhotonTransportInputs,
    tallies: &TalliesPack,
    max_steps: u32,
    vr: &VarianceReductionInputs,
    windows_at_birth: bool,
    variance: TallyVarianceMode,
) -> LaunchResult {
    check(source, inputs);
    check_surface_map(tallies, inputs.geometry.surface_types.len());
    let n = source.seeds.len();
    let client = &idle_client(
        ctx,
        "multi_cell_photon_transport_kernel",
        PHOTON_KERNEL_STORAGE_BUFFER_COUNT,
    );
    let geometry = GeometryBuffers::new(client, &inputs.geometry);
    let tally = TallyBuffers::upload(client, tallies);
    let tables = PhotonTables::upload(client, source, inputs, tallies, vr, windows_at_birth);
    let out = OutputBuffers::new(client, n, tallies, max_steps, variance);
    let resumable = vr.params[VR_WW_ON] != 0.0;

    let mut dispatches = Dispatches::new(client, &PHOTON_SLICE, &PAUSED_LAYOUT, n, resumable);
    while let Some(dispatch) = dispatches.next() {
        launch!(
                    multi_cell_photon_transport_kernel,
                    client,
                    dispatch.groups(WORKGROUP_SIZE),
                    CubeDim::new_1d(WORKGROUP_SIZE),
                    [tables.seeds,
        dispatch.range,
        tables.energies,
        tables.weights,
        tables.parent_in,
        tables.positions,
        tables.directions,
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
        tables.xs_total_per_material,
        tables.xs_coherent_per_material,
        tables.xs_incoherent_per_material,
        tables.xs_photoelectric_per_material,
        tables.xs_pair_per_material,
        tables.heating_xs_per_material,
        tables.rayleigh_x2,
        tables.rayleigh_cdf,
        tables.rayleigh_n_points,
        tally.score_kinds,
        tally.cell_to_bin,
        tally.n_cells,
        tally.edges_offsets,
        tally.n_bins,
        tally.log_edges,
        tally.out_offsets,
        tally.score_data,
        tally.fixed_point_scales,
        tally.is_collision,
        tables.tally_n_parent,
        tables.tally_parent_offsets,
        tables.tally_parent_ids,
        tally.n_mesh,
        tally.mesh_kind,
        tally.mesh_params_offsets,
        tally.mesh_params,
        tally.efunc_offsets,
        tally.efunc_params,
        tally.surface_to_bin,
        tables.ttb_e_grid_log,
        tables.ttb_electron_pdf,
        tables.ttb_electron_cdf,
        tables.ttb_electron_yield,
        tables.ttb_has_data,
        tables.dop_pz_grid,
        tables.dop_electron_pdf,
        tables.dop_binding_energy,
        tables.dop_profile_pdf,
        tables.dop_profile_cdf,
        tables.dop_tail_slope,
        tables.dop_negative_mass,
        tables.dop_n_shells,
        tables.dop_has_data,
        tables.dop_subshell_idx,
        tables.dop_subshell_w0,
        tables.dop_subshell_cnt,
        tables.iff_x,
        tables.iff_s,
        tables.iff_n_points,
        tables.iff_has_data,
        tables.ar_has_data,
        tables.ar_n_shells,
        tables.ar_binding_energy,
        tables.ar_pe_subshell_xs_log,
        tables.ar_n_trans,
        tables.ar_trans_primary,
        tables.ar_trans_secondary,
        tables.ar_trans_energy,
        tables.ar_trans_cum_prob,
        tables.ttb_positron_pdf,
        tables.ttb_positron_cdf,
        tables.ttb_positron_yield,
        tables.pair_has_data,
        tables.pair_r_z,
        tables.pair_a,
        tables.pair_c,
        tables.elem_macro_total,
        tables.mat_elem_meta,
        tables.run_params,
        tables.vr_params,
        out.alive,
        out.n_steps,
        out.final_energy,
        out.tally_out,
        out.hist_total,
        out.spill_bin,
        out.spill_val,
        out.source_idx,
        out.src_acc,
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
    }
    out.read(client, tallies, variance)
}

device_tables! {
    /// What the photon kernel reads besides the geometry and the tallies both
    /// kernels take, each under its name in the kernel's signature.
    struct PhotonTables(
        source: &PhotonSource,
        inputs: &PhotonTransportInputs,
        tallies: &TalliesPack,
        vr: &VarianceReductionInputs,
        windows_at_birth: bool,
    ) {
        seeds: source.seeds,
        energies: source.energies,
        weights: source.weights,
        parent_in: source.parent_nuclides,
        positions: source.positions,
        directions: source.directions,
        log_energy_grid: inputs.log_energy_grid,
        xs_total_per_material: inputs.xs_total,
        xs_coherent_per_material: inputs.xs_coherent,
        xs_incoherent_per_material: inputs.xs_incoherent,
        xs_photoelectric_per_material: inputs.xs_photoelectric,
        xs_pair_per_material: inputs.xs_pair,
        heating_xs_per_material: inputs.xs_heating,
        rayleigh_x2: inputs.rayleigh_x2,
        rayleigh_cdf: inputs.rayleigh_cdf,
        rayleigh_n_points: inputs.rayleigh_n_points,
        tally_n_parent: tallies.n_parent_per_tally,
        tally_parent_offsets: tallies.parent_offsets,
        tally_parent_ids: tallies.parent_ids,
        ttb_e_grid_log: inputs.ttb.e_grid_log,
        ttb_electron_pdf: inputs.ttb.electron_pdf,
        ttb_electron_cdf: inputs.ttb.electron_cdf,
        ttb_electron_yield: inputs.ttb.electron_yield,
        ttb_has_data: inputs.ttb.has_data,
        dop_pz_grid: inputs.doppler.pz_grid,
        dop_electron_pdf: inputs.doppler.electron_pdf,
        dop_binding_energy: inputs.doppler.binding_energy,
        dop_profile_pdf: inputs.doppler.profile_pdf,
        dop_profile_cdf: inputs.doppler.profile_cdf,
        dop_tail_slope: inputs.doppler.profile_tail_slope,
        dop_negative_mass: inputs.doppler.profile_negative_mass,
        dop_n_shells: inputs.doppler.n_shells,
        dop_has_data: inputs.doppler.has_data,
        dop_subshell_idx: inputs.doppler.subshell_idx,
        dop_subshell_w0: inputs.doppler.subshell_w0,
        dop_subshell_cnt: inputs.doppler.subshell_cnt,
        iff_x: inputs.iff.x,
        iff_s: inputs.iff.s,
        iff_n_points: inputs.iff.n_points,
        iff_has_data: inputs.iff.has_data,
        ar_has_data: inputs.atomic_relaxation.has_data,
        ar_n_shells: inputs.atomic_relaxation.n_shells,
        ar_binding_energy: inputs.atomic_relaxation.binding_energy,
        ar_pe_subshell_xs_log: inputs.atomic_relaxation.pe_subshell_xs_log,
        ar_n_trans: inputs.atomic_relaxation.n_trans,
        ar_trans_primary: inputs.atomic_relaxation.trans_primary,
        ar_trans_secondary: inputs.atomic_relaxation.trans_secondary,
        ar_trans_energy: inputs.atomic_relaxation.trans_energy,
        ar_trans_cum_prob: inputs.atomic_relaxation.trans_cum_prob,
        ttb_positron_pdf: inputs.ttb.positron_pdf,
        ttb_positron_cdf: inputs.ttb.positron_cdf,
        ttb_positron_yield: inputs.ttb.positron_yield,
        pair_has_data: inputs.pair.has_data,
        pair_r_z: inputs.pair.r_z,
        pair_a: inputs.pair.a,
        pair_c: inputs.pair.c,
        elem_macro_total: inputs.element_select.elem_macro_total,
        mat_elem_meta: inputs.element_select.mat_elem_meta,
        run_params: run_params(inputs, windows_at_birth),
        vr_params: vr.params,
    }
}

/// The kernel's per-run scalars.
fn run_params(
    inputs: &PhotonTransportInputs,
    windows_at_birth: bool,
) -> [f64; PHOTON_RUN_PARAMS_LEN] {
    let mut params = [0.0; PHOTON_RUN_PARAMS_LEN];
    params[PHOTON_PARAM_CUTOFF] = inputs.photon_cutoff_energy;
    params[PHOTON_PARAM_AR_SHELL_STRIDE] = inputs.atomic_relaxation.shell_stride as f64;
    params[PHOTON_PARAM_AR_TRANS_STRIDE] = inputs.atomic_relaxation.trans_stride as f64;
    params[PHOTON_PARAM_WINDOW_AT_BIRTH] = f64::from(u8::from(windows_at_birth));
    params
}

/// Panic on tables whose lengths disagree, which the kernel would read as
/// another table's values.
fn check(source: &PhotonSource, inputs: &PhotonTransportInputs) {
    let same = |what: &str, len: usize, expected: usize| {
        assert_eq!(len, expected, "photon inputs: length of {what}");
    };
    let n = source.seeds.len();
    same("weights", source.weights.len(), n);
    same("parent_nuclides", source.parent_nuclides.len(), n);

    let geometry = &inputs.geometry;
    let n_surfaces = geometry.surface_types.len();
    same(
        "cell_to_material",
        geometry.cell_to_material.len(),
        geometry.n_cells(),
    );
    same(
        "surface_boundaries",
        geometry.surface_boundaries.len(),
        n_surfaces,
    );

    let n_grid = inputs.log_energy_grid.len();
    let n_materials = inputs.xs_total.len() / n_grid.max(1);
    same(
        "xs_coherent",
        inputs.xs_coherent.len(),
        n_materials * n_grid,
    );
    same("xs_heating", inputs.xs_heating.len(), n_materials * n_grid);

    // The per-element tables have a row for each element of each material.
    let n_slab = inputs.rayleigh_n_points.len();
    let elements = &inputs.element_select;
    same(
        "rayleigh_x2",
        inputs.rayleigh_x2.len(),
        n_slab * MAX_RAYLEIGH_FF,
    );
    same(
        "rayleigh_cdf",
        inputs.rayleigh_cdf.len(),
        n_slab * MAX_RAYLEIGH_FF,
    );
    same(
        "mat_elem_meta",
        elements.mat_elem_meta.len(),
        n_materials * 2,
    );
    same(
        "elem_macro_total",
        elements.elem_macro_total.len(),
        n_slab.max(1) * n_grid,
    );
    let relaxation = &inputs.atomic_relaxation;
    let n_trans = relaxation.n_shells.len() * relaxation.shell_stride;
    same("n_trans", relaxation.n_trans.len(), n_trans);
    same(
        "trans_cum_prob",
        relaxation.trans_cum_prob.len(),
        n_trans * relaxation.trans_stride,
    );
}
