//! Launching the photon transport kernel: check the inputs, upload them,
//! dispatch the histories, read the result back.

use cubecl::prelude::*;

use super::kernel::*;
use super::tables::*;
use crate::common::dispatch_slices::PHOTON_SLICE;
use crate::common::launch::{
    check_surface_map, idle_client, upload_geometry, Buffer, Dispatches, Geometry, LaunchResult,
    OutputBuffers, Tallies, OUTPUT_BINDINGS,
};
use crate::common::tallies::{TalliesPack, TallyVarianceMode};
use crate::neutron::variance_reduction::{VarianceReductionInputs, VR_WW_ON};
use crate::photon::sampling::compton_doppler::BoundElectrons;
use crate::photon::sampling::element_table::PointTables;
use crate::photon::transport_inputs::{PhotonSource, PhotonTransportInputs};
use crate::GpuContext;

/// Keeps `groups = n / 128` under Vulkan's per-dimension limit (65535) up to
/// 8.4M histories a launch.
const WORKGROUP_SIZE: u32 = 128;

/// How many buffers the kernel binds: its groups, and three it takes one by one.
const BINDINGS: u32 = PhotonSourceTables::BINDINGS
    + Geometry::BINDINGS
    + PhotonMaterials::BINDINGS
    + 2 * PointTables::BINDINGS
    + BoundElectrons::BINDINGS
    + AtomicRelaxation::BINDINGS
    + PairProduction::BINDINGS
    + ThickTarget::BINDINGS
    + Tallies::BINDINGS
    + ParentBins::BINDINGS
    + OUTPUT_BINDINGS
    + 3;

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
    let client = &idle_client(ctx, "multi_cell_photon_transport_kernel", BINDINGS);
    let source_tables = PhotonSourceTables::upload(client, source);
    let geometry = upload_geometry(client, &inputs.geometry);
    let materials = PhotonMaterials::upload(client, inputs);
    let coherent = PointTables::upload(client, &inputs.coherent_form_factors);
    let tally_tables = Tallies::upload(client, tallies);
    let parents = ParentBins::upload(client, tallies);
    let ttb = ThickTarget::upload(client, &inputs.ttb);
    let bound = BoundElectrons::upload(client, &inputs.compton_electrons);
    let incoherent = PointTables::upload(client, &inputs.incoherent_form_factors);
    let ar = AtomicRelaxation::upload(client, &inputs.atomic_relaxation);
    let pair = PairProduction::upload(client, &inputs.pair);
    let run_params = Buffer::of(client, &run_params(inputs, windows_at_birth));
    let vr_params = Buffer::of(client, &vr.params);
    let out = OutputBuffers::new(client, n, tallies, max_steps, variance);
    let resumable = vr.params[VR_WW_ON] != 0.0;

    let mut dispatches = Dispatches::new(client, &PHOTON_SLICE, &PAUSED_LAYOUT, n, resumable);
    while let Some(dispatch) = dispatches.next() {
        multi_cell_photon_transport_kernel::launch(
            client,
            dispatch.groups(WORKGROUP_SIZE),
            CubeDim::new_1d(WORKGROUP_SIZE),
            source_tables.args(),
            dispatch.range.arg(),
            geometry.args(),
            materials.args(),
            coherent.args(),
            tally_tables.args(),
            parents.args(),
            ttb.args(),
            bound.args(),
            incoherent.args(),
            ar.args(),
            pair.args(),
            run_params.arg(),
            vr_params.arg(),
            out.ends(),
            out.scores(),
            out.lost(),
            dispatches.paused.args(),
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
    let n_slab = inputs.coherent_form_factors.n_elements();
    let elements = &inputs.element_select;
    same(
        "incoherent_form_factors",
        inputs.incoherent_form_factors.n_elements(),
        n_slab,
    );
    same(
        "compton_electrons",
        inputs.compton_electrons.range.len(),
        2 * n_slab,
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
        "trans_keep",
        relaxation.trans_keep.len(),
        n_trans * relaxation.trans_stride,
    );
}
