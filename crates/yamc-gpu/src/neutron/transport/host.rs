//! Launching the neutron transport kernel: check the inputs, upload them,
//! dispatch the histories, read the result back. The kernel itself is
//! `super::kernel`.

use cubecl::prelude::*;

// The packed tables' column layout, the kernel's launcher and its descriptor
// count come from the parent, which this driver is one half of.
use super::kernel::{BANK_SLOTS_PER_STEP, PAUSED_LAYOUT};
use super::tables::*;
use super::validate::validate_transport_inputs;
use super::*;
use crate::common::dispatch_slices::{Relay, NEUTRON_SLICE};
use crate::common::launch::{
    check_surface_map, idle_client, upload_geometry, Buffer, Dispatches, Geometry, LaunchResult,
    OutputBuffers, Tallies, OUTPUT_BINDINGS,
};
use crate::common::particle_bank::{count_nxn_spills, BANK_F64_STRIDE, BANK_U32_STRIDE};
use crate::common::tallies::TallyVarianceMode;
use crate::neutron::variance_reduction::VR_WW_ON;
use crate::Client;

const WORKGROUP_SIZE: u32 = 64;

/// How many buffers the kernel binds: its groups, the bank, and four it takes
/// one by one.
const BINDINGS: u32 = Source::BINDINGS
    + Geometry::BINDINGS
    + Materials::BINDINGS
    + Nuclides::BINDINGS
    + ThermalTables::BINDINGS
    + Reactions::BINDINGS
    + FissionSpectra::BINDINGS
    + 3 * AngleTables::BINDINGS
    + OutgoingEnergies::BINDINGS
    + CorrelatedTables::BINDINGS
    + KalbachMann::BINDINGS
    + Evaporation::BINDINGS
    + Maxwell::BINDINGS
    + Watt::BINDINGS
    + ProbabilityTables::BINDINGS
    + Tallies::BINDINGS
    + ReactionRates::BINDINGS
    + PhotonProduction::BINDINGS
    + PhotonSpectra::BINDINGS
    + DecayProduction::BINDINGS
    + OUTPUT_BINDINGS
    + 5
    + 4;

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
    let client = &idle_client(ctx, "multi_cell_transport_kernel", BINDINGS);
    let source = Source::upload(client, inputs);
    let geometry = upload_geometry(client, &inputs.geometry);
    let materials = Materials::upload(client, inputs);
    let fission_eout = FissionSpectra::upload(client, &inputs.fission_eout);
    let reactions = Reactions::upload(client, inputs);
    let angle = AngleTables::upload(client, &inputs.angle);
    let eout = OutgoingEnergies::upload(client, &inputs.eout);
    let corr = CorrelatedTables::upload(client, &inputs.corr);
    let elastic_angle = AngleTables::upload(client, &inputs.elastic_angle);
    let km = KalbachMann::upload(client, &inputs.km);
    let evap = Evaporation::upload(client, &inputs.evap);
    let maxwell = Maxwell::upload(client, &inputs.maxwell);
    let watt = Watt::upload(client, &inputs.watt);
    let urr = ProbabilityTables::upload(client, &inputs.urr);
    let tally_tables = Tallies::upload(client, tallies);
    let rates = ReactionRates::upload(client, xs_score_per_mt, tallies);
    let vr_params = Buffer::of(client, &vr.params);
    let free_gas_threshold = Buffer::of(client, &[inputs.free_gas_threshold]);
    let photon_production = PhotonProduction::upload(client, coupled);
    let photon_angle = AngleTables::upload(client, &coupled.angle);
    let photon_eout = PhotonSpectra::upload(client, coupled);
    let decay_production = DecayProduction::upload(client, decay);
    let nuclides = Nuclides::upload(client, &inputs.nuclide_select);
    let sab = ThermalTables::upload(client, &inputs.nuclide_select.thermal);
    let fission_bank_enabled = Buffer::of(client, &fission_bank.enabled);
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
        multi_cell_transport_kernel::launch(
            client,
            dispatch.groups(WORKGROUP_SIZE),
            CubeDim::new_1d(WORKGROUP_SIZE),
            source.args(),
            dispatch.range.arg(),
            geometry.args(),
            materials.args(),
            fission_eout.args(),
            reactions.args(),
            angle.args(),
            eout.args(),
            corr.args(),
            elastic_angle.args(),
            km.args(),
            evap.args(),
            maxwell.args(),
            watt.args(),
            urr.args(),
            tally_tables.args(),
            rates.args(),
            vr_params.arg(),
            free_gas_threshold.arg(),
            photon_production.args(),
            photon_angle.args(),
            photon_eout.args(),
            decay_production.args(),
            nuclides.args(),
            sab.args(),
            fission_bank_enabled.arg(),
            bank.args(),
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

    fn args(&self) -> BankLaunch {
        BankLaunch::new(
            self.f64s.arg(),
            self.u32s.arg(),
            self.count.arg(),
            self.overflow.arg(),
            self.source_idx.arg(),
        )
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
