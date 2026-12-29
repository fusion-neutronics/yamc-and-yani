//! Every history of a run, on every thread, and the sums of what they tally.

use super::scoring::ScoreTables;
use super::{transport_one_particle, CollisionRecord, PendDrain, TwinRun};
use crate::common::geometry::bvh_cell_finding::build_and_flatten_bvh;
use crate::common::lost_particles::{LostParticleRecord, LostParticleResult, LOST_RECORD_CAPACITY};
use crate::common::tallies::TalliesPack;
use crate::neutron::transport::validate::validate_transport_inputs;
use crate::neutron::transport::{
    unpack_tally_outputs, FissionBankInputs, MultiCellResult, PhotonBankResult, TransportInputs,
    VarianceReductionInputs,
};
use rayon::prelude::*;

/// Histories one task runs, so its tally buffer is allocated once for many.
const CHUNK: usize = 4096;

/// What a run of consecutive histories produced.
#[derive(Default)]
struct Histories {
    alive: Vec<u32>,
    n_steps: Vec<u32>,
    final_energies: Vec<f64>,
    tally_acc: Vec<u64>,
    /// The kernel's lost-particle counter and capped record list.
    lost: LostParticleResult,
    n_spilled_secondaries: u64,
    max_pend_depth: u32,
    pend_depth_hist: Vec<u64>,
    /// One collision trace per history, when they are captured.
    traces: Vec<Vec<CollisionRecord>>,
}

impl Histories {
    fn run(&mut self, run: &TwinRun, i: usize, capture_trace: bool) {
        let mut trace = capture_trace.then(Vec::new);
        let outcome = transport_one_particle(run, i, &mut self.tally_acc, trace.as_mut());
        self.alive.push(outcome.alive);
        self.n_steps.push(outcome.n_steps);
        self.final_energies.push(outcome.final_energy);
        self.n_spilled_secondaries += outcome.n_spilled as u64;
        self.max_pend_depth = self.max_pend_depth.max(outcome.max_pend_depth);
        let depth = outcome.peak_pend_depth as usize;
        if self.pend_depth_hist.len() <= depth {
            self.pend_depth_hist.resize(depth + 1, 0);
        }
        self.pend_depth_hist[depth] += 1;
        if let Some(record) = outcome.lost {
            self.lost.count += 1;
            self.keep_lost([record]);
        }
        self.traces.extend(trace);
    }

    fn keep_lost(&mut self, records: impl IntoIterator<Item = LostParticleRecord>) {
        let room = LOST_RECORD_CAPACITY - self.lost.records.len();
        self.lost.records.extend(records.into_iter().take(room));
    }

    /// Add the histories that follow these.
    fn append(&mut self, next: Self) {
        self.alive.extend(next.alive);
        self.n_steps.extend(next.n_steps);
        self.final_energies.extend(next.final_energies);
        for (sum, x) in self.tally_acc.iter_mut().zip(next.tally_acc) {
            *sum = sum.wrapping_add(x);
        }
        self.lost.count += next.lost.count;
        self.keep_lost(next.lost.records);
        self.n_spilled_secondaries += next.n_spilled_secondaries;
        self.max_pend_depth = self.max_pend_depth.max(next.max_pend_depth);
        if self.pend_depth_hist.len() < next.pend_depth_hist.len() {
            self.pend_depth_hist.resize(next.pend_depth_hist.len(), 0);
        }
        for (sum, x) in self.pend_depth_hist.iter_mut().zip(next.pend_depth_hist) {
            *sum += x;
        }
        self.traces.extend(next.traces);
    }
}

/// `run_multi_cell_transport` in plain Rust, on every thread.
///
/// `pend_drain` is `PendDrain::Lifo`, the kernel's order, except in the test
/// that the order does not matter. The tallies agree either way; `alive`,
/// `n_steps` and `final_energies` describe a history's last particle and match
/// the kernel's only under `Lifo`.
///
/// `capture_trace` returns each history's collisions, to compare with the
/// production CPU's track capture; without it that vector is empty.
#[allow(clippy::too_many_arguments)]
pub fn run_multi_cell_transport_cpu(
    inputs: &TransportInputs,
    tallies: &TalliesPack,
    xs_score_per_mt: &[f64],
    vr: &VarianceReductionInputs,
    fission_bank: &FissionBankInputs,
    max_steps: u32,
    capture_trace: bool,
    pend_drain: PendDrain,
) -> (MultiCellResult, Vec<Vec<CollisionRecord>>) {
    validate_transport_inputs(inputs, tallies);
    let n = inputs.seeds.len();
    let n_cells = inputs.geometry.n_cells();
    let cell_surfaces = crate::common::geometry::cell_surfaces::cell_surface_lists(
        &inputs.geometry.region_program,
        n_cells,
        inputs.geometry.surface_types.len(),
    );
    let n_grid = inputs.log_energy_grid.len();
    let n_materials = inputs.target_mass_per_material.len();

    let total_out_len = tallies.total_out_len() as usize;
    let (bvh_aabbs, bvh_meta, bvh_prims, bvh_unb) =
        build_and_flatten_bvh(&inputs.geometry.cell_aabbs);
    let run = TwinRun {
        inputs,
        bvh_aabbs: &bvh_aabbs,
        bvh_meta: &bvh_meta,
        bvh_prims: &bvh_prims,
        bvh_unb: &bvh_unb,
        cell_surfaces: &cell_surfaces,
        scores: ScoreTables {
            tallies,
            n_cells,
            n_grid,
            per_mt: xs_score_per_mt,
            n_mts: xs_score_per_mt.len() / (n_materials * n_grid).max(1),
        },
        max_steps,
        pend_drain,
        vr,
        fission_bank_enabled: fission_bank.is_on(),
    };

    // Histories are independent and the tallies are integers, so summing the
    // chunks gives the bits one serial loop over all of them would.
    let mut chunks = (0..n)
        .into_par_iter()
        .step_by(CHUNK)
        .map(|start| {
            let end = (start + CHUNK).min(n);
            let mut out = Histories {
                tally_acc: vec![0u64; total_out_len],
                ..Default::default()
            };
            for i in start..end {
                out.run(&run, i, capture_trace);
            }
            out
        })
        .collect::<Vec<_>>()
        .into_iter();
    let mut all = chunks.next().unwrap_or_else(|| Histories {
        tally_acc: vec![0u64; total_out_len],
        ..Default::default()
    });
    chunks.for_each(|c| all.append(c));

    let tally_outputs = unpack_tally_outputs(&all.tally_acc, tallies);

    (
        MultiCellResult {
            alive: all.alive,
            n_steps: all.n_steps,
            final_energies: all.final_energies,
            tally_outputs,
            // The CPU mirror is the per-step (mean-only) reference; it emits no
            // per-history sum-of-squares or per-source accumulator (batch-free
            // variance is GPU-only).
            tally_sum_sq: Vec::new(),
            hist_tally_total: Vec::new(),
            src_acc: Vec::new(),
            bank_source_idx: Vec::new(),
            n_bins_per_tally: tallies.n_bins_per_tally.clone(),
            n_cells,
            // The CPU mirror does not emit coupled photons (that is
            // GPU-only); the bank is empty.
            photon_bank: PhotonBankResult::default(),
            lost: all.lost,
            n_spilled_secondaries: all.n_spilled_secondaries,
            max_pend_depth: all.max_pend_depth,
            pend_depth_hist: all.pend_depth_hist,
        },
        all.traces,
    )
}
