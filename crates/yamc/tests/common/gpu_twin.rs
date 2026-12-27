//! Driver for the GPU kernel's exact CPU twin (`run_multi_cell_transport_cpu`).
//!
//! The twin needs no GPU: it is pure CPU code pinned bit-equal to the kernel by
//! the `cpu_gpu_equivalence_*` tests in `yamc-gpu`. So a twin-vs-production-CPU
//! test runs in CI, where an on-hardware test cannot.

use yamc_gpu::common::tallies::TalliesPack;
use yamc_gpu::neutron::transport::{
    run_multi_cell_transport_cpu, FissionBankInputs, MultiCellResult, PendDrain, TransportInputs,
    VarianceReductionInputs,
};

/// The analog, bank-less twin over `inputs`, scoring into `pack`, with at most
/// `max_steps` steps per history.
pub fn run_twin(inputs: &TransportInputs, pack: &TalliesPack, max_steps: u32) -> MultiCellResult {
    run_multi_cell_transport_cpu(
        inputs,
        pack,
        &[],
        &VarianceReductionInputs::off(),
        &FissionBankInputs::off(),
        max_steps,
        false,
        PendDrain::Lifo,
    )
    .0
}

/// Reaction class: 0 elastic, 1 inelastic/scatter-with-multiplicity, 2 fission,
/// 3 absorption (capture / charged-particle).
pub fn class_of(mt: i32) -> u8 {
    match mt {
        2 => 0,
        18 => 2,
        16 | 17 => 1, // (n,2n), (n,3n)
        51..=93 => 1, // discrete + continuum inelastic; twin slots 41/42 -> 92/93
        _ => 3,       // 102 capture, 103/104/107 charged-particle, ...
    }
}
