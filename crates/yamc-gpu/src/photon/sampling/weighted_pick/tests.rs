//! The GPU's picks, of the transitions that fill a vacancy, against the probabilities
//! the CPU picks by.

#![cfg(not(target_os = "macos"))]

use std::path::Path;
use std::sync::Arc;

use super::run_pick_by_weight;
use crate::extract_atomic_relaxation_for_gpu;
use crate::{GpuContext, GpuInitError};
use yamc_element::photon_arrow::read_photon_interaction_from_arrow;

#[test]
fn gpu_transitions_are_picked_by_probability() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(GpuInitError::NoF64Adapter) => {
            println!("no Vulkan f64 adapter -- skipping");
            return;
        }
    };

    let fe = Arc::new(
        read_photon_interaction_from_arrow(Path::new("../yamc/tests/Fe.arrow"))
            .expect("load Fe.arrow photon data"),
    );
    // Iron twice, so that the second's tables start further on.
    let iron = ("Fe".to_string(), fe.clone(), 1.0_f64);
    let ar = extract_atomic_relaxation_for_gpu(&[vec![iron.clone(), iron]], &fe.energy);
    assert_eq!(ar.n_shells[1] as usize, fe.shells.len());

    const N: usize = 400_000;
    let seeds: Vec<u32> = (0..N as u32)
        .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(17))
        .collect();
    for (s, shell) in fe.shells.iter().enumerate() {
        let transitions = shell.transitions.list();
        let row = ar.shell_stride + s;
        assert_eq!(ar.n_trans[row] as usize, transitions.len());
        if transitions.is_empty() {
            continue;
        }
        let first = row * ar.trans_stride;
        let picked = run_pick_by_weight(
            &ctx,
            &seeds,
            first as u32,
            transitions.len() as u32,
            &ar.trans_keep,
            &ar.trans_other,
        );
        let mut counts = vec![0usize; transitions.len()];
        for at in picked {
            counts[at as usize - first] += 1;
        }
        for (i, (count, t)) in counts.iter().zip(transitions).enumerate() {
            assert_eq!(ar.trans_energy[first + i], t.energy);
            let got = *count as f64 / N as f64;
            let sigma = (t.probability * (1.0 - t.probability) / N as f64).sqrt();
            assert!(
                (got - t.probability).abs() < 5.5 * sigma + 1e-9,
                "shell {s}, transition {i}: {got}, not {}",
                t.probability
            );
        }
    }
}
