//! The GPU's Rayleigh cosines against the CPU's, on the same tables.

#![cfg(not(target_os = "macos"))]

use std::path::Path;

use super::run_rayleigh;
use crate::photon::xs::form_factors::ElementTables;
use crate::{GpuContext, GpuInitError};
use rand::SeedableRng;
use yamc_element::photon::MASS_ELECTRON_EV;
use yamc_element::photon_arrow::read_photon_interaction_from_arrow;

#[test]
fn gpu_rayleigh_matches_cpu_distribution() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(GpuInitError::NoF64Adapter) => {
            println!("no Vulkan f64 adapter -- skipping");
            return;
        }
    };

    let load = |name: &str| {
        read_photon_interaction_from_arrow(Path::new(&format!("../yamc/tests/{name}.arrow")))
            .expect("load photon data")
    };
    let elements = [load("Li"), load("Fe")];
    let tables = ElementTables::new(elements.iter().map(|e| &e.coherent_int_form_factor));

    const N: usize = 200_000;
    let seeds: Vec<u32> = (0..N as u32)
        .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(7))
        .collect();
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xBEEF);
    for (i, element) in elements.iter().enumerate() {
        for energy in [2.0e3, 2.0e4, 1.0e5, 1.0e6] {
            let mut gpu = run_rayleigh(&ctx, &seeds, energy, i as u32, &tables);
            assert!(gpu.iter().all(|mu| (-1.0..=1.0).contains(mu)));
            let alpha = energy / MASS_ELECTRON_EV;
            let mut cpu: Vec<f64> = (0..N)
                .map(|_| element.rayleigh_scatter(alpha, &mut rng))
                .collect();
            gpu.sort_by(f64::total_cmp);
            cpu.sort_by(f64::total_cmp);
            // The largest distance between the two cumulative distributions, at
            // the CPU's values.
            let distance = cpu.iter().enumerate().map(|(k, &mu)| {
                (gpu.partition_point(|&g| g <= mu) as f64 - (k + 1) as f64).abs() / N as f64
            });
            let distance = distance.fold(0.0, f64::max);
            // The chance of more than this is 1e-6.
            assert!(
                distance < 2.7 * (2.0 / N as f64).sqrt(),
                "element {i} at {energy} eV: {distance}"
            );
        }
    }
}
