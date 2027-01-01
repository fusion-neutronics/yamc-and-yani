//! Per-mechanism GPU-vs-CPU test for the polar (µ, φ) direction rotation
//! extracted into `kernels::rotate_mu_phi` (the formula the photon kernel
//! uses for Compton/Rayleigh/electron/positron/fluorescence directions).
//! Deterministic: sweeps directions (including near-axial, where the
//! broomstick's long scattered tracks live), µ, and φ, and compares
//! component-wise against the CPU reference
//! `yamc_physics::neutron::interaction::rotate_direction_fast`.
//!
//!   cargo test -p yamc-gpu --release --test integration gpu_rotate_mu_phi:: -- --test-threads=1 --nocapture

#![cfg(not(target_os = "macos"))]

use super::run_rotate_mu_phi;
use crate::{GpuContext, GpuInitError};
use yamc_physics::neutron::interaction::rotate_direction_fast;

#[test]
fn gpu_rotate_mu_phi_matches_cpu() {
    let ctx = match GpuContext::new() {
        Ok(c) => c,
        Err(GpuInitError::NoF64Adapter) => {
            println!("no Vulkan f64 adapter -- skipping");
            return;
        }
    };

    // From one pole to the other, and both exactly.
    let mut dirs: Vec<[f64; 3]> = Vec::new();
    for &cz in &[
        1.0_f64, 0.999_999, 0.999, 0.99, 0.9, 0.7, 0.5, 0.2, 0.0, -0.2, -0.5, -0.9, -0.999,
        -0.999_999, -1.0,
    ] {
        let sz = (1.0 - cz * cz).max(0.0).sqrt();
        for &az in &[0.0_f64, 0.7, 1.9, 3.6, 5.1] {
            dirs.push([sz * az.cos(), sz * az.sin(), cz]);
        }
    }
    let mus: Vec<f64> = vec![
        -1.0, -0.95, -0.7, -0.4, -0.1, 0.0, 0.1, 0.3, 0.6, 0.85, 0.99, 1.0,
    ];
    let phis: Vec<f64> = (0..16)
        .map(|i| i as f64 * std::f64::consts::TAU / 16.0)
        .collect();

    // Cartesian product.
    let mut d_flat = Vec::new();
    let mut m_flat = Vec::new();
    let mut p_flat = Vec::new();
    for d in &dirs {
        for &mu in &mus {
            for &phi in &phis {
                d_flat.extend_from_slice(d);
                m_flat.push(mu);
                p_flat.push(phi);
            }
        }
    }
    let n = m_flat.len();
    let gpu = run_rotate_mu_phi(&ctx, &d_flat, &m_flat, &p_flat);

    for i in 0..n {
        let [x, y, z] = [0, 1, 2].map(|k| d_flat[3 * i + k]);
        let cpu = rotate_direction_fast(x, y, z, m_flat[i], p_flat[i]);
        for k in 0..3 {
            assert!(
                (gpu[3 * i + k] - cpu[k]).abs() < 1e-14,
                "({x}, {y}, {z}) by {} and {}: {:?}, on the CPU {cpu:?}",
                m_flat[i],
                p_flat[i],
                &gpu[3 * i..3 * i + 3]
            );
        }
    }
}
