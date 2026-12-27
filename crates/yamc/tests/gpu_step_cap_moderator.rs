//! GPU vs CPU integral flux for a strong, near-pure scatterer.
//!
//! The CPU transport loop runs every history to completion (it ignores
//! `gpu_max_steps_per_particle` entirely). The GPU kernel cannot loop
//! unbounded, so it caps each history at `gpu_max_steps_per_particle` steps.
//! A cap of 1000 is too low: a 14.06 MeV neutron in a 35 cm pure-H2 sphere --
//! which undergoes many hundreds of elastic collisions before leaking (H2
//! barely absorbs) -- is truncated mid-history on the GPU. Its remaining track
//! length is never scored, so the GPU integral flux comes out ~10% LOW (ratio
//! ~0.90) while the CPU is unaffected.
//!
//! The default cap is therefore 100000 (the loop still exits the instant a
//! particle leaks or is absorbed, so it is free for fast cases). This test pins
//! the behaviour: with the default cap the GPU/CPU flux ratio must be within
//! statistical noise. A 1000-step cap is also exercised: a binding cap is an
//! error rather than a warning, because the under-counted flux it produces is
//! not a valid answer, so that case asserts the refusal.

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use crate::common::setup::{loaded_material, point_neutrons, sphere_geometry};
use std::sync::Arc;

use yamc::model::{Model, TransportSettings};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, Score};
use yamc_tallies::tally::Tally;

fn sphere(
    nuclide: &str,
    arrow: &str,
    seed: u64,
    max_steps: u32,
) -> (Model, Arc<Tally>, TransportSettings) {
    let material = loaded_material(nuclide, 1.0, arrow);
    let geometry = sphere_geometry(35.0, material);
    let source = point_neutrons(14.06e6);
    let n_particles = 80_000;
    let mut tally = Tally::new();
    tally.filters.push(Filter::Cell(CellFilter::from_id(1)));
    tally.scores = vec![Score::Flux(FluxScore)];
    tally.reset_accumulation();
    let tally = Arc::new(tally);
    let mut model = Model::new(geometry, vec![source], vec![Arc::clone(&tally)]);
    model.gpu_max_steps_per_particle = max_steps;
    let settings = TransportSettings {
        total_particles: Some(n_particles),
        seed,
        threads: Some(1),
        ..Default::default()
    };
    (model, tally, settings)
}

fn cpu_flux(max_steps: u32) -> f64 {
    let (mut m, t, settings) = sphere("H2", "tests/H2.arrow", 7, max_steps);
    m.simulate_transport(&settings).unwrap();
    t.get_mean().iter().sum::<f64>()
}

fn gpu_flux(max_steps: u32) -> f64 {
    let (mut m, t, settings) = sphere("H2", "tests/H2.arrow", 7, max_steps);
    yamc::gpu::run_on_gpu(&mut m, &settings).expect("GPU dispatch");
    t.get_mean().iter().sum::<f64>()
}

fn gpu_run(max_steps: u32) -> Result<yamc::gpu::GpuRunResult, yamc::gpu::GpuDispatchError> {
    let (mut m, _t, settings) = sphere("H2", "tests/H2.arrow", 7, max_steps);
    yamc::gpu::run_on_gpu(&mut m, &settings)
}

#[test]
fn gpu_h2_flux_matches_cpu_with_default_step_cap() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping -- no GPU with f64 compute available");
        return;
    }
    // Default cap (100000 in Model::new) -- must agree with CPU.
    let cpu = cpu_flux(100_000);
    let gpu = gpu_flux(100_000);
    let ratio = gpu / cpu;
    eprintln!("H2 r=35 default cap: CPU = {cpu:.4e}  GPU = {gpu:.4e}  ratio = {ratio:.4}");
    assert!(
        (0.98..1.02).contains(&ratio),
        "H2 GPU/CPU flux ratio {ratio:.4} outside [0.98, 1.02] with the \
         default step cap -- the GPU step cap may be truncating histories"
    );
}

#[test]
fn gpu_h2_low_step_cap_is_refused() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping -- no GPU with f64 compute available");
        return;
    }
    // The CPU ignores the cap (runs to completion). The GPU honours it, and
    // at 1000 steps a 14 MeV neutron in 35 cm of H2 is still scattering, so
    // histories truncate and the flux would come out ~10% LOW. That is an
    // error, raised at the first launch that truncates, so the under-counted
    // flux is never returned at all: a warning gated on `verbose.summary` would
    // let a `verbose=[]` run return the deficit in silence. If the GPU ever
    // stops truncating H2 at 1000 (e.g. the cap semantics change) this test
    // should be revisited.
    match gpu_run(1_000) {
        Err(yamc::gpu::GpuDispatchError::HistoriesTruncated {
            truncated,
            launched,
            max_steps,
        }) => {
            eprintln!("H2 r=35 cap=1000: {truncated} of {launched} truncated at {max_steps}");
            assert_eq!(max_steps, 1_000);
            assert!(truncated > 0 && truncated <= launched);
            // The message has to carry the remedy, since it is all the user sees.
            let msg = yamc::gpu::GpuDispatchError::HistoriesTruncated {
                truncated,
                launched,
                max_steps,
            }
            .to_string();
            assert!(msg.contains("gpu_max_steps_per_particle=1000"), "{msg}");
            assert!(msg.contains("Raise gpu_max_steps_per_particle"), "{msg}");
        }
        Err(other) => panic!("expected HistoriesTruncated, got {other}"),
        Ok(_) => panic!(
            "expected the 1000-step cap to truncate H2 histories and fail the run \
             (~10% of the flux would be lost); it ran to completion instead"
        ),
    }
}
