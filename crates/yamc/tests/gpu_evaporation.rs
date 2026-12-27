//! GPU Evaporation E_out distribution test.
//!
//! C12's continuum (MT 91) and (n,n'p) (MT 28) channels use the Evaporation
//! energy distribution (`p(E_out) ~ E_out · exp(-E_out/θ(E_in))`, `0 < E_out <
//! E_in - u`). Falling through to closed-form Q-value energy for those slots
//! would give a single fixed E_out per E_in instead of the actual continuum
//! spectrum. C12 is a common moderator, so the gap matters in real workloads.
//!
//! The kernel samples E_out via the standard rejection algorithm (`E = -ln((1 -
//! v·xi1)·(1 - v·xi2))`, accept when `E ≤ y = (E_in - u) / θ`, `E_out = E · θ`)
//! using the slot's tabulated `θ(E_in)` and restriction energy `u`. mu_sampled
//! comes from the angular table (UAE) or the isotropic fallback (top-level
//! Evaporation).
//!
//! This test runs CPU and GPU on a 14 MeV C12 sphere and asserts the integrated
//! flux ratio is close to 1. The closed-form fallback would bias it at every MT
//! 28 / MT 91 collision.

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use crate::common::setup::{loaded_material, point_neutrons, sphere_geometry};
use std::sync::Arc;

use yamc::model::{Model, TransportSettings};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, Score};
use yamc_tallies::tally::Tally;

fn c12_sphere(
    seed: u64,
    radius: f64,
    source_energy: f64,
) -> (Model, Arc<Tally>, TransportSettings) {
    let material = loaded_material("C12", 2.26, "tests/C12.arrow");
    let geometry = sphere_geometry(radius, material);
    let source = point_neutrons(source_energy);
    let n_particles = 20_000;
    let mut tally = Tally::new();
    tally.filters.push(Filter::Cell(CellFilter::from_id(1)));
    tally.scores = vec![Score::Flux(FluxScore)];
    tally.reset_accumulation();
    let tally = Arc::new(tally);
    let mut model = Model::new(geometry, vec![source], vec![Arc::clone(&tally)]);
    model.gpu_max_steps_per_particle = 10_000;
    let settings = TransportSettings {
        total_particles: Some(n_particles),
        seed,
        threads: Some(1),
        ..Default::default()
    };
    (model, tally, settings)
}

#[test]
fn gpu_evaporation_c12_matches_cpu() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping -- no GPU with f64 compute available");
        return;
    }
    // C12 sphere, 14 MeV source. MT 91 (continuum) and MT 28
    // ((n,n'p)) both use Evaporation. Closed-form Q-value energy for these
    // would bias the spectrum; the rejection sampler matches CPU within
    // statistical noise.
    let (mut cpu_m, cpu_t, settings) = c12_sphere(42, 10.0, 14.06e6);
    cpu_m.simulate_transport(&settings).unwrap();
    let cpu = cpu_t.get_mean().iter().sum::<f64>();
    let (mut gpu_m, gpu_t, settings) = c12_sphere(42, 10.0, 14.06e6);
    yamc::gpu::run_on_gpu(&mut gpu_m, &settings).expect("GPU dispatch");
    let gpu = gpu_t.get_mean().iter().sum::<f64>();
    let ratio = gpu / cpu;
    eprintln!("C12 r=10 (14.06 MeV): CPU = {cpu:.4e}  GPU = {gpu:.4e}  ratio = {ratio:.3}");
    assert!(
        (0.85..1.15).contains(&ratio),
        "C12 r=10 GPU/CPU flux ratio {ratio:.3} outside [0.85, 1.15] -- \
         Evaporation E_out sampler may have regressed to the \
         closed-form Q-value fallback for MT 28 / MT 91"
    );
}
