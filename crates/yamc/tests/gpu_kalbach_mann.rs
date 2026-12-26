//! GPU Kalbach-Mann inelastic continuum test.
//!
//! Pb208's continuum (MT 91) and multi-neutron-out channels (MT 16, 17, 28, 32,
//! 33, 37) all use Kalbach-Mann correlated angle-energy distributions. The
//! kernel samples (E_out_cm, mu_cm) from the tabulated KM data (PDF + CDF for
//! E_out, plus per-(E_in, E_out) `r` and `a` parameters for the mu sampler),
//! then runs the CM→lab kinematics.
//!
//! Falling back to closed-form Q-value energy + isotropic mu is wrong twice:
//! closed-form gives a single E_out per E_in (instead of the actual continuum
//! spectrum) and isotropic mu replaces the forward-peaked compound +
//! precompound mixture KM systematics produces. The bias compounds over ~9
//! inelastic collisions per particle on a 20 cm Pb208 sphere and pushes the
//! integrated GPU/CPU flux ratio to 8.6×; with the KM data it is ~1.0.
//!
//! Asserts a moderately tight bound on the Pb208 r=20 cm sphere to catch any
//! change that disables the KM path.

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use crate::common::setup::{loaded_material, point_neutrons, sphere_geometry};
use std::sync::Arc;

use yamc::model::{Model, TransportSettings};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::score::{FluxScore, Score};
use yamc_tallies::tally::Tally;

fn pb208_sphere(
    seed: u64,
    radius: f64,
    source_energy: f64,
) -> (Model, Arc<Tally>, TransportSettings) {
    let material = loaded_material("Pb208", 11.34, "tests/Pb208.arrow");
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
fn gpu_kalbach_mann_pb208_large_sphere_matches_cpu() {
    if yamc_gpu::GpuContext::new().is_err() {
        eprintln!("skipping -- no GPU with f64 compute available");
        return;
    }
    // Pb208 r=20 cm with 14 MeV source. Closed-form Q-value energy and
    // isotropic mu for every inelastic collision give GPU/CPU = 8.6×; the KM
    // data gives ~1.0.
    let (mut cpu_m, cpu_t, settings) = pb208_sphere(42, 20.0, 14.06e6);
    cpu_m.simulate_transport(&settings).unwrap();
    let cpu = cpu_t.get_mean().iter().sum::<f64>();
    let (mut gpu_m, gpu_t, settings) = pb208_sphere(42, 20.0, 14.06e6);
    yamc::gpu::run_on_gpu(&mut gpu_m, &settings).expect("GPU dispatch");
    let gpu = gpu_t.get_mean().iter().sum::<f64>();
    let ratio = gpu / cpu;
    eprintln!("Pb208 r=20 (14.06 MeV): CPU = {cpu:.4e}  GPU = {gpu:.4e}  ratio = {ratio:.3}");
    assert!(
        (0.85..1.15).contains(&ratio),
        "Pb208 r=20 14 MeV GPU/CPU flux ratio {ratio:.3} outside [0.85, 1.15] -- \
         Kalbach-Mann inelastic continuum sampling may have regressed \
         (the closed-form + isotropic fallback gives 8.6×)"
    );
}
