//! GPU rectangular mesh tallies on the COUPLED neutron->photon path,
//! on-hardware parity check.
//!
//! A 14 MeV neutron point source in an Fe56 sphere with
//! `transport_secondary_photons = true`. The coupled dispatch scores a
//! neutron-filtered mesh flux tally in the neutron kernel (per-source direct,
//! `has_mesh_n`) and a photon-filtered mesh flux tally in the drained photon
//! sub-pass (`has_mesh_p`). Both must reproduce the CPU coupled mesh tallies:
//!   - neutron mesh flux: tight parity (same transport, matched stream);
//!   - photon mesh flux: the wider coupled-photon band the `gpu_coupled_photon`
//!     test already documents (the GPU photon kernel is an approximate mirror).
//!
//! Self-skips if the bundled Fe data or an f64 GPU is absent. Run it:
//!   cargo test -p yamc --features gpu,mesh --release \
//!       --test integration gpu_coupled_mesh_tally:: -- --nocapture --test-threads=1
#![cfg(all(feature = "gpu", feature = "mesh", not(target_os = "macos")))]

use crate::common::gpu::{gpu_available, run_gpu_retry};
use crate::common::setup::{
    coupled_iron, iron_data_present, one_thread, point_neutrons, quiet_model, sphere_geometry,
    tally_of,
};
use std::sync::Arc;

use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings};
use yamc_particle::particle::ParticleType;
use yamc_tallies::filter::mesh::MeshFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::tally::Tally;

const SEED: u64 = 424242;
const RADIUS: f64 = 10.0;
const MAX_STEPS: u32 = 10_000;

fn fe_sphere() -> Geometry {
    let material = coupled_iron();

    sphere_geometry(RADIUS, material)
}

/// A `mesh=`-only flux tally filtered to `particle`: `shape^3` voxels over the
/// sphere bounding box, row-major (the GPU-supported layout).
fn mesh_flux_tally(particle: ParticleType, shape: usize) -> Arc<Tally> {
    let mesh = RegularRectangularMesh::new(
        [-RADIUS, -RADIUS, -RADIUS],
        [RADIUS, RADIUS, RADIUS],
        [shape, shape, shape],
    );
    Arc::new(tally_of(
        "flux",
        vec![
            Filter::Mesh(MeshFilter::new(mesh)),
            Filter::ParticleType(ParticleTypeFilter::new(particle)),
        ],
    ))
}

fn build_model(tallies: Vec<Arc<Tally>>, total_particles: usize) -> (Model, TransportSettings) {
    let mut model = quiet_model(fe_sphere(), vec![point_neutrons(14_000_000.0)], tallies);
    model.gpu_max_steps_per_particle = MAX_STEPS;
    model.transport_secondary_photons = true;
    let settings = one_thread(total_particles, SEED);
    (model, settings)
}

#[test]
fn gpu_cpu_coupled_mesh_flux_parity() {
    if !iron_data_present() || !gpu_available() {
        eprintln!("skipping gpu_cpu_coupled_mesh_flux_parity: Fe data / GPU absent");
        return;
    }
    let shape = 4usize; // 4x4x4 = 64 voxels
    let total: usize = 200_000;

    // CPU reference: neutron + photon mesh flux from one coupled run.
    let cpu_n = mesh_flux_tally(ParticleType::Neutron, shape);
    let cpu_p = mesh_flux_tally(ParticleType::Photon, shape);
    let (mut cpu_model, csettings) =
        build_model(vec![Arc::clone(&cpu_n), Arc::clone(&cpu_p)], total);
    cpu_model
        .simulate_transport(&csettings)
        .expect("CPU run failed");
    let cpu_n_mean = cpu_n.get_mean().to_vec();
    let cpu_p_mean = cpu_p.get_mean().to_vec();

    // GPU: same coupled run through the two-pass dispatch.
    let gpu_n = mesh_flux_tally(ParticleType::Neutron, shape);
    let gpu_p = mesh_flux_tally(ParticleType::Photon, shape);
    let (mut gpu_model, gsettings) =
        build_model(vec![Arc::clone(&gpu_n), Arc::clone(&gpu_p)], total);
    run_gpu_retry(&mut gpu_model, &gsettings).expect("GPU run failed");
    let gpu_n_mean = gpu_n.get_mean().to_vec();
    let gpu_p_mean = gpu_p.get_mean().to_vec();

    let nvox = shape * shape * shape;
    assert_eq!(cpu_n_mean.len(), nvox, "neutron voxel count");
    assert_eq!(cpu_p_mean.len(), nvox, "photon voxel count");
    assert_eq!(gpu_n_mean.len(), nvox);
    assert_eq!(gpu_p_mean.len(), nvox);

    // --- Neutron mesh: tight parity (same transport). ---
    let cpu_n_total: f64 = cpu_n_mean.iter().sum();
    let gpu_n_total: f64 = gpu_n_mean.iter().sum();
    assert!(
        cpu_n_total > 0.0 && gpu_n_total > 0.0,
        "no neutron mesh flux"
    );
    let n_ratio = gpu_n_total / cpu_n_total;
    eprintln!(
        "coupled neutron mesh flux: CPU={cpu_n_total:.5e} GPU={gpu_n_total:.5e} (ratio {n_ratio:.4})"
    );
    assert!(
        (0.97..=1.03).contains(&n_ratio),
        "coupled neutron mesh flux ratio {n_ratio:.4} outside [0.97, 1.03]"
    );

    // --- Photon mesh: the wider coupled-photon band (approximate GPU kernel). ---
    let cpu_p_total: f64 = cpu_p_mean.iter().sum();
    let gpu_p_total: f64 = gpu_p_mean.iter().sum();
    assert!(
        cpu_p_total > 0.0 && gpu_p_total > 0.0,
        "no coupled photon mesh flux scored"
    );
    let p_ratio = gpu_p_total / cpu_p_total;
    eprintln!(
        "coupled photon mesh flux: CPU={cpu_p_total:.5e} GPU={gpu_p_total:.5e} (ratio {p_ratio:.4})"
    );
    assert!(
        (0.75..=1.25).contains(&p_ratio),
        "coupled photon mesh flux ratio {p_ratio:.4} outside the coupled band [0.75, 1.25]"
    );

    // Per-voxel neutron parity on well-populated voxels (>= 10% of the peak).
    let max_n = cpu_n_mean.iter().cloned().fold(0.0f64, f64::max);
    let mut worst_n = 0.0f64;
    let mut n_checked = 0usize;
    for i in 0..nvox {
        if cpu_n_mean[i] < 0.10 * max_n {
            continue;
        }
        n_checked += 1;
        worst_n = worst_n.max((gpu_n_mean[i] - cpu_n_mean[i]).abs() / cpu_n_mean[i]);
    }
    assert!(n_checked >= 6, "too few neutron voxels ({n_checked})");
    eprintln!(
        "coupled neutron per-voxel: {n_checked} voxels, worst mean dev {:.1}%",
        100.0 * worst_n
    );
    assert!(
        worst_n < 0.08,
        "worst neutron voxel dev {:.1}% exceeds 8%",
        100.0 * worst_n
    );
}
