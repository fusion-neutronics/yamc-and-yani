//! Histories/sec benchmark for the multi-cell multi-step transport
//! kernel -- the full geometry + per-cell-material composition. Each
//! particle runs up to `MAX_STEPS` events (collisions or surface
//! crossings) until it absorbs, escapes, or hits the cap.
//!
//! Two scenarios:
//!
//! - `2cells`: two adjacent unit cubes along x with two distinct
//!   materials. Particles start at (0.5, 0.5, 0.5) heading +x.
//!   Cell-finding is trivially fast here (BVH or linear).
//!
//! - `64cells`: 8×8×1 grid of unit cubes spanning [0,8]×[0,8]×[0,1].
//!   Particles seeded at random positions inside the grid. With
//!   linear cell-finding this is O(64) per step; with BVH it's
//!   O(log 64) ≈ 6. Designed to surface the BVH benefit.
//!
//! Run with:
//!     cargo bench -p yamc-gpu --bench multi_cell_transport
use criterion::{criterion_group, criterion_main, Criterion, Throughput};
use yamc_gpu::common::geometry::boundary_distance::SURFACE_PARAM_STRIDE;
use yamc_gpu::common::tallies::{TalliesPack, TallyVarianceMode};
use yamc_gpu::neutron::transport::{
    run_multi_cell_transport, run_multi_cell_transport_cpu, CoupledPhotonInputs, DecayPhotonInputs,
    FissionBankInputs, PendDrain, TransportInputs, VarianceReductionInputs,
};
use yamc_gpu::{GpuContext, GpuInitError};

const N: usize = 1_000_000;
const MAX_STEPS: u32 = 50;
const N_ENERGY_BINS: usize = 8;

/// Build a log-uniform edge array for the kernel's tally bins.
fn log_uniform_edges(log_e_min: f64, log_e_max: f64, n_bins: usize) -> Vec<f64> {
    let step = (log_e_max - log_e_min) / n_bins as f64;
    (0..=n_bins)
        .map(|i| log_e_min + (i as f64) * step)
        .collect()
}

fn xs_setup() -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let n_grid = 100usize;
    let log_e_min = (1e-3_f64).ln();
    let log_e_max = (1e3_f64).ln();
    let log_grid: Vec<f64> = (0..n_grid)
        .map(|i| log_e_min + (log_e_max - log_e_min) * (i as f64) / (n_grid as f64 - 1.0))
        .collect();
    // Material 0: σ_e = 2, σ_a = 1 (Σ_a/Σ_t = 1/3)
    // Material 1: σ_e = 5, σ_a = 0.1 (mostly elastic)
    let mut xs_e_per_mat: Vec<f64> = Vec::with_capacity(2 * n_grid);
    xs_e_per_mat.extend(std::iter::repeat_n(2.0, n_grid));
    xs_e_per_mat.extend(std::iter::repeat_n(5.0, n_grid));
    let mut xs_a_per_mat: Vec<f64> = Vec::with_capacity(2 * n_grid);
    xs_a_per_mat.extend(std::iter::repeat_n(1.0, n_grid));
    xs_a_per_mat.extend(std::iter::repeat_n(0.1, n_grid));
    let target_mass: Vec<f64> = vec![12.0, 12.0];
    (log_grid, xs_e_per_mat, xs_a_per_mat, target_mass)
}

/// Repack stride-7 surface rows into the kernel's `SURFACE_PARAM_STRIDE`
/// layout by zero-padding each surface's unused tail.
fn pad_surface_params(rows7: &[f64]) -> Vec<f64> {
    assert_eq!(rows7.len() % 7, 0, "fixture rows must be 7 wide");
    rows7
        .as_chunks::<7>()
        .0
        .iter()
        .flat_map(|c| c.iter().copied().chain([0.0; SURFACE_PARAM_STRIDE - 7]))
        .collect()
}

fn build_workload_2cells() -> TransportInputs {
    let cell_aabbs: Vec<f64> = vec![
        0.0, 0.0, 0.0, 1.0, 1.0, 1.0, // cell 0
        1.0, 0.0, 0.0, 2.0, 1.0, 1.0, // cell 1
    ];
    let cell_to_material: Vec<u32> = vec![0, 1];
    let surface_types = vec![1u32; 7];
    let surface_params = pad_surface_params(&[
        -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, // x = 0
        1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, // x = 1
        1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, // x = 2
        0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, // y = 0
        0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, // y = 1
        0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, // z = 0
        0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, // z = 1
    ]);

    let (log_grid, xs_e_per_mat, xs_a_per_mat, target_mass) = xs_setup();

    let seeds: Vec<u32> = (0..N)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761))
        .collect();
    let energies: Vec<f64> = vec![1.0; N];
    let mut positions = Vec::with_capacity(3 * N);
    let mut directions = Vec::with_capacity(3 * N);
    for _ in 0..N {
        positions.extend_from_slice(&[0.5, 0.5, 0.5]);
        directions.extend_from_slice(&[1.0, 0.0, 0.0]);
    }

    TransportInputs {
        // Transmission everywhere, and zero prefix offsets: every cell is its box.
        surface_boundaries: vec![0; surface_types.len()],
        region_program: vec![0; cell_to_material.len() + 1],
        weights: vec![1.0; N],
        xs_elastic_per_material: xs_e_per_mat,
        xs_absorption_per_material: xs_a_per_mat,
        temperature_k_per_material: vec![294.0; target_mass.len()],
        seeds,
        energies,
        positions,
        directions,
        cell_aabbs,
        cell_to_material,
        surface_types,
        surface_params,
        ..TransportInputs::single_nuclide(&log_grid, &target_mass)
    }
}

/// 8×8×1 grid of unit cubes (64 cells). Cells alternate between
/// material 0 and material 1 in a checkerboard pattern. Particles
/// start at random positions inside the box.
fn build_workload_64cells() -> TransportInputs {
    const G: usize = 8;
    let n_cells = G * G;
    let mut cell_aabbs: Vec<f64> = Vec::with_capacity(6 * n_cells);
    let mut cell_to_material: Vec<u32> = Vec::with_capacity(n_cells);
    for ix in 0..G {
        for iy in 0..G {
            let x0 = ix as f64;
            let y0 = iy as f64;
            cell_aabbs.extend_from_slice(&[x0, y0, 0.0, x0 + 1.0, y0 + 1.0, 1.0]);
            cell_to_material.push(((ix + iy) % 2) as u32);
        }
    }

    // Bounding planes: x = 0..G, y = 0..G, z = 0, z = 1.
    let mut surface_types: Vec<u32> = Vec::new();
    let mut surface_params: Vec<f64> = Vec::new();
    for ix in 0..=G {
        let sign = if ix == 0 { -1.0 } else { 1.0 };
        let d = if ix == 0 { 0.0 } else { ix as f64 };
        surface_types.push(1);
        surface_params.extend_from_slice(&[sign, 0.0, 0.0, d, 0.0, 0.0, 0.0]);
    }
    for iy in 0..=G {
        let sign = if iy == 0 { -1.0 } else { 1.0 };
        let d = if iy == 0 { 0.0 } else { iy as f64 };
        surface_types.push(1);
        surface_params.extend_from_slice(&[0.0, sign, 0.0, d, 0.0, 0.0, 0.0]);
    }
    surface_types.push(1);
    surface_params.extend_from_slice(&[0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0]);
    surface_types.push(1);
    surface_params.extend_from_slice(&[0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    // Widen the stride-7 rows built above to the kernel's stride-10.
    let surface_params = pad_surface_params(&surface_params);

    let (log_grid, xs_e_per_mat, xs_a_per_mat, target_mass) = xs_setup();

    let seeds: Vec<u32> = (0..N)
        .map(|i| (i as u32).wrapping_mul(2_654_435_761))
        .collect();
    let energies: Vec<f64> = vec![1.0; N];
    let mut positions = Vec::with_capacity(3 * N);
    let mut directions = Vec::with_capacity(3 * N);
    for i in 0..N {
        // Pseudo-random starting point inside the 8×8×1 box.
        let f = i as f64;
        let px = (f * 0.137).rem_euclid(8.0);
        let py = (f * 0.241).rem_euclid(8.0);
        let pz = (f * 0.317).rem_euclid(1.0);
        positions.extend_from_slice(&[px, py, pz]);
        // Direction roughly +x with a small jitter so particles
        // don't all march in lockstep.
        let jx = (f * 0.097).sin();
        let jy = (f * 0.199).sin();
        let mag = (1.0 + jx * jx + jy * jy).sqrt();
        directions.extend_from_slice(&[1.0 / mag, jx / mag, jy / mag]);
    }

    TransportInputs {
        // Transmission everywhere, and zero prefix offsets: every cell is its box.
        surface_boundaries: vec![0; surface_types.len()],
        region_program: vec![0; cell_to_material.len() + 1],
        weights: vec![1.0; N],
        xs_elastic_per_material: xs_e_per_mat,
        xs_absorption_per_material: xs_a_per_mat,
        temperature_k_per_material: vec![294.0; target_mass.len()],
        seeds,
        energies,
        positions,
        directions,
        cell_aabbs,
        cell_to_material,
        surface_types,
        surface_params,
        ..TransportInputs::single_nuclide(&log_grid, &target_mass)
    }
}

fn bench_one(c: &mut Criterion, name: &str, w: &TransportInputs) {
    let mut group = c.benchmark_group(name);
    group.throughput(Throughput::Elements(N as u64));
    group.sample_size(10);

    // Build the multi-tally pack once outside the timed loop. This
    // mirrors how the dispatch layer hands a pre-built pack to the
    // kernel and keeps the per-iteration work focused on transport.
    let n_grid = w.log_energy_grid.len();
    let tallies = TalliesPack::flux_abs_pack(
        (w.cell_aabbs.len() / 6) as u32,
        &log_uniform_edges(
            w.log_energy_grid[0],
            w.log_energy_grid[n_grid - 1],
            N_ENERGY_BINS,
        ),
    );

    group.bench_function("cpu", |b| {
        b.iter(|| {
            run_multi_cell_transport_cpu(
                w,
                &tallies,
                &[],
                &VarianceReductionInputs::off(),
                &FissionBankInputs::off(),
                MAX_STEPS,
                false,
                PendDrain::Fifo,
            )
        });
    });

    match GpuContext::new() {
        Ok(ctx) => {
            group.bench_function("gpu", |b| {
                b.iter(|| {
                    run_multi_cell_transport(
                        &ctx,
                        w,
                        &tallies,
                        &[],
                        &VarianceReductionInputs::off(),
                        &CoupledPhotonInputs::coupled_off(1, 1),
                        &DecayPhotonInputs::decay_off(1, 1),
                        &FissionBankInputs::off(),
                        1,
                        MAX_STEPS,
                        TallyVarianceMode::PerStep,
                    )
                });
            });
        }
        Err(GpuInitError::NoF64Adapter) => {
            eprintln!("skipping GPU bench: no Vulkan f64 adapter on this host");
        }
    }
    group.finish();
}

fn bench_multi_cell(c: &mut Criterion) {
    let w2 = build_workload_2cells();
    bench_one(c, "multi_cell_transport_2cells_1M", &w2);
    let w64 = build_workload_64cells();
    bench_one(c, "multi_cell_transport_64cells_1M", &w64);
}

criterion_group!(benches, bench_multi_cell);
criterion_main!(benches);
