//! Weight-window generation gives the same windows every time it runs with
//! the same seed, however its threads share out the histories.
//!
//! A pass's flux sums differ in their last bits with the order the threads
//! add them in. The windows a pass runs under come from the previous pass's
//! flux, and scaled to the source the source voxel's lower bound sat within
//! rounding of 1/3, the weight of a source particle's copies split three
//! ways: a last bit then decided whether `weight <= lower` rouletted them,
//! and the windows came out a few percent apart from run to run (and between
//! an MPI and a serial run, which `mpi_weight_windows.rs` checks).
use crate::common::setup::{
    below, box_region, coupled_iron, iron_data_present, iron_sphere_model, isotropic, line, plane,
    quiet_model, tally_of, vacuum_sphere,
};
use std::sync::Arc;
use yamc::geo::BoundaryType;
use yamc::geometry::cell::Cell;
use yamc::geometry::csg::Geometry;
use yamc::model::{Model, TransportSettings};
use yamc::variance_reduction::WeightWindowGeneratorDeGVR;
use yamc_particle::ParticleType;
use yamc_source::source::ParticleSource;
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::RegularRectangularMesh;

fn generator() -> WeightWindowGeneratorDeGVR {
    generator_with(false)
}

fn generator_with(importance: bool) -> WeightWindowGeneratorDeGVR {
    WeightWindowGeneratorDeGVR {
        mesh: RegularRectangularMesh::new([-20.0, -20.0, -20.0], [20.0, 20.0, 20.0], [4, 4, 4]),
        energy_bins: None,
        particles: vec![ParticleType::Neutron],
        photon_energy: None,
        density_reduction: Some(4.0),
        ratio: 5.0,
        survival_factor: 3.0,
        max_split: 10,
        weight_floor: 1e-38,
        auto_energy_groups: false,
        targets: Vec::new(),
        importance,
    }
}

/// Lower bounds of the generated neutron window, at a fixed budget, on
/// several threads.
fn lower_bounds() -> Vec<f64> {
    lower_bounds_from(&generator())
}

fn lower_bounds_from(generator: &WeightWindowGeneratorDeGVR) -> Vec<f64> {
    let settings = TransportSettings {
        total_particles: Some(4000),
        seed: 7,
        threads: Some(4),
        ..Default::default()
    };
    let (windows, _) = iron_sphere_model()
        .generate_weight_windows(generator, &settings, None)
        .expect("generate weight windows");
    windows[0].lower_bounds.clone()
}

fn assert_same(run: usize, again: &[f64], first: &[f64]) {
    assert_eq!(again.len(), first.len());
    for (i, (a, b)) in again.iter().zip(first).enumerate() {
        let tol = 1e-9 * b.abs().max(f64::MIN_POSITIVE);
        assert!(
            (a - b).abs() <= tol,
            "run {run}, voxel {i}: lower bound {a:e} differs from the first run's {b:e}"
        );
    }
}

#[test]
fn generation_gives_the_same_windows_every_run() {
    let first = lower_bounds();
    // Without the passes' windows snapped to a grid, about one run in six comes
    // out different here.
    for run in 1..12 {
        assert_same(run, &lower_bounds(), &first);
    }
}

/// The importance passes run each stage to its share of `total_particles`.
/// Stopping each stage on a time limit would make how many histories a stage
/// runs, and the windows, depend on the machine's load.
#[test]
fn generation_with_importance_gives_the_same_windows_every_run() {
    let generator = generator_with(true);
    let first = lower_bounds_from(&generator);
    for run in 1..4 {
        assert_same(run, &lower_bounds_from(&generator), &first);
    }
}

/// The optical-depth estimate that picks the density reduction traces its
/// rays in parallel (on the full-density tokamak benchmark one core took 50 s
/// for each estimate). It gives the same depth on any number of threads.
#[test]
fn the_optical_depth_estimate_is_the_same_on_any_number_of_threads() {
    let mut generator = generator();
    generator.mesh =
        RegularRectangularMesh::new([-20.0, -20.0, -20.0], [20.0, 20.0, 20.0], [12, 12, 12]);
    generator.density_reduction = None;
    let model = iron_sphere_model();
    let on = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .expect("a thread pool")
            .install(|| model.estimate_density_reduction(&generator))
            .expect("an optical-depth estimate")
    };
    let (n, tau) = on(1);
    assert!(tau > 0.0, "the iron sphere has some depth, got {tau}");
    for threads in [2, 4, 7] {
        assert_eq!(on(threads), (n, tau), "on {threads} threads");
    }
}

/// A 20 cm iron slab in a void, 14 MeV neutrons before it and a detector cell
/// behind, scoring neutron and photon flux.
fn slab_in_a_void() -> Model {
    let across = |id: usize, x: f64| plane(id, 1.0, 0.0, 0.0, x, BoundaryType::Transmission);
    let [front, back, near, far] =
        [(1, 0.0), (2, 20.0), (3, 25.0), (4, 35.0)].map(|(id, x)| across(id, x));
    let side =
        |id: usize, b: f64, c: f64, at: f64| plane(id, 0.0, b, c, at, BoundaryType::Transmission);
    let sides = [
        (side(5, 1.0, 0.0, -20.0), true),
        (side(6, 1.0, 0.0, 20.0), false),
        (side(7, 0.0, 1.0, -20.0), true),
        (side(8, 0.0, 1.0, 20.0), false),
    ];
    let between = |low: &Arc<_>, high: &Arc<_>| {
        let mut parts = vec![(Arc::clone(low), true), (Arc::clone(high), false)];
        parts.extend(sides.iter().cloned());
        box_region(&parts)
    };
    let world = Arc::new(vacuum_sphere(9, 80.0));
    let (slab, detector) = (between(&front, &back), between(&near, &far));
    let outside = below(&world)
        .intersection(&slab.complement())
        .intersection(&detector.complement());
    let cells = vec![
        Cell::new(Some(1), slab, None, Some(0)),
        Cell::new(Some(2), detector, None, None),
        Cell::new(Some(3), outside, None, None),
    ];
    let tallies = [ParticleType::Neutron, ParticleType::Photon].map(|particle| {
        Arc::new(tally_of(
            "flux",
            vec![
                Filter::Cell(CellFilter::from_id(2)),
                Filter::ParticleType(ParticleTypeFilter::new(particle)),
            ],
        ))
    });
    let geometry = Geometry::new(cells, vec![Arc::new(coupled_iron())]).unwrap();
    let source = ParticleSource::Neutron(isotropic([-5.0, 0.0, 0.0], line(14.06e6)));
    let mut model = quiet_model(geometry, vec![source], tallies.to_vec());
    model.transport_secondary_photons = true;
    model
}

/// With no mesh given, a probe generation's importance gradients choose it,
/// so any difference in the probe changes the mesh and every window. In the
/// void beside the slab, both density passes fly the same uncollided
/// particles and score the same flux but for its last bits, which decided
/// whether a voxel took its energy group's own windows.
#[test]
fn an_automatic_mesh_and_its_windows_are_the_same_every_run() {
    if !iron_data_present() {
        eprintln!("skipping: iron fixtures absent");
        return;
    }
    let model = slab_in_a_void();
    let generator = WeightWindowGeneratorDeGVR {
        particles: vec![ParticleType::Neutron, ParticleType::Photon],
        density_reduction: None,
        auto_energy_groups: true,
        ..generator_with(true)
    };
    let on = |threads: usize| {
        let settings = TransportSettings {
            total_particles: Some(4000),
            seed: 1,
            threads: Some(threads),
            ..Default::default()
        };
        model
            .generate_weight_windows_on_adapted_mesh(&generator, &settings, None)
            .expect("generate weight windows")
            .0
    };
    let first = on(8);
    for (run, threads) in [8, 8, 4, 3].into_iter().enumerate() {
        for (a, b) in on(threads).iter().zip(&first) {
            assert_eq!(a.mesh.shape(), b.mesh.shape(), "on {threads} threads");
            assert_eq!(a.energy_bins, b.energy_bins, "on {threads} threads");
            assert_same(run + 1, &a.lower_bounds, &b.lower_bounds);
        }
    }
}
