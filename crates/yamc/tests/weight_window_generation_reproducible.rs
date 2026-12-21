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
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings};
use yamc::variance_reduction::WeightWindowGeneratorDeGVR;
use yamc_materials::Material;
use yamc_particle::ParticleType;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::RegularRectangularMesh;

fn iron_sphere_model() -> Model {
    let sphere = Surface {
        surface_id: Some(1),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: 30.0,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));

    let mut material = Material::new(
        HashMap::from([("Fe56".into(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.87),
    )
    .unwrap();
    material.set_material_id(1);
    material.set_temperature("294");
    let data = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/Fe56.arrow");
    let nuclide_map = HashMap::from([("Fe56".to_string(), data.to_string_lossy().into_owned())]);
    material.read_nuclear_data(&nuclide_map, None).unwrap();

    let cell = Cell::new(Some(1), region, Some("iron".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(material)]).unwrap();

    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(
            Discrete::new(vec![14.06e6], vec![1.0]).unwrap(),
        ),
        strength: 1.0,
    });

    Model::new(geometry, vec![source], Vec::new())
}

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
    // Before the passes' windows were snapped to a grid, about one run in
    // six came out different here.
    for run in 1..12 {
        assert_same(run, &lower_bounds(), &first);
    }
}

/// The importance passes run each stage to its share of `total_particles`.
/// They used to stop each stage on a time limit of a fraction of a second,
/// so how many histories a stage ran, and the windows, depended on the
/// machine's load (#207).
#[test]
fn generation_with_importance_gives_the_same_windows_every_run() {
    let generator = generator_with(true);
    let first = lower_bounds_from(&generator);
    for run in 1..4 {
        assert_same(run, &lower_bounds_from(&generator), &first);
    }
}

/// The optical-depth estimate that picks the density reduction traces its
/// rays in parallel (on the full-density tokamak of #196 one core took 50 s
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
