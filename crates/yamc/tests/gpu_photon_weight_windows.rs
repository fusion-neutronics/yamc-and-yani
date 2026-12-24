//! Photon weight windows on the GPU agree with the same windows on the CPU.
//!
//! An iron ball, a void gap and an iron shell scored for photon flux, under
//! photon windows that fall with radius, so photons heading out split and those
//! scattering back in are rouletted. The source is 5 MeV photons, then 14 MeV
//! neutrons whose secondary photons the windows act on. Both backends play the
//! windows at collisions, alone and then with entries to a voxel, with scatters
//! unaimed, so they run the same game: the shell's flux mean and its
//! per-history standard deviation must agree within Monte Carlo spread. The
//! standard deviation is what checks that split copies score in their own
//! history's sample; the void gap, that none are split where they would fly
//! together.
//!
//! Run it:
//!   cargo test -p yamc --features gpu --release \
//!       --test integration gpu_photon_weight_windows:: -- --nocapture --test-threads=1

#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TrackingMode, TransportSettings, Verbose};
use yamc::variance_reduction::{VarianceReduction, WeightWindowBounds, WindowChecks};
use yamc_materials::Material;
use yamc_particle::particle::ParticleType;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::tally::Tally;
use yamc_tallies::Estimator;

const SEED: u64 = 20261224;
const RADII: [f64; 3] = [12.0, 16.0, 24.0];
const SHELL_ID: u32 = 3;
const N_HISTORIES: usize = 50_000;

fn iron() -> Material {
    let mut iron = Material::new(
        HashMap::from([("Fe56".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.874),
    )
    .unwrap();
    iron.set_material_id(1);
    iron.set_temperature("294");
    let paths = HashMap::from([("Fe56".to_string(), "tests/Fe56.arrow".to_string())]);
    let photon_paths = HashMap::from([("Fe".to_string(), "tests/Fe.arrow".to_string())]);
    iron.read_nuclear_data(&paths, Some(&photon_paths)).unwrap();
    iron.init_photon_data(&photon_paths).unwrap();
    iron
}

/// An iron ball, a void gap and an iron shell.
fn geometry() -> Geometry {
    let surfaces: Vec<Arc<Surface>> = RADII
        .iter()
        .enumerate()
        .map(|(i, &radius)| {
            Arc::new(Surface {
                surface_id: Some(i + 1),
                kind: SurfaceKind::Sphere {
                    x0: 0.0,
                    y0: 0.0,
                    z0: 0.0,
                    radius,
                },
                boundary: if i + 1 == RADII.len() {
                    BoundaryType::Vacuum
                } else {
                    BoundaryType::Transmission
                },
                name: None,
            })
        })
        .collect();
    let below =
        |i: usize| Region::new_from_halfspace(HalfspaceType::Below(Arc::clone(&surfaces[i])));
    let above =
        |i: usize| Region::new_from_halfspace(HalfspaceType::Above(Arc::clone(&surfaces[i])));
    Geometry::new(
        vec![
            Cell::new(Some(1), below(0), Some("ball".into()), Some(0)),
            Cell::new(
                Some(2),
                above(0).intersection(&below(1)),
                Some("gap".into()),
                None,
            ),
            Cell::new(
                Some(SHELL_ID),
                above(1).intersection(&below(2)),
                Some("shell".into()),
                Some(0),
            ),
        ],
        vec![Arc::new(iron())],
    )
    .unwrap()
}

/// Photon windows that fall by e every 5 cm of radius from a lower bound of
/// `scale` at the centre.
fn windows(checks: WindowChecks, scale: f64) -> WeightWindowBounds {
    let outer = RADII[2];
    let shape = [8usize, 8, 8];
    let mesh = RegularRectangularMesh::new([-outer; 3], [outer; 3], shape);
    let width = 2.0 * outer / shape[0] as f64;
    let mut lower = Vec::new();
    for k in 0..shape[2] {
        for j in 0..shape[1] {
            for i in 0..shape[0] {
                let c = |n: usize| -outer + (n as f64 + 0.5) * width;
                let r = (c(i).powi(2) + c(j).powi(2) + c(k).powi(2)).sqrt();
                lower.push(scale * (-r / 5.0).exp());
            }
        }
    }
    WeightWindowBounds {
        mesh,
        particle: ParticleType::Photon,
        energy_bins: None,
        upper_bounds: lower.iter().map(|l| 5.0 * l).collect(),
        lower_bounds: lower,
        survival_factor: 3.0,
        max_split: 10,
        weight_floor: 1e-38,
        checks: Some(checks),
        crossing_factor: yamc::variance_reduction::DEFAULT_CROSSING_FACTOR,
        interpolated: false,
        scatter_aim: false,
        direction_lobes: None,
    }
}

fn shell_flux() -> Arc<Tally> {
    let mut t = Tally::new();
    t.filters.push(Filter::Cell(CellFilter::from_id(SHELL_ID)));
    t.filters.push(Filter::ParticleType(ParticleTypeFilter::new(
        ParticleType::Photon,
    )));
    t.scores = vec!["flux".parse().unwrap()];
    t.estimator = Estimator::TrackLength;
    t.reset_accumulation();
    Arc::new(t)
}

fn build(source: ParticleType, w: Option<WeightWindowBounds>) -> (Model, TransportSettings) {
    let at = |energy: f64| Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![energy], vec![1.0]).unwrap()),
        strength: 1.0,
    };
    let source = match source {
        ParticleType::Photon => ParticleSource::Photon(at(5.0e6)),
        _ => ParticleSource::Neutron(at(14.0e6)),
    };
    let mut model = Model::new(geometry(), vec![source], vec![shell_flux()]);
    model.verbose = Verbose::silent();
    model.gpu_max_steps_per_particle = 10_000;
    model.tracking_mode = TrackingMode::Surface;
    model.transport_secondary_photons = true;
    let _ = model.ensure_photon_data_for_gpu();
    model.variance_reduction = w
        .into_iter()
        .map(|w| VarianceReduction::WeightWindowBounds(Box::new(w)))
        .collect();
    let settings = TransportSettings {
        total_particles: Some(N_HISTORIES),
        seed: SEED,
        threads: Some(0),
        ..Default::default()
    };
    (model, settings)
}

/// `(mean, standard_deviation)` of the shell's photon flux.
fn stats(model: &Model) -> (f64, f64) {
    let t = &model.tallies[0];
    (t.get_mean()[0], t.get_standard_deviation()[0])
}

fn run_gpu(source: ParticleType, w: Option<WeightWindowBounds>) -> (f64, f64) {
    let (mut model, settings) = build(source, w);
    yamc::gpu::run_on_gpu(&mut model, &settings).expect("GPU run");
    stats(&model)
}

fn sigmas_apart(a: (f64, f64), b: (f64, f64)) -> f64 {
    (a.0 - b.0) / a.1.hypot(b.1)
}

/// The GPU under windows of scale `scale` against the CPU under the same, and
/// against the GPU without windows.
fn check(source: ParticleType, scale: f64) {
    let data = ["tests/Fe56.arrow", "tests/Fe.arrow"];
    if data.iter().any(|p| !std::path::Path::new(p).exists())
        || yamc_gpu::GpuContext::new().is_err()
    {
        eprintln!("skipping gpu_photon_weight_windows: Fe data or f64 GPU absent");
        return;
    }
    let analog = run_gpu(source, None);
    for entry in [false, true] {
        let checks = WindowChecks {
            entry,
            ..WindowChecks::COLLISIONS
        };
        let (mut model, settings) = build(source, Some(windows(checks, scale)));
        model.simulate_transport(&settings).expect("CPU run");
        let cpu = stats(&model);
        let gpu = run_gpu(source, Some(windows(checks, scale)));
        eprintln!(
            "{source:?} source, entry checks {entry}: shell photon flux\n  \
             CPU windows  {:.6e} +- {:.3e}\n  GPU windows  {:.6e} +- {:.3e}\n  \
             GPU analog   {:.6e} +- {:.3e}",
            cpu.0, cpu.1, gpu.0, gpu.1, analog.0, analog.1
        );
        let (z, z_analog) = (sigmas_apart(gpu, cpu), sigmas_apart(gpu, analog));
        assert!(z.abs() < 4.0, "GPU vs CPU windows: {z:.2} sigma apart");
        assert!(
            z_analog.abs() < 4.0,
            "GPU windows vs analog: {z_analog:.2} sigma apart"
        );
        // The same game on both backends spreads the same: a copy whose scores
        // formed a sample of their own would move it.
        let ratio = gpu.1 / cpu.1;
        assert!(
            (ratio - 1.0).abs() < 0.1,
            "GPU windows' standard deviation is {ratio:.3} of the CPU's"
        );
        // And the windows acted.
        assert!(
            (gpu.1 / analog.1 - 1.0).abs() > 0.05,
            "the windows left the shell's spread as it was"
        );
    }
}

#[test]
fn gpu_photon_windows_agree_with_the_cpu() {
    check(ParticleType::Photon, 0.5);
}

/// The windows act on the photons a neutron source makes. The neutrons carry
/// most of this flux's spread, so windows that split would hardly narrow it:
/// these sit far above the photons' weights instead, and their roulette widens
/// it.
#[test]
fn gpu_photon_windows_act_on_secondary_photons() {
    check(ParticleType::Neutron, 100.0);
}
