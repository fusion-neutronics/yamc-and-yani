//! Neutron weight windows on the GPU agree with the same windows on the CPU.
//!
//! An iron sphere (14 MeV source at its centre) with an outer shell scored for
//! neutron flux, under windows that fall with radius, so neutrons heading out
//! split and those scattering back in are rouletted. Both backends play the
//! windows at collisions, alone and then with entries to a voxel, with
//! scatters unaimed, so they run the same game: the shell's flux mean and its
//! per-history standard deviation must agree within Monte Carlo spread.
//!
//! A split can make up to `max_split` copies at once, more than the kernel's
//! four in-thread slots, so copies spill to the device bank and finish in a
//! later launch. The standard deviation comparison is what checks that their
//! scores fold back into their own history's sample; the test asserts copies
//! did spill, so it exercises that path rather than assuming it.
//!
//! Run it:
//!   cargo test -p yamc --features gpu --release \
//!       --test integration gpu_weight_windows:: -- --nocapture --test-threads=1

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
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::tally::Tally;
use yamc_tallies::Estimator;

const SEED: u64 = 20261222;
const INNER: f64 = 20.0;
const OUTER: f64 = 30.0;
const SHELL_ID: u32 = 2;
const N_HISTORIES: usize = 50_000;
const MAX_STEPS: u32 = 10_000;
const COLLISIONS_AND_ENTRIES: WindowChecks = WindowChecks {
    collision: true,
    entry: true,
    exit: false,
};

fn gpu_available() -> bool {
    yamc_gpu::GpuContext::new().is_ok()
}

fn sphere(id: usize, radius: f64, boundary: BoundaryType) -> Arc<Surface> {
    Arc::new(Surface {
        surface_id: Some(id),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius,
        },
        boundary,
        name: None,
    })
}

/// An iron core (r < 20 cm) inside an iron shell (20 < r < 30 cm).
fn geometry() -> Geometry {
    let s1 = sphere(1, INNER, BoundaryType::Transmission);
    let s2 = sphere(2, OUTER, BoundaryType::Vacuum);
    let core = Region::new_from_halfspace(HalfspaceType::Below(Arc::clone(&s1)));
    let shell = Region::new_from_halfspace(HalfspaceType::Above(Arc::clone(&s1)))
        .intersection(&Region::new_from_halfspace(HalfspaceType::Below(s2)));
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
    iron.read_nuclear_data(&paths, None).unwrap();
    Geometry::new(
        vec![
            Cell::new(Some(1), core, Some("core".into()), Some(0)),
            Cell::new(Some(SHELL_ID), shell, Some("shell".into()), Some(0)),
        ],
        vec![Arc::new(iron)],
    )
    .unwrap()
}

/// Windows over the sphere that fall by e every 6 cm of radius, in two
/// energy groups (the slow group's a third lower), checked at `checks` and not
/// aimed.
fn windows(checks: WindowChecks) -> WeightWindowBounds {
    let shape = [8usize, 8, 8];
    let mesh = RegularRectangularMesh::new([-OUTER; 3], [OUTER; 3], shape);
    let width = 2.0 * OUTER / shape[0] as f64;
    let mut lower = Vec::new();
    for group_scale in [1.0 / 3.0, 1.0] {
        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    let c = |n: usize| -OUTER + (n as f64 + 0.5) * width;
                    let r = (c(i).powi(2) + c(j).powi(2) + c(k).powi(2)).sqrt();
                    lower.push(group_scale * 0.5 * (-r / 6.0).exp());
                }
            }
        }
    }
    WeightWindowBounds {
        mesh,
        particle: ParticleType::Neutron,
        energy_bins: Some(vec![1.0e-5, 1.0e5, 2.0e7]),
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
    t.scores = vec!["flux".parse().unwrap()];
    t.estimator = Estimator::TrackLength;
    t.reset_accumulation();
    Arc::new(t)
}

fn build(checks: Option<WindowChecks>) -> (Model, TransportSettings) {
    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![14.0e6], vec![1.0]).unwrap()),
        strength: 1.0,
    });
    let mut model = Model::new(geometry(), vec![source], vec![shell_flux()]);
    model.verbose = Verbose::silent();
    model.gpu_max_steps_per_particle = MAX_STEPS;
    model.tracking_mode = TrackingMode::Surface;
    if let Some(checks) = checks {
        model.variance_reduction = vec![VarianceReduction::WeightWindowBounds(Box::new(windows(
            checks,
        )))];
    }
    let settings = TransportSettings {
        total_particles: Some(N_HISTORIES),
        seed: SEED,
        threads: Some(0),
        ..Default::default()
    };
    (model, settings)
}

/// `(mean, standard_deviation)` of the shell's flux.
fn stats(model: &Model) -> (f64, f64) {
    let t = &model.tallies[0];
    (t.get_mean()[0], t.get_standard_deviation()[0])
}

/// A GPU run's `(mean, standard_deviation)` and the copies it spilled to the
/// device bank, retrying the shared adapter's transient errors.
fn run_gpu(checks: Option<WindowChecks>) -> ((f64, f64), u64) {
    let mut last = String::new();
    for _ in 0..5 {
        let (mut model, settings) = build(checks);
        match yamc::gpu::run_on_gpu(&mut model, &settings) {
            Ok(r) => return (stats(&model), r.n_spilled_secondaries),
            Err(e) => {
                last = e.to_string();
                if !(last.contains("BufferAsync") || last.contains("buffer async")) {
                    break;
                }
            }
        }
    }
    panic!("GPU run failed: {last}");
}

#[test]
fn gpu_windows_agree_with_the_cpu() {
    if !std::path::Path::new("tests/Fe56.arrow").exists() || !gpu_available() {
        eprintln!("skipping gpu_weight_windows: Fe56 data or f64 GPU absent");
        return;
    }
    let ((analog_mean, analog_sd), _) = run_gpu(None);
    for checks in [WindowChecks::COLLISIONS, COLLISIONS_AND_ENTRIES] {
        compare_with_the_cpu(checks, analog_mean, analog_sd);
    }
}

/// The GPU's game under windows checked at `checks` against the CPU's and
/// against the GPU's analog result.
fn compare_with_the_cpu(checks: WindowChecks, analog_mean: f64, analog_sd: f64) {
    let (mut cpu_model, cpu_settings) = build(Some(checks));
    cpu_model
        .simulate_transport(&cpu_settings)
        .expect("CPU run");
    let (cpu_mean, cpu_sd) = stats(&cpu_model);
    let ((gpu_mean, gpu_sd), spilled) = run_gpu(Some(checks));
    eprintln!(
        "shell flux, {N_HISTORIES} histories, {checks:?}:\n  \
         CPU windows  {cpu_mean:.6e} +- {cpu_sd:.3e}\n  \
         GPU windows  {gpu_mean:.6e} +- {gpu_sd:.3e} ({spilled} copies spilled)\n  \
         GPU analog   {analog_mean:.6e} +- {analog_sd:.3e}"
    );
    assert!(
        spilled > 0,
        "no split copy spilled to the device bank, so the drain went untested"
    );
    let z = (gpu_mean - cpu_mean) / cpu_sd.hypot(gpu_sd);
    assert!(
        z.abs() < 4.0,
        "GPU windows' mean {gpu_mean:.6e} vs CPU's {cpu_mean:.6e} is {z:.2} sigma apart"
    );
    let z_analog = (gpu_mean - analog_mean) / analog_sd.hypot(gpu_sd);
    assert!(
        z_analog.abs() < 4.0,
        "GPU windows' mean {gpu_mean:.6e} vs GPU analog {analog_mean:.6e} is \
         {z_analog:.2} sigma apart"
    );
    // The same game on both backends spreads the same: a spilled copy whose
    // scores formed a sample of their own, or joined the wrong history's,
    // would move it.
    let ratio = gpu_sd / cpu_sd;
    assert!(
        (ratio - 1.0).abs() < 0.1,
        "GPU windows' standard deviation {gpu_sd:.3e} vs CPU's {cpu_sd:.3e} (ratio {ratio:.3})"
    );
    // And the windows acted: splitting toward the shell narrows its spread.
    assert!(
        gpu_sd < 0.8 * analog_sd,
        "the windows did not narrow the shell's spread: {gpu_sd:.3e} vs analog {analog_sd:.3e}"
    );
}

/// Windows the kernel cannot play are refused before any launch, naming the
/// setting to change.
#[test]
fn gpu_refuses_windows_checked_on_leaving_a_voxel() {
    let (mut model, settings) = build(Some(WindowChecks {
        exit: true,
        ..WindowChecks::COLLISIONS
    }));
    let err = match yamc::gpu::run_on_gpu(&mut model, &settings) {
        Ok(_) => panic!("windows checked at exits must be refused"),
        Err(e) => e.to_string(),
    };
    assert!(err.contains("windows.checks"), "{err}");
}
