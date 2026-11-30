//! A coupled step is a predictor-corrector pair, and it is more accurate than
//! holding the start-of-step rates at the same transport cost.
//!
//! The case makes the rates move hard with the composition: a W186 sphere
//! around a 14.1 MeV point source, whose only reaction is `(n,2n)` to a W185
//! with no transport data, so the sphere thins as it burns. The uncollided
//! path through it lengthens and the rate per W186 atom climbs by more than
//! half over the run, which holding the start-of-step rate gets wrong at
//! first order. Self-skips when the W186 fixture is missing.

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface, SurfaceKind};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings, Verbose};
use yamc_materials::Material;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yani::{BranchTable, ChainNuclide, ChainReaction};
use yani_transmute::{Schedule, ScheduleStep, TransmutationResults};

const RADIUS: f64 = 5.0;
/// Source neutrons per second over the one-second run: enough to burn seven
/// eighths of the W186.
const SOURCE_RATE: f64 = 1.2e26;
const RUN_S: f64 = 1.0;
/// Particles per step.
const PARTICLES: usize = 16_000;
const SEED: u64 = 17;

fn nuclide(name: &str, reactions: Vec<ChainReaction>) -> ChainNuclide {
    ChainNuclide {
        name: name.to_string(),
        half_life: None,
        decay_energy: 0.0,
        reactions: reactions.into(),
        decays: vec![],
        fission_yields: None,
        sources: Default::default(),
        half_life_uncertainty: None,
        decay_energy_uncertainty: None,
        decay_evaluated: true,
        excitation_energy: None,
        level_index: None,
        decay_energy_components: Default::default(),
    }
}

/// W186 `(n,2n)` to a stable W185, and nothing else.
fn chain() -> Arc<HashMap<String, ChainNuclide>> {
    let n2n = ChainReaction {
        kind: "(n,2n)".to_string(),
        target: Some("W185".to_string()),
        branching: 1.0,
        q_value: None,
        branching_uncertainty: None,
        evaluated_branching: None,
        multiplicity: None,
    };
    Arc::new(HashMap::from([
        ("W186".to_string(), nuclide("W186", vec![n2n])),
        ("W185".to_string(), nuclide("W185", vec![])),
    ]))
}

/// The sphere with W186 at `density` atoms/b-cm.
fn model(path: &str, density: f64) -> Model {
    let mut material = Material::new(
        HashMap::from([("W186".to_string(), density)]),
        "atom",
        "sum",
        None,
    )
    .unwrap();
    material.set_temperature("294");
    material.set_material_id(1);
    material.transmutable = true;
    material.volume = Some(4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3));
    material
        .read_nuclear_data(
            &HashMap::from([("W186".to_string(), path.to_string())]),
            None,
        )
        .unwrap();
    let sphere = Surface {
        surface_id: Some(1),
        kind: SurfaceKind::Sphere {
            x0: 0.0,
            y0: 0.0,
            z0: 0.0,
            radius: RADIUS,
        },
        boundary: BoundaryType::Vacuum,
        name: None,
    };
    let region = Region::new_from_halfspace(HalfspaceType::Below(Arc::new(sphere)));
    let cell = Cell::new(Some(1), region, Some("w".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(material)]).unwrap();
    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![14.1e6], vec![1.0]).unwrap()),
        strength: 1.0,
    });
    let mut model = Model::new(geometry, vec![source], vec![]);
    model.verbose = Verbose::silent();
    model
}

/// W186 at 19.3 g/cm3, atoms/b-cm.
fn initial_density() -> f64 {
    19.3 / 185.954 * 0.602_214_076
}

/// `steps` equal steps of `dt` each.
fn run(
    path: &str,
    method: &str,
    density: f64,
    (steps, dt): (usize, f64),
    particles: usize,
    seed: u64,
) -> TransmutationResults {
    let schedule = Schedule::new(vec![
        ScheduleStep {
            rate: SOURCE_RATE,
            dt,
            is_pulse: true,
        };
        steps
    ])
    .unwrap();
    model(path, density)
        .transmute(
            method,
            &schedule,
            chain(),
            Arc::new(BranchTable::new()),
            Default::default(),
            &TransportSettings {
                total_particles: Some(particles),
                seed,
                threads: Some(4),
                ..Default::default()
            },
            None,
            0.0,
            None,
        )
        .unwrap()
}

/// W186 left at the end of a coupled run of `steps` steps.
fn coupled(path: &str, steps: usize, particles: usize) -> (f64, TransmutationResults) {
    let results = run(
        path,
        "coupled",
        initial_density(),
        (steps, RUN_S / steps as f64),
        particles,
        SEED,
    );
    let left = results.get_material(1, steps).unwrap().nuclides["W186"];
    (left, results)
}

/// W186 left after sixteen coupled steps, the reference both tests measure
/// against, run once.
fn reference(path: &str) -> f64 {
    static REFERENCE: std::sync::OnceLock<f64> = std::sync::OnceLock::new();
    *REFERENCE.get_or_init(|| coupled(path, 16, PARTICLES).0)
}

/// W186 left after `steps` steps that each hold the rates of one transport at
/// the composition the step starts from, as the coupled loop used to: one
/// single-step independent run per step, from the last one's W186, each on
/// its own seed.
fn held(path: &str, steps: usize, particles: usize) -> f64 {
    let mut density = initial_density();
    for k in 0..steps {
        let results = run(
            path,
            "independent",
            density,
            (1, RUN_S / steps as f64),
            particles,
            SEED + 1000 + k as u64,
        );
        density = results.get_material(1, 1).unwrap().nuclides["W186"];
    }
    density
}

/// At equal transport cost, the predictor-corrector pair is several times
/// more accurate than holding the start-of-step rates: four coupled steps
/// (eight transports of half the step's particles) against eight held steps
/// of the same transports, both measured against sixteen coupled steps. The
/// held steps burn too little, since the rate only climbs. Measured: W186
/// left 0.51% high after the pair, 3.1% high after the held steps.
#[test]
fn the_pair_beats_held_rates_at_equal_transport_cost() {
    let Some(path) = yamc_test_cache::transport_nuclide("W186") else {
        eprintln!("skipping: W186 fixture missing");
        return;
    };
    let n0 = initial_density();
    let reference = reference(&path);
    let clock = std::time::Instant::now();
    let (pair, _) = coupled(&path, 4, PARTICLES);
    let pair_secs = clock.elapsed().as_secs_f64();
    let clock = std::time::Instant::now();
    let held = held(&path, 8, PARTICLES / 2);
    let held_secs = clock.elapsed().as_secs_f64();
    eprintln!(
        "wall time: pair {pair_secs:.1} s, held {held_secs:.1} s (each held step also runs \
         a scouting transport)"
    );
    let error = |n: f64| n / reference - 1.0;
    eprintln!(
        "W186 left: reference {:.6} of the start, pair {:+.4e}, held {:+.4e}",
        reference / n0,
        error(pair),
        error(held)
    );
    assert!(
        reference < 0.4 * n0,
        "the run burns most of the W186: {}",
        reference / n0
    );
    assert!(error(held) > 0.0, "held rates burn too little");
    assert!(
        error(pair).abs() < 0.25 * error(held).abs(),
        "the pair ({:+e}) is several times closer than held rates ({:+e})",
        error(pair),
        error(held)
    );
}

/// The pair converges at second order in the step (measured: 6.8%, 1.7% and
/// 0.51% over one, two and four steps), and the first step's
/// predictor-corrector difference falls with the step, well above its noise
/// throughout (0.27, 0.083 and 0.041 against noise of 0.006, 0.002 and
/// 0.002). Once that difference is largest on W185, which the step makes from
/// nothing, it is relative to a density itself proportional to the step and
/// falls at first order.
#[test]
fn the_pair_converges_and_its_estimate_falls_with_the_step() {
    let Some(path) = yamc_test_cache::transport_nuclide("W186") else {
        eprintln!("skipping: W186 fixture missing");
        return;
    };
    let reference = reference(&path);
    let mut errors = Vec::new();
    let mut first_estimates = Vec::new();
    for steps in [1, 2, 4] {
        let (left, results) = coupled(&path, steps, PARTICLES);
        let estimates = &results.step_estimates[&1];
        assert_eq!(estimates.len(), steps);
        let first = estimates[0].as_ref().expect("an irradiation step");
        eprintln!(
            "{steps} step(s): error {:+.4e}; first step {:?} {:.3e} (noise {:.1e}), \
             activity {:.1e}",
            left / reference - 1.0,
            first.density_nuclide,
            first.density,
            first.density_noise.unwrap_or(f64::NAN),
            first.activity,
        );
        assert!(first.density_noise.is_some_and(|n| n > 0.0));
        assert!(
            first.density > 3.0 * first.density_noise.unwrap(),
            "the first step's difference is integration error, well above its noise"
        );
        errors.push((left / reference - 1.0).abs());
        first_estimates.push(first.density);
    }
    for w in first_estimates.windows(2) {
        assert!(
            w[0] / w[1] > 1.6,
            "the estimate falls with the step: {first_estimates:?}"
        );
    }
    for w in errors.windows(2) {
        assert!(
            w[0] / w[1] > 2.5,
            "halving the step cuts the error fourfold at second order, twofold at \
             first: {errors:?}"
        );
    }
}
