//! A coupled step under processing: the materials a transfer links are
//! solved together on the predictor-corrector pair, the processing terms
//! holding their own rates on every substep.
//!
//! Water circulates between a sphere of 14 MeV neutrons and a pool outside
//! the geometry. Self-skips when the H1, O16 or chain fixtures are missing.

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
use yani_transmute::{Processing, ProcessingRun, Rate, Schedule, ScheduleStep};

const RADIUS: f64 = 10.0;
const CORE: u32 = 1;
const POOL: u32 = 2;
/// Volumetric flow between the core and the pool [cm3/s].
const FLOW: f64 = 500.0;

fn water(id: u32, volume: f64) -> Material {
    let mut m = Material::new(
        HashMap::from([("H1".to_string(), 2.0), ("O16".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(1.0),
    )
    .unwrap();
    m.set_material_id(id);
    m.set_temperature("294");
    m.volume = Some(volume);
    m
}

fn core_volume() -> f64 {
    4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3)
}

fn model(h1: &str, o16: &str) -> Model {
    let mut core = water(CORE, core_volume());
    core.transmutable = true;
    core.read_nuclear_data(
        &HashMap::from([
            ("H1".to_string(), h1.to_string()),
            ("O16".to_string(), o16.to_string()),
        ]),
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
    let cell = Cell::new(Some(1), region, Some("core".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(core)]).unwrap();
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

/// A minute's pulse and a minute's cooldown, coupled, with water flowing
/// from the core to the pool and back at `flow` cm3/s, or with no processing
/// at all.
fn run(h1: &str, o16: &str, flow: Option<f64>) -> yani_transmute::TransmutationResults {
    let dir = yamc_test_cache::chain_dir().expect("checked by the caller");
    let (chain, branch) = yani::parse_chain_dir(&dir).expect("chain");
    let pool = water(POOL, 1.0e5);
    let mut processing = Processing::new();
    if let Some(flow) = flow {
        processing
            .add_transfer(
                CORE,
                None,
                Rate::Constant(flow / core_volume()),
                "1/s",
                Some(POOL),
                None,
            )
            .unwrap();
        processing
            .add_transfer(
                POOL,
                None,
                Rate::Constant(flow / 1.0e5),
                "1/s",
                Some(CORE),
                None,
            )
            .unwrap();
    }
    let schedule = Schedule::new(vec![
        ScheduleStep {
            rate: 1.0e18,
            dt: 60.0,
            is_pulse: true,
        },
        ScheduleStep {
            rate: 0.0,
            dt: 60.0,
            is_pulse: false,
        },
    ])
    .unwrap();
    model(h1, o16)
        .transmute(
            "coupled",
            &schedule,
            Arc::new(chain),
            Arc::new(branch),
            Default::default(),
            &TransportSettings {
                total_particles: Some(4000),
                seed: 5,
                threads: Some(4),
                ..Default::default()
            },
            None,
            yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
            flow.map(|_| ProcessingRun {
                processing: &processing,
                receivers: vec![pool],
            }),
        )
        .unwrap()
}

/// The core and the pool stay full, N16 made in the core reaches the pool,
/// and the irradiation step reports its predictor-corrector estimate while
/// the cooldown reports none. With no flow the linked materials are still
/// solved as one block on the linear rate model, and the core agrees with a
/// run without processing to rounding.
#[test]
fn a_coupled_step_solves_a_transfer_group_on_the_pair() {
    let (Some(h1), Some(o16), Some(_)) = (
        yamc_test_cache::transport_nuclide("H1"),
        yamc_test_cache::transport_nuclide("O16"),
        yamc_test_cache::chain_dir(),
    ) else {
        eprintln!("skipping: H1, O16 or chain fixture missing");
        return;
    };
    let results = run(&h1, &o16, Some(FLOW));
    let density = |id: u32, nuclide: &str, step: usize| {
        results
            .get_material(id, step)
            .unwrap()
            .nuclides
            .get(nuclide)
            .copied()
            .unwrap_or(0.0)
    };
    let h1_start = density(POOL, "H1", 0);
    for id in [CORE, POOL] {
        let h1_end = density(id, "H1", 2);
        assert!(
            (h1_end / h1_start - 1.0).abs() < 1e-6,
            "material {id} stays full: H1 {h1_end:e} against {h1_start:e}"
        );
    }
    assert!(density(POOL, "N16", 1) > 0.0, "N16 reaches the pool");
    let estimates = &results.step_estimates[&CORE];
    assert_eq!(estimates.len(), 2);
    let pulse = estimates[0].as_ref().expect("the pulse has a pair");
    assert!(pulse.density_noise.is_some());
    assert!(estimates[1].is_none(), "a cooldown has no pair");
    assert!(
        !results.step_estimates.contains_key(&POOL),
        "the pool is not transported"
    );

    // No flow: the core and the pool are still one block, solved on the
    // linear rate model with transfers of rate zero, and the core comes out
    // as it does with no processing at all. The transports see the same
    // compositions to rounding, so they run the same histories.
    let still = run(&h1, &o16, Some(0.0));
    let plain = run(&h1, &o16, None);
    for step in [1, 2] {
        let plain = &plain.get_material(CORE, step).unwrap().nuclides;
        let still = &still.get_material(CORE, step).unwrap().nuclides;
        for (nuclide, &value) in plain.iter().filter(|(_, v)| **v > 1e-20) {
            let other = still.get(nuclide).copied().unwrap_or(0.0);
            assert!(
                (other / value - 1.0).abs() < 1e-9,
                "step {step} {nuclide}: {other:e} in the block against {value:e} alone"
            );
        }
    }
}
