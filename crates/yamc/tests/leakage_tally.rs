//! The `leakage` score: the weight of every particle leaving through any
//! vacuum boundary, with no surfaces listed.
//!
//! Tallies do not change the histories, so on one seed a leakage tally and
//! `current-above` on the vacuum surfaces see the same exits, and must agree
//! bin by bin to rounding. Delta tracking leaks through the same boundaries,
//! so it agrees with surface tracking within statistics, cell by cell.

use std::collections::HashMap;
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region, Surface};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TrackingMode, TransportSettings, Verbose};
use yamc_materials::Material;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::distribution::energy::Discrete;
use yamc_source::distribution::spatial::Point;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};
use yamc_tallies::filter::Filter;
use yamc_tallies::tally::{Score, Tally};
use yamc_tallies::{
    CellFilter, CurrentScore, EnergyFilter, Estimator, FluxScore, LeakageScore, SurfaceFilter,
};

const PARTICLES: usize = 20_000;
const EDGES: [f64; 5] = [1e-5, 1e4, 1e6, 1e7, 2e7];

fn below(s: &Arc<Surface>) -> Region {
    Region::new_from_halfspace(HalfspaceType::Below(s.clone()))
}

fn above(s: &Arc<Surface>) -> Region {
    Region::new_from_halfspace(HalfspaceType::Above(s.clone()))
}

fn iron() -> Arc<Material> {
    let mut m = Material::new(
        HashMap::from([("Fe56".into(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.874),
    )
    .unwrap();
    m.set_material_id(1);
    m.set_temperature("294");
    let paths = HashMap::from([("Fe56".to_string(), "tests/Fe56.arrow".to_string())]);
    m.read_nuclear_data(&paths, None).unwrap();
    Arc::new(m)
}

/// Iron inside sphere 1 (r = 4) and in the shell out to vacuum sphere 2 (r = 8).
fn iron_spheres() -> Geometry {
    let inner = Arc::new(Surface::new_sphere(0.0, 0.0, 0.0, 4.0, Some(1), None));
    let outer = Arc::new(Surface::new_sphere(
        0.0,
        0.0,
        0.0,
        8.0,
        Some(2),
        Some(BoundaryType::Vacuum),
    ));
    let cells = vec![
        Cell::new(Some(1), below(&inner), None, Some(0)),
        Cell::new(
            Some(2),
            above(&inner).intersection(&below(&outer)),
            None,
            Some(0),
        ),
    ];
    Geometry::new(cells, vec![iron()]).unwrap()
}

/// An iron rod: vacuum cylinder 1 (r = 3) between vacuum planes z = -5 (id 2)
/// and z = 5 (id 3).
fn iron_rod() -> Geometry {
    let vacuum = || Some(BoundaryType::Vacuum);
    let side = Arc::new(Surface::z_cylinder(0.0, 0.0, 3.0, Some(1), vacuum()));
    let bottom = Arc::new(Surface::z_plane(-5.0, Some(2), vacuum()));
    let top = Arc::new(Surface::z_plane(5.0, Some(3), vacuum()));
    let region = below(&side)
        .intersection(&above(&bottom))
        .intersection(&below(&top));
    Geometry::new(
        vec![Cell::new(Some(1), region, None, Some(0))],
        vec![iron()],
    )
    .unwrap()
}

fn tally(scores: Vec<Score>, mut filters: Vec<Filter>, estimator: Estimator) -> Arc<Tally> {
    let mut t = Tally::new();
    t.scores = scores;
    t.estimator = estimator;
    filters.push(Filter::Energy(EnergyFilter::new(EDGES.to_vec())));
    t.filters = filters;
    t.validate().unwrap();
    Arc::new(t)
}

fn leakage(filters: Vec<Filter>) -> Arc<Tally> {
    tally(
        vec![Score::Leakage(LeakageScore)],
        filters,
        Estimator::TrackLength,
    )
}

fn current(score: CurrentScore, surface: usize) -> Arc<Tally> {
    tally(
        vec![Score::Current(score)],
        vec![Filter::Surface(SurfaceFilter::from_ids(vec![surface]))],
        Estimator::Surface,
    )
}

fn run(geometry: Geometry, tallies: Vec<Arc<Tally>>, mode: TrackingMode) -> Model {
    let source = ParticleSource::Neutron(Source {
        space: SourceSpatialDistribution::Point(Point::new([0.0, 0.0, 0.0])),
        angle: AngularDistribution::Isotropic,
        energy: SourceEnergyDistribution::Discrete(Discrete::new(vec![14.1e6], vec![1.0]).unwrap()),
        strength: 1.0,
    });
    let mut model = Model::new(geometry, vec![source], tallies);
    model.verbose = Verbose::silent();
    model.tracking_mode = mode;
    model
        .simulate_transport(&TransportSettings {
            total_particles: Some(PARTICLES),
            seed: 3,
            threads: Some(4),
            ..Default::default()
        })
        .unwrap();
    model
}

fn assert_same(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-12 * x.abs().max(1.0), "{a:?} vs {b:?}");
    }
}

#[test]
fn leakage_is_the_outward_current_through_a_vacuum_sphere() {
    let model = run(
        iron_spheres(),
        vec![leakage(vec![]), current(CurrentScore::ABOVE, 2)],
        TrackingMode::Surface,
    );
    let leak = model.tallies[0].get_mean();
    assert_same(&leak, &model.tallies[1].get_mean());
    let total: f64 = leak.iter().sum();
    assert!(total > 0.5 && total < 1.5, "{leak:?}");
}

#[test]
fn leakage_sums_the_currents_out_through_every_vacuum_surface() {
    let model = run(
        iron_rod(),
        vec![
            leakage(vec![]),
            current(CurrentScore::ABOVE, 1),
            current(CurrentScore::BELOW, 2),
            current(CurrentScore::ABOVE, 3),
        ],
        TrackingMode::Surface,
    );
    let leak = model.tallies[0].get_mean();
    let summed: Vec<f64> = (0..leak.len())
        .map(|i| (1..4).map(|t| model.tallies[t].get_mean()[i]).sum())
        .collect();
    assert_same(&leak, &summed);
    for t in &model.tallies[1..4] {
        assert!(t.get_mean().iter().sum::<f64>() > 0.05);
    }
}

/// Per cell (inner, shell) and energy: only the shell touches the vacuum, and
/// delta tracking, whose flights cross the inner sphere unchecked, must still
/// credit the shell.
#[test]
fn delta_tracking_leaks_as_surface_tracking_does() {
    let by_cell = || leakage(vec![Filter::Cell(CellFilter::from_ids(vec![1, 2]))]);
    let surface = run(iron_spheres(), vec![by_cell()], TrackingMode::Surface);
    for mode in [TrackingMode::Woodcock, TrackingMode::Hybrid] {
        let delta = run(iron_spheres(), vec![by_cell()], mode);
        let (a, b) = (&surface.tallies[0], &delta.tallies[0]);
        let (ma, mb, sa, sb) = (
            a.get_mean(),
            b.get_mean(),
            a.get_standard_deviation(),
            b.get_standard_deviation(),
        );
        let bins = EDGES.len() - 1;
        assert!(mb[..bins].iter().all(|&v| v == 0.0), "{mode:?}: {mb:?}");
        for i in bins..ma.len() {
            let z = (ma[i] - mb[i]).abs() / (sa[i].powi(2) + sb[i].powi(2)).sqrt().max(1e-300);
            assert!(
                z < 4.0,
                "{mode:?} bin {i}: {} vs {} (z = {z})",
                ma[i],
                mb[i]
            );
        }
    }
}

#[test]
fn a_leakage_tally_takes_only_leakage_and_exit_filters() {
    let mut t = Tally::new();
    t.scores = vec![Score::Leakage(LeakageScore), Score::Flux(FluxScore)];
    assert!(t.validate().unwrap_err().contains("'flux'"));
    t.scores = vec![Score::Leakage(LeakageScore)];
    t.filters = vec![Filter::Surface(SurfaceFilter::from_ids(vec![1]))];
    assert!(t.validate().is_err());
    t.filters = vec![];
    t.validate().unwrap();
}
