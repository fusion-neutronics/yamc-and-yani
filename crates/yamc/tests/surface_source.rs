//! A problem split at a surface: a run that records the particles reaching it
//! and one that starts from them score, together, what one run of the whole
//! problem scores.

use crate::common::setup::{
    above, below, centred_sphere, coupled_iron, iron_data_present, one_thread, point_neutrons,
    quiet_model, run_settings, tally_of, vacuum_sphere,
};
use std::sync::Arc;
use yamc::geo::BoundaryType;
use yamc::geometry::cell::Cell;
use yamc::geometry::csg::Geometry;
use yamc::model::{Model, TrackingMode, TransportSettings};
use yamc_particle::ParticleType;
use yamc_source::source::ParticleSource;
use yamc_source::surface_source::SurfaceSource;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;

/// Id of the surface between the two halves.
const SPLIT: usize = 2;

/// A ball split at `inner`, in a vacuum at `outer`, both parts of `material`
/// (void without one).
fn ball(inner: f64, outer: f64, iron: bool) -> Geometry {
    let split = centred_sphere(SPLIT, inner, BoundaryType::Transmission);
    let edge = Arc::new(vacuum_sphere(1, outer));
    let slot = iron.then_some(0);
    let cells = vec![
        Cell::new(Some(1), below(&split), None, slot),
        Cell::new(
            Some(2),
            above(&split).intersection(&below(&edge)),
            None,
            slot,
        ),
    ];
    let materials = if iron {
        vec![Arc::new(coupled_iron())]
    } else {
        vec![]
    };
    Geometry::new(cells, materials).unwrap()
}

fn recording(total: usize, seed: u64) -> TransportSettings {
    TransportSettings {
        record_surfaces: vec![SPLIT],
        ..run_settings(total, seed)
    }
}

fn fluxes(model: &Model) -> Vec<(f64, f64)> {
    model
        .tallies
        .iter()
        .map(|t| (t.get_mean()[0], t.get_standard_deviation()[0]))
        .collect()
}

fn replaying(model: &Model, source: SurfaceSource) -> Model {
    let mut second = model.clone();
    second.sources = vec![ParticleSource::Recorded(Arc::new(source))];
    second.tallies = model
        .tallies
        .iter()
        .map(|t| {
            let mut fresh = tally_of("flux", t.filters.clone());
            fresh.scores = t.scores.clone();
            Arc::new(fresh)
        })
        .collect();
    second
}

fn void_model() -> Model {
    quiet_model(
        ball(5.0, 12.0, false),
        vec![point_neutrons(1e6)],
        vec![Arc::new(tally_of("flux", vec![]))],
    )
}

#[test]
fn two_runs_of_a_void_share_its_one_flight() {
    let mut first = void_model();
    first.simulate_transport(&recording(50, 1)).unwrap();
    let source = first.last_surface_source.clone().unwrap();
    assert_eq!(source.particles().len(), 50);
    assert_eq!(source.contributing_histories(), 50);
    let mut second = replaying(&first, source.with_replays(3).unwrap());
    second
        .simulate_transport(&TransportSettings {
            total_particles: None,
            ..run_settings(1, 1)
        })
        .unwrap();
    assert_eq!(
        second.last_particles_run, 50,
        "all of the recording by default"
    );
    let (a, b) = (fluxes(&first)[0].0, fluxes(&second)[0].0);
    assert!((a - 5.0).abs() < 1e-6, "{a}");
    assert!((b - 7.0).abs() < 1e-6, "{b}");
}

#[test]
fn an_ordinary_run_records_nothing() {
    let mut model = void_model();
    model.simulate_transport(&run_settings(10, 1)).unwrap();
    assert!(model.last_surface_source.is_none());
    assert!((fluxes(&model)[0].0 - 12.0).abs() < 1e-6);
}

#[test]
fn wrong_uses_are_refused_with_the_reason() {
    let refused = |model: &mut Model, settings: &TransportSettings| {
        model.simulate_transport(settings).unwrap_err()
    };
    let mut model = void_model();
    let naming = |id| TransportSettings {
        record_surfaces: vec![id],
        ..run_settings(10, 1)
    };
    assert!(refused(&mut model, &naming(77)).contains("no cell"));
    assert!(refused(&mut model, &naming(1)).contains("Vacuum"));
    model.tracking_mode = TrackingMode::Hybrid;
    assert!(refused(&mut model, &recording(10, 1)).contains("tracking_mode"));

    let mut first = void_model();
    first.simulate_transport(&recording(10, 1)).unwrap();
    let source = first.last_surface_source.clone().unwrap();
    let mut second = replaying(&first, source);
    assert!(refused(&mut second, &run_settings(11, 1)).contains("replays"));
    second.sources.push(point_neutrons(1e6));
    assert!(refused(&mut second, &run_settings(10, 1)).contains("only source"));
    let mut empty = replaying(&first, SurfaceSource::new(vec![], 10).unwrap());
    assert!(refused(&mut empty, &run_settings(10, 1)).contains("no particles"));
}

/// Neutron and photon flux in each half of an iron ball.
fn iron_model() -> Model {
    let mut tallies = Vec::new();
    for particle in [ParticleType::Neutron, ParticleType::Photon] {
        for cell in [1, 2] {
            tallies.push(Arc::new(tally_of(
                "flux",
                vec![
                    Filter::ParticleType(ParticleTypeFilter::new(particle)),
                    Filter::Cell(yamc_tallies::filter::cell::CellFilter::from_ids(vec![cell])),
                ],
            )));
        }
    }
    let mut model = quiet_model(ball(6.0, 12.0, true), vec![point_neutrons(14e6)], tallies);
    model.transport_secondary_photons = true;
    model
}

#[test]
fn a_split_coupled_run_matches_the_whole_one() {
    if !iron_data_present() {
        return;
    }
    let mut whole = iron_model();
    whole.simulate_transport(&run_settings(20_000, 11)).unwrap();
    let mut first = iron_model();
    first.simulate_transport(&recording(20_000, 12)).unwrap();
    let source = first.last_surface_source.clone().unwrap();
    assert!(source.emits(ParticleType::Neutron) && source.emits(ParticleType::Photon));
    // The base seed of the recording: the replay draws its own streams.
    let mut second = replaying(&first, source);
    second
        .simulate_transport(&run_settings(20_000, 12))
        .unwrap();
    // What comes back into the inner half is the second run's.
    assert!(fluxes(&second)[0].0 > 0.02 * fluxes(&whole)[0].0);
    assert_eq!(fluxes(&first)[1].0, 0.0, "nothing passes the surface");
    for ((w, a), b) in fluxes(&whole)
        .iter()
        .zip(fluxes(&first))
        .zip(fluxes(&second))
    {
        let sigma = (w.1 * w.1 + a.1 * a.1 + b.1 * b.1).sqrt();
        let apart = (a.0 + b.0 - w.0) / sigma;
        assert!(
            apart.abs() < 4.0,
            "{w:?} against {a:?} + {b:?}: {apart} sigma"
        );
        assert!(sigma < 0.05 * w.0);
    }
}

#[test]
fn a_recording_and_its_replay_do_not_depend_on_the_threads() {
    if !iron_data_present() {
        return;
    }
    let record = |settings: TransportSettings| {
        let mut m = iron_model();
        m.simulate_transport(&TransportSettings {
            record_surfaces: vec![SPLIT],
            ..settings
        })
        .unwrap();
        m
    };
    let first = record(run_settings(500, 3));
    let source = first.last_surface_source.clone().unwrap();
    assert_eq!(
        record(one_thread(500, 3)).last_surface_source.unwrap(),
        source
    );
    let replay = |settings: TransportSettings| {
        let mut m = replaying(&first, source.clone());
        m.simulate_transport(&settings).unwrap();
        fluxes(&m)
    };
    for (a, b) in replay(run_settings(500, 3))
        .iter()
        .zip(replay(one_thread(500, 3)))
    {
        assert!((a.0 - b.0).abs() <= 1e-12 * a.0, "{a:?} {b:?}");
    }
}
