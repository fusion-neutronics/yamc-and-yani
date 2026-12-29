//! A lost particle's history can be rerun, and its track runs from birth to
//! where the run lost it.

use crate::common::setup::{
    centred_sphere, coupled_iron, one_thread, point_neutrons, quiet_model, run_settings, tally_of,
};
use std::sync::Arc;

use yamc::geo::{BoundaryType, HalfspaceType, Region};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TrackingMode};
use yamc::track::TrackEventType;
use yamc::util::lost_particle::LostParticle;
use yamc_particle::particle::ParticleType;
use yamc_tallies::filter::Filter;
use yamc_tallies::CellFilter;

/// An iron sphere that nothing surrounds, so what leaves it is lost.
fn uncovered_iron(mode: TrackingMode) -> Model {
    let sphere = centred_sphere(1, 5.0, BoundaryType::Transmission);
    let region = Region::new_from_halfspace(HalfspaceType::Below(sphere));
    let cell = Cell::new(Some(1), region, Some("iron".into()), Some(0));
    let geometry = Geometry::new(vec![cell], vec![Arc::new(coupled_iron())]).unwrap();
    let flux = tally_of("flux", vec![Filter::Cell(CellFilter::from_id(1))]);
    let mut model = quiet_model(geometry, vec![point_neutrons(14.06e6)], vec![flux.into()]);
    model.transport_secondary_photons = true;
    model.max_lost_particles = usize::MAX;
    model.tracking_mode = mode;
    model
}

/// Replay `lost` and check that one track runs from a birth to its loss.
fn check_track(model: &Model, lost: &LostParticle) {
    let history = lost.history.as_ref().unwrap().index as usize;
    let tracks = model.track_lost_particle(lost).unwrap().tracks;
    assert!(tracks.iter().all(|t| t.history == history));
    assert_eq!(tracks[0].events[0].event_type, TrackEventType::SourceBirth);
    let found = tracks.iter().filter(|t| {
        let end = t.events.last().unwrap();
        end.event_type == TrackEventType::Lost
            && t.particle_type == lost.particle_type
            && end.position == lost.position
            && end.direction == lost.direction
            && end.energy_out == lost.energy
            && end.cell_id == lost.last_cell_id
    });
    assert_eq!(found.count(), 1, "history {history}: {lost:?}");
}

#[test]
fn a_track_ends_where_the_run_lost_the_particle() {
    for mode in [
        TrackingMode::Surface,
        TrackingMode::Woodcock,
        TrackingMode::Hybrid,
    ] {
        let mut model = uncovered_iron(mode);
        // Every thread, and a seed that is not the default.
        model.simulate_transport(&run_settings(300, 77)).unwrap();
        let flux = model.tallies[0].total_mean();
        assert!(flux > 0.0);
        for kind in [ParticleType::Neutron, ParticleType::Photon] {
            let of_kind = |l: &&LostParticle| l.particle_type == kind;
            let n = model.lost_particles.iter().filter(of_kind).count();
            assert!(n >= 5, "{mode:?} lost {n} of {kind:?}");
            for lost in model.lost_particles.iter().filter(of_kind).step_by(n / 5) {
                check_track(&model, lost);
            }
        }
        // The run's results are left alone.
        assert_eq!(model.tallies[0].total_mean(), flux);
    }
}

#[test]
fn a_particle_lost_by_a_run_that_aborted_has_a_track() {
    let mut model = uncovered_iron(TrackingMode::Surface);
    model.max_lost_particles = 3;
    let error = model.simulate_transport(&one_thread(300, 5)).unwrap_err();
    assert!(error.contains("Maximum lost particles exceeded"), "{error}");
    assert_eq!(model.lost_particles.len(), 4);
    for lost in &model.lost_particles {
        check_track(&model, lost);
    }
}

#[test]
fn a_track_of_another_model_or_without_a_history_is_refused() {
    let mut model = uncovered_iron(TrackingMode::Surface);
    model.simulate_transport(&one_thread(20, 5)).unwrap();
    let mut lost = model.lost_particles[0].clone();

    let mut changed = model.clone();
    changed.sources = vec![point_neutrons(2e6)];
    let error = changed.track_lost_particle(&lost).unwrap_err();
    assert!(
        error.contains("did not lose this particle again"),
        "{error}"
    );

    lost.history = None;
    let error = model.track_lost_particle(&lost).unwrap_err();
    assert!(error.contains("cannot be replayed"), "{error}");
}
