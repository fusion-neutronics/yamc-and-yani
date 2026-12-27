//! On a run tracing score origins, a secondary takes the origin its parent
//! collided with, not the one the weight window gives the parent after the
//! collision.
//!
//! The windows here play a roulette every colliding particle survives at the
//! weight it had, so all that a check changes is the origin: a source particle
//! has none until it has collided once, and what its first collision makes
//! starts with none. The windows are checked at collisions only, so a
//! secondary that has not collided still carries the origin it was born with.
//! Self-skips when the nuclear-data fixtures are missing.

use crate::common::setup::{
    coupled_iron, iron_data_present, point_neutrons, point_photons, quiet_model, run_settings,
    sphere_geometry, tally_of,
};
use std::sync::Arc;

use yamc::model::{TrackingMode, TransportSettings};
use yamc::variance_reduction::{
    VarianceReduction, WeightWindowBounds, WindowChecks, DEFAULT_CROSSING_FACTOR,
};
use yamc_particle::particle::ParticleType;
use yamc_source::source::ParticleSource;
use yamc_tallies::filter::energy::EnergyFilter;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::origins::NO_ORIGIN;

const RADIUS: f64 = 0.2;

/// The share of the photon flux between `energies` that has no origin, with
/// one window voxel over an iron sphere checking `particle`.
fn share_without_origin(
    source: ParticleSource,
    particle: ParticleType,
    energies: [f64; 2],
    mode: TrackingMode,
) -> f64 {
    let windows = WeightWindowBounds {
        mesh: RegularRectangularMesh::new([-RADIUS; 3], [RADIUS; 3], [1, 1, 1]),
        particle,
        energy_bins: None,
        lower_bounds: vec![1.0],
        upper_bounds: vec![5.0],
        survival_factor: 1.0 + 1e-9,
        max_split: 10,
        weight_floor: 1e-38,
        checks: Some(WindowChecks::COLLISIONS),
        crossing_factor: DEFAULT_CROSSING_FACTOR,
        interpolated: false,
        scatter_aim: false,
        direction_lobes: None,
    };
    let flux = tally_of(
        "flux",
        vec![
            Filter::ParticleType(ParticleTypeFilter::new(ParticleType::Photon)),
            Filter::Energy(EnergyFilter::new(energies.to_vec())),
        ],
    );
    let mut model = quiet_model(
        sphere_geometry(RADIUS, coupled_iron()),
        vec![source],
        vec![Arc::new(flux)],
    );
    model.tracking_mode = mode;
    model.transport_secondary_photons = true;
    model
        .variance_reduction
        .push(VarianceReduction::WeightWindowBounds(Box::new(windows)));
    model
        .simulate_transport(&TransportSettings {
            weight_window_maps: true,
            ..run_settings(20_000, 3)
        })
        .unwrap();
    let origins = &model.last_score_origins.as_ref().unwrap().by_tally[0];
    let total: f64 = origins.values().map(|[score, _]| score).sum();
    assert!(total > 0.0);
    origins
        .get(&NO_ORIGIN)
        .map_or(0.0, |[score, _]| score / total)
}

const MODES: [TrackingMode; 3] = [
    TrackingMode::Surface,
    TrackingMode::Woodcock,
    TrackingMode::Hybrid,
];

/// Below 75 keV, less than two Compton scatters leave a 1 MeV photon with, the
/// flux in a small sphere is mostly from what first scatters freed: their
/// recoil electrons' bremsstrahlung and iron's fluorescence.
#[test]
fn a_compton_scatters_photons_keep_the_origin_it_collided_with() {
    if !iron_data_present() {
        eprintln!("skipping: Fe56 or Fe data missing");
        return;
    }
    for mode in MODES {
        let share = share_without_origin(
            point_photons(1.0e6),
            ParticleType::Photon,
            [1.0e3, 75.0e3],
            mode,
        );
        assert!(share > 0.5, "{mode:?}: {share}");
    }
}

/// The 847 keV photon of an inelastic scatter off Fe56's first level, whose
/// neutron goes on into the window's roulette.
#[test]
fn an_inelastic_photon_keeps_the_origin_its_neutron_collided_with() {
    if !iron_data_present() {
        eprintln!("skipping: Fe56 or Fe data missing");
        return;
    }
    for mode in MODES {
        let share = share_without_origin(
            point_neutrons(1.5e6),
            ParticleType::Neutron,
            [840.0e3, 855.0e3],
            mode,
        );
        assert!(share > 0.5, "{mode:?}: {share}");
    }
}
