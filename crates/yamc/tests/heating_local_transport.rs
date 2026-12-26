//! Heating-local against a coupled run's photons.
//!
//! MT 901 is built from MT 301 and the photon products the transport samples,
//! so the photon energy it deposits locally per absorption must equal what a
//! coupled run's photons deposit per absorption where none escape. W184 at
//! thermal is the case the HEATR tape got wrong: its capture spectrum is one
//! coarse lin-lin bin, and the tape's MT 901 carried 2.115 MeV per capture
//! where the photon data, and a coupled run, give 5.43 MeV.
//!
//! Self-skips without the W184 neutron and W photon fixtures
//! (`python3 scripts/fetch_test_fixtures.py`).

use crate::common::setup::{nuclide_material, point_neutrons, read_coupled_data, sphere_geometry};
use std::path::Path;
use std::sync::Arc;

use yamc::model::{Model, TransportSettings};
use yamc_particle::particle::ParticleType;
use yamc_tallies::filter::particle_type::ParticleTypeFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::tally::{HeatingLocalScore, HeatingScore, ReactionRateScore, Score, Tally};
use yamc_tallies::{CellFilter, Estimator};

const NEUTRON: &str = "tests/W184.arrow";
const PHOTON: &str = "tests/W.arrow";

/// A 0.0253 eV point source at the centre of a 30 cm W184 sphere: every
/// neutron is absorbed within a few centimetres of the centre, and the 5 MeV
/// capture photons are some twenty mean free paths from the surface, so
/// almost none escape. Tallies, all collision estimators in the one cell:
/// heating-local and heating scored by neutrons, heating scored by photons,
/// and absorptions.
fn tungsten_sphere() -> (Model, Vec<Arc<Tally>>) {
    let mut material = nuclide_material("W184", 19.3);
    material.set_material_id(1);
    material.set_temperature("294");
    read_coupled_data(&mut material, &[("W184", NEUTRON)], &[("W", PHOTON)]);
    let geometry = sphere_geometry(30.0, material);

    let source = point_neutrons(0.0253);

    let tally = |score: Score, particle: ParticleType| {
        let mut t = Tally::new();
        t.filters.push(Filter::Cell(CellFilter::from_id(1)));
        t.filters
            .push(Filter::ParticleType(ParticleTypeFilter::new(particle)));
        t.scores = vec![score];
        t.estimator = Estimator::Collision;
        t.reset_accumulation();
        Arc::new(t)
    };
    let tallies = vec![
        tally(
            Score::HeatingLocal(HeatingLocalScore),
            ParticleType::Neutron,
        ),
        tally(Score::Heating(HeatingScore), ParticleType::Neutron),
        tally(Score::Heating(HeatingScore), ParticleType::Photon),
        tally(
            Score::ReactionRate(ReactionRateScore::absorption()),
            ParticleType::Neutron,
        ),
    ];
    let mut model = Model::new(geometry, vec![source], tallies.clone());
    model.transport_secondary_photons = true;
    (model, tallies)
}

/// The photon energy heating-local deposits per absorption is what the
/// coupled run's photons deposit per absorption: 5.43 MeV, not the 2.115
/// MeV the HEATR tape's MT 901 carried.
#[test]
fn w184_heating_local_matches_the_coupled_photons() {
    if !Path::new(NEUTRON).exists() || !Path::new(PHOTON).exists() {
        eprintln!("skipping: {NEUTRON} or {PHOTON} fixture not present");
        return;
    }
    let (mut model, tallies) = tungsten_sphere();
    model
        .simulate_transport(&TransportSettings {
            total_particles: Some(40_000),
            seed: 27,
            threads: Some(2),
            ..Default::default()
        })
        .unwrap();
    let mean = |t: &Tally| t.get_mean()[0];
    let sd = |t: &Tally| t.get_standard_deviation()[0];
    let (local, heating, photons, absorbed) = (
        mean(&tallies[0]),
        mean(&tallies[1]),
        mean(&tallies[2]),
        mean(&tallies[3]),
    );
    let built = (local - heating) / absorbed;
    let coupled = photons / absorbed;
    let sigma = coupled
        * ((sd(&tallies[2]) / photons).powi(2) + (sd(&tallies[3]) / absorbed).powi(2)).sqrt();
    eprintln!(
        "per absorption: heating-local {:.4} MeV, of which photons {:.4} MeV; coupled photon \
         heating {:.4} +- {:.4} MeV ({absorbed:.4} absorptions per source neutron)",
        local / absorbed / 1e6,
        built / 1e6,
        coupled / 1e6,
        sigma / 1e6
    );
    assert!(
        (built - 5.43e6).abs() < 0.01 * 5.43e6,
        "heating-local's photons give {built} eV per absorption, the W184 capture photons \
         5.43 MeV"
    );
    assert!(
        (built - coupled).abs() < 4.0 * sigma + 0.005 * coupled,
        "heating-local's photons give {built} eV per absorption, the coupled run's photons \
         {coupled} +- {sigma}"
    );
}
