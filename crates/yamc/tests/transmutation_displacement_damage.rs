//! Displacement damage on a transport-coupled transmutation (issue #91).
//!
//! Each step's tallied flux, folded with MT=444, has to give the damage energy
//! the transport's own track-length damage-energy tally scores over the same
//! histories, to within the union-grid collapse. Both methods, a cooling step
//! that adds nothing, and replicas that each carry a series.
//!
//! Self-skips when the nuclear-data fixtures are missing.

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
use yamc_tallies::score::{DamageEnergyScore, Score};
use yamc_tallies::tally::Tally;
use yamc_tallies::Estimator;
use yani::{BranchTable, ChainNuclide, ChainReaction};
use yani_transmute::uncertainty::{DataUncertainty, Source as UncertaintySource};
use yani_transmute::{DamageRequest, Schedule, ScheduleStep, TransmutationResults};

const RADIUS: f64 = 10.0;
const RATE: f64 = 1.0e17;
const DAY: f64 = 86400.0;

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

/// W186 captures to a stable W187, and nothing else happens.
fn chain() -> Arc<HashMap<String, ChainNuclide>> {
    let capture = ChainReaction {
        kind: "(n,gamma)".to_string(),
        target: Some("W187".to_string()),
        branching: 1.0,
        q_value: None,
        branching_uncertainty: None,
        evaluated_branching: None,
        multiplicity: None,
    };
    Arc::new(HashMap::from([
        ("W186".to_string(), nuclide("W186", vec![capture])),
        ("W187".to_string(), nuclide("W187", vec![])),
    ]))
}

/// A W186 sphere around a 14.1 MeV point source, irradiated for a day and
/// cooled for a day, with a track-length damage-energy tally over it.
fn run(
    path: &str,
    method: &str,
    uncertainty: Option<&DataUncertainty>,
) -> (TransmutationResults, f64, f64) {
    let mut material = Material::new(
        HashMap::from([("W186".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(19.3),
    )
    .unwrap();
    material.set_temperature("294");
    material.set_material_id(1);
    material.transmutable = true;
    let volume = 4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3);
    material.volume = Some(volume);
    material
        .read_nuclear_data(
            &HashMap::from([("W186".to_string(), path.to_string())]),
            None,
        )
        .unwrap();
    let atoms = material.get_atoms_per_barn_cm().unwrap()["W186"] * 1.0e24 * volume;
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
    let mut damage = Tally::new();
    damage.set_scores_mixed(vec![Score::DamageEnergy(DamageEnergyScore)]);
    damage.estimator = Estimator::TrackLength;
    let damage = Arc::new(damage);
    let mut model = Model::new(geometry, vec![source], vec![Arc::clone(&damage)]);
    model.verbose = Verbose::silent();
    let step = |rate| ScheduleStep {
        rate,
        dt: DAY,
        is_pulse: rate > 0.0,
    };
    let schedule = Schedule::new(vec![step(RATE), step(0.0)]).unwrap();
    let settings = TransportSettings {
        total_particles: Some(4_000),
        seed: 7,
        ..Default::default()
    };
    let (results, tallies) = model
        .transmute_with_tallies(
            method,
            &schedule,
            chain(),
            Arc::new(BranchTable::new()),
            Default::default(),
            &settings,
            uncertainty,
            0.0,
            None,
            Some(&DamageRequest::default()),
        )
        .unwrap();
    // eV per source particle over the sphere: per atom over the day.
    let (mean, _) = tallies.evolution(&damage).unwrap();
    (results, mean[0][0] * RATE * DAY / atoms, atoms)
}

fn check(method: &str) {
    let Some(path) = yamc_test_cache::transport_nuclide("W186") else {
        eprintln!("skipping: W186 fixture missing");
        return;
    };
    let (results, tallied, _) = run(&path, method, None);
    let damage = results
        .get_displacement_damage(1)
        .expect("damage asked for");
    assert_eq!(damage.damage_energy[0], 0.0);
    let folded = damage.damage_energy[1];
    // The predictor's tally against the step's mean flux in the coupled
    // method, which at this burnup are the same to well under a percent.
    assert!(
        (folded / tallied - 1.0).abs() < 0.03,
        "{method}: folded {folded:e} eV/atom vs tallied {tallied:e}"
    );
    assert_eq!(damage.damage_energy[2], folded, "cooling adds nothing");
    let dpa = damage.total_dpa().unwrap();
    // NRT at E_d = 90 eV for tungsten.
    assert!((dpa[1] - 0.8 * folded / 180.0).abs() <= 1e-12 * dpa[1]);
    assert!(damage.replicas.is_none());
}

#[test]
fn independent_damage_matches_the_damage_energy_tally() {
    check("independent");
}

#[test]
fn coupled_damage_matches_the_damage_energy_tally() {
    check("coupled");
}

/// With the statistical source, every coupled replica transports on its own
/// seed and carries its own series, spread about the nominal.
#[test]
fn coupled_replicas_carry_their_own_damage() {
    let Some(path) = yamc_test_cache::transport_nuclide("W186") else {
        eprintln!("skipping: W186 fixture missing");
        return;
    };
    let request = DataUncertainty {
        sources: vec![UncertaintySource::Statistical],
        samples: Some(8),
        seed: 11,
        ..Default::default()
    };
    let (results, _, _) = run(&path, "coupled", Some(&request));
    let damage = results.get_displacement_damage(1).unwrap();
    let replicas = damage.replicas.as_ref().expect("a series per replica");
    assert_eq!(replicas.damage_energy.len(), 8);
    let values: Vec<f64> = replicas.damage_energy.iter().map(|r| r[1]).collect();
    assert!(values.iter().all(|v| *v > 0.0));
    assert!(values.windows(2).any(|w| w[0] != w[1]), "{values:?}");
    let estimate = results.dpa_uncertainty(1, 1, None).unwrap().unwrap();
    assert!(estimate.standard_deviation.unwrap() > 0.0);
    assert!((estimate.mean.unwrap() / estimate.nominal - 1.0).abs() < 0.1);
}
