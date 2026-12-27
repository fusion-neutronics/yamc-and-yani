//! Each coupled step transports on its own seed.
//!
//! One seed reused for every step makes every step's Monte Carlo noise the same
//! draw, so it accumulates through the run instead of averaging out. At a rate
//! too low to change the composition it gives bit-identical tallies on every
//! step. So the first step keeps the user's seed, later steps get their own,
//! and a rerun repeats them.

use crate::common::setup::{
    nuclide_material, point_neutrons, read_data, run_settings, sphere_geometry, tally_of,
};
use crate::common::transmutation::tungsten_capture_chain;
use std::sync::Arc;

use yamc::model::{Model, Verbose};
use yamc::StepTallies;
use yamc_tallies::tally::Tally;
use yani::BranchTable;
use yani_transmute::{Schedule, ScheduleStep};

const SEED: u64 = 3;

/// Three coupled irradiation steps of a W186 sphere around a 14.1 MeV point
/// source, with a decay-only step between the second and third, at a rate
/// that leaves the composition unchanged to many digits.
fn run(path: &str, capture: &Arc<Tally>) -> StepTallies {
    let mut material = nuclide_material("W186", 19.3);
    material.set_temperature("294");
    material.set_material_id(1);
    material.transmutable = true;
    material.volume = Some(4.0 / 3.0 * std::f64::consts::PI * 1000.0);
    read_data(&mut material, &[("W186", path)], &[]);
    let geometry = sphere_geometry(10.0, material);
    let source = point_neutrons(14.1e6);
    let mut model = Model::new(geometry, vec![source], vec![Arc::clone(capture)]);
    model.verbose = Verbose::silent();
    let step = |rate| ScheduleStep {
        rate,
        dt: 1.0,
        is_pulse: rate > 0.0,
    };
    let schedule = Schedule::new(vec![step(1.0e6), step(1.0e6), step(0.0), step(1.0e6)]).unwrap();
    let settings = run_settings(2_000, SEED);
    model
        .transmute_with_tallies(
            "coupled",
            &schedule,
            tungsten_capture_chain(),
            Arc::new(BranchTable::new()),
            Default::default(),
            &settings,
            None,
            0.0,
            None,
            None,
        )
        .unwrap()
        .1
}

#[test]
fn every_coupled_step_transports_on_its_own_seed() {
    let Some(path) = yamc_test_cache::transport_nuclide("W186") else {
        eprintln!("skipping: W186 fixture missing");
        return;
    };
    let capture = Arc::new(tally_of("(n,gamma)", vec![]));

    let tallies = run(&path, &capture);
    let seeds: Vec<u64> = tallies.runs.iter().map(|r| r.runs[0].seed).collect();
    assert_eq!(seeds.len(), 3, "one transport per irradiation step");
    assert_eq!(seeds[0], SEED, "the first step keeps the user's seed");
    assert!(
        seeds[0] != seeds[1] && seeds[1] != seeds[2] && seeds[0] != seeds[2],
        "every step has its own seed: {seeds:?}"
    );
    let (mean, _) = tallies.evolution(&capture).unwrap();
    assert_ne!(mean[0], mean[1], "the steps' noise is not the same draw");

    let again = run(&path, &capture);
    let (repeat, _) = again.evolution(&capture).unwrap();
    // Same random numbers; only the threads' summation order can differ.
    for (a, b) in mean.iter().flatten().zip(repeat.iter().flatten()) {
        assert!(
            (a - b).abs() <= 1e-12 * a.abs(),
            "a rerun repeats: {a} vs {b}"
        );
    }
    assert_eq!(
        seeds,
        again
            .runs
            .iter()
            .map(|r| r.runs[0].seed)
            .collect::<Vec<_>>()
    );
}
