//! A transport-coupled transmutation's replicas under delta tracking,
//! survival biasing and weight windows.
//!
//! The transmutation tally scores each replica with the same factors as the
//! transport's own tallies, so on one set of histories its replica `k`
//! capture rate over the nominal is the capture tally's replica `k` over its
//! nominal, to rounding, whatever game the transport plays. On the cached
//! ENDF/B-VIII.1 W186 directory with the converter's covariance and
//! resonance parameters, in a pure W186 sphere around a 1 keV source.
//! Self-skips when the nuclear-data fixtures are missing.

use crate::common::setup::{
    nuclide_material, one_thread, point_neutrons, read_data, sphere_geometry, tally_of,
};
use crate::common::transmutation::{branch, chain, short_pulse, w186};
use std::path::Path;
use std::sync::Arc;

use yamc::model::{Model, TrackingMode, TransportDataUncertainty, TransportSettings, Verbose};
use yamc::variance_reduction::{SurvivalBiasing, VarianceReduction, WeightWindowBounds};
use yamc_particle::particle::ParticleType;
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::tally::Tally;
use yani_transmute::uncertainty::{DataUncertainty, Source as UqSource};

const SEED: u64 = 31;
const REPLICAS: usize = 8;
const PARTICLES: usize = 3000;
const RADIUS: f64 = 5.0;

#[derive(Clone, Copy, Debug)]
enum Mode {
    Woodcock,
    Hybrid,
    SurvivalBiasing,
    WeightWindows,
}

/// Windows that roulette collisions near the centre up to a weight of 6 and
/// split them again further out.
fn weight_windows() -> WeightWindowBounds {
    let n = 4;
    let mesh = RegularRectangularMesh::new([-RADIUS; 3], [RADIUS; 3], [n, n, n]);
    let (mut lower, mut upper) = (Vec::new(), Vec::new());
    for k in 0..n {
        for j in 0..n {
            for i in 0..n {
                let inner = [i, j, k].iter().all(|&x| x == 1 || x == 2);
                lower.push(if inner { 2.0 } else { 0.1 });
                upper.push(if inner { 10.0 } else { 0.5 });
            }
        }
    }
    WeightWindowBounds {
        mesh,
        particle: ParticleType::Neutron,
        energy_bins: None,
        lower_bounds: lower,
        upper_bounds: upper,
        survival_factor: 3.0,
        max_split: 10,
        weight_floor: 1e-38,
        checks: None,
        crossing_factor: yamc::variance_reduction::DEFAULT_CROSSING_FACTOR,
        interpolated: false,
        scatter_aim: true,
        direction_lobes: None,
    }
}

/// A pure W186 sphere around a 1 keV point source, transported in `mode`.
fn model(dir: &Path, mode: Mode, tallies: Vec<Arc<Tally>>) -> Model {
    let mut m = nuclide_material("W186", 19.3);
    m.set_material_id(1);
    m.set_temperature("294");
    m.volume = Some(4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3));
    m.transmutable = true;
    read_data(&mut m, &[("W186", &dir.to_string_lossy())], &[]);
    let geometry = sphere_geometry(RADIUS, m);
    let source = point_neutrons(1.0e3);
    let mut model = Model::new(geometry, vec![source], tallies);
    model.verbose = Verbose::silent();
    model.tracking_mode = match mode {
        Mode::Woodcock => TrackingMode::Woodcock,
        Mode::Hybrid => TrackingMode::Hybrid,
        _ => TrackingMode::Surface,
    };
    match mode {
        Mode::SurvivalBiasing => model
            .variance_reduction
            .push(VarianceReduction::SurvivalBiasing(
                SurvivalBiasing::default(),
            )),
        Mode::WeightWindows => {
            model
                .variance_reduction
                .push(VarianceReduction::WeightWindowBounds(Box::new(
                    weight_windows(),
                )))
        }
        _ => {}
    }
    model
}

fn settings() -> TransportSettings {
    one_thread(PARTICLES, 5)
}

/// Under each transport game, the transmutation's replica `k` is the
/// transport capture tally's replica `k` on the same histories, and the
/// replicas move capture.
#[test]
fn each_replica_is_the_transports_replica_in_every_game() {
    let tmp = tempfile::tempdir().expect("temp dir");
    let (Some(dir), Some(chain)) = (w186(tmp.path()), chain()) else {
        eprintln!("skipping: W186 or chain fixture not fetched");
        return;
    };
    let request = DataUncertainty {
        seed: SEED,
        samples: Some(REPLICAS),
        sources: vec![UqSource::CrossSections],
        ..Default::default()
    };
    for mode in [
        Mode::Woodcock,
        Mode::Hybrid,
        Mode::SurvivalBiasing,
        Mode::WeightWindows,
    ] {
        let results = model(&dir, mode, vec![])
            .transmute(
                "independent",
                &short_pulse(),
                Arc::clone(&chain),
                branch(),
                Default::default(),
                &settings(),
                Some(&request),
                yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
                None,
            )
            .expect("transmute");
        let nominal = results.get_nuclide_density(1, "W187", 1).expect("W187");
        let shifts: Vec<f64> = results
            .uncertainty_inventories(1, 1)
            .expect("replicas")
            .iter()
            .map(|i| i.get("W187").copied().unwrap_or(0.0) / nominal - 1.0)
            .collect();

        let capture = Arc::new(tally_of(
            "(n,gamma)",
            vec![Filter::Cell(CellFilter::from_id(1))],
        ));
        model(&dir, mode, vec![Arc::clone(&capture)])
            .simulate_transport(&TransportSettings {
                data_uncertainty: Some(TransportDataUncertainty {
                    seed: SEED,
                    replicas: REPLICAS,
                }),
                ..settings()
            })
            .expect("transport");
        let sums = capture.get_replica_sums().expect("replica sums");
        let finalized = capture.finalize();
        let total = finalized.mean[0] * finalized.n_histories as f64;

        let mut moved = 0.0_f64;
        for (k, shift) in shifts.iter().enumerate() {
            let tally = sums.sums[k] / total - 1.0;
            eprintln!("{mode:?} replica {k}: transmutation {shift:+.6e}, capture {tally:+.6e}");
            assert!(
                (shift - tally).abs() < 1e-7,
                "{mode:?} replica {k}: transmutation {shift:e}, capture tally {tally:e}"
            );
            moved = moved.max(shift.abs());
        }
        assert!(moved > 1e-3, "{mode:?}: the replicas move capture");
    }
}
