//! Uncertainty on a coupled transport-transmutation, each replica the whole
//! coupled run again.
//!
//! The case is the one the method exists for: a B10 sphere burned hard enough
//! that it shapes its own flux. Every pulse burns a fifth of the B10, so the
//! sphere leaks more and the later steps' rates depend on what the earlier
//! steps left, noise and decay data included.
//!
//! Each replica must BE the coupled run, not an approximation of it: replica
//! `k` is bit-identical to a plain coupled run with replica `k`'s transport
//! seed and replica `k`'s decay data. On one pulse, where the two methods
//! solve the same problem, the coupled replicas' spread must match the
//! independent method's statistical sigma, which comes from the per-history
//! covariance of a single transport instead. Self-skips when the nuclear-data
//! fixtures are missing.

use crate::common::setup::{
    nuclide_material, one_thread, point_neutrons, read_data, sphere_geometry,
};
use crate::common::transmutation::{branch, chain, inventories, replica};
use std::collections::HashMap;
use std::sync::Arc;

use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::{Model, TransportSettings, Verbose};
use yamc_materials::Material;
use yani_transmute::coupled_uncertainty::CoupledReplicas;
use yani_transmute::uncertainty::{DataUncertainty, FluxResponseReport, Source as UqSource};
use yani_transmute::{Schedule, ScheduleStep, TransmutationResults};

const RADIUS: f64 = 2.0;
const PARTICLES: usize = 2000;
const BASE_SEED: u64 = 11;

type Chain = Arc<HashMap<String, yani::ChainNuclide>>;

fn b10() -> Option<String> {
    let path = yamc_test_cache::nuclide("B10")?;
    std::path::Path::new(&path)
        .join("reactions.arrow")
        .exists()
        .then_some(path)
}

/// A bare B10 sphere around a 1 keV point source.
fn model(path: &str) -> Model {
    let mut m = nuclide_material("B10", 2.3);
    m.set_material_id(1);
    m.set_temperature("294");
    m.volume = Some(4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3));
    m.transmutable = true;
    read_data(&mut m, &[("B10", path)], &[]);
    let geometry = sphere_geometry(RADIUS, m);
    let source = point_neutrons(1.0e3);
    let mut model = Model::new(geometry, vec![source], vec![]);
    model.verbose = Verbose::silent();
    model
}

fn settings(seed: u64) -> TransportSettings {
    one_thread(PARTICLES, seed)
}

/// Three pulses that each burn about a fifth of the B10, and a cooldown.
fn burnout() -> Schedule {
    let pulse = ScheduleStep {
        rate: 1.0e20,
        dt: 1.0e4,
        is_pulse: true,
    };
    let cooldown = ScheduleStep {
        rate: 0.0,
        dt: 3.0e8,
        is_pulse: false,
    };
    Schedule::new(vec![pulse.clone(), pulse.clone(), pulse, cooldown]).expect("schedule")
}

fn request(sources: Vec<UqSource>, samples: usize) -> DataUncertainty {
    DataUncertainty {
        seed: 3,
        samples: Some(samples),
        sources,
        ..Default::default()
    }
}

fn transmute(
    model: &mut Model,
    method: &str,
    schedule: &Schedule,
    chain: &Chain,
    seed: u64,
    request: Option<&DataUncertainty>,
) -> TransmutationResults {
    model
        .transmute(
            method,
            schedule,
            Arc::clone(chain),
            branch(),
            Default::default(),
            &settings(seed),
            request,
            yani_transmute::DEFAULT_PRODUCT_THRESHOLD,
            None,
        )
        .expect("transmute")
}

/// The nominal results and the model left behind are those of a run without
/// uncertainty, bit for bit; the burnout really does move the flux; and each
/// replica is bit-identical to the plain coupled run with its transport seed.
#[test]
fn each_statistical_replica_is_a_whole_coupled_run() {
    let (Some(path), Some(chain)) = (b10(), chain()) else {
        eprintln!("skipping: B10 or chain fixture not fetched");
        return;
    };
    let schedule = burnout();
    let steps = 4;
    let request = request(vec![UqSource::Statistical], 3);

    let mut plain_model = model(&path);
    let plain = transmute(
        &mut plain_model,
        "coupled",
        &schedule,
        &chain,
        BASE_SEED,
        None,
    );
    let mut uq_model = model(&path);
    let uq = transmute(
        &mut uq_model,
        "coupled",
        &schedule,
        &chain,
        BASE_SEED,
        Some(&request),
    );
    assert_eq!(inventories(&plain, steps), inventories(&uq, steps));
    let left = |m: &Model| m.geometry.materials()[0].nuclides.clone();
    assert_eq!(
        left(&plain_model),
        left(&uq_model),
        "the model is left as the nominal run leaves it"
    );

    // Real feedback: the B10 burns down step on step, and the B10 that
    // remains captures at a rate per atom that rises as the sphere thins.
    let b10_at = |i: usize| plain.get_nuclide_density(1, "B10", i).expect("B10");
    let burned: Vec<f64> = (0..=3).map(b10_at).collect();
    assert!(
        burned[3] < 0.75 * burned[0],
        "the pulses burn the B10 down: {burned:?}"
    );
    let per_atom = |i: usize| (burned[i - 1] / burned[i]).ln();
    assert!(
        per_atom(3) > 1.01 * per_atom(1),
        "the capture per B10 atom rises as the sphere burns: {} then {}",
        per_atom(1),
        per_atom(3)
    );

    let info = &uq.uncertainty_info[&1];
    assert_eq!(info.samples, 3);
    assert_eq!(info.flux_response, FluxResponseReport::CoupledReplicas);
    assert!(!info
        .not_perturbed
        .iter()
        .any(|s| s == "tallied-rate statistics"));

    let replicas = CoupledReplicas::new(&request, &chain, &branch(), []).expect("carried");
    for k in 0..3 {
        let seed = replicas.transport_seed(BASE_SEED, k as u64);
        assert_ne!(seed, BASE_SEED);
        let rerun = transmute(&mut model(&path), "coupled", &schedule, &chain, seed, None);
        assert_eq!(
            replica(&uq, k, steps),
            inventories(&rerun, steps),
            "replica {k} is the coupled run with its own seed"
        );
    }
    let spread = uq.uncertainty_inventories(1, 3).expect("replicas");
    assert!(
        spread.iter().any(|r| r["B10"] != spread[0]["B10"]),
        "independent seeds must give different burnups"
    );
}

/// With the decay data drawn and no statistical source, a replica is the
/// coupled run on its own chain with the nominal random numbers, bit for bit,
/// and its tritium decays with the half-life the ensemble records for it.
///
/// The chain fixture states no half-life sigma, so the burnout's tritium is
/// given one of 10% here.
#[test]
fn each_decay_data_replica_is_the_coupled_run_on_its_own_chain() {
    let (Some(path), Some(chain)) = (b10(), chain()) else {
        eprintln!("skipping: B10 or chain fixture not fetched");
        return;
    };
    let mut edited = (*chain).clone();
    let h3 = edited.get_mut("H3").expect("H3 in the chain");
    h3.half_life_uncertainty = Some(0.1 * h3.half_life.expect("H3 decays"));
    let chain: Chain = Arc::new(edited);
    let schedule = burnout();
    let steps = 4;
    let request = request(vec![UqSource::HalfLife], 2);
    let uq = transmute(
        &mut model(&path),
        "coupled",
        &schedule,
        &chain,
        BASE_SEED,
        Some(&request),
    );
    let info = &uq.uncertainty_info[&1];
    assert!(info.half_lives_perturbed.contains("H3"), "{info:?}");
    assert!(info
        .not_perturbed
        .iter()
        .any(|s| s == "tallied-rate statistics"));

    let replicas = CoupledReplicas::new(&request, &chain, &branch(), []).expect("carried");
    let half_lives = uq.uncertainty[&1].half_lives();
    for k in 0..2 {
        assert_eq!(replicas.transport_seed(BASE_SEED, k), BASE_SEED);
        let (edited, drawn) = replicas.chain(&chain, k);
        assert_eq!(half_lives[k as usize]["H3"], drawn.half_lives["H3"]);
        assert_ne!(drawn.half_lives["H3"], chain["H3"].half_life.unwrap());
        let rerun = transmute(
            &mut model(&path),
            "coupled",
            &schedule,
            &edited,
            BASE_SEED,
            None,
        );
        assert_eq!(
            replica(&uq, k as usize, steps),
            inventories(&rerun, steps),
            "replica {k} is the coupled run on its own decay data"
        );
    }
}

/// On a single pulse the coupled method's two transports, half the particles
/// each, carry the histories of the independent method's one, so the spread
/// of coupled replicas run on fresh seeds must agree with the independent
/// method's statistical sigma, drawn from the per-history covariance of that
/// one transport. 128 coupled replicas know a sigma to about 6% and 1024
/// independent ones to about 2%; four of their combined standard error, with
/// the covariance's own, is the tolerance. Both also agree with the spread of
/// 64 plain runs on 64 seeds (5.1e-4 for B10).
///
/// The nominal inventories differ by more than that noise, and they should.
/// The sphere is nearly black to the source, so it absorbs about the same
/// number of neutrons however much B10 is left, and the capture per B10 atom
/// climbs as the B10 burns: by over a quarter across this pulse. Holding the
/// start-of-pulse rate, as the independent method does, burns the B10
/// exponentially at that rate and leaves 3% too much; the coupled step,
/// which follows the rate to the end of the pulse, burns it down about
/// linearly, as a black absorber does.
#[test]
fn on_one_pulse_the_replicas_agree_with_the_per_history_covariance() {
    let (Some(path), Some(chain)) = (b10(), chain()) else {
        eprintln!("skipping: B10 or chain fixture not fetched");
        return;
    };
    let schedule = Schedule::new(vec![ScheduleStep {
        rate: 1.0e20,
        dt: 1.0e4,
        is_pulse: true,
    }])
    .expect("schedule");
    let run = |method: &str, samples: usize| {
        let request = request(vec![UqSource::Statistical], samples);
        transmute(
            &mut model(&path),
            method,
            &schedule,
            &chain,
            BASE_SEED,
            Some(&request),
        )
    };
    let coupled = run("coupled", 128);
    let independent = run("independent", 1024);
    let at = |r: &TransmutationResults, nuclide: &str| inventories(r, 1)[0][nuclide];
    let (b10_c, b10_i) = (at(&coupled, "B10"), at(&independent, "B10"));
    let (li7_c, li7_i) = (at(&coupled, "Li7"), at(&independent, "Li7"));
    eprintln!(
        "B10 left: coupled {b10_c:e}, independent {b10_i:e} ({:+.3e}); Li7: coupled {li7_c:e}, \
         independent {li7_i:e}",
        b10_c / b10_i - 1.0
    );
    assert!(
        b10_c < b10_i && b10_c > 0.95 * b10_i,
        "the coupled step burns a few percent more B10 than held rates"
    );
    assert!(
        ((li7_c - li7_i) / (b10_i - b10_c) - 1.0).abs() < 0.02,
        "and the B10 it burns more is Li7"
    );
    for nuclide in ["B10", "Li7"] {
        let a = coupled.uncertainty[&1].standard_deviation_at(0)[nuclide];
        let b = independent.uncertainty[&1].standard_deviation_at(0)[nuclide];
        eprintln!("{nuclide}: sigma {a:e} from coupled replicas, {b:e} from the covariance");
        assert!(
            (a / b - 1.0).abs() < 0.3,
            "{nuclide}: coupled replicas give {a:e}, the per-history covariance {b:e}"
        );
    }
}

/// Attribution reruns the ensemble with each source alone, as many replicas
/// as the whole request and on the same streams, so each source's entry is
/// bit for bit the variance of a coupled run asking for that source alone.
#[test]
fn attribution_is_each_source_alone() {
    let (Some(path), Some(chain)) = (b10(), chain()) else {
        eprintln!("skipping: B10 or chain fixture not fetched");
        return;
    };
    let mut edited = (*chain).clone();
    let h3 = edited.get_mut("H3").expect("H3 in the chain");
    h3.half_life_uncertainty = Some(0.1 * h3.half_life.expect("H3 decays"));
    let chain: Chain = Arc::new(edited);
    let schedule = burnout();
    let steps = 4;
    let sources = vec![UqSource::Statistical, UqSource::HalfLife];
    let whole = DataUncertainty {
        attribution: true,
        ..request(sources.clone(), 3)
    };
    let uq = transmute(
        &mut model(&path),
        "coupled",
        &schedule,
        &chain,
        BASE_SEED,
        Some(&whole),
    );
    let attribution = uq.uncertainty[&1]
        .attribution
        .as_ref()
        .expect("attribution");
    assert!(attribution.contributors.is_empty());
    assert!(attribution.linearity.values().all(Option::is_none));
    for source in sources {
        let alone = transmute(
            &mut model(&path),
            "coupled",
            &schedule,
            &chain,
            BASE_SEED,
            Some(&request(vec![source], 3)),
        );
        let by_step = &attribution.by_source[source.name()][..steps];
        for (step, attributed) in by_step.iter().enumerate() {
            let variances: HashMap<String, f64> = alone.uncertainty[&1]
                .standard_deviation_at(step)
                .into_iter()
                .filter(|(_, s)| *s > 0.0)
                .map(|(n, s)| (n, s * s))
                .collect();
            assert_eq!(attributed, &variances, "{} at step {step}", source.name());
        }
    }
    let h3 = |name: &str| attribution.by_source[name][3].get("H3").copied();
    assert!(
        h3("half_life").is_some_and(|v| v > 0.0),
        "H3 decays by its drawn half-life"
    );
}

/// Iron holding 0 to 2% B10 in the ball, which is transmutable, and 0 to 4% in
/// the shell around it, which is not.
fn ranged_model() -> Option<Model> {
    use crate::common::setup::{above, below, centred_sphere};
    use yamc::geo::BoundaryType;
    use yamc_materials::material::{CompositionEntry, CompositionRange};
    let (b10, fe56) = (b10()?, yamc_test_cache::nuclide("Fe56")?);
    let made = |id: u32, top: f64| {
        let entry = |key: &str, fraction: f64, range| CompositionEntry {
            key: key.to_string(),
            fraction,
            range,
            nuclides: HashMap::from([(key.to_string(), fraction)]),
        };
        let entries = [
            entry("Fe56", 1.0 - 0.5 * top, None),
            entry("B10", 0.5 * top, Some((0.0, top))),
        ];
        let nuclides = entries.iter().map(|e| (e.key.clone(), e.fraction));
        let mut m = Material::new(nuclides.collect(), "atom", "g/cm3", Some(7.8)).unwrap();
        m.set_material_id(id);
        m.set_temperature("294");
        read_data(&mut m, &[("B10", &b10), ("Fe56", &fe56)], &[]);
        m.set_composition_ranges(CompositionRange::of(&entries).unwrap());
        m
    };
    let mut ball = made(1, 0.02);
    ball.transmutable = true;
    ball.volume = Some(4.0 / 3.0 * std::f64::consts::PI * RADIUS.powi(3));
    let inner = centred_sphere(1, RADIUS, BoundaryType::Transmission);
    let outer = centred_sphere(2, 2.0 * RADIUS, BoundaryType::Vacuum);
    let cells = vec![
        Cell::new(Some(1), below(&inner), None, Some(0)),
        Cell::new(
            Some(2),
            above(&inner).intersection(&below(&outer)),
            None,
            Some(1),
        ),
    ];
    let geometry = Geometry::new(cells, vec![Arc::new(ball), Arc::new(made(2, 0.04))]).unwrap();
    let mut model = Model::new(geometry, vec![point_neutrons(1.0e3)], vec![]);
    model.verbose = Verbose::silent();
    Some(model)
}

/// A range is transported, not only solved: a replica is bit for bit the
/// coupled run of a model holding the composition it drew, in the material
/// that transmutes and in the one that does not, on its own seed, and each end
/// of a range is that run at the nominal seed.
#[test]
fn each_composition_replica_is_the_coupled_run_on_its_own_composition() {
    let (Some(nominal), Some(chain)) = (ranged_model(), chain()) else {
        eprintln!("skipping: B10, Fe56 or chain fixture not fetched");
        return;
    };
    let schedule = burnout();
    let steps = 4;
    let sources = vec![UqSource::Statistical, UqSource::Composition];
    let request = request(sources, 3);
    let uq = transmute(
        &mut nominal.clone(),
        "coupled",
        &schedule,
        &chain,
        BASE_SEED,
        Some(&request),
    );
    let info = &uq.uncertainty_info[&1];
    assert_eq!(info.sources, ["statistical", "composition"]);
    assert_eq!(info.composition_ranges["B10"], (0.0, 0.02));

    let materials = nominal.geometry.materials().to_vec();
    let replicas = CoupledReplicas::new(
        &request,
        &chain,
        &branch(),
        materials.iter().map(|m| m.as_ref()),
    )
    .expect("carried");
    // The model holding `ball` and `shell`, the fraction of B10 in each.
    let run = |fractions: [f64; 2], seed: u64| {
        let mut plain = nominal.clone();
        for (slot, fraction) in plain.geometry.materials_mut().iter_mut().zip(fractions) {
            let mut m = (**slot).clone();
            m.set_atoms_per_barn_cm(m.atoms_per_barn_cm_at(&[fraction]).unwrap());
            *slot = Arc::new(m);
        }
        transmute(&mut plain, "coupled", &schedule, &chain, seed, None)
    };
    let atoms = |m: &Material| m.get_atoms_per_barn_cm().unwrap();
    let starts = uq.uncertainty[&1].starts();
    let none = HashMap::new();
    assert_eq!(starts.len(), 3);
    for (k, start) in starts.iter().enumerate() {
        let (drawn, _) = replicas
            .starting(&materials, &none, k as u64)
            .expect("drawn");
        let fractions = [0, 1].map(|i: usize| {
            let n = atoms(&drawn[i]);
            n["B10"] / (n["B10"] + n["Fe56"])
        });
        assert_eq!(*start, atoms(&drawn[0]));
        assert!(fractions[0] < 0.02 && fractions[1] < 0.04, "{fractions:?}");
        assert!(fractions.iter().all(|f| *f > 0.0), "{fractions:?}");
        let want = run(fractions, replicas.transport_seed(BASE_SEED, k as u64));
        let want = inventories(&want, steps);
        for (got, want) in replica(&uq, k, steps).iter().zip(&want) {
            for nuclide in ["B10", "Li7", "Fe56"] {
                let off = got[nuclide] / want[nuclide] - 1.0;
                assert!(off.abs() < 1e-9, "replica {k} {nuclide}: {off:e}");
            }
        }
    }
    let effect = |results: &TransmutationResults| {
        results
            .composition_effect(1, steps, &chain, "activity", None)
            .expect("effect")
    };
    let (key, low, high) = effect(&uq).remove(0);
    assert_eq!(key, "B10");
    let tritium = run([0.02, 0.02], BASE_SEED);
    let tritium = tritium.get_material(1, steps).expect("step");
    let volume = tritium.volume.expect("the ball's");
    let want = yani_decay::activity_total(&tritium.nuclides, volume, &chain);
    assert!(
        (high / want - 1.0).abs() < 1e-9,
        "{high:e} against {want:e}"
    );
    assert!(low < 1e-3 * high, "tritium comes from the boron: {low:e}");
}

/// A range moves the histories, so without the statistical source its spread
/// would hold their noise.
#[test]
fn a_composition_needs_the_statistical_source() {
    let Some(nominal) = ranged_model() else {
        eprintln!("skipping: B10 or Fe56 fixture not fetched");
        return;
    };
    let materials = nominal.geometry.materials().to_vec();
    let of = |sources| {
        let ranged = materials.iter().map(|m| m.as_ref());
        CoupledReplicas::new(&request(sources, 2), &HashMap::new(), &branch(), ranged)
    };
    let refused = of(vec![UqSource::Composition]).err().expect("refused");
    assert!(refused.contains("\"composition\" only with \"statistical\""));
    assert!(of(vec![UqSource::HalfLife]).is_ok(), "nothing drawn");
    assert!(of(vec![]).is_ok(), "every source");
}
