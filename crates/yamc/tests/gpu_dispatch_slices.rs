//! A launch dispatched to the GPU in slices gives exactly the result of one
//! dispatch.
//!
//! The launch chunk is not bounded by run time; each launch goes
//! to the GPU in slices short enough for the driver's watchdog, sized from
//! measured wall time. That is only sound if the slicing cannot change the
//! answer, so this runs the same neutron and photon models in one dispatch per
//! launch and in 97-history slices (`YAMC_GPU_DISPATCH_SLICE`, set on a child
//! process) and requires every tally mean, standard deviation and per-history
//! output to agree bit for bit.
//!
//! Under weight windows one history can outlast the watchdog, so a launch's
//! dispatches are limited in steps and a history pauses from one to the next.
//! A neutron and a photon model with windows that split run unpaused and
//! paused every 13 steps (`YAMC_GPU_DISPATCH_STEPS`). Between those dispatches
//! idle threads take over split copies that wait in other threads' histories,
//! so a history's scores add up in another order: its tallies must agree to
//! rounding.
//!
//! Self-skips without the Fe56 / Fe fixtures or an f64 GPU. Run it:
//!   cargo test -p yamc --features gpu --release --test integration gpu_dispatch_slices:: \
//!       -- --nocapture --test-threads=1
#![cfg(all(feature = "gpu", not(target_os = "macos")))]

use crate::common::setup::{isotropic, line, quiet_model, run_settings, tally_of, vacuum_sphere};
use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::Arc;

use yamc::geo::{HalfspaceType, Region};
use yamc::geometry::cell::Cell;
use yamc::geometry::Geometry;
use yamc::model::Model;
use yamc::variance_reduction::{VarianceReduction, WeightWindowBounds, WindowChecks};
use yamc_materials::Material;
use yamc_particle::particle::ParticleType;
use yamc_source::source::ParticleSource;
use yamc_tallies::filter::cell::CellFilter;
use yamc_tallies::filter::energy::EnergyFilter;
use yamc_tallies::filter::Filter;
use yamc_tallies::mesh::RegularRectangularMesh;
use yamc_tallies::tally::Tally;

const SLICE_ENV: &str = "YAMC_GPU_DISPATCH_SLICE";
const SLICE: &str = "97";
const STEPS_ENV: &str = "YAMC_GPU_DISPATCH_STEPS";
/// More steps than any history here takes, so none pauses.
const UNPAUSED: &str = "1000000000";
const PAUSED: &str = "13";
const HISTORIES: usize = 3_000;

fn iron(photon: bool) -> Option<Material> {
    let nuclide = yamc_test_cache::nuclide("Fe56")?;
    let element = yamc_test_cache::element("Fe")?;
    let mut m = Material::new(
        HashMap::from([("Fe56".to_string(), 1.0)]),
        "atom",
        "g/cm3",
        Some(7.874),
    )
    .ok()?;
    m.set_material_id(1);
    m.set_temperature("294");
    let photons = HashMap::from([("Fe".to_string(), element)]);
    m.read_nuclear_data(
        &HashMap::from([("Fe56".to_string(), nuclide)]),
        photon.then_some(&photons),
    )
    .ok()?;
    if photon {
        m.init_photon_data(&photons).ok()?;
    }
    Some(m)
}

/// The 20 cm iron sphere, with photon data when `photon`.
fn geometry(photon: bool) -> Option<Geometry> {
    let sphere = Arc::new(vacuum_sphere(1, 20.0));
    let cell = Cell::new(
        Some(1),
        Region::new_from_halfspace(HalfspaceType::Below(sphere)),
        None,
        Some(0),
    );
    Geometry::new(vec![cell], vec![Arc::new(iron(photon)?)]).ok()
}

/// A 20 cm iron sphere with a point source of neutrons (14 MeV) or photons
/// (1.25 MeV), and an energy-binned flux tally.
fn model(photon: bool) -> Option<(Model, Arc<Tally>)> {
    let geometry = geometry(photon)?;
    let source = isotropic([0.0; 3], line(if photon { 1.25e6 } else { 14.06e6 }));
    let source = if photon {
        ParticleSource::Photon(source)
    } else {
        ParticleSource::Neutron(source)
    };
    let tally = Arc::new(tally_of(
        "flux",
        vec![
            Filter::Cell(CellFilter::from_id(1)),
            Filter::Energy(EnergyFilter::new(vec![1e-5, 1e3, 1e5, 1e6, 2e7])),
        ],
    ));
    let model = quiet_model(geometry, vec![source], vec![Arc::clone(&tally)]);
    Some((model, tally))
}

/// Windows that fall by e every 2 cm of radius for photons and 8 cm for
/// neutrons, so particles split on their way out. Neutrons collide far more
/// often, and under the steeper windows an unpaused history would outlast the
/// driver's watchdog.
fn windows(photon: bool) -> WeightWindowBounds {
    let fall = if photon { 2.0 } else { 8.0 };
    let shape = [8usize, 8, 8];
    let mut lower = Vec::new();
    for k in 0..8 {
        for j in 0..8 {
            for i in 0..8 {
                let c = |n: usize| -20.0 + (n as f64 + 0.5) * 5.0;
                let r = (c(i).powi(2) + c(j).powi(2) + c(k).powi(2)).sqrt();
                lower.push(0.5 * (-r / fall).exp());
            }
        }
    }
    WeightWindowBounds {
        mesh: RegularRectangularMesh::new([-20.0; 3], [20.0; 3], shape),
        particle: if photon {
            ParticleType::Photon
        } else {
            ParticleType::Neutron
        },
        energy_bins: None,
        upper_bounds: lower.iter().map(|l| 5.0 * l).collect(),
        lower_bounds: lower,
        survival_factor: 3.0,
        max_split: 10,
        weight_floor: 1e-38,
        checks: Some(WindowChecks::COLLISIONS),
        crossing_factor: yamc::variance_reduction::DEFAULT_CROSSING_FACTOR,
        interpolated: false,
        scatter_aim: false,
        direction_lobes: None,
    }
}

/// A digest of everything the run returned (each tally bin's mean and
/// standard deviation, and each history's final energy, step count and fate),
/// and the tally values themselves.
fn digest(photon: bool, windowed: bool, coupled: bool) -> Option<(u64, Vec<f64>)> {
    let (mut model, tally) = model(photon)?;
    if coupled {
        // The neutron run needs photon data for the photons it makes.
        model.geometry = yamc::GeometryKind::Csg(geometry(true)?);
        model.transport_secondary_photons = true;
    }
    if windowed {
        model.variance_reduction = vec![VarianceReduction::WeightWindowBounds(Box::new(windows(
            photon,
        )))];
    }
    let settings = run_settings(HISTORIES, 21);
    let run = yamc::gpu::run_on_gpu(&mut model, &settings).expect("GPU transport");
    let mut h = DefaultHasher::new();
    let mut values = tally.get_mean();
    values.extend(tally.get_standard_deviation());
    for v in &values {
        v.to_bits().hash(&mut h);
    }
    for e in &run.final_energies {
        e.to_bits().hash(&mut h);
    }
    run.n_steps.hash(&mut h);
    run.alive.hash(&mut h);
    Some((h.finish(), values))
}

/// The digests of the neutron and photon runs, without and with windows, and
/// of a windowed neutron run that carries its secondary photons.
fn digests() -> [(u64, Vec<f64>); 5] {
    [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (true, true, false),
        (false, true, true),
    ]
    .map(|(photon, windowed, coupled)| {
        digest(photon, windowed, coupled).expect("the fixtures were checked")
    })
}

/// `digests` in a process of its own, with this slice size and step limit.
fn digests_in_child(slice: &str, steps: &str) -> Vec<(u64, Vec<f64>)> {
    // libtest names a test by its module path less the crate: `<file>::<name>`
    // in `tests/integration.rs`, the bare name in a binary of its own.
    let test_path = match module_path!().split_once("::") {
        Some((_, m)) => format!("{m}::slicing_a_launch_does_not_change_its_result"),
        None => "slicing_a_launch_does_not_change_its_result".to_string(),
    };
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test_path.as_str(), "--exact", "--nocapture"])
        .env(SLICE_ENV, slice)
        .env(STEPS_ENV, steps)
        .output()
        .expect("re-run the test binary");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success(),
        "the child with slices of {slice} and {steps} steps failed:\n{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    stdout
        .lines()
        .filter_map(|l| l.strip_prefix("DIGEST "))
        .map(|l| {
            let mut words = l.split_whitespace();
            let digest = words.next().unwrap().parse().unwrap();
            (digest, words.map(|v| v.parse().unwrap()).collect())
        })
        .collect()
}

#[test]
fn slicing_a_launch_does_not_change_its_result() {
    if std::env::var(STEPS_ENV).is_ok() {
        // A child: report its digests.
        // On a line of its own: on one core libtest leaves its own line open.
        println!();
        for (digest, values) in digests() {
            let values: Vec<String> = values.iter().map(|v| format!("{v:e}")).collect();
            println!("DIGEST {digest} {}", values.join(" "));
        }
        return;
    }
    if yamc_gpu::GpuContext::new().is_err() || model(true).is_none() {
        eprintln!("skipping: no f64 GPU or no Fe56 / Fe fixtures");
        return;
    }
    let whole = digests_in_child("1000000", UNPAUSED);
    let sliced = digests_in_child(SLICE, PAUSED);
    eprintln!(
        "one dispatch {whole:?}, {SLICE}-history slices or {PAUSED}-step dispatches {sliced:?}"
    );
    assert_eq!((whole.len(), sliced.len()), (5, 5));
    assert_ne!(whole[0].0, whole[2].0, "the neutron windows did not act");
    assert_ne!(whole[1].0, whole[3].0, "the photon windows did not act");
    let runs = [
        "neutron",
        "photon",
        "windowed neutron",
        "windowed photon",
        "windowed coupled",
    ];
    for (i, run) in runs.iter().enumerate() {
        if i < 2 {
            assert_eq!(
                whole[i], sliced[i],
                "the {run} result depends on how its launch was dispatched"
            );
        }
        assert_eq!(whole[i].1.len(), sliced[i].1.len());
        for (a, b) in whole[i].1.iter().zip(&sliced[i].1) {
            assert!(
                (a - b).abs() <= 1e-7 * a.abs(),
                "the {run} result depends on how its launch was dispatched: {a:e} against {b:e}"
            );
        }
    }
}
