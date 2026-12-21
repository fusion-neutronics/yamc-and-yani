//! A spectrum that cannot be integrated is refused, not integrated anyway.
//!
//! `Histogram::new` rejected boundaries that were not strictly ascending with
//! `w[1] <= w[0]`, which a NaN passes: every comparison against a NaN is false.
//! Such a boundary reached the multigroup collapse, gave a NaN group average, a
//! NaN reaction rate and an inventory of NaNs, with no error anywhere along the
//! way.
//!
//! It is also the only input under which the collapse's point set could depend
//! on anything but an ascending grid, which is what the collapse's bisection
//! rests on -- so it is checked here rather than assumed.
//!
//! Needs no nuclear data: every case is refused before a cross section is read.

use std::collections::HashMap;
use std::sync::Arc;

use yamc_materials::Material;
use yani_transmute::{transmute_material, MultigroupSpectrum, TransmuteStep};

/// The published chain fixture and its branching table, parsed once.
fn loaded() -> &'static (Arc<HashMap<String, yani::ChainNuclide>>, yani::BranchTable) {
    static LOADED: std::sync::OnceLock<(
        Arc<HashMap<String, yani::ChainNuclide>>,
        yani::BranchTable,
    )> = std::sync::OnceLock::new();
    LOADED.get_or_init(|| {
        let dir = yamc_test_cache::chain_dir()
            .expect("the transmutation chain fixture: run scripts/fetch_test_fixtures.py");
        let (chain, branch) = yani::parse_chain_dir(&dir).expect("parse the chain fixture");
        (Arc::new(chain), branch)
    })
}

fn chain() -> Arc<HashMap<String, yani::ChainNuclide>> {
    Arc::clone(&loaded().0)
}

/// The chain's branching table, which carries its (n,X) multiplicities.
fn branch() -> &'static yani::BranchTable {
    &loaded().1
}

fn iron() -> Material {
    let mut m = Material::new(
        HashMap::from([("Fe56".to_string(), 1.0)]),
        "atom",
        "sum",
        None,
    )
    .expect("Fe56 material");
    m.density = Some(7.87);
    m.set_temperature("294");
    m
}

fn run(spectrum: MultigroupSpectrum) -> Result<(), String> {
    run_at_rate(spectrum, 1.0e14)
}

fn run_at_rate(spectrum: MultigroupSpectrum, rate: f64) -> Result<(), String> {
    let steps = vec![TransmuteStep {
        dt: 3600.0,
        irradiation: Some((0, rate)),
    }];
    transmute_material(
        &mut iron(),
        &[spectrum],
        &steps,
        chain(),
        branch(),
        Default::default(),
        None,
    )
    .map(|_| ())
    .map_err(|e| e.to_string())
}

fn spectrum(boundaries: Vec<f64>, masses: Vec<f64>) -> MultigroupSpectrum {
    MultigroupSpectrum {
        boundaries,
        masses,
        flux_error: None,
    }
}

#[test]
fn nonfinite_pulse_rates_are_refused_before_loading_cross_sections() {
    for rate in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = run_at_rate(spectrum(vec![1.0, 2e7], vec![1.0]), rate).unwrap_err();
        assert!(
            err.contains("step 0: rate") && err.contains("finite"),
            "{err}"
        );
    }
}

#[test]
fn a_nan_boundary_is_refused_rather_than_producing_a_nan_inventory() {
    let err = run(spectrum(vec![1.0e-5, f64::NAN, 2.0e7], vec![0.5, 0.5]))
        .expect_err("a NaN boundary must be refused");
    assert!(
        err.contains("not a finite energy"),
        "the error must name the boundary as the problem, got {err:?}"
    );
}

#[test]
fn an_infinite_boundary_is_refused_too() {
    let err = run(spectrum(vec![1.0e-5, 1.0e5, f64::INFINITY], vec![0.5, 0.5]))
        .expect_err("an infinite boundary must be refused");
    assert!(err.contains("not a finite energy"), "got {err:?}");
}

#[test]
fn a_descending_boundary_pair_is_refused_and_named() {
    let err = run(spectrum(vec![1.0e-5, 2.0e7, 1.0e5], vec![0.5, 0.5]))
        .expect_err("boundaries that go backwards must be refused");
    assert!(
        err.contains("ascend strictly"),
        "the error must say what is wrong, got {err:?}"
    );
}

#[test]
fn a_repeated_boundary_is_refused() {
    // A zero-width group is not integrable and the collapse silently returned
    // 0.0 for it, which reads as "this energy range contributes nothing".
    let err = run(spectrum(
        vec![1.0e-5, 1.0e5, 1.0e5, 2.0e7],
        vec![0.3, 0.3, 0.4],
    ))
    .expect_err("a repeated boundary must be refused");
    assert!(err.contains("ascend strictly"), "got {err:?}");
}

#[test]
fn a_nan_mass_is_refused() {
    let err = run(spectrum(vec![1.0e-5, 1.0e5, 2.0e7], vec![0.5, f64::NAN]))
        .expect_err("a NaN mass must be refused");
    assert!(err.contains("finite and non-negative"), "got {err:?}");
}

fn with_flux_error(error: yani_transmute::flux_uncertainty::FluxError) -> MultigroupSpectrum {
    MultigroupSpectrum {
        boundaries: vec![1.0e-5, 1.0e5, 2.0e7],
        masses: vec![0.5, 0.5],
        flux_error: Some(error),
    }
}

#[test]
fn a_nan_flux_sigma_is_refused_rather_than_taken_as_exact() {
    // A NaN fails `sigma > 0.0`, so unchecked it drew no deviate and reported
    // no gap: the bin read as exact and the spread came out too narrow.
    let err = run(with_flux_error(
        yani_transmute::flux_uncertainty::FluxError::RelativeStandardDeviation(vec![f64::NAN, 0.1]),
    ))
    .expect_err("a NaN flux sigma must be refused");
    assert!(err.contains("finite and non-negative"), "got {err:?}");
}

#[test]
fn an_infinite_or_negative_flux_sigma_is_refused() {
    for bad in [f64::INFINITY, -0.1] {
        let err = run(with_flux_error(
            yani_transmute::flux_uncertainty::FluxError::RelativeStandardDeviation(vec![0.1, bad]),
        ))
        .expect_err("a bad flux sigma must be refused");
        assert!(
            err.contains("finite and non-negative"),
            "{bad}: got {err:?}"
        );
    }
}

#[test]
fn a_flux_error_of_the_wrong_length_is_refused() {
    // `perturb_rates` meets the deviates through a zip, so a short error
    // would silently leave the trailing bins exact.
    let err = run(with_flux_error(
        yani_transmute::flux_uncertainty::FluxError::RelativeStandardDeviation(vec![0.1]),
    ))
    .expect_err("a flux error that does not line up must be refused");
    assert!(err.contains("describes 1 bins"), "got {err:?}");
}

#[test]
fn an_ordinary_spectrum_still_passes_validation() {
    // Whatever it goes on to do without nuclear data loaded, it must not fail
    // in the validation above: a guard that refuses valid input is worse than
    // no guard.
    let ok = run(spectrum(
        vec![1.0e-5, 0.625, 1.0e5, 2.0e7],
        vec![0.1, 0.3, 0.6],
    ));
    if let Err(e) = &ok {
        assert!(
            !e.contains("finite") && !e.contains("ascend"),
            "a valid spectrum was refused by validation: {e}"
        );
    }
}
