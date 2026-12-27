//! A correlated flux error reaches the inventory with its correlations.
//!
//! Fe56(n,p)Mn56 under a spectrum of two fast groups, each carrying a 10%
//! error. If the two groups move together, the rate moves by the full 10%. If
//! they move independently it moves by `sqrt(w1^2 + w2^2) x 10%`, where `w` is
//! each group's share of the rate. A per-bin standard deviation can only say
//! the second; the covariance form says whichever is true.
//!
//! Self-skips when the Fe56 fixture is missing.

use crate::common::{branch, cached_iron, chain, irradiation_step, replicas};

use yani_transmute::flux_uncertainty::{FluxError, RelativeFluxCovariance};
use yani_transmute::uncertainty::Source;
use yani_transmute::{transmute_material, MultigroupSpectrum};

const RELATIVE: f64 = 0.10;
const FLUX: [f64; 2] = [1.0, 1.0];

/// Mn56's relative sigma after a short irradiation, with a given flux error.
fn mn56_relative_sigma(error: FluxError) -> Option<f64> {
    let mut material = cached_iron()?;
    let spectrum = MultigroupSpectrum {
        boundaries: vec![5.0e6, 1.0e7, 2.0e7],
        masses: vec![0.5, 0.5],
        flux_error: Some(error),
    };
    // Short, so Mn56 is far from saturation and its density is proportional
    // to the rate.
    let steps = vec![irradiation_step(60.0, 1.0e14)];
    let request = replicas(1024, 2, vec![Source::FluxSpectrum]);
    let results = transmute_material(
        &mut material,
        &[spectrum],
        &steps,
        chain(),
        branch(),
        Default::default(),
        Some(&request),
    )
    .expect("transmute");
    let nominal = results.get_material(0, 1).unwrap().nuclides["Mn56"];
    Some(results.uncertainty[&0].standard_deviation_at(0)["Mn56"] / nominal)
}

fn covariance(correlation: f64) -> FluxError {
    let v = RELATIVE * RELATIVE;
    let cov = vec![vec![v, correlation * v], vec![correlation * v, v]];
    FluxError::RelativeCovariance(RelativeFluxCovariance::from_absolute(&FLUX, &cov).unwrap())
}

#[test]
fn correlated_bins_move_a_rate_by_their_full_error() {
    let Some(correlated) = mn56_relative_sigma(covariance(1.0)) else {
        eprintln!("skipping -- Fe56 fixture absent");
        return;
    };
    let independent = mn56_relative_sigma(covariance(0.0)).unwrap();
    let per_bin =
        mn56_relative_sigma(FluxError::RelativeStandardDeviation(vec![RELATIVE; 2])).unwrap();

    // Sampling error on a sigma from 1024 replicas is about 2%.
    assert!(
        (correlated / RELATIVE - 1.0).abs() < 0.06,
        "fully correlated bins move the rate by their whole error: {correlated:.4}"
    );
    // Uncorrelated, the covariance and the per-bin form are one statement and
    // must agree; both sit below the correlated case by the rate's split
    // between the groups, which here leaves them well under 10%.
    assert!(
        (independent / per_bin - 1.0).abs() < 1e-9,
        "a diagonal covariance is the per-bin sigma: {independent} vs {per_bin}"
    );
    assert!(
        independent < 0.9 * correlated,
        "independent bins partly average out: {independent:.4} vs {correlated:.4}"
    );
}
