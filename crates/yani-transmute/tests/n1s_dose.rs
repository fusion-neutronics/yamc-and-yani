//! A N1S dose over the campaigns of a schedule: their tallies corrected, summed
//! and given the spread of their time-correction factors.

use crate::common::{chain_without_uncertainties, replicas};
use std::collections::HashMap;
use std::sync::Arc;

use yani_transmute::n1s_dose::{time_corrected_dose, CampaignTally};
use yani_transmute::uncertainty::Source;

const HOUR: f64 = 3600.0;
const YEAR: f64 = 365.25 * 24.0 * HOUR;
const SIGMA: f64 = 0.05;

/// Mn56 (2.6 h) and Co60 (5.3 y), each half-life with a 5% sigma.
fn chain() -> Arc<HashMap<String, yani::ChainNuclide>> {
    let mut chain = chain_without_uncertainties();
    for name in ["Mn56", "Co60"] {
        let nuclide = chain.get_mut(name).expect(name);
        nuclide.half_life_uncertainty = Some(nuclide.half_life.unwrap() * SIGMA);
    }
    Arc::new(chain)
}

/// One score, one energy and mesh bin per emitter.
fn campaign(emitters: &[(&str, f64, f64)], source_rates: Vec<f64>) -> CampaignTally {
    CampaignTally {
        nuclides: emitters.iter().map(|e| e.0.to_string()).collect(),
        n_scores: 1,
        mean: emitters.iter().map(|e| e.1).collect(),
        standard_deviation: emitters.iter().map(|e| e.2).collect(),
        source_rates,
    }
}

fn assert_close(a: f64, b: f64) {
    assert!((a / b - 1.0).abs() < 1.0e-12, "{a} against {b}");
}

#[test]
fn campaigns_add_and_their_errors_add_in_quadrature() {
    let chain = chain();
    let timesteps = [HOUR, HOUR, HOUR];
    let first = campaign(
        &[("Mn56", 2.0, 0.2), ("Co60", 5.0, 0.1)],
        vec![1.0e10, 0.0, 0.0],
    );
    let second = campaign(
        &[("Mn56", 3.0, 0.5), ("Co60", 1.0, 0.3)],
        vec![0.0, 1.0e10, 0.0],
    );
    let dose = |campaigns: &[CampaignTally]| {
        time_corrected_dose(campaigns, &timesteps, &[1, 3], &chain, None).unwrap()
    };
    let (a, b) = (
        dose(std::slice::from_ref(&first)),
        dose(std::slice::from_ref(&second)),
    );
    let both = dose(&[first, second]);

    // The second campaign has not run by the end of the first step.
    assert_eq!(b.mean[0][0], 0.0);
    assert_eq!(both.mean[0][0], a.mean[0][0]);
    assert_close(both.mean[1][0], a.mean[1][0] + b.mean[1][0]);
    assert_close(
        both.standard_deviation[1][0],
        a.standard_deviation[1][0].hypot(b.standard_deviation[1][0]),
    );
    assert_close(
        both.by_nuclide["Mn56"][1][0] + both.by_nuclide["Co60"][1][0],
        both.mean[1][0],
    );
    assert!(both.data.is_none());
}

#[test]
fn tallies_of_different_shapes_are_refused() {
    let first = campaign(&[("Mn56", 2.0, 0.2)], vec![1.0e10, 0.0]);
    let mut second = campaign(&[("Mn56", 3.0, 0.5)], vec![0.0, 1.0e10]);
    second.mean.push(1.0);
    second.standard_deviation.push(0.1);
    let refused = time_corrected_dose(&[first, second], &[HOUR, HOUR], &[2], &chain(), None);
    assert!(refused.unwrap_err().contains("mismatched bin counts"));
}

/// After five years Mn56 has gone, so the dose is Co60's, `exp(-lambda t)`,
/// which only the second campaign's tally has.
#[test]
fn an_emitter_of_a_later_campaign_alone_carries_its_uncertainty() {
    let chain = chain();
    let campaigns = [
        campaign(&[("Mn56", 2.0, 0.0)], vec![1.0e10, 0.0, 0.0]),
        campaign(&[("Co60", 5.0, 0.01)], vec![0.0, 1.0e10, 0.0]),
    ];
    let request = replicas(512, 3, vec![Source::HalfLife]);
    let timesteps = [HOUR, HOUR, 5.0 * YEAR];
    let dose = time_corrected_dose(&campaigns, &timesteps, &[3], &chain, Some(&request)).unwrap();
    let data = dose.data.unwrap();

    // The production over the short pulse is `lambda t_pulse`, which moves the
    // other way: `d ln(lambda exp(-lambda t)) = (1 - lambda t) d ln lambda`.
    let lambda_t = std::f64::consts::LN_2 * timesteps[2] / chain["Co60"].half_life.unwrap();
    let relative = data.standard_deviation[0][0] / dose.mean[0][0];
    let want = (1.0 - lambda_t).abs() * SIGMA;
    assert!(
        (relative / want - 1.0).abs() < 0.12,
        "{relative:.4} against {want:.4}"
    );
    assert!(data.standard_error[0][0] > 0.0);
    assert_close(
        data.total[0][0],
        data.standard_deviation[0][0].hypot(dose.standard_deviation[0][0]),
    );
    // No photon normalisation was drawn, so there is no range to report.
    assert_eq!(data.standard_deviation_correlated, data.standard_deviation);
}
