//! How far a transport-coupled step's corrector moved from its predictor, set
//! against how far the transports' statistical noise alone would move it.
//!
//! A transport-coupled step is a predictor-corrector pair (see
//! [`crate::transmutation_stepper::step_linear_rates`]): a constant-rate solve
//! on the rates of the transport at the start of the step predicts the end of
//! the step, and the corrector solves the step again with the rates linear in
//! time from those to the rates of a second transport at the prediction. The
//! predictor is first order and the corrector second, so their difference
//! measures the predictor's integration error, which bounds the corrector's.
//!
//! The difference also carries the two transports' Monte Carlo noise, and
//! once the steps are short enough that is all it carries: shortening them
//! further changes nothing, and only more histories would. So the estimate is
//! reported beside the noise part of the same difference, worked out by
//! solving the same pair again on rates drawn from each transport's
//! statistical uncertainty. A difference well above its noise is integration
//! error, which more steps would reduce; one at its noise is not.

use std::collections::{BTreeMap, HashMap};

use yamc_materials::material::Material;
use yani::{ChainParts, ReactionRates};

use crate::covariance_sample::standard_normals;
use crate::transmutation_stepper::{reachable_either, solve_constant, solve_linear, RateEnd};

/// The share of a material's atoms a nuclide must hold for
/// [`StepErrorEstimate::density`] to look at it.
///
/// A trace product is a few atoms in a million at the most, and its density
/// changes by its whole value with any noise in the one rate making it, so
/// without a floor the largest relative difference would be set by whatever
/// trace product had the noisiest rate. The products that dominate what a
/// material emits are weighted into [`StepErrorEstimate::activity`] instead.
pub const ESTIMATE_ATOM_FRACTION: f64 = 1e-6;

/// How many draws of the transports' statistical uncertainty the noise part
/// of the difference is measured over. Each costs one predictor-corrector
/// solve and no transport, and the root mean square over eight is known to
/// about a quarter.
pub const NOISE_DRAWS: usize = 8;

/// One transmutable material's predictor-corrector difference over one
/// transport-coupled irradiation step, and the part of it the transports'
/// statistical noise accounts for.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct StepErrorEstimate {
    /// The largest `|corrected - predicted| / corrected` over the nuclides
    /// holding at least [`ESTIMATE_ATOM_FRACTION`] of the corrected
    /// material's atoms.
    pub density: f64,
    /// The nuclide [`Self::density`] is on, `None` when no nuclide changed.
    pub density_nuclide: Option<String>,
    /// The standard deviation the transports' statistical noise puts on that
    /// nuclide's difference, relative to its corrected density. `None` when
    /// the transports gave no statistical uncertainty (fewer than two chunks).
    pub density_noise: Option<f64>,
    /// `sum(lambda * |corrected - predicted|) / sum(lambda * corrected)` over
    /// every nuclide: the difference weighted by what each nuclide emits, so
    /// a short-lived product counts by its activity rather than its atoms.
    pub activity: f64,
    /// The same measure of the noise part of the difference, as a root mean
    /// square over the draws. `None` as for [`Self::density_noise`].
    pub activity_noise: Option<f64>,
}

/// One transport's statistical uncertainty on the rates it gave.
#[derive(Clone, Copy)]
pub struct RateNoise<'a> {
    /// Each tallied rate's relative standard deviation, keyed as the rates.
    pub rates: &'a ReactionRates,
    /// The flux's relative standard deviation, taken for every rate the
    /// tally does not score directly (a partial folded from the flux
    /// moments, say).
    pub flux: f64,
}

impl RateNoise<'_> {
    /// `rates` with every rate moved by its relative standard deviation times
    /// a standard normal deviate from `state`, drawn in nuclide and reaction
    /// order so the draws are the same every run.
    fn draw(&self, rates: &ReactionRates, state: &mut u64) -> ReactionRates {
        let ordered: BTreeMap<&String, BTreeMap<&String, f64>> = rates
            .iter()
            .map(|(nuclide, kinds)| (nuclide, kinds.iter().map(|(k, &v)| (k, v)).collect()))
            .collect();
        let count = ordered.values().map(BTreeMap::len).sum();
        let mut z = standard_normals(state, count).into_iter();
        let mut out: ReactionRates = HashMap::new();
        for (nuclide, kinds) in ordered {
            let sigmas = self.rates.get(nuclide.as_str());
            let drawn = out.entry(nuclide.clone()).or_default();
            for (kind, rate) in kinds {
                let sigma = sigmas
                    .and_then(|s| s.get(kind.as_str()))
                    .copied()
                    .unwrap_or(self.flux);
                let factor = 1.0 + sigma * z.next().expect("one deviate per rate");
                drawn.insert(kind.clone(), rate * factor.max(0.0));
            }
        }
        out
    }
}

/// The predictor-corrector difference of one material's step, and its noise.
///
/// `start` is the composition the step started from, `predicted` the
/// predictor's end of step and `corrected` the corrector's, solved on
/// `predictor` (the rates of the transport at `start`) and `corrector` (those
/// of the transport at `predicted`) over `dt`. `noise` is each transport's
/// statistical uncertainty, `None` when either gave none. The draws come from
/// `seed`, so a rerun reports the same noise.
///
/// The noise part is the difference between the pair solved on drawn rates
/// and the pair solved on the rates as tallied, both by the plain solvers, so
/// it is that of a step without processing terms even where the step had
/// them: the terms move every draw alike and are not noise.
#[allow(clippy::too_many_arguments)]
pub fn estimate_step(
    start: &Material,
    predicted: &Material,
    corrected: &Material,
    predictor: RateEnd<'_>,
    corrector: RateEnd<'_>,
    noise: Option<(RateNoise<'_>, RateNoise<'_>)>,
    parts: ChainParts,
    dt: f64,
    seed: u64,
) -> Result<StepErrorEstimate, String> {
    let lambda = |name: &str| {
        predictor
            .chain
            .get(name)
            .and_then(|n| n.half_life)
            .filter(|&t| t > 0.0)
            .map_or(0.0, |t| std::f64::consts::LN_2 / t)
    };
    let predicted_at = |name: &str| predicted.nuclides.get(name).copied().unwrap_or(0.0);

    let total: f64 = corrected.nuclides.values().sum();
    let floor = ESTIMATE_ATOM_FRACTION * total;
    let mut names: Vec<&String> = corrected.nuclides.keys().collect();
    names.sort();
    let mut density = 0.0;
    let mut density_nuclide: Option<String> = None;
    for name in &names {
        let c = corrected.nuclides[*name];
        if c < floor || c <= 0.0 {
            continue;
        }
        let d = (c - predicted_at(name)).abs() / c;
        if d > density {
            density = d;
            density_nuclide = Some(name.to_string());
        }
    }

    let emitted: f64 = names
        .iter()
        .map(|n| lambda(n) * corrected.nuclides[*n])
        .sum();
    // In name order, as every sum here is, so a rerun reports the same bits.
    let mut gone: Vec<&String> = predicted
        .nuclides
        .keys()
        .filter(|n| !corrected.nuclides.contains_key(*n))
        .collect();
    gone.sort();
    let moved: f64 = names
        .iter()
        .chain(&gone)
        .copied()
        .map(|n| {
            let c = corrected.nuclides.get(n).copied().unwrap_or(0.0);
            lambda(n) * (c - predicted_at(n)).abs()
        })
        .sum();
    let activity = if emitted > 0.0 { moved / emitted } else { 0.0 };

    let (density_noise, activity_noise) = match noise {
        None => (None, None),
        Some((at_start, at_prediction)) => {
            let atoms = start.get_atoms_per_barn_cm().map_err(|e| e.to_string())?;
            let network = reachable_either(
                atoms
                    .iter()
                    .filter(|&(_, &d)| d > 0.0)
                    .map(|(n, _)| n.as_str()),
                predictor,
                corrector,
            );
            let n0: Vec<f64> = network
                .iter()
                .map(|n| atoms.get(n).copied().unwrap_or(0.0))
                .collect();
            let pair = |p: RateEnd<'_>, c: RateEnd<'_>| -> Result<Vec<f64>, String> {
                let predicted = solve_constant(&network, &n0, p, parts, dt)?;
                let corrected = solve_linear(&network, &n0, p, c, parts, dt)?;
                Ok(corrected
                    .iter()
                    .zip(&predicted)
                    .map(|(c, p)| c - p)
                    .collect())
            };
            let tallied = pair(predictor, corrector)?;
            let mut state = seed;
            let mut squares = vec![0.0; network.len()];
            let mut activity_squares = 0.0;
            for _ in 0..NOISE_DRAWS {
                let first = at_start.draw(predictor.rates, &mut state);
                let second = at_prediction.draw(corrector.rates, &mut state);
                let drawn = pair(
                    RateEnd {
                        rates: &first,
                        ..predictor
                    },
                    RateEnd {
                        rates: &second,
                        ..corrector
                    },
                )?;
                let mut activity_moved = 0.0;
                for (i, (d, t)) in drawn.iter().zip(&tallied).enumerate() {
                    let part = d - t;
                    squares[i] += part * part;
                    activity_moved += lambda(&network[i]) * part.abs();
                }
                let a = if emitted > 0.0 {
                    activity_moved / emitted
                } else {
                    0.0
                };
                activity_squares += a * a;
            }
            let draws = NOISE_DRAWS as f64;
            let density_noise = density_nuclide.as_ref().map_or(0.0, |name| {
                network.iter().position(|n| n == name).map_or(0.0, |i| {
                    (squares[i] / draws).sqrt() / corrected.nuclides[name.as_str()]
                })
            });
            (Some(density_noise), Some((activity_squares / draws).sqrt()))
        }
    };

    Ok(StepErrorEstimate {
        density,
        density_nuclide,
        density_noise,
        activity,
        activity_noise,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transmutation_stepper::step_linear_rates;
    use crate::{ForwardEulerStepper, TransmutationStepper};
    use yani::{ChainNuclide, ChainReaction};

    fn nuclide(name: &str, half_life: Option<f64>, to: Option<(&str, &str)>) -> ChainNuclide {
        let edge = to.map(|(kind, target)| ChainReaction {
            kind: kind.to_string(),
            target: Some(target.to_string()),
            branching: 1.0,
            q_value: None,
            branching_uncertainty: None,
            evaluated_branching: None,
            multiplicity: None,
        });
        let (reactions, decays) = match half_life {
            None => (edge.into_iter().collect::<Vec<_>>(), vec![]),
            Some(_) => (vec![], edge.into_iter().collect()),
        };
        ChainNuclide {
            name: name.to_string(),
            half_life,
            decay_energy: 0.0,
            reactions: reactions.into(),
            decays,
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

    /// Cr50 captures to Cr51, which decays to a stable V51.
    fn chain() -> HashMap<String, ChainNuclide> {
        HashMap::from([
            (
                "Cr50".to_string(),
                nuclide("Cr50", None, Some(("(n,gamma)", "Cr51"))),
            ),
            (
                "Cr51".to_string(),
                nuclide("Cr51", Some(0.5), Some(("beta-", "V51"))),
            ),
            ("V51".to_string(), nuclide("V51", None, None)),
        ])
    }

    fn rates(r: f64) -> ReactionRates {
        HashMap::from([(
            "Cr50".to_string(),
            HashMap::from([("(n,gamma)".to_string(), r)]),
        )])
    }

    /// The step from pure Cr50 under rates running from `r0` to `r1`, and its
    /// estimate with each transport's relative sigma `sigma`.
    fn estimate(r0: f64, r1: f64, sigma: f64, seed: u64) -> StepErrorEstimate {
        let chain = chain();
        let start = Material::new(
            HashMap::from([("Cr50".to_string(), 1.0)]),
            "atom",
            "sum",
            None,
        )
        .unwrap();
        let (first, last, none) = (rates(r0), rates(r1), HashMap::new());
        let a = RateEnd {
            chain: &chain,
            rates: &first,
            fy_weights: &none,
        };
        let b = RateEnd {
            chain: &chain,
            rates: &last,
            ..a
        };
        let parts = ChainParts::default();
        let predicted = ForwardEulerStepper
            .step(&start, &chain, &first, &none, parts, 1.0)
            .unwrap();
        let corrected = step_linear_rates(&start, a, b, parts, 1.0).unwrap();
        let sigmas = rates(sigma);
        let noise = RateNoise {
            rates: &sigmas,
            flux: 0.0,
        };
        estimate_step(
            &start,
            &predicted,
            &corrected,
            a,
            b,
            Some((noise, noise)),
            parts,
            1.0,
            seed,
        )
        .unwrap()
    }

    /// The difference is the corrector's from the predictor's on the
    /// nuclide it is largest on; its noise grows with the transports' sigma, is the same for the same
    /// seed, and is nothing when the transports are exact.
    #[test]
    fn the_estimate_is_the_pairs_difference_beside_its_noise() {
        let exact = estimate(1.0, 2.0, 0.0, 3);
        // Half of the Cr50 burns over the step, so the largest relative
        // difference is on Cr50 itself.
        assert_eq!(exact.density_nuclide.as_deref(), Some("Cr50"), "{exact:?}");
        assert!(exact.density > 0.1, "{exact:?}");
        assert!(exact.activity > 0.1, "{exact:?}");
        assert_eq!(exact.density_noise, Some(0.0));
        assert_eq!(exact.activity_noise, Some(0.0));

        let noisy = estimate(1.0, 2.0, 0.01, 3);
        assert_eq!(noisy.density, exact.density);
        let small = noisy.density_noise.unwrap();
        assert!(small > 1e-4 && small < 0.05, "{noisy:?}");
        assert_eq!(
            estimate(1.0, 2.0, 0.01, 3),
            noisy,
            "the same seed, the same noise"
        );
        let large = estimate(1.0, 2.0, 0.04, 3).density_noise.unwrap();
        assert!(
            (large / small - 4.0).abs() < 0.4,
            "the noise is linear in the sigma: {small:e} then {large:e}"
        );

        let still = estimate(1.0, 1.0, 0.01, 3);
        assert!(still.density < 1e-10, "{still:?}");
        assert!(still.activity_noise.unwrap() > 0.0);
    }
}
