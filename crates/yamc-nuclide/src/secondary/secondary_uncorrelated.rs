// Uncorrelated angle-energy distributions

// use serde::{Deserialize, Serialize};
use crate::reaction_product::{AngleDistribution, EnergyDistribution};
use rand::Rng;

/// Sample from uncorrelated angle-energy distribution
/// Implements UncorrelatedAngleEnergy sampling
///
/// The angle and energy are sampled independently:
/// - If angle distribution exists, sample mu from it
/// - Otherwise use isotropic scattering
/// - If energy distribution exists, sample E_out from it
/// - If energy distribution is missing, panic
pub fn sample_uncorrelated<R: Rng>(
    incoming_energy: f64,
    angle: &AngleDistribution,
    energy: &Option<EnergyDistribution>,
    rng: &mut R,
) -> (f64, f64) {
    // Sample cosine of scattering angle
    let mu = angle.sample(incoming_energy, rng);

    // Sample outgoing energy if distribution exists
    let Some(energy_dist) = energy.as_ref() else {
        panic!("Missing energy distribution for uncorrelated angle-energy sampling");
    };
    let e_out = energy_dist.sample(incoming_energy, rng);

    (e_out, mu)
}
