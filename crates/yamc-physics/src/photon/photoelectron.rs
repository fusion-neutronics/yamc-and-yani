//! Photoelectron emission direction.
//!
//! Split out of the CPU photoelectric branch so the GPU kernel's `#[cube]`
//! copy (`yamc_gpu::photon::sampling::sauter_direction`) is tested against the
//! exact sampler the CPU transport runs. Keep the two in lock-step, the same
//! arrangement `sample_ttb_photon_energy` uses for the TTB inverse CDF.

use rand::RngExt;
use yamc_element::photon::MASS_ELECTRON_EV;

/// The cosine between a photoelectron of `electron_energy` (kinetic, eV) and the
/// photon that set it free, from three uniform numbers.
///
/// The distribution is Sauter's for the K shell in its non-relativistic form
/// (Ann. Phys. 11, 454, 1931), `(1 - mu^2) / (1 - beta mu)^4` for an electron of
/// speed `beta`. Seen from a frame that moves at `beta` along the photon it is
/// the dipole pattern `3/4 (1 - c^2)`, and `mu` is `c` with that motion added.
/// With `c = 2 r - 1` the pattern is `6 r (1 - r)`, the density of the middle one
/// of three uniform numbers.
pub fn photoelectron_cosine(electron_energy: f64, xi: [f64; 3]) -> f64 {
    let [a, b, c] = xi;
    let middle = a.min(b).max(a.max(b).min(c));
    let dipole = 2.0 * middle - 1.0;
    let beta = (electron_energy * (electron_energy + 2.0 * MASS_ELECTRON_EV)).sqrt()
        / (electron_energy + MASS_ELECTRON_EV);
    (dipole + beta) / (1.0 + beta * dipole)
}

/// Sample the direction of a photoelectron with kinetic energy `electron_energy`
/// (eV), set free by a photon with the unit direction `incident`: the angle from
/// [`photoelectron_cosine`] and a uniform azimuth.
///
/// `mu` is the cosine of the angle to the incident photon's direction, which
/// is what the Sauter distribution describes. Taking it about a fixed lab axis
/// instead would send the photoelectron's bremsstrahlung, which is emitted
/// along it, preferentially along that axis whatever way the photon was going,
/// so rotating the geometry would change the photon field.
pub fn sample_photoelectron_direction<R: rand::Rng + ?Sized>(
    electron_energy: f64,
    incident: [f64; 3],
    rng: &mut R,
) -> [f64; 3] {
    let mu = photoelectron_cosine(electron_energy, [rng.random(), rng.random(), rng.random()]);
    let phi: f64 = rng.random_range(0.0..std::f64::consts::TAU);
    crate::neutron::interaction::rotate_direction_fast(
        incident[0],
        incident[1],
        incident[2],
        mu,
        phi,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// Samples against the exact cumulative distribution, by the largest distance
    /// between the two. In the moving frame it is `(2 + 3 c - c^3) / 4`.
    #[test]
    fn the_cosine_follows_the_sauter_distribution() {
        const N: usize = 200_000;
        let mut rng = rand::rngs::StdRng::seed_from_u64(11);
        for energy in [1.0e3, 5.0e4, 5.0e5, 5.0e6] {
            let gamma = 1.0 + energy / MASS_ELECTRON_EV;
            let beta = (1.0 - 1.0 / (gamma * gamma)).sqrt();
            let mut mu: Vec<f64> = (0..N)
                .map(|_| photoelectron_cosine(energy, [rng.random(), rng.random(), rng.random()]))
                .collect();
            mu.sort_by(f64::total_cmp);
            assert!(mu[0] >= -1.0 && mu[N - 1] <= 1.0);
            let distance = mu.iter().enumerate().map(|(i, mu)| {
                let c = (mu - beta) / (1.0 - beta * mu);
                (0.25 * (2.0 + c * (3.0 - c * c)) - (i as f64 + 0.5) / N as f64).abs()
            });
            let distance = distance.fold(0.0, f64::max);
            // The chance of more than this is 1e-6.
            assert!(
                distance < 2.7 / (N as f64).sqrt(),
                "{energy} eV: {distance}"
            );
        }
    }

    /// The middle number counts, whatever the order.
    #[test]
    fn the_order_of_the_numbers_does_not_matter() {
        let expected = photoelectron_cosine(1.0e5, [0.2, 0.3, 0.9]);
        for xi in [
            [0.2, 0.9, 0.3],
            [0.3, 0.2, 0.9],
            [0.3, 0.9, 0.2],
            [0.9, 0.2, 0.3],
            [0.9, 0.3, 0.2],
        ] {
            assert_eq!(photoelectron_cosine(1.0e5, xi), expected);
        }
    }

    /// The emission is symmetric about the photon's direction: the mean
    /// direction is `<mu>` along it, with nothing transverse, whichever way
    /// the photon travels.
    #[test]
    fn the_photoelectron_is_emitted_about_the_photon_direction() {
        let mut rng = rand::rngs::StdRng::seed_from_u64(7);
        let n = 200_000;
        for incident in [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.267, -0.445, 0.855]] {
            let norm = incident.iter().map(|v: &f64| v * v).sum::<f64>().sqrt();
            let u = incident.map(|v| v / norm);
            let mut mean = [0.0; 3];
            let mut mu = 0.0;
            for _ in 0..n {
                let d = sample_photoelectron_direction(5.0e5, u, &mut rng);
                for k in 0..3 {
                    mean[k] += d[k] / n as f64;
                }
                mu += (d[0] * u[0] + d[1] * u[1] + d[2] * u[2]) / n as f64;
            }
            // 500 keV is well forward.
            assert!(mu > 0.7, "{u:?}: <mu> {mu}");
            for k in 0..3 {
                assert!(
                    (mean[k] - mu * u[k]).abs() < 5e-3,
                    "{u:?}: mean direction {mean:?}, expected {mu} along it"
                );
            }
        }
    }
}
