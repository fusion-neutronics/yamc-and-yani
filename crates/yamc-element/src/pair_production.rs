//! How the electron and the positron that a photon turns into share its energy, and
//! which way they go.
//!
//! The energy spectrum is the one in the PENELOPE-2011 manual (Salvat, Fernandez-Varea
//! and Sempau, NEA, 2011): the Bethe-Heitler cross section for an exponentially
//! screened nucleus, with the Coulomb correction of Davies, Bethe and Maximon (1954)
//! and an empirical correction at low energies. It is sampled here by rejection from
//! an even spectrum.

use crate::photon::{PhotonInteraction, FINE_STRUCTURE, MASS_ELECTRON_EV};
use rand::RngExt;

/// The screening radius of each element from hydrogen on, times the electron's mass in
/// natural units. From PENELOPE-2011.
const SCREENING_RADII: [f64; 99] = [
    122.81, 73.167, 69.228, 67.301, 64.696, 61.228, 57.524, 54.033, 50.787, 47.851, 46.373, 45.401,
    44.503, 43.815, 43.074, 42.321, 41.586, 40.953, 40.524, 40.256, 39.756, 39.144, 38.462, 37.778,
    37.174, 36.663, 35.986, 35.317, 34.688, 34.197, 33.786, 33.422, 33.068, 32.740, 32.438, 32.143,
    31.884, 31.622, 31.438, 31.142, 30.950, 30.758, 30.561, 30.285, 30.097, 29.832, 29.581, 29.411,
    29.247, 29.085, 28.930, 28.721, 28.580, 28.442, 28.312, 28.139, 27.973, 27.819, 27.675, 27.496,
    27.285, 27.093, 26.911, 26.705, 26.516, 26.304, 26.108, 25.929, 25.730, 25.577, 25.403, 25.245,
    25.100, 24.941, 24.790, 24.655, 24.506, 24.391, 24.262, 24.145, 24.039, 23.922, 23.813, 23.712,
    23.621, 23.523, 23.430, 23.331, 23.238, 23.139, 23.048, 22.967, 22.833, 22.694, 22.624, 22.545,
    22.446, 22.358, 22.264,
];

/// What the energies of a pair depend on beside the photon's: constants of the element.
#[derive(Debug, Clone, Copy)]
pub struct PairConstants {
    /// The screening radius.
    pub radius: f64,
    /// The part of the spectrum's level that is the same at every photon energy.
    pub level: f64,
    /// The rest of the level: the factors of the first four powers of
    /// `sqrt(2 / alpha)`.
    pub low_energy: [f64; 4],
}

impl PairConstants {
    /// Those of the element of atomic number `z`. The radii end at 99, whose value
    /// serves heavier elements.
    pub fn new(z: u32) -> Self {
        let radius = SCREENING_RADII[(z.max(1) as usize).min(SCREENING_RADII.len()) - 1];
        let a = f64::from(z) / FINE_STRUCTURE;
        let a2 = a * a;
        const COULOMB: [f64; 7] = [
            0.202059, -0.03693, 0.00835, -0.00201, 0.00049, -0.00012, 0.00003,
        ];
        let coulomb = a2 * (1.0 / (1.0 + a2) + polynomial(&COULOMB, a2));
        let low_energy = [
            [-0.1774, -12.10, 11.18],
            [8.523, 73.26, -44.41],
            [-13.52, -121.1, 96.41],
            [8.946, 62.05, -63.41],
        ];
        PairConstants {
            radius,
            level: 4.0 * (radius.ln() - coulomb),
            low_energy: low_energy.map(|factors| polynomial(&factors, a)),
        }
    }
}

/// The polynomial with these `factors`, lowest power first, at `x`.
fn polynomial(factors: &[f64], x: f64) -> f64 {
    factors
        .iter()
        .rev()
        .fold(0.0, |sum, factor| sum * x + factor)
}

/// The spectrum of the electron's share of a photon's energy, rest mass included. The
/// positron has the rest, and the spectrum is even about one half.
#[derive(Debug, Clone, Copy)]
pub struct PairSpectrum {
    /// How far from one half the share can be: as far as leaves both their rest mass.
    half_width: f64,
    /// The screening parameter, times the shares of both.
    screening: f64,
    level: f64,
    /// The density is nowhere above this.
    bound: f64,
}

impl PairSpectrum {
    /// The spectrum for a photon of `alpha` electron masses, more than two.
    pub fn new(constants: &PairConstants, alpha: f64) -> Self {
        let x = (2.0 / alpha).sqrt();
        let mut spectrum = PairSpectrum {
            half_width: 0.5 - 1.0 / alpha,
            screening: constants.radius / (2.0 * alpha),
            level: constants.level + x * polynomial(&constants.low_energy, x),
            bound: 0.0,
        };
        // Up to about 15 MeV the density is greatest in the middle. The factor was
        // fitted from above to how much it exceeds that at higher energies, over every
        // element.
        spectrum.bound = spectrum.density(0.5) * (1.0 + 0.53 * alpha / (alpha + 550.0));
        spectrum
    }

    /// The density at a share, not normalised.
    fn density(&self, share: f64) -> f64 {
        let b = self.screening / (share * (1.0 - share));
        let b2 = b * b;
        let log = 2.0 * (1.0 + b2).ln();
        let arc = b * (1.0 / b).atan();
        let rest = b2 * (4.0 - 4.0 * arc - 3.0 * (1.0 + 1.0 / b2).ln());
        let phi1 = self.level + 7.0 / 3.0 - log - 6.0 * arc - rest;
        let phi2 = self.level + 11.0 / 6.0 - log - 3.0 * arc + 0.5 * rest;
        let away = share - 0.5;
        2.0 * away * away * phi1 + phi2
    }

    /// A share, by the density. Where that is below zero, as it can be at the ends for
    /// a heavy element, it counts as zero.
    pub fn sample<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> f64 {
        loop {
            let share = 0.5 + self.half_width * (2.0 * rng.random::<f64>() - 1.0);
            if rng.random::<f64>() * self.bound < self.density(share) {
                return share;
            }
        }
    }
}

/// The cosine of the angle between the photon and an electron or positron of `kinetic`
/// energy, given `xi` drawn evenly from 0 to 1. In the frame of the particle all
/// directions are as likely, which gives the density `1 / (1 - beta mu)^2`, the leading
/// term of the theory for high energies (Heitler 1954).
fn emission_cosine(kinetic: f64, xi: f64) -> f64 {
    let t = kinetic / MASS_ELECTRON_EV;
    let beta = (t * (t + 2.0)).sqrt() / (t + 1.0);
    let even = 2.0 * xi - 1.0;
    (even + beta) / (1.0 + even * beta)
}

impl PhotonInteraction {
    /// The pair a photon of `alpha` electron masses makes: the kinetic energies in eV of
    /// the electron and the positron, then the cosines of their angles to the photon.
    pub fn pair_production<R: rand::Rng + ?Sized>(
        &self,
        alpha: f64,
        rng: &mut R,
    ) -> (f64, f64, f64, f64) {
        let constants = PairConstants::new(self.atomic_number);
        let share = PairSpectrum::new(&constants, alpha).sample(rng);
        let kinetic = |share: f64| (alpha * share - 1.0).max(0.0) * MASS_ELECTRON_EV;
        let (electron, positron) = (kinetic(share), kinetic(1.0 - share));
        let electron_mu = emission_cosine(electron, rng.random());
        let positron_mu = emission_cosine(positron, rng.random());
        (electron, positron, electron_mu, positron_mu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    fn spectrum(z: u32, ev: f64) -> PairSpectrum {
        PairSpectrum::new(&PairConstants::new(z), ev / MASS_ELECTRON_EV)
    }

    /// Checks samples against the distribution `cdf`, at a chance of one in a million.
    fn assert_follows(mut samples: Vec<f64>, cdf: impl Fn(f64) -> f64, what: &str) {
        samples.sort_by(f64::total_cmp);
        let n = samples.len() as f64;
        let off = samples.iter().enumerate().map(|(i, &x)| {
            let at = cdf(x);
            (at - i as f64 / n)
                .abs()
                .max((at - (i + 1) as f64 / n).abs())
        });
        let off = off.fold(0.0, f64::max);
        assert!(off < 2.7 / n.sqrt(), "{what}: off by {off}");
    }

    #[test]
    fn radii_are_in_order_of_atomic_number() {
        // H, He, Fe, W and Es in PENELOPE-2011, and Fm, which takes the last.
        let radius = |z| PairConstants::new(z).radius;
        let radii = [1, 2, 26, 74, 99, 100].map(radius);
        assert_eq!(radii, [122.81, 73.167, 36.663, 24.941, 22.264, 22.264]);
    }

    /// The screening functions against their definition as written in the manual.
    #[test]
    fn the_density_is_the_published_one() {
        for (z, ev) in [(1, 1.1e6), (26, 6.0e6), (74, 14.1e6), (92, 1.0e8)] {
            let alpha: f64 = ev / MASS_ELECTRON_EV;
            let a = f64::from(z) / FINE_STRUCTURE;
            let radius = SCREENING_RADII[z as usize - 1];
            let f_c = a.powi(2)
                * (1.0 / (1.0 + a.powi(2)) + 0.202059 - 0.03693 * a.powi(2) + 0.00835 * a.powi(4)
                    - 0.00201 * a.powi(6)
                    + 0.00049 * a.powi(8)
                    - 0.00012 * a.powi(10)
                    + 0.00003 * a.powi(12));
            let f_0 = (-0.1774 - 12.10 * a + 11.18 * a.powi(2)) * (2.0 / alpha).powf(0.5)
                + (8.523 + 73.26 * a - 44.41 * a.powi(2)) * (2.0 / alpha)
                - (13.52 + 121.1 * a - 96.41 * a.powi(2)) * (2.0 / alpha).powf(1.5)
                + (8.946 + 62.05 * a - 63.41 * a.powi(2)) * (2.0 / alpha).powi(2);
            let g_0 = 4.0 * radius.ln() - 4.0 * f_c + f_0;
            for k in 1..20 {
                let e = 1.0 / alpha + (1.0 - 2.0 / alpha) * f64::from(k) / 20.0;
                let b = radius / (2.0 * alpha * e * (1.0 - e));
                let c = 4.0 - 4.0 * b * (1.0 / b).atan() - 3.0 * (1.0 + b.powi(-2)).ln();
                let g_1 = 7.0 / 3.0 - 2.0 * (1.0 + b * b).ln() - 6.0 * b * (1.0 / b).atan();
                let g_2 = 11.0 / 6.0 - 2.0 * (1.0 + b * b).ln() - 3.0 * b * (1.0 / b).atan();
                let want = 2.0 * (0.5 - e).powi(2) * (g_1 - b * b * c + g_0)
                    + (g_2 + 0.5 * b * b * c + g_0);
                let got = spectrum(z, ev).density(e);
                assert!(
                    (got - want).abs() < 1e-9,
                    "Z {z}, {ev} eV, {e}: {got}, {want}"
                );
            }
        }
    }

    /// From the threshold to 500 GeV, for every element.
    #[test]
    fn the_density_is_never_above_the_bound() {
        for z in 1..=100 {
            for step in 0..=120 {
                let alpha = 2.0 + 1e-4 * 10f64.powf(f64::from(step) / 12.0);
                let spectrum = PairSpectrum::new(&PairConstants::new(z), alpha);
                assert!(spectrum.bound > 1.0);
                for k in 0..=200 {
                    // Closer together towards the end, where the density drops.
                    let from_end = (f64::from(k) / 200.0).powi(3);
                    let share = 0.5 + spectrum.half_width * (1.0 - from_end);
                    let density = spectrum.density(share);
                    assert!(density <= spectrum.bound, "Z {z}, alpha {alpha}, {share}");
                }
            }
        }
    }

    #[test]
    fn energies_follow_the_spectrum() {
        for (z, ev) in [
            (1, 1.1e6),
            (6, 2.5e6),
            (26, 6.0e6),
            (74, 14.1e6),
            (82, 1.0e8),
        ] {
            let spectrum = spectrum(z, ev);
            // The share from one end to the other, summed over even steps.
            const STEPS: usize = 20_000;
            let start = 0.5 - spectrum.half_width;
            let step = 2.0 * spectrum.half_width / STEPS as f64;
            let mut sums = vec![0.0];
            for k in 0..STEPS {
                let middle = start + (k as f64 + 0.5) * step;
                sums.push(sums[k] + spectrum.density(middle).max(0.0));
            }
            let cdf = |share: f64| {
                let at = ((share - start) / step).clamp(0.0, STEPS as f64 - 1e-6);
                let k = at as usize;
                (sums[k] + (at - k as f64) * (sums[k + 1] - sums[k])) / sums[STEPS]
            };
            let mut rng = rand::rngs::StdRng::seed_from_u64(7);
            let samples = (0..200_000).map(|_| spectrum.sample(&mut rng)).collect();
            assert_follows(samples, cdf, &format!("Z {z} at {ev} eV"));
        }
    }

    #[test]
    fn directions_follow_the_boosted_distribution() {
        for kinetic in [1.0e3, 5.0e5, 1.0e7] {
            let t: f64 = kinetic / MASS_ELECTRON_EV;
            let beta = (1.0 - (t + 1.0).powi(-2)).sqrt();
            let cdf = |mu: f64| (1.0 + mu) * (1.0 - beta) / (2.0 * (1.0 - beta * mu));
            let mut rng = rand::rngs::StdRng::seed_from_u64(8);
            let samples = (0..200_000).map(|_| emission_cosine(kinetic, rng.random()));
            assert_follows(samples.collect(), cdf, &format!("{kinetic} eV"));
        }
    }

    #[test]
    fn a_pair_has_the_photon_energy_less_two_rest_masses() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../yamc/tests/Fe.arrow");
        let fe = crate::photon::get_or_load_element("Fe", path).unwrap();
        let mut rng = rand::rngs::StdRng::seed_from_u64(42);
        for ev in [2.0001 * MASS_ELECTRON_EV, 2.0e6, 1.0e7, 1.0e9] {
            for _ in 0..2000 {
                let alpha = ev / MASS_ELECTRON_EV;
                let (electron, positron, electron_mu, positron_mu) =
                    fe.pair_production(alpha, &mut rng);
                assert!(electron >= 0.0 && positron >= 0.0);
                let sum = electron + positron;
                assert!((sum - (ev - 2.0 * MASS_ELECTRON_EV)).abs() < 1e-9 * ev);
                assert!(electron_mu.abs() <= 1.0 && positron_mu.abs() <= 1.0);
            }
        }
    }
}
