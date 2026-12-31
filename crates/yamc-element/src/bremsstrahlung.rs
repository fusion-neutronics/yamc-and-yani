//! Thick-target bremsstrahlung: the photons an electron or positron makes while
//! it slows down and stops in a material.
//!
//! # The method
//!
//! While it slows down by `de`, a particle of energy `e` goes `de / S(e)` cm, `S`
//! being the energy it loses per cm. In terms of the scaled cross section of
//! Seltzer and Berger (1986), `chi(e, k) = (beta^2 / Z^2) w dsigma/dw`, with the
//! photon's share `k = w / e` of the energy, the photons it makes on the way that
//! have more than the energy `w0` number, per eV,
//!
//! ```text
//! rate(e) = 1 / (beta^2 S(e))  integral from w0/e to 1 of  sum(n Z^2 chi(e, k)) dk/k
//! ```
//!
//! So everything that happens to a particle of any starting energy happens to a
//! faster one too, from the moment that it has slowed down to there. One table per
//! material holds for all of them: [`Slowing::emitted`], the integral of the rate.
//! To make a photon, the energy at which the particle radiates is drawn from it,
//! and then the photon's from the cross section at that energy. Nothing is
//! interpolated between starting energies.

use crate::photon::MASS_ELECTRON_EV;
use crate::stopping_power::{ElectronStopping, ElementElectrons};
use rand::{Rng, RngExt};

/// An element of a material, as far as radiation goes.
#[derive(Debug, Clone, Copy)]
pub struct RadiatingElement<'a> {
    pub electrons: ElementElectrons<'a>,
    /// `chi` at each electron energy, for each share of it.
    pub spectrum: &'a [Vec<f64>],
}

/// What the electrons, or the positrons, make as they slow down.
#[derive(Debug, Clone)]
pub struct Slowing {
    /// Photons made per eV of slowing down, at each energy.
    pub rate: Vec<f64>,
    /// Photons made by a particle that starts at each energy.
    pub emitted: Vec<f64>,
}

/// A material's bremsstrahlung.
#[derive(Debug, Clone)]
pub struct Bremsstrahlung {
    /// The electron energies of the table in eV. No photon has less than the
    /// lowest.
    pub energy: Vec<f64>,
    /// The photon's shares of the electron's energy, from 0 to 1.
    pub share: Vec<f64>,
    /// The sum of `n Z^2 chi`, at `[i * share.len() + j]` for electron energy `i`
    /// and share `j`. A positron's is lower by a factor that does not depend on
    /// the photon, so its photons are drawn from the same.
    pub spectrum: Vec<f64>,
    /// The highest value of the spectrum between each energy and the next, for
    /// photons above the lowest energy. It is 0 at the last.
    pub peak: Vec<f64>,
    pub electron: Slowing,
    pub positron: Slowing,
}

/// The interval of `grid` that `x` is in, and how far into it.
fn place(grid: &[f64], x: f64) -> (usize, f64) {
    let i = grid.partition_point(|&g| g <= x).clamp(1, grid.len() - 1) - 1;
    (i, (x - grid[i]) / (grid[i + 1] - grid[i]))
}

/// `a` at 0 and `b` at 1.
fn between(a: f64, b: f64, x: f64) -> f64 {
    a + x * (b - a)
}

/// `beta^2` of an electron of kinetic energy `e`.
fn beta_squared(e: f64) -> f64 {
    1.0 - (1.0 + e / MASS_ELECTRON_EV).powi(-2)
}

/// A positron's radiation over an electron's, in a material whose mean `Z^2` is
/// `z_squared`: the fit that PENELOPE-2011 gives for it.
fn positron_factor(e: f64, z_squared: f64) -> f64 {
    let t = (1.0 + 1e6 * e / (z_squared * MASS_ELECTRON_EV)).ln();
    let powers = [
        -1.2359e-1, 6.1274e-2, -3.1516e-2, 7.7446e-3, -1.0595e-3, 7.0568e-5, -1.8080e-6,
    ];
    let exponent = powers.iter().rev().fold(0.0, |sum, c| (sum + c) * t);
    -exponent.exp_m1()
}

/// The integral of a spectrum over `dk`, from 0 to 1.
fn energy_integral(share: &[f64], spectrum: &[f64]) -> f64 {
    let pairs = share.windows(2).zip(spectrum.windows(2));
    pairs
        .map(|(k, s)| 0.5 * (k[1] - k[0]) * (s[0] + s[1]))
        .sum()
}

/// The integral of a spectrum over `dk/k`, from `least` to 1. The spectrum is a
/// straight line between its points.
fn number_integral(share: &[f64], spectrum: &[f64], least: f64) -> f64 {
    let mut sum = 0.0;
    for (k, s) in share.windows(2).zip(spectrum.windows(2)) {
        if k[1] <= least {
            continue;
        }
        let from = k[0].max(least);
        let slope = (s[1] - s[0]) / (k[1] - k[0]);
        sum += (s[0] - slope * k[0]) * (k[1] / from).ln() + slope * (k[1] - from);
    }
    sum
}

/// The points and weights of four-point Gauss-Legendre quadrature on [0, 1].
const QUADRATURE: [(f64, f64); 4] = [
    (0.069_431_844_202_973_71, 0.173_927_422_568_726_93),
    (0.330_009_478_207_571_87, 0.326_072_577_431_273_07),
    (0.669_990_521_792_428_1, 0.326_072_577_431_273_07),
    (0.930_568_155_797_026_3, 0.173_927_422_568_726_93),
];

impl Bremsstrahlung {
    /// The bremsstrahlung of a material of `elements`, whose spectra are at the
    /// electron energies `energy` (eV) and the photon's shares `share` of it.
    pub fn new(energy: &[f64], share: &[f64], elements: &[RadiatingElement]) -> Self {
        let (n_e, n_k) = (energy.len(), share.len());
        let mut spectrum = vec![0.0; n_e * n_k];
        let (mut density, mut z_squared) = (0.0, 0.0);
        for element in elements {
            let z = f64::from(element.electrons.atomic_number);
            let weight = element.electrons.atom_density * z * z;
            density += element.electrons.atom_density;
            z_squared += weight;
            let values = element.spectrum.iter().flatten();
            for (sum, value) in spectrum.iter_mut().zip(values) {
                *sum += weight * value;
            }
        }
        z_squared /= density;
        let row = |i: usize| &spectrum[i * n_k..(i + 1) * n_k];

        // Between two energies the spectrum is the straight line between theirs.
        let lowest = energy[0];
        let peak = (0..n_e).map(|i| {
            if i + 1 == n_e {
                return 0.0;
            }
            let least = lowest / energy[i + 1];
            let (at, x) = place(share, least);
            [row(i), row(i + 1)].iter().fold(0.0, |peak: f64, s| {
                let edge = between(s[at], s[at + 1], x);
                s[at + 1..].iter().fold(peak.max(edge), |p, &v| p.max(v))
            })
        });
        let peak = peak.collect();

        let electrons: Vec<ElementElectrons> = elements.iter().map(|e| e.electrons).collect();
        let stopping = ElectronStopping::new(&electrons);
        let energies: Vec<f64> = (0..n_e).map(|i| energy_integral(share, row(i))).collect();
        let slowing = |positron: bool| {
            // The photons per eV at an energy that is `x` into interval `i`.
            let rate_at = |i: usize, x: f64| {
                let e = between(energy[i], energy[i + 1], x);
                let least = lowest / e;
                let number = between(
                    number_integral(share, row(i), least),
                    number_integral(share, row(i + 1), least),
                    x,
                );
                let radiated = e * between(energies[i], energies[i + 1], x);
                let factor = if positron {
                    positron_factor(e, z_squared)
                } else {
                    1.0
                };
                factor * number / (beta_squared(e) * stopping.at(e, positron) + factor * radiated)
            };
            let mut slowing = Slowing {
                rate: (0..n_e)
                    .map(|i| {
                        let interval = i.min(n_e - 2);
                        rate_at(interval, (i - interval) as f64)
                    })
                    .collect(),
                emitted: vec![0.0; n_e],
            };
            for i in 0..n_e - 1 {
                let mean: f64 = QUADRATURE.iter().map(|&(x, w)| w * rate_at(i, x)).sum();
                slowing.emitted[i + 1] = slowing.emitted[i] + mean * (energy[i + 1] - energy[i]);
            }
            slowing
        };
        let (electron, positron) = (slowing(false), slowing(true));
        Self {
            energy: energy.to_vec(),
            share: share.to_vec(),
            spectrum,
            peak,
            electron,
            positron,
        }
    }

    /// The electrons' table, or the positrons'.
    pub fn slowing(&self, positron: bool) -> &Slowing {
        if positron {
            &self.positron
        } else {
            &self.electron
        }
    }

    /// The number of photons a particle of energy `e` makes on average. One faster
    /// than the table goes counts as the fastest in it.
    pub fn emitted_from(&self, slowing: &Slowing, e: f64) -> f64 {
        let e = e.clamp(self.energy[0], self.energy[self.energy.len() - 1]);
        let (i, x) = place(&self.energy, e);
        // The rate is a straight line across the interval, scaled to its integral.
        let (r0, r1) = (slowing.rate[i], slowing.rate[i + 1]);
        let part = x * (2.0 * r0 + x * (r1 - r0)) / (r0 + r1);
        between(slowing.emitted[i], slowing.emitted[i + 1], part)
    }

    /// The energy by which a slowing particle has yet to make `number` photons,
    /// the inverse of [`emitted_from`](Self::emitted_from), and the interval of
    /// the table that it is in.
    pub fn energy_at(&self, slowing: &Slowing, number: f64) -> (usize, f64) {
        let (i, part) = place(&slowing.emitted, number);
        let part = part.min(1.0);
        let (r0, r1) = (slowing.rate[i], slowing.rate[i + 1]);
        // In a form that needs no special case for equal rates. The first rate is 0.
        let root = (r0 * r0 + part * (r1 * r1 - r0 * r0)).sqrt();
        let x = if root > 0.0 {
            part * (r0 + r1) / (r0 + root)
        } else {
            0.0
        };
        (i, between(self.energy[i], self.energy[i + 1], x))
    }

    /// The energy of a photon made by a particle of energy `e`, in interval `i` of
    /// the table, and above the lowest energy there: an even draw in the logarithm,
    /// kept in proportion to the spectrum.
    pub fn photon_energy<R: Rng + ?Sized>(&self, i: usize, e: f64, rng: &mut R) -> f64 {
        let n_k = self.share.len();
        let x = (e - self.energy[i]) / (self.energy[i + 1] - self.energy[i]);
        let (low, high) = self.spectrum[i * n_k..(i + 2) * n_k].split_at(n_k);
        let ln_least = (self.energy[0] / e).min(1.0).ln();
        loop {
            let k = (rng.random::<f64>() * ln_least).exp();
            let (j, y) = place(&self.share, k);
            let value = between(
                between(low[j], low[j + 1], y),
                between(high[j], high[j + 1], y),
                x,
            );
            if rng.random::<f64>() * self.peak[i] <= value {
                return k * e;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    const SHELLS: ([f64; 2], [f64; 2]) = ([2.0, 11.0], [7000.0, 60.0]);

    fn grid() -> Vec<f64> {
        (0..=80)
            .map(|i| 1e3 * 10f64.powf(0.05 * i as f64))
            .collect()
    }

    fn material(share: &[f64], spectrum: impl Fn(f64, f64) -> f64) -> Bremsstrahlung {
        let energy = grid();
        let spectrum: Vec<Vec<f64>> = energy
            .iter()
            .map(|&e| share.iter().map(|&k| spectrum(e, k)).collect())
            .collect();
        let element = RadiatingElement {
            electrons: ElementElectrons {
                atom_density: 0.06,
                atomic_number: 13,
                n_electrons: &SHELLS.0,
                ionization_energy: &SHELLS.1,
                mean_excitation_energy: 166.0,
            },
            spectrum: &spectrum,
        };
        Bremsstrahlung::new(&energy, share, &[element])
    }

    /// Barns, about what aluminium has.
    const LEVEL: f64 = 0.01;

    fn stopping() -> ElectronStopping {
        ElectronStopping::new(&[ElementElectrons {
            atom_density: 0.06,
            atomic_number: 13,
            n_electrons: &SHELLS.0,
            ionization_energy: &SHELLS.1,
            mean_excitation_energy: 166.0,
        }])
    }

    /// With a flat spectrum, `chi = c`, the photons above `w` that a particle of
    /// energy `e` makes are the integral over its slowing down of
    /// `n Z^2 c ln(e' / w) / (beta^2 S)`.
    fn flat_number(e: f64, w: f64) -> f64 {
        let weight = 0.06 * 169.0 * LEVEL;
        let stopping = stopping();
        let steps = 20_000;
        let ln_step = (e / w).ln() / steps as f64;
        (0..steps)
            .map(|i| {
                let ln_ratio = (i as f64 + 0.5) * ln_step;
                let at = w * ln_ratio.exp();
                let lost = beta_squared(at) * stopping.at(at, false) + weight * at;
                weight * ln_ratio / lost * at * ln_step
            })
            .sum()
    }

    #[test]
    fn a_flat_spectrum_gives_the_number_of_photons_worked_out_directly() {
        let material = material(&[0.0, 0.3, 1.0], |_, _| LEVEL);
        for e in [1.5e3, 2.0e4, 3.3e5, 1.0e6, 9.0e6] {
            let number = material.emitted_from(&material.electron, e);
            let direct = flat_number(e, 1e3);
            assert!(
                (number / direct - 1.0).abs() < 1e-3,
                "{e}: {number} {direct}"
            );
        }
    }

    #[test]
    fn photons_are_drawn_from_the_spectrum_of_the_whole_slowing_down() {
        let material = material(&[0.0, 0.3, 1.0], |_, _| LEVEL);
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let n = 200_000;
        for e in [2.0e4, 3.3e6] {
            let all = material.emitted_from(&material.electron, e);
            let photons: Vec<f64> = (0..n)
                .map(|_| {
                    let number = all * rng.random::<f64>();
                    let (i, at) = material.energy_at(&material.electron, number);
                    let photon = material.photon_energy(i, at, &mut rng);
                    assert!(photon <= at && at <= e);
                    photon
                })
                .collect();
            for w in [1.2e3, 3e3, 1.1e4] {
                let above = photons.iter().filter(|&&p| p > w).count() as f64 / n as f64;
                let expected = flat_number(e, w) / flat_number(e, 1e3);
                let sd = (expected * (1.0 - expected) / n as f64).sqrt();
                assert!(
                    (above - expected).abs() < 4.5 * sd,
                    "{e} {w}: {above} {expected}"
                );
            }
        }
    }

    /// The photons have the energy that the radiative part of the stopping power
    /// says they have, but for those below the lowest energy.
    #[test]
    fn the_photons_carry_the_energy_radiated() {
        let shape = |e: f64, k: f64| LEVEL * (1.0 + (e / 1e3).ln()) * (1.0 - 0.9 * k);
        let share: Vec<f64> = (0..=20).map(|i| i as f64 / 20.0).collect();
        let material = material(&share, shape);
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        let (e, n) = (5e6, 400_000);
        let all = material.emitted_from(&material.electron, e);
        let mean = (0..n)
            .map(|_| {
                let number = all * rng.random::<f64>();
                let (i, at) = material.energy_at(&material.electron, number);
                material.photon_energy(i, at, &mut rng)
            })
            .sum::<f64>()
            / n as f64;

        let (weight, stopping) = (0.06 * 169.0, stopping());
        let steps = 20_000;
        let ln_step = (e / 1e3).ln() / steps as f64;
        let radiated: f64 = (0..steps)
            .map(|i| {
                let at = 1e3 * ((i as f64 + 0.5) * ln_step).exp();
                let above = 1e3 / at;
                // The integral of the shape over k, from 0 and from 1 keV.
                let size = weight * shape(at, 0.0) * at;
                let (whole, part) = (0.55, (1.0 - above) - 0.45 * (1.0 - above * above));
                let lost = beta_squared(at) * stopping.at(at, false) + size * whole;
                size * part / lost * at * ln_step
            })
            .sum();
        assert!(
            (all * mean / radiated - 1.0).abs() < 0.01,
            "{} {radiated}",
            all * mean
        );
    }

    #[test]
    fn energy_at_is_the_inverse_of_emitted_from() {
        let material = material(&[0.0, 0.5, 1.0], |e, k| LEVEL * (2.0 - k) * e.ln());
        for slowing in [&material.electron, &material.positron] {
            for i in 0..1000 {
                let e = 1e3 * 10f64.powf(4.0 * (i as f64 + 0.5) / 1000.0);
                let (_, back) = material.energy_at(slowing, material.emitted_from(slowing, e));
                assert!((back / e - 1.0).abs() < 1e-9, "{e} {back}");
            }
            assert_eq!(material.energy_at(slowing, 0.0), (0, 1e3));
            assert_eq!(material.emitted_from(slowing, 1e3), 0.0);
        }
    }

    #[test]
    fn no_photon_is_proposed_above_the_peak() {
        let share = [0.0, 0.1, 0.4, 0.8, 1.0];
        let material = material(&share, |e, k| {
            LEVEL * (1.0 + (9.0 * k + e.ln()).sin().abs())
        });
        let n_k = share.len();
        for i in 0..material.energy.len() - 1 {
            for (x, k) in (0..500).map(|n| (n % 20, n / 20)) {
                let e = between(
                    material.energy[i],
                    material.energy[i + 1],
                    f64::from(x) / 20.0,
                );
                let least = material.energy[0] / e;
                let (j, y) = place(&share, between(least, 1.0, f64::from(k) / 25.0));
                let at = |row: usize| {
                    let s = &material.spectrum[row * n_k..];
                    between(s[j], s[j + 1], y)
                };
                let value = between(at(i), at(i + 1), f64::from(x) / 20.0);
                assert!(value <= material.peak[i] * (1.0 + 1e-12));
            }
        }
    }

    #[test]
    fn a_positron_radiates_less_at_low_energy_and_the_same_at_high() {
        assert!((positron_factor(1e3, 169.0) - 0.18638).abs() < 1e-5);
        assert!((positron_factor(1e6, 169.0) - 0.89258).abs() < 1e-5);
        assert!(positron_factor(1e5, 169.0) < positron_factor(1e6, 169.0));
        assert!((positron_factor(1e9, 169.0) - 1.0).abs() < 0.01);
    }
}
