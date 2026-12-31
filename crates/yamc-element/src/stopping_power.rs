//! The energy electrons and positrons lose to the electrons of a material they pass,
//! per cm.
//!
//! The formula is that of ICRU Report 37 (1984), with the density effect of
//! Sternheimer, Phys. Rev. 88, 851 (1952), in the general form of Sternheimer, Berger
//! and Seltzer, At. Data Nucl. Data Tables 30, 261 (1984). In it each shell is an
//! oscillator, whose energy is the ionization energy times a factor `rho` that makes
//! the mean excitation energy come out right.

use crate::photon::{FINE_STRUCTURE, MASS_ELECTRON_EV, PLANCK_C};
use std::f64::consts::{LN_2, PI, TAU};

/// An element of a material, as far as its electrons go.
#[derive(Debug, Clone, Copy)]
pub struct ElementElectrons<'a> {
    /// Atoms per barn-cm.
    pub atom_density: f64,
    pub atomic_number: u32,
    /// Electrons in each shell. A negative number is one of conduction electrons.
    pub n_electrons: &'a [f64],
    /// The ionization energy of each shell in eV.
    pub ionization_energy: &'a [f64],
    /// The mean excitation energy in eV.
    pub mean_excitation_energy: f64,
}

/// The electrons of a shell, as an oscillator.
#[derive(Debug, Clone, Copy)]
struct Oscillator {
    /// Its share of the electrons of the material.
    share: f64,
    /// Its energy over the plasma energy, squared.
    energy: f64,
}

/// The electrons of a material, which slow down an electron or positron.
#[derive(Debug, Clone)]
pub struct ElectronStopping {
    /// The electrons per barn-cm.
    electrons: f64,
    /// The logarithm of the mean excitation energy in eV.
    ln_excitation: f64,
    bound: Vec<Oscillator>,
    /// The share of the electrons that conduct, whose oscillator has no energy.
    free: f64,
}

impl ElectronStopping {
    /// The electrons of a material made of `elements`, whose mean excitation energies
    /// combine by their share of the electrons.
    pub fn new(elements: &[ElementElectrons]) -> Self {
        let total = |of: &dyn Fn(&ElementElectrons) -> f64| elements.iter().map(of).sum::<f64>();
        let electrons = total(&|e| e.atom_density * f64::from(e.atomic_number));
        let ln_excitation =
            total(&|e| e.atom_density * f64::from(e.atomic_number) * e.mean_excitation_energy.ln())
                / electrons;

        // In units of 1/A^3, eV A and eV.
        let hbar_c = PLANCK_C / TAU;
        let plasma = 4.0 * PI * electrons * hbar_c.powi(3) / (FINE_STRUCTURE * MASS_ELECTRON_EV);

        let mut free = 0.0;
        let mut bound = Vec::new();
        for element in elements {
            let shells = element.n_electrons.iter().zip(element.ionization_energy);
            for (&n, &energy) in shells {
                let share = n.abs() * element.atom_density / electrons;
                if n < 0.0 {
                    free += share;
                } else if n > 0.0 {
                    let energy = energy * energy / plasma;
                    bound.push(Oscillator { share, energy });
                }
            }
        }
        let rho_squared = adjustment(&bound, free, 2.0 * ln_excitation - plasma.ln());
        for oscillator in &mut bound {
            oscillator.energy *= rho_squared;
        }
        ElectronStopping {
            electrons,
            ln_excitation,
            bound,
            free,
        }
    }

    /// The collision stopping power in eV/cm for an electron, or a positron, of
    /// `energy` eV.
    pub fn at(&self, energy: f64, positron: bool) -> f64 {
        let tau = energy / MASS_ELECTRON_EV;
        let gamma = tau + 1.0;
        let rest = 1.0 / (gamma * gamma);
        let beta_squared = tau * (tau + 2.0) * rest;
        // What of the Moller and Bhabha cross sections is not in the other terms.
        let exchange = if positron {
            let t = 1.0 / (tau + 2.0);
            2.0 * LN_2 - beta_squared / 12.0 * (23.0 + t * (14.0 + t * (10.0 + t * 4.0)))
        } else {
            rest * (1.0 + tau * tau / 8.0 - (2.0 * tau + 1.0) * LN_2)
        };
        let number = 2.0 * (energy.ln() - self.ln_excitation) + (0.5 * tau).ln_1p() + exchange
            - self.density_effect(tau);

        // The radius of the electron in A, and 1 A^2 per A^3 in 1/cm.
        let radius = PLANCK_C / (TAU * FINE_STRUCTURE * MASS_ELECTRON_EV);
        const PER_CM: f64 = 1.0e8;
        let scale = TAU * radius * radius * MASS_ELECTRON_EV * self.electrons * PER_CM;
        scale / beta_squared * number
    }

    /// How much the polarization of the material takes off the stopping number, for a
    /// kinetic energy of `tau` electron masses.
    fn density_effect(&self, tau: f64) -> f64 {
        // The momentum over the mass, squared. The frequency `y` (over the plasma's,
        // squared) is where `resistance(y)`, one over the sum of `share / (energy + y)`,
        // equals it.
        let p2 = tau * (tau + 2.0);
        let mean = self.bound.iter().map(|o| o.share * o.energy).sum::<f64>();
        // The resistance is at most `y + mean`, as a harmonic mean is at most the
        // arithmetic one, and at most `y / free`. So the root is not below this.
        let mut y = (p2 - mean).max(self.free * p2);
        if y <= 0.0 {
            // An insulator has no density effect below some energy.
            y = 0.0;
            if self.resistance(y).0 >= p2 {
                return 0.0;
            }
        }
        // The resistance is a concave function that rises, so that Newton's method
        // goes up to the root from below it and cannot pass it.
        for _ in 0..200 {
            let (resistance, slope) = self.resistance(y);
            let step = (p2 - resistance) / slope;
            y += step;
            if step <= 1e-13 * y {
                break;
            }
        }
        let bound = self.bound.iter().map(|o| {
            let l2 = o.energy + 2.0 / 3.0 * o.share;
            o.share * (y / l2).ln_1p()
        });
        let free = if self.free > 0.0 {
            self.free * (y / self.free).ln_1p()
        } else {
            0.0
        };
        bound.sum::<f64>() + free - y / (p2 + 1.0)
    }

    /// One over the sum of `share / (energy + y)` over all electrons, and its slope.
    fn resistance(&self, y: f64) -> (f64, f64) {
        let (mut sum, mut squares) = (0.0, 0.0);
        let free = (self.free > 0.0).then_some(Oscillator {
            share: self.free,
            energy: 0.0,
        });
        for o in self.bound.iter().chain(&free) {
            let term = 1.0 / (o.energy + y);
            sum += o.share * term;
            squares += o.share * term * term;
        }
        (1.0 / sum, squares / (sum * sum))
    }
}

/// The square of the factor `rho` that the ionization energies are multiplied by, such
/// that the logarithm of the mean excitation energy over the plasma energy, squared,
/// is `target`. The energies of `bound` are not multiplied yet.
fn adjustment(bound: &[Oscillator], free: f64, target: f64) -> f64 {
    let target = target - if free > 0.0 { free * free.ln() } else { 0.0 };
    let electrons = bound.iter().map(|o| o.share).sum::<f64>();
    // With no factor at all, the electrons as good as free, it may be too much already.
    let least: f64 = bound
        .iter()
        .map(|o| o.share * (2.0 / 3.0 * o.share).ln())
        .sum();
    if electrons <= 0.0 || least >= target {
        return 0.0;
    }
    // In the logarithm of the factor the sum is a convex function that rises, and
    // without the terms in the share it is a line below it. Newton's method then comes
    // down to the root from where that line has it, and cannot pass it.
    let line: f64 = bound.iter().map(|o| o.share * o.energy.ln()).sum();
    let mut ln_factor = (target - line) / electrons;
    for _ in 0..200 {
        let factor = ln_factor.exp();
        let (mut sum, mut slope) = (0.0, 0.0);
        for o in bound {
            let energy = o.energy * factor;
            let l2 = energy + 2.0 / 3.0 * o.share;
            sum += o.share * l2.ln();
            slope += o.share * energy / l2;
        }
        let step = (sum - target) / slope;
        ln_factor -= step;
        if step <= 1e-13 {
            break;
        }
    }
    ln_factor.exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    const ENERGIES: [f64; 9] = [
        1.0e3, 1.0e4, 1.0e5, 5.0e5, 1.0e6, 3.0e6, 1.41e7, 1.0e8, 1.0e10,
    ];

    /// An element with the shells of Sternheimer, Berger and Seltzer.
    fn element(name: &str, atom_density: f64) -> ElectronStopping {
        let (atomic_number, excitation, n_electrons, energies): (u32, f64, &[f64], &[f64]) =
            match name {
                "H" => (1, 19.2, &[1.0], &[13.6]),
                "Fe" => (
                    26,
                    286.0,
                    &[2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 4.0, 6.0, -2.0],
                    &[7117.0, 851.0, 726.0, 713.0, 98.0, 61.0, 59.0, 9.0, 7.87],
                ),
                "W" => (
                    74,
                    727.0,
                    &[
                        2.0, 2.0, 2.0, 4.0, 2.0, 2.0, 4.0, 4.0, 6.0, 2.0, 2.0, 4.0, 4.0, 6.0, 6.0,
                        8.0, 2.0, 2.0, 4.0, -6.0,
                    ],
                    &[
                        69529.0, 12103.0, 11546.0, 10209.0, 2823.0, 2577.0, 2283.0, 1874.0, 1811.0,
                        599.0, 495.0, 428.0, 261.0, 248.0, 38.0, 36.0, 80.0, 51.0, 41.0, 8.667,
                    ],
                ),
                _ => unreachable!(),
            };
        ElectronStopping::new(&[ElementElectrons {
            atom_density,
            atomic_number,
            n_electrons,
            ionization_energy: energies,
            mean_excitation_energy: excitation,
        }])
    }

    /// The plasma energy squared over that of the mean excitation, from the constants
    /// 28.816 eV for 1 mol of electrons per cm^3 and the density of the electrons.
    fn plasma_over_excitation(stopping: &ElectronStopping) -> f64 {
        let moles = stopping.electrons / 0.602214076;
        28.816_f64.powi(2) * moles / (2.0 * stopping.ln_excitation).exp()
    }

    /// With one shell the equations can be solved by hand.
    #[test]
    fn one_shell_has_the_closed_form() {
        let (excitation, density): (f64, f64) = (19.2, 0.02);
        let stopping = ElectronStopping::new(&[ElementElectrons {
            atom_density: density,
            atomic_number: 1,
            n_electrons: &[1.0],
            ionization_energy: &[13.6],
            mean_excitation_energy: excitation,
        }]);
        let l2 = 1.0 / plasma_over_excitation(&stopping);
        for energy in ENERGIES {
            let tau = energy / MASS_ELECTRON_EV;
            let p2 = tau * (tau + 2.0);
            let y = (p2 - (l2 - 2.0 / 3.0)).max(0.0);
            let want = (1.0 + y / l2).ln() - y / (p2 + 1.0);
            let got = stopping.density_effect(tau);
            assert!(
                (got - want).abs() < 1e-4 * want.max(1e-3),
                "{energy}: {got}, {want}"
            );
        }
    }

    /// The factor on the ionization energies gives the mean excitation energy back, and
    /// the density effect is the one a bisection finds.
    #[test]
    fn the_equations_are_solved() {
        for (name, density) in [("H", 5e-5), ("H", 0.04), ("Fe", 0.085), ("W", 0.063)] {
            let stopping = element(name, density);
            let shares = stopping.bound.iter().map(|o| o.share).sum::<f64>() + stopping.free;
            assert!((shares - 1.0).abs() < 1e-12, "{name}: {shares}");
            let sum: f64 = stopping
                .bound
                .iter()
                .map(|o| {
                    assert!(o.energy > 0.0);
                    o.share * (o.energy + 2.0 / 3.0 * o.share).ln()
                })
                .sum();
            let free = if stopping.free > 0.0 {
                stopping.free * stopping.free.ln()
            } else {
                0.0
            };
            let want = -plasma_over_excitation(&stopping).ln();
            assert!(
                (sum + free - want).abs() < 1e-4,
                "{name}: {}, {want}",
                sum + free
            );

            for energy in ENERGIES {
                let tau = energy / MASS_ELECTRON_EV;
                let p2 = tau * (tau + 2.0);
                let (mut low, mut high) = (0.0, p2);
                for _ in 0..200 {
                    let middle = 0.5 * (low + high);
                    if stopping.resistance(middle).0 < p2 {
                        low = middle;
                    } else {
                        high = middle;
                    }
                }
                let mut want = -low / (p2 + 1.0);
                for o in &stopping.bound {
                    want += o.share * (1.0 + low / (o.energy + 2.0 / 3.0 * o.share)).ln();
                }
                if stopping.free > 0.0 {
                    want += stopping.free * (1.0 + low / stopping.free).ln();
                }
                let got = stopping.density_effect(tau);
                assert!(
                    (got - want).abs() < 1e-9,
                    "{name} at {energy} eV: {got}, {want}"
                );
            }
        }
    }

    /// Far above all shells only the number of electrons counts.
    #[test]
    fn at_high_energy_the_material_is_a_plasma() {
        for (name, density) in [("H", 5e-5), ("Fe", 0.085), ("W", 0.063)] {
            let stopping = element(name, density);
            let tau: f64 = 1e8;
            let want = (plasma_over_excitation(&stopping) * tau * (tau + 2.0)).ln() - 1.0;
            let got = stopping.density_effect(tau);
            assert!((got - want).abs() < 1e-4, "{name}: {got}, {want}");
        }
    }

    /// A gas has no density effect at low energy, a metal always has.
    #[test]
    fn only_conductors_have_a_density_effect_at_low_energy() {
        assert_eq!(element("H", 5e-5).density_effect(0.01), 0.0);
        assert!(element("Fe", 0.085).density_effect(0.01) > 0.0);
    }

    /// The same electrons in two elements or in one.
    #[test]
    fn elements_add_up() {
        let shells: (&[f64], &[f64]) = (&[2.0, -1.0], &[58.0, 5.392]);
        let part = |atom_density| ElementElectrons {
            atom_density,
            atomic_number: 3,
            n_electrons: shells.0,
            ionization_energy: shells.1,
            mean_excitation_energy: 40.0,
        };
        let low = ElectronStopping::new(&[part(0.02)]);
        let high = ElectronStopping::new(&[part(0.04)]);
        for energy in ENERGIES {
            for positron in [false, true] {
                assert!(low.at(energy, positron) > 0.0);
                // Twice as dense stops a little less than twice as much.
                let ratio = high.at(energy, positron) / low.at(energy, positron);
                assert!(ratio > 1.8 && ratio <= 2.0, "{energy}: {ratio}");
            }
        }
    }
}
