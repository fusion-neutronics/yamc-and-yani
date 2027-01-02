//! The energy a photon keeps when it scatters off a bound electron.
//!
//! Electrons at rest would leave every photon scattered through one angle the same
//! energy. Bound ones move, which spreads it (Doppler broadening). In the impulse
//! approximation the electron counts as free while it is hit, with the momentum it had
//! in the atom, and only the part of that along the momentum the photon loses matters:
//! `p`, in units of `m c`. A photon of `a` electron masses that scatters through the
//! cosine `mu` keeps the part `y` of its energy for which
//!
//! ```text
//! p = (f y - 1) / q,   f = 1 + a (1 - mu),   q^2 = 1 - 2 mu y + y^2
//! ```
//!
//! and `y` increases with `p`. The Compton profile `J(p)` of a subshell says how the
//! momenta of its electrons are spread. An electron takes part with the chance
//! `J(p) y` (the approximate cross section of T. Kaltiaisenaho, "Implementing a photon
//! physics model in Serpent 2", Aalto University 2016, section 3.4.8), if the energy
//! the photon loses can free it from its subshell.
//!
//! # Sampling
//!
//! `q` is at most 2 because `y` is at most 1, so `f y = 1 + p q` is at most `1 + 2 p`
//! for `p > 0`, and at most 1 otherwise. An electron is therefore drawn from
//! `K(p) = J(p) (1 + 2 max(p, 0))` and kept with the chance `f y / (1 + 2 max(p, 0))`.
//! `K` does not depend on the photon. One table made when the element is loaded holds
//! it for all the electrons of the atom, and a draw is one look-up in it, however many
//! subshells there are and however finely their profiles are tabulated. At 10 keV a
//! scatter takes 1.5 draws in beryllium and 2.9 in tungsten, and from 100 keV on at
//! most 1.3.

use rand::RngExt;
use yamc_rng::alias::AliasTable;

use crate::photon::{FINE_STRUCTURE, MASS_ELECTRON_EV};

/// Electrons drawn for a scatter before none is taken to be within its reach: a photon
/// of low energy turned by little can free hardly any. Above 10 keV fewer than one
/// scatter in 30,000 comes to this.
pub const MAX_DRAWS: u32 = 1000;

/// A subshell, as far as a scatter off one of its electrons is concerned.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ComptonShell {
    /// The electrons in it.
    pub electrons: f64,
    /// The energy that frees one of them (eV).
    pub binding_energy: f64,
    /// Where that leaves a vacancy: an index into
    /// [`PhotonInteraction::shells`](crate::photon::PhotonInteraction::shells), none
    /// for a subshell the relaxation data do not have.
    pub vacancy: Option<usize>,
}

/// The Compton profile of a subshell, as tabulated.
#[derive(Debug, Clone)]
pub struct ComptonProfile {
    pub shell: ComptonShell,
    /// Momenta in atomic units, rising from 0. A profile is the same for negative ones.
    pub pz: Vec<f64>,
    /// The profile at each momentum. Its scale does not matter.
    pub j: Vec<f64>,
}

/// The electrons of an atom, by subshell and momentum, to draw from.
#[derive(Debug, Clone, Default)]
pub struct ComptonElectrons {
    shells: Vec<ComptonShell>,
    points: Vec<MomentumPoint>,
    bins: AliasTable,
}

/// A point of the density `K` of one subshell. It is straight from each point to the
/// next, and those two bound a bin. The points of a subshell follow those of the one
/// before, and its last one starts no bin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MomentumPoint {
    /// `p`, in units of `m c`.
    pub momentum: f64,
    /// `K(p)`, scaled so that its `J` integrates to the electrons in the subshell.
    pub density: f64,
    /// Index of the subshell.
    pub shell: u32,
}

impl ComptonElectrons {
    /// The table of an atom with these subshells. Fails on a profile that is not one.
    pub fn new(profiles: &[ComptonProfile]) -> Result<Self, String> {
        let mut points = Vec::new();
        for (shell, profile) in profiles.iter().enumerate() {
            check(profile).map_err(|e| format!("Compton profile {shell}: {e}"))?;
            push_points(profile, shell as u32, &mut points);
        }
        let weight = |pair: &[MomentumPoint]| {
            let (low, high) = (pair[0], pair[1]);
            if low.shell == high.shell {
                0.5 * (low.density + high.density) * (high.momentum - low.momentum)
            } else {
                0.0
            }
        };
        let mut weights: Vec<f64> = points.windows(2).map(weight).collect();
        // So that a point and the bin it starts have the same index.
        weights.extend(points.last().map(|_| 0.0));
        Ok(ComptonElectrons {
            shells: profiles.iter().map(|profile| profile.shell).collect(),
            bins: AliasTable::new(&weights),
            points,
        })
    }

    /// The energy (eV) left to a photon of `energy` eV that an electron scatters
    /// through the cosine `mu`, and the subshell the electron came from.
    ///
    /// Without profiles, or when no electron is within reach, that is the energy an
    /// electron at rest would leave it, and no subshell.
    pub fn scatter<R: rand::Rng + ?Sized>(
        &self,
        energy: f64,
        mu: f64,
        rng: &mut R,
    ) -> (f64, Option<ComptonShell>) {
        let turn = Turn::new(energy / MASS_ELECTRON_EV, mu);
        let draws = if self.points.is_empty() { 0 } else { MAX_DRAWS };
        for _ in 0..draws {
            let (momentum, shell) = self.draw(rng);
            if momentum >= turn.momentum_without_loss {
                continue;
            }
            let kept = turn.energy_kept(momentum);
            if (1.0 - kept) * energy < shell.binding_energy {
                continue;
            }
            if rng.random::<f64>() * (1.0 + 2.0 * momentum.max(0.0)) < turn.at_rest * kept {
                return (kept * energy, Some(shell));
            }
        }
        (energy / turn.at_rest, None)
    }

    /// A momentum from `K`, and the subshell it is of.
    #[inline]
    fn draw<R: rand::Rng + ?Sized>(&self, rng: &mut R) -> (f64, ComptonShell) {
        let bin = self.bins.pick(rng.random());
        let (low, high) = (self.points[bin], self.points[bin + 1]);
        // Across a straight line, by the square of the density.
        let t = rng.random::<f64>();
        let density = (1.0 - t) * low.density * low.density + t * high.density * high.density;
        let across = t * (low.density + high.density) / (low.density + density.sqrt());
        (
            low.momentum + across * (high.momentum - low.momentum),
            self.shells[low.shell as usize],
        )
    }

    /// The subshells, in the order of the profiles.
    pub fn shells(&self) -> &[ComptonShell] {
        &self.shells
    }

    /// The points of `K`, those of each subshell together.
    pub fn points(&self) -> &[MomentumPoint] {
        &self.points
    }

    /// What picks a bin, by its share of `K`.
    pub fn bins(&self) -> &AliasTable {
        &self.bins
    }
}

/// A photon of `a` electron masses turned through the cosine `mu`.
struct Turn {
    mu: f64,
    /// `f`. An electron at rest would leave the photon `1 / f` of its energy.
    at_rest: f64,
    /// `1 - 2 f mu + f^2` and `1 - mu^2`, for the root in [`Self::energy_kept`].
    spread: [f64; 2],
    /// The momentum of an electron that would leave the photon all of its energy.
    momentum_without_loss: f64,
}

impl Turn {
    fn new(a: f64, mu: f64) -> Self {
        let d = 1.0 - mu;
        let at_rest = 1.0 + a * d;
        Turn {
            mu,
            at_rest,
            spread: [a * a * d * d + 2.0 * d * at_rest, d * (1.0 + mu)],
            momentum_without_loss: a * (0.5 * d).sqrt(),
        }
    }

    /// The part of its energy an electron of momentum `p` leaves the photon: the root
    /// `y` of `(f^2 - p^2) y^2 - 2 (f - p^2 mu) y + 1 - p^2 = 0` on the side of `1 / f`
    /// that `p` is on. `p` lies between -1 and [`Self::momentum_without_loss`].
    fn energy_kept(&self, p: f64) -> f64 {
        let (f, square) = (self.at_rest, p * p);
        let half = f - square * self.mu;
        // half^2 - (f^2 - p^2) (1 - p^2), without the difference of large numbers.
        let root = (square * (self.spread[0] - square * self.spread[1]))
            .max(0.0)
            .sqrt();
        // The same root in the form that does not subtract.
        if p <= 0.0 {
            (1.0 - square) / (half + root)
        } else if half >= 0.0 {
            (half + root) / (f * f - square)
        } else {
            (1.0 - square) / (half - root)
        }
    }
}

/// Whether a profile can be sampled, and what is wrong with it if not.
fn check(profile: &ComptonProfile) -> Result<(), String> {
    let (pz, j) = (&profile.pz, &profile.j);
    if pz.len() < 2 || pz.len() != j.len() {
        let (momenta, values) = (pz.len(), j.len());
        return Err(format!("{momenta} momenta with {values} values"));
    }
    if pz[0] != 0.0 || !pz.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err("the momenta do not rise from 0".into());
    }
    let sum: f64 = j.iter().sum();
    if !j.iter().all(|&j| j >= 0.0) || !(sum > 0.0 && sum.is_finite()) {
        return Err("the values are not those of a density".into());
    }
    let (electrons, bound_by) = (profile.shell.electrons, profile.shell.binding_energy);
    if electrons > 0.0 && electrons.is_finite() && bound_by >= 0.0 {
        Ok(())
    } else {
        Err(format!("{electrons} electrons bound by {bound_by} eV"))
    }
}

/// The points of one subshell, from an electron that would leave the photon none of its
/// energy (`p = -1`) to the fastest tabulated.
fn push_points(profile: &ComptonProfile, shell: u32, points: &mut Vec<MomentumPoint>) {
    let (pz, j) = (&profile.pz, &profile.j);
    let bins = pz.windows(2).zip(j.windows(2));
    let half: f64 = bins
        .map(|(pz, j)| 0.5 * (j[0] + j[1]) * (pz[1] - pz[0]))
        .sum();
    let scale = 0.5 * profile.shell.electrons / half * FINE_STRUCTURE;
    let mut push = |momentum: f64, j: f64| {
        points.push(MomentumPoint {
            momentum,
            density: scale * j * (1.0 + 2.0 * momentum.max(0.0)),
            shell,
        });
    };
    let within = pz.partition_point(|&pz| pz < FINE_STRUCTURE);
    if within < pz.len() {
        let (low, high) = (within - 1, within);
        let across = (FINE_STRUCTURE - pz[low]) / (pz[high] - pz[low]);
        push(-1.0, j[low] + across * (j[high] - j[low]));
    }
    for i in (1..within).rev() {
        push(-pz[i] / FINE_STRUCTURE, j[i]);
    }
    for (pz, j) in pz.iter().zip(j) {
        push(pz / FINE_STRUCTURE, *j);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    /// An inner subshell of two electrons and an outer one of eight, with the profiles
    /// of electrons bound by a point charge, which are `(1 + (pz / width)^2)^-3`.
    fn atom() -> Vec<ComptonProfile> {
        let subshell = |electrons, binding_energy, width: f64, vacancy| {
            let pz: Vec<f64> = (0..=120).map(|i| width * 0.1 * f64::from(i)).collect();
            let j = |pz: &f64| (1.0 + (pz / width).powi(2)).powi(-3);
            ComptonProfile {
                shell: ComptonShell {
                    electrons,
                    binding_energy,
                    vacancy: Some(vacancy),
                },
                j: pz.iter().map(j).collect(),
                pz,
            }
        };
        vec![subshell(2.0, 7.1e3, 25.0, 0), subshell(8.0, 20.0, 1.5, 1)]
    }

    /// The momentum that leaves a photon the part `kept` of its energy, from the
    /// conservation of energy and momentum.
    fn momentum(a: f64, mu: f64, kept: f64) -> f64 {
        let loss = ((1.0 - kept).powi(2) + 2.0 * kept * (1.0 - mu)).sqrt();
        ((1.0 + a * (1.0 - mu)) * kept - 1.0) / loss
    }

    /// The energy kept is the one the momentum was worked out from, from a hundredth of
    /// the photon's to all of it.
    #[test]
    fn energy_kept_undoes_the_kinematics() {
        for a in [1e-3, 0.02, 0.2, 1.0, 6.0, 40.0, 200.0] {
            for mu in [-1.0, -0.6, 0.0, 0.4, 0.9, 0.99, 0.9999] {
                let turn = Turn::new(a, mu);
                let all_kept = momentum(a, mu, 1.0) / turn.momentum_without_loss;
                assert!((all_kept - 1.0).abs() < 1e-8, "a {a} mu {mu}: {all_kept}");
                assert_eq!(turn.energy_kept(0.0), 1.0 / turn.at_rest);
                for kept in (1..100).map(|i| f64::from(i) * 0.01) {
                    let found = turn.energy_kept(momentum(a, mu, kept));
                    assert!(
                        (found - kept).abs() < 1e-9,
                        "a {a} mu {mu}: {found}, not {kept}"
                    );
                }
            }
        }
    }

    /// Momenta and subshells are drawn by the electrons and their profiles: the shares of
    /// each subshell on either side of a few momenta, against sums over its table.
    #[test]
    fn draws_follow_the_profiles() {
        let atom = atom();
        let table = ComptonElectrons::new(&atom).unwrap();
        let mut rng = StdRng::seed_from_u64(7);
        const N: usize = 400_000;
        let draws: Vec<_> = (0..N).map(|_| table.draw(&mut rng)).collect();
        let weight = |shell: usize, below: f64| -> f64 {
            let pairs = table.points.windows(2);
            pairs
                .filter(|p| p[0].shell == p[1].shell && p[0].shell as usize == shell)
                .map(|p| {
                    let width = p[1].momentum - p[0].momentum;
                    let part = ((below - p[0].momentum) / width).clamp(0.0, 1.0);
                    let end = p[0].density + part * (p[1].density - p[0].density);
                    0.5 * (p[0].density + end) * part * width
                })
                .sum()
        };
        let all = weight(0, 9.0) + weight(1, 9.0);
        for shell in 0..2 {
            for below in [-0.3, -0.1, -0.02, -0.003, 0.0, 0.007, 0.05, 0.2, 9.0] {
                let counted = draws
                    .iter()
                    .filter(|(p, s)| s.vacancy == Some(shell) && *p < below)
                    .count() as f64;
                let expected = weight(shell, below) / all * N as f64;
                let z = (counted - expected) / expected.max(1.0).sqrt();
                assert!(
                    z.abs() < 4.5,
                    "{shell} below {below}: {counted}, {expected}"
                );
            }
        }
        // Without the factor that favours the momenta against the photon, each subshell
        // has its electrons.
        let electrons: f64 = table
            .points
            .windows(2)
            .filter(|p| p[0].shell == 0 && p[1].shell == 0 && p[1].momentum <= 0.0)
            .map(|p| 0.5 * (p[0].density + p[1].density) * (p[1].momentum - p[0].momentum))
            .sum();
        assert!(
            (electrons - 1.0).abs() < 1e-4,
            "{electrons} of 1 on one side"
        );
    }

    /// The energies left to photons, and the subshells that lost the electron, have the
    /// shares that summing the cross section over the momenta gives.
    #[test]
    fn scatters_follow_the_cross_section() {
        let atom = atom();
        let table = ComptonElectrons::new(&atom).unwrap();
        let mut rng = StdRng::seed_from_u64(11);
        const N: usize = 200_000;
        const BINS: usize = 50;
        for energy in [5.0e3, 1.2e4, 6.0e4, 5.0e5, 6.0e6] {
            for mu in [0.9, 0.3, -0.8] {
                let turn = Turn::new(energy / MASS_ELECTRON_EV, mu);
                // By subshell and energy kept.
                let mut expected = vec![0.0; 2 * BINS];
                for pair in table.points.windows(2).filter(|p| p[0].shell == p[1].shell) {
                    let shell = pair[0].shell as usize;
                    const STEPS: u32 = 400;
                    for step in 0..STEPS {
                        let t = (f64::from(step) + 0.5) / f64::from(STEPS);
                        let p = pair[0].momentum + t * (pair[1].momentum - pair[0].momentum);
                        if p >= turn.momentum_without_loss {
                            break;
                        }
                        let kept = turn.energy_kept(p);
                        if (1.0 - kept) * energy >= atom[shell].shell.binding_energy {
                            let density = pair[0].density + t * (pair[1].density - pair[0].density);
                            let profile = density / (1.0 + 2.0 * p.max(0.0));
                            expected[shell * BINS + (kept * BINS as f64) as usize] +=
                                profile * kept * (pair[1].momentum - pair[0].momentum);
                        }
                    }
                }
                let scale = N as f64 / expected.iter().sum::<f64>();
                let mut counted = vec![0.0; 2 * BINS];
                for _ in 0..N {
                    let (left, shell) = table.scatter(energy, mu, &mut rng);
                    let shell = shell.expect("an electron within reach");
                    assert!(energy - left >= shell.binding_energy * (1.0 - 1e-9));
                    let bin = (left / energy * BINS as f64) as usize;
                    counted[shell.vacancy.unwrap() * BINS + bin] += 1.0;
                }
                let (mut chi2, mut used) = (0.0, 0.0);
                for (expected, counted) in expected.iter().zip(&counted) {
                    let expected = expected * scale;
                    if expected > 20.0 {
                        chi2 += (counted - expected).powi(2) / expected;
                        used += 1.0;
                    } else {
                        assert!(*counted < 60.0, "{counted} where {expected} are expected");
                    }
                }
                let z = (chi2 - used) / (2.0_f64 * used).sqrt();
                assert!(z < 4.5, "{energy} eV, mu {mu}: chi2 {chi2} of {used} bins");
            }
        }
    }

    /// A photon that cannot free any electron, and one of an element without profiles,
    /// scatter as off an electron at rest, which leaves no vacancy.
    #[test]
    fn without_an_electron_in_reach_it_is_at_rest() {
        let mut rng = StdRng::seed_from_u64(3);
        let table = ComptonElectrons::new(&atom()).unwrap();
        for (table, energy) in [(&table, 15.0), (&ComptonElectrons::default(), 1.0e6)] {
            let (left, shell) = table.scatter(energy, -0.5, &mut rng);
            let at_rest = energy / (1.0 + energy / MASS_ELECTRON_EV * 1.5);
            assert!((left / at_rest - 1.0).abs() < 1e-12, "{left} {at_rest}");
            assert_eq!(shell, None);
        }
    }

    #[test]
    fn what_is_no_profile_is_refused() {
        let good = atom().swap_remove(0);
        assert!(ComptonElectrons::new(std::slice::from_ref(&good)).is_ok());
        let broken: [fn(&mut ComptonProfile); 8] = [
            |p| p.pz.truncate(1),
            |p| p.j.truncate(5),
            |p| p.pz[0] = 0.1,
            |p| p.pz[4] = p.pz[3],
            |p| p.j[2] = f64::NAN,
            |p| p.j[2] = -1.0,
            |p| p.j.fill(0.0),
            |p| p.shell.electrons = 0.0,
        ];
        for (i, damage) in broken.into_iter().enumerate() {
            let mut profile = good.clone();
            damage(&mut profile);
            assert!(ComptonElectrons::new(&[profile]).is_err(), "case {i}");
        }
    }
}
