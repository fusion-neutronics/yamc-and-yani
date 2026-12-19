//! Properties every solve must keep, on random decay networks with and
//! without neutron reactions: atoms are conserved and none go negative, one
//! step gives what the same time in uneven pieces gives, networks that share
//! no nuclide solve the same together as alone, and the decay heat a pulse
//! leaves integrates to the energy of the decays its branchings imply.
//!
//! Decay branchings are 1, 1/2 + 1/2 or 1/2 + 1/4 + 1/4, which binary floating
//! point holds exactly, so every column of the matrix sums to zero and the
//! exact solution conserves atoms: the error a test sees is the solver's.
//! Seeds are fixed, so a failure reproduces.

use std::f64::consts::{LN_10, LN_2};

use yani::cram48_sparse;

/// Networks drawn per regime and test.
const SEEDS: u64 = 50;

/// SplitMix64, so a seed draws the same network on every platform.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uniform(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn log_uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo * (hi / lo).powf(self.uniform())
    }
}

/// The networks a test draws and the error it allows on them.
struct Regime {
    /// The shortest half-life drawn, in seconds; the longest is 1e17 s.
    shortest: f64,
    /// Neutron reactions drawn between random nuclides, at 1e-12 to 1e-4 /s,
    /// the top being a strong absorber in a 1e15 n/cm2/s flux. They run both
    /// up and down the decay order, so they close production cycles.
    reactions: usize,
    /// Step lengths, in seconds.
    steps: &'static [f64],
    /// Error allowed on a nuclide: `rel` of its own amount plus `abs` of its
    /// network's starting atoms. `abs` is also as far below zero as it may go.
    rel: f64,
    abs: f64,
}

/// Decay alone, from 8Be's 1e-17 s up, over 1 ms to 30 million years. Each
/// nuclide is then a block of its own, so its error stays relative to its own
/// amount, down to amounts of about 1e-40 of the network's atoms.
const DECAY: Regime = Regime {
    shortest: 1e-17,
    reactions: 0,
    steps: &[1e-3, 1.0, 3600.0, 3.15e7, 3.15e9, 1e15],
    rel: 1e-12,
    abs: 1e-40,
};

/// Irradiation, from 1 µs up, over 1 ms to 100 years. A production cycle is
/// one block, solved by LU and refined once, whose rounding on the longest
/// steps reaches 8e-12 of a nuclide and 1e-34 of the network's atoms.
const IRRADIATION: Regime = Regime {
    shortest: 1e-6,
    reactions: 30,
    steps: &[1e-3, 1.0, 3600.0, 3.15e7, 1.26e9, 3.15e9],
    rel: 1e-10,
    abs: 1e-33,
};

/// A matrix as triplets, and the atoms it starts from.
struct Network {
    n: usize,
    triplets: Vec<(usize, usize, f64)>,
    n0: Vec<f64>,
}

impl Network {
    /// 40 nuclides, half-lives log-uniform in `shortest..longest`. Four in five
    /// decay, the last never does, and a decay only feeds later nuclides, so
    /// decay alone closes no cycle. A quarter start empty, the rest with 1 to
    /// 1e22 atoms.
    fn draw(rng: &mut Rng, shortest: f64, longest: f64, reactions: usize) -> Self {
        let n = 40;
        let mut triplets = Vec::new();
        for i in 0..n - 1 {
            if rng.below(5) == 0 {
                continue;
            }
            let lambda = LN_2 / rng.log_uniform(shortest, longest);
            triplets.push((i, i, -lambda));
            let shares: &[f64] = match rng.below(3) {
                0 => &[1.0],
                1 => &[0.5, 0.5],
                _ => &[0.5, 0.25, 0.25],
            };
            for &share in shares {
                triplets.push((i + 1 + rng.below(n - 1 - i), i, share * lambda));
            }
        }
        for _ in 0..reactions {
            let from = rng.below(n);
            let to = (from + 1 + rng.below(n - 1)) % n;
            let rate = rng.log_uniform(1e-12, 1e-4);
            triplets.extend([(to, from, rate), (from, from, -rate)]);
        }
        let n0 = (0..n)
            .map(|_| match rng.below(4) {
                0 => 0.0,
                _ => rng.log_uniform(1.0, 1e22),
            })
            .collect();
        Self { n, triplets, n0 }
    }

    fn of(rng: &mut Rng, regime: &Regime) -> Self {
        Self::draw(rng, regime.shortest, 1e17, regime.reactions)
    }

    fn atoms(&self) -> f64 {
        self.n0.iter().sum()
    }

    fn solve(&self, n0: &[f64], dt: f64) -> Vec<f64> {
        cram48_sparse(&self.triplets, self.n, n0, dt).unwrap()
    }
}

/// Asserts every nuclide of `got` is `want`'s to within what `regime` allows
/// a network of `atoms`.
fn assert_close(want: &[f64], got: &[f64], regime: &Regime, atoms: f64, case: &str) {
    for (i, (w, g)) in want.iter().zip(got).enumerate() {
        let allowed = regime.rel * w.abs() + regime.abs * atoms;
        assert!(
            (w - g).abs() <= allowed,
            "{case}: nuclide {i} is {g:e}, not {w:e} to within {allowed:e}"
        );
    }
}

#[test]
fn atoms_are_conserved_and_none_go_negative() {
    for regime in [&DECAY, &IRRADIATION] {
        for seed in 0..SEEDS {
            let net = Network::of(&mut Rng(seed), regime);
            let atoms = net.atoms();
            for &dt in regime.steps {
                let n = net.solve(&net.n0, dt);
                let sum: f64 = n.iter().sum();
                assert!(
                    (sum - atoms).abs() <= (regime.rel + regime.abs) * atoms,
                    "seed {seed}, {dt} s: {sum:e} atoms from {atoms:e}"
                );
                let least = n.iter().copied().fold(f64::INFINITY, f64::min);
                assert!(
                    least >= -regime.abs * atoms,
                    "seed {seed}, {dt} s: a nuclide at {least:e} of {atoms:e} atoms"
                );
            }
        }
    }
}

/// exp(A t) is exp(A t1) exp(A t2) ... for any t1 + t2 + ... = t, so one step
/// must give what the same time cut at four random points gives.
#[test]
fn one_step_gives_what_uneven_pieces_of_it_give() {
    for regime in [&DECAY, &IRRADIATION] {
        for seed in 0..SEEDS {
            let mut rng = Rng(seed);
            let net = Network::of(&mut rng, regime);
            for &dt in regime.steps {
                let mut cuts: Vec<f64> = (0..4).map(|_| rng.uniform()).chain([0.0, 1.0]).collect();
                cuts.sort_by(f64::total_cmp);
                let pieces = cuts
                    .windows(2)
                    .fold(net.n0.clone(), |n, w| net.solve(&n, dt * (w[1] - w[0])));
                let case = format!("seed {seed}, {dt} s");
                assert_close(&net.solve(&net.n0, dt), &pieces, regime, net.atoms(), &case);
            }
        }
    }
}

/// Two networks and two empty pairs, one decaying as fast as 8Be and one at
/// 1e-25 /s, share no nuclide. Solved as one matrix with their nuclides
/// shuffled, each must come out as it does alone, the pairs at exactly zero.
#[test]
fn networks_that_share_no_nuclide_solve_the_same_together_as_alone() {
    for regime in [&DECAY, &IRRADIATION] {
        for seed in 0..SEEDS {
            let mut rng = Rng(seed);
            let mut parts: Vec<Network> = (0..2).map(|_| Network::of(&mut rng, regime)).collect();
            parts.extend([8.45e15, 1e-25].map(|lambda| Network {
                n: 2,
                triplets: vec![(0, 0, -lambda), (1, 0, lambda)],
                n0: vec![0.0; 2],
            }));
            let size = parts.iter().map(|p| p.n).sum();
            let mut at: Vec<usize> = (0..size).collect();
            for i in (1..size).rev() {
                at.swap(i, rng.below(i + 1));
            }
            let mut rest = &at[..];
            let places: Vec<&[usize]> = parts
                .iter()
                .map(|p| {
                    let (here, after) = rest.split_at(p.n);
                    rest = after;
                    here
                })
                .collect();
            let mut whole = Network {
                n: size,
                triplets: Vec::new(),
                n0: vec![0.0; size],
            };
            for (part, place) in parts.iter().zip(&places) {
                let moved = part
                    .triplets
                    .iter()
                    .map(|&(r, c, v)| (place[r], place[c], v));
                whole.triplets.extend(moved);
                for (&i, &atoms) in place.iter().zip(&part.n0) {
                    whole.n0[i] = atoms;
                }
            }
            for &dt in regime.steps {
                let together = whole.solve(&whole.n0, dt);
                for (part, place) in parts.iter().zip(&places) {
                    let got: Vec<f64> = place.iter().map(|&i| together[i]).collect();
                    let case = format!("seed {seed}, {dt} s, a part of {}", part.n);
                    let alone = part.solve(&part.n0, dt);
                    assert_close(&alone, &got, regime, part.atoms(), &case);
                }
            }
        }
    }
}

/// Every atom a pulse leaves decays to a stable nuclide in the end, so its
/// decay heat over all time is the energy of all those decays: nuclide j
/// decays D_j = N_j(0) + sum over its parents k of b_kj D_k times.
///
/// Steps a cooling series from 1e-16 s to 1e11 s, 20 to a decade, and
/// integrates the heat by the trapezoid rule in ln t, which converges
/// geometrically on sums of exponentials. With half-lives of 1 ms to 1e9 s,
/// under 1e-13 of the integral lies outside that span.
#[test]
fn decay_heat_after_a_pulse_integrates_to_the_energy_of_its_decays() {
    for seed in 0..SEEDS {
        let mut rng = Rng(seed);
        let net = Network::draw(&mut rng, 1e-3, 1e9, 0);
        let mut lambda = vec![0.0; net.n];
        for &(j, k, v) in &net.triplets {
            if j == k {
                lambda[k] -= v;
            }
        }
        let energy: Vec<f64> = lambda
            .iter()
            .map(|&l| {
                if l > 0.0 {
                    rng.log_uniform(1e3, 1e7)
                } else {
                    0.0
                }
            })
            .collect();
        // The triplets come in parent order and a parent comes before its
        // daughters, so each D_k is whole before it feeds a daughter.
        let mut decays = net.n0.clone();
        for &(j, k, v) in &net.triplets {
            if j != k {
                decays[j] += v / lambda[k] * decays[k];
            }
        }
        let expected: f64 = decays.iter().zip(&energy).map(|(d, e)| d * e).sum();
        let heat = |n: &[f64]| -> f64 {
            n.iter()
                .zip(&lambda)
                .zip(&energy)
                .map(|((n, l), e)| n * l * e)
                .sum()
        };
        let h = LN_10 / 20.0;
        let (mut t, mut n, mut integral) = (0.0, net.n0.clone(), 0.0);
        for k in 0..=540 {
            let next = 1e-16 * (h * k as f64).exp();
            n = net.solve(&n, next - t);
            t = next;
            integral += h * t * heat(&n);
        }
        assert!(
            (integral - expected).abs() <= 1e-11 * expected,
            "seed {seed}: {integral:e} eV of heat, not {expected:e}"
        );
    }
}
