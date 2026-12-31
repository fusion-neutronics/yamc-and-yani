//! Bound thermal scattering: the outgoing energy and lab cosine of a neutron
//! scattered by a nuclide bound in a material, from a thermal scattering
//! table (ENDF-6 manual, BNL-203218-2018, section 7; the inelastic tables as
//! NJOY's THERMR and ACER write them).
//!
//! Every sampler works on flat slices and draws through `yamc_rng::next_xi`
//! on a threaded PCG state, so the GPU kernel can call the same functions.
//! Each returns `(E', mu)` in the lab frame: a thermal law is written for the
//! bound system, so there is no target velocity and no centre-of-mass step.
//!
//! # Draw schedule
//!
//! Per sampler, in order:
//! - [`coherent_elastic`]: one draw (the Bragg edge).
//! - [`incoherent_elastic`]: one draw (the cosine).
//! - [`incoherent_inelastic`]: four draws: the outgoing energy, the incident
//!   grid point the cosine is from, the cosine, and the place around it.
//!
//! The choices above them (bound or free, which table temperature, elastic or
//! inelastic, coherent or incoherent) are drawn by the caller and documented
//! where they are made.

use yamc_rng::next_xi;

/// Coherent elastic scattering off the Bragg edges below `e_in`: an edge is
/// chosen with probability proportional to its own share of the cumulative
/// factor, and the cosine is that edge's, `mu = 1 - 2 E_k / E` (ENDF-6 eq.
/// 7.2). The energy is unchanged. `e_in` must be at or above the first edge
/// (below it the coherent cross section is zero and no caller samples it).
pub fn coherent_elastic(
    e_in: f64,
    bragg_edges: &[f64],
    factors: &[f64],
    pcg: &mut u64,
) -> (f64, f64) {
    let n = bragg_edges.partition_point(|&e| e <= e_in).max(1);
    let target = next_xi(pcg) * factors[n - 1];
    // The first edge whose cumulative factor reaches the target; an edge
    // whose factor does not increase (a zero step) is never chosen.
    let k = factors[..n].partition_point(|&f| f < target).min(n - 1);
    (e_in, 1.0 - 2.0 * bragg_edges[k] / e_in)
}

/// Incoherent elastic scattering with Debye-Waller integral `w` (1/eV): the
/// cosine has density proportional to `exp(-c (1 - mu))`, `c = 2 E W'`
/// (ENDF-6 eq. 7.4), inverted exactly. Written as
/// `1 + ln(e^(-2c) + u (1 - e^(-2c))) / c`, which neither overflows for a
/// large `c` nor loses the low-`c` limit (`mu = 2u - 1`). The energy is
/// unchanged.
pub fn incoherent_elastic(e_in: f64, w: f64, pcg: &mut u64) -> (f64, f64) {
    let u = next_xi(pcg);
    let c = 2.0 * e_in * w;
    if c < 1e-10 {
        return (e_in, 2.0 * u - 1.0);
    }
    let low = (-2.0 * c).exp();
    let mu = 1.0 + (low + u * (-(-2.0 * c).exp_m1())).ln() / c;
    (e_in, mu.clamp(-1.0, 1.0))
}

/// One incident energy's outgoing distribution, as flat slices.
#[derive(Debug, Clone, Copy)]
pub struct Outgoing<'a> {
    /// An outgoing energy, its pdf and its cdf.
    pub rows: &'a [[f64; 3]],
    /// Entry `i` of `n` is a row to start from for a share of `i / n` and more.
    /// Without entries the search starts at the first row.
    pub guide: &'a [u16],
    /// `mu[j * n_mu + k]`.
    pub mu: &'a [f32],
    pub n_mu: usize,
}

impl Outgoing<'_> {
    /// Where the distribution has the share `r` of its probability below: the
    /// outgoing energy, the row of the table it is above, and the fraction of
    /// the way to the next.
    fn at_share(&self, r: f64) -> (f64, usize, f64) {
        // From the guide's row on, to the last but one at most.
        let entry = (r * self.guide.len() as f64) as usize;
        let mut j = self.guide.get(entry).map_or(0, |&row| usize::from(row));
        while j + 2 < self.rows.len() && self.rows[j + 1][2] <= r {
            j += 1;
        }
        let ([e0, p0, c0], [e1, p1, c1]) = (self.rows[j], self.rows[j + 1]);
        let share = if c1 > c0 {
            ((r - c0) / (c1 - c0)).clamp(0.0, 1.0)
        } else {
            1.0
        };
        // The pdf is a straight line from p0 to p1, so the share up to the
        // fraction x is (p0 x + (p1 - p0) x^2 / 2) / ((p0 + p1) / 2). Solved
        // for x, in the form that needs no special case for p0 = p1.
        let root = (p0 * p0 + share * (p1 * p1 - p0 * p0)).max(0.0).sqrt();
        let x = if p0 + root > 0.0 {
            (share * (p0 + p1) / (p0 + root)).min(1.0)
        } else {
            share
        };
        (e0 + x * (e1 - e0), j, x)
    }

    /// Cosine `k` at fraction `x` of the way from row `j` to the next.
    fn cosine(&self, j: usize, x: f64, k: usize) -> f64 {
        let below = f64::from(self.mu[j * self.n_mu + k]);
        let above = f64::from(self.mu[(j + 1) * self.n_mu + k]);
        below + x * (above - below)
    }
}

/// Incoherent inelastic scattering from the tabulated continuous outgoing
/// distributions at incident energies `energy`.
///
/// **Between two incident energies**, the distributions of both are read at the
/// same share of their probability, and the outgoing energies there are
/// interpolated (the corresponding-point method of the ENDF-6 manual, section
/// 0.5.2.1). So the outgoing distribution changes gradually with the incident
/// energy, and its mean is the interpolated mean.
///
/// **The cosine.** The two distributions have nearly the same cosines there, so
/// one of them is chosen, with the weight of its energy. It gives `n_mu` equally
/// likely ones, each the mean of its share of the angular distribution. One is
/// chosen, and stands for the range halfway to its neighbours. See [`spread`].
///
/// Leaving out every second incident energy of seven tables and predicting it
/// from its neighbours gives the left-out spectrum to 0.5% or better. Above 1 eV,
/// where a spectrum is a narrow peak that moves with the incident energy, it is
/// good to 0.07%.
///
/// `outgoing(l)` returns grid point `l`'s distribution.
pub fn incoherent_inelastic<'a>(
    e_in: f64,
    energy: &[f64],
    outgoing: impl Fn(usize) -> Outgoing<'a>,
    pcg: &mut u64,
) -> (f64, f64) {
    // The grid points around e_in, and the fraction of the way between them.
    let last = energy.len() - 1;
    let above = energy.partition_point(|&e| e <= e_in).clamp(1, last.max(1));
    let below = above - 1;
    let above = above.min(last);
    let f = if above > below {
        ((e_in - energy[below]) / (energy[above] - energy[below])).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let (low, high) = (outgoing(below), outgoing(above));

    let share = next_xi(pcg);
    let (e_low, j_low, x_low) = low.at_share(share);
    let (e_high, j_high, x_high) = high.at_share(share);

    let (from, j, x) = if next_xi(pcg) < f {
        (&high, j_high, x_high)
    } else {
        (&low, j_low, x_low)
    };
    let k = ((next_xi(pcg) * from.n_mu as f64) as usize).min(from.n_mu - 1);
    let mu = spread(k, from.n_mu, |k| from.cosine(j, x, k), next_xi(pcg));
    (e_low + f * (e_high - e_low), mu.clamp(-1.0, 1.0))
}

/// A cosine from the range that cosine `k` of `n` equally likely ones stands
/// for, with `xi` uniform in [0, 1).
///
/// The range ends halfway to the cosines on either side, so that the ranges
/// leave no gaps. The first and the last reach as far out as they do in, within
/// [-1, 1]. A cosine is seldom in the middle of its range, so the two sides are
/// taken with the chances that keep the mean where it is: a side is as likely as
/// the other one is long.
fn spread(k: usize, n: usize, cosine: impl Fn(usize) -> f64, xi: f64) -> f64 {
    let mu = cosine(k);
    let mut down = 1.0 + mu;
    let mut up = 1.0 - mu;
    if k > 0 {
        down = 0.5 * (mu - cosine(k - 1));
        up = up.min(down);
    }
    if k + 1 < n {
        up = 0.5 * (cosine(k + 1) - mu);
        if k == 0 {
            down = down.min(up);
        }
    }
    // Below with probability up / (down + up), above with the rest.
    let place = xi * (down + up);
    if place < up {
        mu - down * (place / up)
    } else if down > 0.0 {
        mu + up * ((place - up) / down)
    } else {
        mu
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bragg_edge_gives_its_own_cosine_and_a_zero_step_is_never_chosen() {
        let edges = [1e-3, 2e-3, 3e-3];
        // The middle edge adds nothing.
        let factors = [1.0, 1.0, 3.0];
        let mut pcg = 12345u64;
        let mut counts = [0usize; 3];
        for _ in 0..30_000 {
            let (e, mu) = coherent_elastic(5e-3, &edges, &factors, &mut pcg);
            assert_eq!(e, 5e-3);
            let k = edges
                .iter()
                .position(|&ek| (mu - (1.0 - 2.0 * ek / 5e-3)).abs() < 1e-15)
                .unwrap();
            counts[k] += 1;
        }
        assert_eq!(counts[1], 0);
        let share = counts[0] as f64 / 30_000.0;
        assert!((share - 1.0 / 3.0).abs() < 0.01, "{share}");
        // Below the second edge only the first can scatter.
        let (_, mu) = coherent_elastic(1.5e-3, &edges, &factors, &mut pcg);
        assert_eq!(mu, 1.0 - 2.0 * 1e-3 / 1.5e-3);
    }

    /// Chi-squared of the sampled cosines against the closed-form cdf.
    #[test]
    fn incoherent_elastic_cosines_follow_the_debye_waller_density() {
        for &(e, w) in &[(0.01, 10.0), (0.1, 2.0), (2.0, 1.0), (1e-6, 1.0)] {
            let c: f64 = 2.0 * e * w;
            let cdf = |mu: f64| {
                if c < 1e-10 {
                    (mu + 1.0) / 2.0
                } else {
                    ((c * (mu - 1.0)).exp() - (-2.0 * c).exp()) / -(-2.0 * c).exp_m1()
                }
            };
            let bins = 20;
            let n = 200_000;
            let mut counts = vec![0usize; bins];
            let mut pcg = 99u64;
            for _ in 0..n {
                let (_, mu) = incoherent_elastic(e, w, &mut pcg);
                assert!((-1.0..=1.0).contains(&mu));
                counts[(((mu + 1.0) / 2.0 * bins as f64) as usize).min(bins - 1)] += 1;
            }
            let mut chi2 = 0.0;
            let mut used = 0;
            for (b, &obs) in counts.iter().enumerate() {
                let lo = -1.0 + 2.0 * b as f64 / bins as f64;
                let hi = lo + 2.0 / bins as f64;
                let exp = n as f64 * (cdf(hi) - cdf(lo));
                if exp > 5.0 {
                    chi2 += (obs as f64 - exp).powi(2) / exp;
                    used += 1;
                }
            }
            // A generous bound: about 3.5 sigma for the bins used.
            let dof = (used - 1) as f64;
            assert!(
                chi2 < dof + 3.5 * (2.0 * dof).sqrt(),
                "E={e} W={w}: chi2 {chi2} over {dof}"
            );
        }
    }

    #[test]
    fn a_large_debye_waller_exponent_neither_overflows_nor_leaves_forward_scattering() {
        // c = 2 E W' = 500: exp(2c) overflows a float, the stable form does not.
        let mut pcg = 5u64;
        let n = 100_000;
        let mean: f64 = (0..n)
            .map(|_| incoherent_elastic(5.0, 50.0, &mut pcg).1)
            .sum::<f64>()
            / n as f64;
        // The mean cosine of exp(-c(1 - mu)) on [-1, 1] is 1 - 1/c for large c.
        assert!((mean - (1.0 - 1.0 / 500.0)).abs() < 1e-4, "{mean}");
    }

    /// Incident energies, and the rows and the cosines of each.
    type Table = (Vec<f64>, Vec<Vec<[f64; 3]>>, Vec<Vec<f32>>);

    fn table() -> Table {
        // Two incident energies, flat pdf on [0, 2E] (cdf linear), 4 cosines.
        let energy = vec![0.01, 0.02];
        let mut rows = Vec::new();
        let mut mu = Vec::new();
        for &e in &energy {
            let p = 0.5 / e;
            rows.push(vec![[0.0, p, 0.0], [e, p, 0.5], [2.0 * e, p, 1.0]]);
            mu.push([-0.75f32, -0.25, 0.25, 0.75].repeat(3));
        }
        (energy, rows, mu)
    }

    fn sampled(e_in: f64, table: &Table, n: usize) -> Vec<(f64, f64)> {
        let (energy, rows, mu) = table;
        let get = |l: usize| Outgoing {
            rows: &rows[l],
            guide: &[],
            mu: &mu[l],
            n_mu: 4,
        };
        let mut pcg = 7u64;
        (0..n)
            .map(|_| incoherent_inelastic(e_in, energy, get, &mut pcg))
            .collect()
    }

    fn mean(values: impl Iterator<Item = f64>, n: usize) -> f64 {
        values.sum::<f64>() / n as f64
    }

    /// Both grid points are flat on `[0, 2 E]`, and so is everything between
    /// them: the outgoing energy is uniform on `[0, 2 e_in]`.
    #[test]
    fn between_grid_points_the_spectrum_stretches_with_the_incident_energy() {
        let n = 200_000;
        for e_in in [0.01, 0.013, 0.0175, 0.02] {
            let mut shares: Vec<f64> = sampled(e_in, &table(), n)
                .iter()
                .map(|(e, mu)| {
                    assert!((-1.0..=1.0).contains(mu));
                    e / (2.0 * e_in)
                })
                .collect();
            shares.sort_by(f64::total_cmp);
            // The largest distance from a uniform distribution's cdf.
            let off = shares
                .iter()
                .enumerate()
                .map(|(i, s)| (s - (i as f64 + 0.5) / n as f64).abs())
                .fold(0.0, f64::max);
            assert!(off < 1.7 / (n as f64).sqrt(), "{e_in}: {off}");
        }
    }

    /// The cosines at one grid point are 0.9 and at the other symmetric, so the
    /// mean cosine is `0.9 f`.
    #[test]
    fn the_cosines_are_interpolated_between_grid_points() {
        let mut table = table();
        table.2[1] = vec![0.9f32; 12];
        let n = 200_000;
        for (e_in, f) in [(0.01, 0.0), (0.0175, 0.75), (0.02, 1.0)] {
            let mu = mean(sampled(e_in, &table, n).iter().map(|s| s.1), n);
            assert!((mu - 0.9 * f).abs() < 0.005, "{e_in}: {mu}");
        }
    }

    /// A pdf that rises, is flat, has an empty stretch and falls: the share of
    /// the probability below the energy returned is the one asked for.
    #[test]
    fn the_energy_at_a_share_of_the_probability_inverts_the_table() {
        let rows = [
            [0.0, 0.0, 0.0],
            [1.0, 0.4, 0.2],
            [2.0, 0.4, 0.6],
            [3.0, 0.0, 0.8],
            [5.0, 0.0, 0.8],
            [6.0, 0.4, 1.0],
        ];
        let mu = [0.0f32; 6];
        // Two of the guides `OutgoingDistribution::new` could make.
        let guides: [&[u16]; 3] = [&[], &[0, 1], &[0, 1, 1, 2]];
        let d = |guide| Outgoing {
            rows: &rows,
            guide,
            mu: &mu,
            n_mu: 1,
        };
        for i in 0..1000 {
            let r = (i as f64 + 0.5) / 1000.0;
            let (e, j, x) = d(guides[0]).at_share(r);
            for guide in guides {
                assert_eq!(d(guide).at_share(r), (e, j, x));
            }
            assert!(!(3.0 < e && e < 5.0), "{e} has no probability");
            let ([e0, p0, c0], [e1, p1, _]) = (rows[j], rows[j + 1]);
            let width = e1 - e0;
            let p = p0 + x * (p1 - p0);
            let below = c0 + 0.5 * (p0 + p) * x * width;
            assert!((below - r).abs() < 1e-14, "{r}: {e} has {below} below it");
            assert!((e - (e0 + x * width)).abs() < 1e-14);
        }
        assert_eq!(d(guides[0]).at_share(1.0).0, 6.0);
    }

    /// Each cosine keeps its mean, and the ranges of neighbours meet.
    #[test]
    fn spreading_the_cosines_keeps_their_means_and_leaves_no_gaps() {
        for cosines in [
            vec![-0.95, -0.2, 0.0, 0.7, 0.99],
            vec![0.97, 0.98, 0.995, 0.999],
            vec![-0.5, 0.8],
            vec![0.3],
        ] {
            let n = cosines.len();
            let draws = 20_000;
            let mut end: Option<f64> = None;
            for k in 0..n {
                let at = |xi| spread(k, n, |i| cosines[i], xi);
                let all: Vec<f64> = (0..draws)
                    .map(|i| at((i as f64 + 0.5) / draws as f64))
                    .collect();
                assert!(all.iter().all(|mu| (-1.0..=1.0).contains(mu)));
                let middle = mean(all.iter().copied(), draws);
                assert!((middle - cosines[k]).abs() < 5e-5, "{middle}");
                let (low, high) = all
                    .iter()
                    .fold((1.0, -1.0), |(a, b): (f64, f64), &m| (a.min(m), b.max(m)));
                if let Some(end) = end {
                    assert!((low - end).abs() < 1e-3, "a gap from {end} to {low}");
                }
                end = Some(high);
            }
        }
    }
}
