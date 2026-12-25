use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

/// Where a cumulative probability lands in a tabulated distribution.
struct Landing {
    /// The value at that probability.
    x: f64,
    /// The tabulated point whose own data apply to it: the line it is, or for a
    /// value between two points the one nearer in cumulative probability.
    point: usize,
    /// Whether it is a discrete line rather than part of the continuum.
    is_line: bool,
}

/// The value at cumulative probability `xi` of a table of points `x` with
/// densities `p` and cumulative probabilities `c`.
///
/// As in an ENDF File 6 LAW=1 spectrum, the first `n_lines` points are discrete
/// lines, `c` at a line counting the line itself, and the rest is a continuum.
/// Over a continuum interval the density is constant (histogram) or linear, so
/// the probability gathered a distance `t` past its lower point is
/// `p t + s t^2 / 2` with `s` the slope of the density. The root of that is taken
/// as `2 q / (p + sqrt(p^2 + 2 s q))`, which holds for any slope, zero included,
/// and subtracts no nearly equal numbers.
fn invert_cdf(
    x: &[f64],
    p: &[f64],
    c: &[f64],
    interpolation: Interpolation,
    n_lines: usize,
    xi: f64,
) -> Landing {
    let line = |point: usize| Landing {
        x: x[point],
        point,
        is_line: true,
    };
    let hit = c[..n_lines].partition_point(|&sum| sum <= xi);
    if hit < n_lines {
        return line(hit);
    }
    // One continuum point has no width, so rounding in the lines' sum is all
    // that can bring a draw here.
    if x.len() < n_lines + 2 {
        return line(n_lines.saturating_sub(1));
    }

    let last = x.len() - 1;
    let lower = n_lines + c[n_lines + 1..last].partition_point(|&sum| sum <= xi);
    let upper = lower + 1;
    // The continuum starts from what the lines add up to.
    let start = if lower == n_lines && n_lines > 0 {
        c[n_lines - 1]
    } else {
        c[lower]
    };
    let gathered = (xi - start).max(0.0);
    let width = x[upper] - x[lower];
    let (slope, histogram) = match interpolation {
        Interpolation::Histogram => (0.0, true),
        Interpolation::LinLin if width > 0.0 => ((p[upper] - p[lower]) / width, false),
        Interpolation::LinLin => (0.0, false),
    };
    let root = (p[lower] * p[lower] + 2.0 * slope * gathered)
        .max(0.0)
        .sqrt();
    let denominator = p[lower] + root;
    let step = if denominator > 0.0 {
        (2.0 * gathered / denominator).min(width)
    } else {
        0.0
    };
    let nearer_lower = histogram || xi - start < c[upper] - xi;
    Landing {
        x: x[lower] + step,
        point: if nearer_lower { lower } else { upper },
        is_line: false,
    }
}

/// Interpolation type for tabular distributions
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Interpolation {
    Histogram,
    LinLin,
}

/// Tabular distribution for outgoing energy or angle
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Tabular {
    pub x: Vec<f64>,
    pub p: Vec<f64>,
    pub c: Vec<f64>,
    pub interpolation: Interpolation,
    pub n_discrete: usize, // Number of discrete lines (for outgoing energy)
}

impl Tabular {
    /// Normalize the PDF and CDF by the integral (last CDF value).
    /// Ensures the PDF integrates to 1 and the CDF ends at 1.
    pub fn normalize(&mut self) {
        if self.c.is_empty() || self.c.len() < 2 {
            return;
        }
        let integral = *self.c.last().unwrap();
        if integral <= 0.0 || (integral - 1.0).abs() < 1e-14 {
            return;
        }
        for p_val in &mut self.p {
            *p_val /= integral;
        }
        for c_val in &mut self.c {
            *c_val /= integral;
        }
    }

    /// Draw a value from the distribution, with one random number.
    pub fn sample<R: Rng>(&self, rng: &mut R) -> f64 {
        invert_cdf(
            &self.x,
            &self.p,
            &self.c,
            self.interpolation,
            self.n_discrete,
            rng.random::<f64>(),
        )
        .x
    }
}

/// Correlated angle-energy distribution
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrelatedAngleEnergy {
    pub energy: Vec<f64>, // incident energy grid
    pub distributions: Vec<CorrTable>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrTable {
    pub interpolation: Interpolation,
    pub n_discrete: usize,
    pub e_out: Vec<f64>,
    pub p: Vec<f64>,
    pub c: Vec<f64>,
    pub angle: Vec<Tabular>, // angular distributions for each outgoing energy
}

impl CorrTable {
    /// Normalize the PDF and CDF by the integral (last CDF value).
    /// Also normalizes all angle distributions.
    pub fn normalize(&mut self) {
        if self.c.is_empty() || self.c.len() < 2 {
            return;
        }
        let integral = *self.c.last().unwrap();
        if integral > 0.0 && (integral - 1.0).abs() >= 1e-14 {
            for p_val in &mut self.p {
                *p_val /= integral;
            }
            for c_val in &mut self.c {
                *c_val /= integral;
            }
        }
        // Normalize all angle distributions
        for ang in &mut self.angle {
            ang.normalize();
        }
    }

    /// The lowest and highest energies of the continuum, or of the lines when
    /// there is no continuum.
    fn continuum_range(&self) -> (f64, f64) {
        let first = if self.n_discrete < self.e_out.len() {
            self.n_discrete
        } else {
            0
        };
        (self.e_out[first], self.e_out[self.e_out.len() - 1])
    }
}

impl CorrelatedAngleEnergy {
    /// The tables either side of `e_in` and how far it lies from the first to
    /// the second, from 0 to 1. Outside the grid the end table applies.
    fn bracket(&self, e_in: f64) -> (usize, usize, f64) {
        let top = self.energy.len() - 1;
        let above = self.energy.partition_point(|&e| e <= e_in);
        if above == 0 {
            (0, 0, 0.0)
        } else if above > top {
            (top, top, 0.0)
        } else {
            let (e0, e1) = (self.energy[above - 1], self.energy[above]);
            (above - 1, above, (e_in - e0) / (e1 - e0))
        }
    }

    /// Draw an outgoing energy and scattering cosine for incident energy `e_in`,
    /// in the frame the data are given in.
    ///
    /// Follows ENDF-6 File 6, LAW=1, with the angular distribution tabulated at
    /// each outgoing energy. Between two incident energies the continuum is
    /// interpolated on a unit base: one of the two spectra is drawn from, chosen
    /// with probability equal to its interpolation weight, and the result keeps
    /// its fractional position in a range whose ends are interpolated linearly.
    /// Discrete lines keep their tabulated energy. The cosine comes from the
    /// angular table at the drawn energy's nearer point.
    ///
    /// Takes three random numbers: spectrum, energy, cosine.
    pub fn sample<R: Rng>(&self, e_in: f64, rng: &mut R) -> (f64, f64) {
        let isotropic = |xi: f64| 2.0 * xi - 1.0;
        if self.energy.is_empty() {
            return (e_in, isotropic(rng.random::<f64>()));
        }

        let (below, above, fraction) = self.bracket(e_in);
        let chosen = if rng.random::<f64>() < fraction {
            above
        } else {
            below
        };
        let table = &self.distributions[chosen];
        let landing = invert_cdf(
            &table.e_out,
            &table.p,
            &table.c,
            table.interpolation,
            table.n_discrete,
            rng.random::<f64>(),
        );

        let (low, high) = table.continuum_range();
        let e_out = if landing.is_line || high <= low {
            landing.x
        } else {
            let position = (landing.x - low) / (high - low);
            let (low0, high0) = self.distributions[below].continuum_range();
            let (low1, high1) = self.distributions[above].continuum_range();
            let low = low0 + fraction * (low1 - low0);
            let high = high0 + fraction * (high1 - high0);
            low + position * (high - low)
        };

        let mu = match table.angle.get(landing.point).or(table.angle.last()) {
            Some(angle) => angle.sample(rng),
            None => isotropic(rng.random::<f64>()),
        };
        (e_out, mu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LINLIN: Interpolation = Interpolation::LinLin;
    const HISTOGRAM: Interpolation = Interpolation::Histogram;

    /// A density of `2 x` on [0, 1] has cumulative probability `x^2`.
    #[test]
    fn a_linear_density_inverts_to_the_square_root() {
        for xi in [0.0, 1e-12, 0.1, 0.5, 0.9, 0.999_999] {
            let x = invert_cdf(&[0.0, 1.0], &[0.0, 2.0], &[0.0, 1.0], LINLIN, 0, xi).x;
            assert!((x - xi.sqrt()).abs() < 1e-14, "xi {xi} gave {x}");
        }
        // Falling to zero, where `1 - x` is the square root.
        for xi in [0.0, 0.3, 0.99] {
            let x = invert_cdf(&[0.0, 1.0], &[2.0, 0.0], &[0.0, 1.0], LINLIN, 0, xi).x;
            assert!((x - (1.0 - (1.0 - xi).sqrt())).abs() < 1e-14);
        }
    }

    #[test]
    fn a_flat_density_inverts_linearly_in_both_interpolations() {
        for interpolation in [LINLIN, HISTOGRAM] {
            let at = |xi| invert_cdf(&[2.0, 6.0], &[0.25; 2], &[0.0, 1.0], interpolation, 0, xi).x;
            assert_eq!((at(0.0), at(0.25), at(0.75)), (2.0, 3.0, 5.0));
        }
    }

    /// Two lines holding 0.2 and 0.3, then a flat continuum holding the rest.
    #[test]
    fn lines_come_before_the_continuum() {
        let x = [7.0, 9.0, 1.0, 2.0];
        let p = [0.2, 0.3, 0.5, 0.5];
        let c = [0.2, 0.5, 0.5, 1.0];
        let at = |xi| invert_cdf(&x, &p, &c, LINLIN, 2, xi);
        assert_eq!((at(0.1).x, at(0.1).is_line), (7.0, true));
        assert_eq!((at(0.2).x, at(0.4).x), (9.0, 9.0));
        assert_eq!((at(0.75).x, at(0.75).is_line), (1.5, false));
        // Lines alone, with a draw that rounding leaves above their sum.
        let end = invert_cdf(&x[..2], &p[..2], &c[..2], LINLIN, 2, 0.7);
        assert_eq!((end.x, end.is_line), (9.0, true));
    }

    /// The nearer point supplies the angular table in every interval, the last
    /// one included.
    #[test]
    fn the_nearer_point_is_taken_in_every_interval() {
        let at = |xi, interpolation| {
            invert_cdf(
                &[0.0, 1.0, 2.0],
                &[0.5; 3],
                &[0.0, 0.5, 1.0],
                interpolation,
                0,
                xi,
            )
            .point
        };
        let points = [0.1, 0.4, 0.6, 0.9].map(|xi| at(xi, LINLIN));
        assert_eq!(points, [0, 1, 1, 2]);
        // A histogram interval belongs to its lower point throughout.
        let points = [0.1, 0.4, 0.6, 0.9].map(|xi| at(xi, HISTOGRAM));
        assert_eq!(points, [0, 0, 1, 1]);
    }

    /// Flat spectra on [0, 1] and [2, 5]: a quarter of the way between them the
    /// range is [0.5, 2], filled evenly whichever spectrum is drawn from.
    #[test]
    fn the_continuum_is_interpolated_on_a_unit_base() {
        let flat = |low: f64, high: f64| CorrTable {
            interpolation: LINLIN,
            n_discrete: 0,
            e_out: vec![low, high],
            p: vec![1.0 / (high - low); 2],
            c: vec![0.0, 1.0],
            angle: Vec::new(),
        };
        let law = CorrelatedAngleEnergy {
            energy: vec![10.0, 14.0],
            distributions: vec![flat(0.0, 1.0), flat(2.0, 5.0)],
        };
        let range = |e_in: f64| {
            let mut rng = seeded(7);
            let draws: Vec<f64> = (0..20_000).map(|_| law.sample(e_in, &mut rng).0).collect();
            let low = draws.iter().copied().fold(f64::INFINITY, f64::min);
            let high = draws.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            (low, high, draws.iter().sum::<f64>() / draws.len() as f64)
        };
        for (e_in, low, high) in [(11.0, 0.5, 2.0), (5.0, 0.0, 1.0), (20.0, 2.0, 5.0)] {
            let (a, b, mean) = range(e_in);
            let width = high - low;
            assert!(a >= low && a < low + 0.001 * width, "low end {a} at {e_in}");
            assert!(
                b <= high && b > high - 0.001 * width,
                "high end {b} at {e_in}"
            );
            assert!((mean - 0.5 * (low + high)).abs() < 0.01 * width);
        }
    }

    fn seeded(seed: u64) -> rand::rngs::StdRng {
        rand::SeedableRng::seed_from_u64(seed)
    }
}
