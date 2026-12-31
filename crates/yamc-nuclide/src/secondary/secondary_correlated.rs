use super::tables::{Bracket, Table};
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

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
        crate::reaction_product::tabulated::normalize_table(&mut self.p, &mut self.c);
    }

    /// Draw a value from the distribution, with one random number.
    pub fn sample<R: Rng>(&self, rng: &mut R) -> f64 {
        Table {
            x: &self.x,
            p: &self.p,
            c: &self.c,
            linear: self.interpolation == Interpolation::LinLin,
            n_lines: self.n_discrete,
        }
        .at(rng.random::<f64>())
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

    fn spectrum(&self) -> Table<'_> {
        Table {
            x: &self.e_out,
            p: &self.p,
            c: &self.c,
            linear: self.interpolation == Interpolation::LinLin,
            n_lines: self.n_discrete,
        }
    }
}

impl CorrelatedAngleEnergy {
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

        let bracket = Bracket::of(&self.energy, e_in);
        let chosen = bracket.pick(rng.random::<f64>());
        let table = &self.distributions[chosen];
        let landing = table.spectrum().at(rng.random::<f64>());
        let e_out = if landing.is_line {
            landing.x
        } else {
            bracket.on_unit_base(landing.x, chosen, |i| self.distributions[i].spectrum())
        };

        let mu = match table.angle.get(landing.nearer).or(table.angle.last()) {
            Some(angle) => angle.sample(rng),
            None => isotropic(rng.random::<f64>()),
        };
        (e_out, mu)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flat spectra on [0, 1] and [2, 5]: a quarter of the way between them the
    /// range is [0.5, 2], filled evenly whichever spectrum is drawn from.
    #[test]
    fn the_continuum_is_interpolated_on_a_unit_base() {
        let flat = |low: f64, high: f64| CorrTable {
            interpolation: Interpolation::LinLin,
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
