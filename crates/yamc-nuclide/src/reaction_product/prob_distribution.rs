//! Tabulated outgoing-energy probability distribution (with discrete-line support).

use super::TabulatedInterp;
use crate::tables::Table;
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

/// Tabulated probability distribution for outgoing energy
/// Includes CDF values directly from the Arrow data for accurate sampling
/// Supports n_discrete for distributions with discrete energy lines at the beginning
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum TabulatedProbability {
    #[serde(rename = "Tabulated")]
    Tabulated {
        x: Vec<f64>, // Outgoing energy values
        p: Vec<f64>, // PDF values
        #[serde(default)]
        c: Vec<f64>, // CDF values (from the Arrow data for accuracy)
        #[serde(default)]
        interp: TabulatedInterp, // Per-bin interpolation (histogram or lin-lin)
        /// Number of discrete energy lines at the beginning of the distribution.
        /// The first n_discrete entries are discrete lines (delta functions).
        /// Discrete lines precede the continuous portion in the CDF
        #[serde(default)]
        n_discrete: usize,
    },
}

impl TabulatedProbability {
    /// Normalize the PDF and CDF by the integral (last CDF value).
    /// Ensures the PDF integrates to 1 and the CDF ends at 1.
    /// Must be called after loading from the Arrow data to ensure proper sampling.
    pub fn normalize(&mut self) {
        match self {
            TabulatedProbability::Tabulated { p, c, .. } => {
                super::tabulated::normalize_table(p, c);
            }
        }
    }

    /// The distribution as [`Table`], which draws from it.
    pub fn table(&self) -> Table<'_> {
        let TabulatedProbability::Tabulated {
            x,
            p,
            c,
            interp,
            n_discrete,
        } = self;
        Table {
            x,
            p,
            c,
            linear: *interp == TabulatedInterp::LinLin,
            n_lines: *n_discrete,
        }
    }

    /// Draw an outgoing energy, with one random number.
    pub fn sample<R: Rng>(&self, rng: &mut R) -> f64 {
        self.table().at(rng.random::<f64>()).x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;

    /// Two lines ahead of a lin-lin continuum: a draw is one of the lines
    /// exactly, or lies in the continuum, never between.
    #[test]
    fn a_line_is_drawn_at_its_own_energy() {
        let mut spectrum = TabulatedProbability::Tabulated {
            x: vec![5.0, 7.0, 1.0, 2.0],
            p: vec![0.6, 0.6, 0.8, 0.8],
            c: vec![0.6, 1.2, 1.2, 2.0],
            interp: TabulatedInterp::LinLin,
            n_discrete: 2,
        };
        spectrum.normalize();
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let n = 20_000;
        let draws: Vec<f64> = (0..n).map(|_| spectrum.sample(&mut rng)).collect();
        let share =
            |f: &dyn Fn(f64) -> bool| draws.iter().filter(|&&e| f(e)).count() as f64 / n as f64;
        assert!((share(&|e| e == 5.0) - 0.3).abs() < 0.015);
        assert!((share(&|e| e == 7.0) - 0.3).abs() < 0.015);
        let continuum = share(&|e| (1.0..=2.0).contains(&e));
        assert!((continuum - 0.4).abs() < 0.015, "{continuum}");
        assert!(draws
            .iter()
            .all(|e| *e == 5.0 || *e == 7.0 || (1.0..=2.0).contains(e)));
    }
}
