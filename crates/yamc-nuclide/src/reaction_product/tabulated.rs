//! Tabular probability distributions: `Tabulated` (x/PDF/CDF with histogram or
//! lin-lin interpolation) and the `Tabulated1D` interpolation table.

use crate::tables::Table;
use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

// ============================================================================
// SHARED TYPES
// ============================================================================

/// Interpolation type for tabular distributions
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum TabulatedInterp {
    #[default]
    Histogram,
    LinLin,
}

/// Tabulated probability distribution with x, p (PDF), and c (CDF) values
/// Matches the Tabular distribution structure
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tabulated {
    pub x: Vec<f64>, // x values (e.g., mu for angle, energy for energy)
    pub p: Vec<f64>, // PDF values
    #[serde(default)]
    pub c: Vec<f64>, // CDF values (from the Arrow data)
    #[serde(default)]
    pub interp: TabulatedInterp, // Interpolation type
}

impl Tabulated {
    /// Whether this is an even density of the cosine over `[-1, 1]`.
    pub fn is_uniform_cosine(&self) -> bool {
        let n = self.x.len();
        if n < 2 || self.p.len() != n {
            return false;
        }
        if (self.x[0] + 1.0).abs() > 1e-9 || (self.x[n - 1] - 1.0).abs() > 1e-9 {
            return false;
        }
        // A histogram's last value is not used.
        let used = match self.interp {
            TabulatedInterp::Histogram => &self.p[..n - 1],
            TabulatedInterp::LinLin => &self.p[..],
        };
        let first = used[0];
        first > 0.0 && used.iter().all(|&p| (p - first).abs() <= 1e-6 * first)
    }

    /// Normalize the PDF and CDF by the integral (last CDF value).
    /// Ensures the PDF integrates to 1 and the CDF ends at 1.
    /// Must be called after loading from the Arrow data to ensure proper sampling.
    pub fn normalize(&mut self) {
        normalize_table(&mut self.p, &mut self.c);
    }

    /// The distribution as [`Table`], which draws from it.
    pub fn table(&self) -> Table<'_> {
        Table {
            x: &self.x,
            p: &self.p,
            c: &self.c,
            linear: self.interp == TabulatedInterp::LinLin,
            n_lines: 0,
        }
    }

    /// Draw a value, with one random number. 0 when the table is empty.
    pub fn sample<R: Rng>(&self, rng: &mut R) -> f64 {
        if self.x.is_empty() {
            return 0.0;
        }
        self.table().at(rng.random::<f64>()).x
    }
}

/// 1D tabulated function
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Tabulated1D {
    #[serde(rename = "Tabulated1D")]
    Tabulated1D {
        x: Vec<f64>,
        y: Vec<f64>,
        breakpoints: Vec<i32>,
        interpolation: Vec<i32>,
    },
}

impl Tabulated1D {
    pub fn evaluate(&self, energy: f64) -> f64 {
        match self {
            Tabulated1D::Tabulated1D {
                x,
                y,
                breakpoints,
                interpolation,
            } => {
                if x.is_empty() || y.is_empty() {
                    return 0.0;
                }

                if energy <= x[0] {
                    return y[0];
                }
                if energy >= x[x.len() - 1] {
                    return y[y.len() - 1];
                }

                let i = x
                    .binary_search_by(|&val| val.partial_cmp(&energy).unwrap())
                    .unwrap_or_else(|i| i.saturating_sub(1));

                if i >= x.len() - 1 {
                    return y[y.len() - 1];
                }

                // Determine interpolation scheme from breakpoints
                let mut interp = interpolation.first().copied().unwrap_or(2);
                if !breakpoints.is_empty() && !interpolation.is_empty() {
                    let n_regions = breakpoints.len().min(interpolation.len());
                    for j in 0..n_regions {
                        let bp = breakpoints[j];
                        let bp0 = if bp > 0 { (bp - 1) as usize } else { 0 };
                        if i < bp0 {
                            interp = interpolation[j];
                            break;
                        }
                    }
                }

                let x0 = x[i];
                let x1 = x[i + 1];
                let y0 = y[i];
                let y1 = y[i + 1];

                match interp {
                    1 => y0, // histogram
                    3 => {
                        // lin-log
                        if x0 > 0.0 && x1 > 0.0 {
                            let r = (energy / x0).ln() / (x1 / x0).ln();
                            y0 + r * (y1 - y0)
                        } else {
                            let r = (energy - x0) / (x1 - x0);
                            y0 + r * (y1 - y0)
                        }
                    }
                    4 => {
                        // log-lin
                        if y0 > 0.0 && y1 > 0.0 {
                            let r = (energy - x0) / (x1 - x0);
                            y0 * (r * (y1 / y0).ln()).exp()
                        } else {
                            let r = (energy - x0) / (x1 - x0);
                            y0 + r * (y1 - y0)
                        }
                    }
                    5 => {
                        // log-log
                        if x0 > 0.0 && x1 > 0.0 && y0 > 0.0 && y1 > 0.0 {
                            let r = (energy / x0).ln() / (x1 / x0).ln();
                            y0 * (r * (y1 / y0).ln()).exp()
                        } else {
                            let r = (energy - x0) / (x1 - x0);
                            y0 + r * (y1 - y0)
                        }
                    }
                    _ => {
                        // lin-lin (default)
                        let r = (energy - x0) / (x1 - x0);
                        y0 + r * (y1 - y0)
                    }
                }
            }
        }
    }
}

// ----------------------------- Tests -----------------------------

/// Scale a PDF and its CDF so the CDF ends at 1. Tables that already do, or
/// that hold nothing to scale, are left alone.
pub(crate) fn normalize_table(p: &mut [f64], c: &mut [f64]) {
    let &mut [_, .., integral] = c else {
        return;
    };
    if integral <= 0.0 || (integral - 1.0).abs() < 1e-14 {
        return;
    }
    for x in p.iter_mut().chain(c) {
        *x /= integral;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tabulated_single_point_samples_that_point() {
        let t = Tabulated {
            x: vec![2.5],
            p: vec![1.0],
            c: vec![1.0],
            interp: TabulatedInterp::Histogram,
        };
        let mut rng = rand::rng();
        assert_eq!(t.sample(&mut rng), 2.5);
    }
}
