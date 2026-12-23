//! Reaction-product yield (multiplicity) as a function of energy.

use serde::{Deserialize, Serialize};

/// Yield (multiplicity) of reaction product as function of energy
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum Yield {
    #[serde(rename = "Polynomial")]
    Polynomial { coefficients: Vec<f64> },
    #[serde(rename = "Tabulated")]
    Tabulated { x: Vec<f64>, y: Vec<f64> },
    #[serde(rename = "Tabulated1D")]
    Tabulated1D {
        x: Vec<f64>,
        y: Vec<f64>,
        breakpoints: Option<Vec<usize>>,
        interpolation: Option<Vec<u32>>,
    },
}

/// `y` interpolated linearly on `x` at `energy`, held flat off the ends, and
/// 1 for an empty table or a NaN energy.
///
/// The interval is found by bisection, and it is the one a scan from the left
/// finds, the first `[x_i, x_{i+1}]` holding `energy`: a discontinuity (two
/// equal abscissae) takes its left value at its own energy. A scan was what
/// this did, and a photon line's yield runs to hundreds of points, read at
/// every collision that makes photons and at every grid point when a nuclide
/// builds its heating-local row.
fn interpolate(x: &[f64], y: &[f64], energy: f64) -> f64 {
    if x.is_empty() || y.is_empty() {
        return 1.0;
    }
    if energy <= x[0] {
        return y[0];
    }
    if energy >= x[x.len() - 1] {
        return y[y.len() - 1];
    }
    // `energy` is strictly inside the table here, so the first abscissa at
    // or above it has one below it. Not for a NaN, which compares with
    // nothing, nor for a table out of order.
    let j = x.partition_point(|&v| v < energy);
    if j == 0 || j >= x.len() {
        return 1.0;
    }
    let i = j - 1;
    let f = (energy - x[i]) / (x[i + 1] - x[i]);
    y[i] + f * (y[i + 1] - y[i])
}

impl Yield {
    /// Evaluate yield at given energy
    pub fn evaluate(&self, energy: f64) -> f64 {
        match self {
            Yield::Polynomial { coefficients } => {
                if coefficients.is_empty() {
                    return 1.0;
                }
                coefficients
                    .iter()
                    .enumerate()
                    .fold(0.0, |acc, (i, &coeff)| acc + coeff * energy.powi(i as i32))
            }
            Yield::Tabulated { x, y } | Yield::Tabulated1D { x, y, .. } => {
                interpolate(x, y, energy)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The scan the bisection replaced.
    fn scan(x: &[f64], y: &[f64], energy: f64) -> f64 {
        if energy <= x[0] {
            return y[0];
        }
        if energy >= x[x.len() - 1] {
            return y[y.len() - 1];
        }
        for i in 0..x.len() - 1 {
            if energy >= x[i] && energy <= x[i + 1] {
                let f = (energy - x[i]) / (x[i + 1] - x[i]);
                return y[i] + f * (y[i + 1] - y[i]);
            }
        }
        1.0
    }

    #[test]
    fn bisection_finds_the_interval_the_scan_found() {
        // A discontinuity at 2 and at 5, and a run of equal values.
        let x = vec![1.0, 2.0, 2.0, 3.0, 5.0, 5.0, 5.0, 8.0, 13.0];
        let y = vec![0.1, 0.4, 0.9, 0.7, 0.2, 0.6, 0.3, 0.3, 1.5];
        let table = Yield::Tabulated1D {
            x: x.clone(),
            y: y.clone(),
            breakpoints: None,
            interpolation: None,
        };
        let mut energies: Vec<f64> = x.clone();
        energies.extend((0..=1400).map(|k| 0.01 * k as f64));
        energies.extend([f64::NEG_INFINITY, f64::INFINITY]);
        for e in energies {
            assert_eq!(table.evaluate(e), scan(&x, &y, e), "at {e}");
        }
        assert_eq!(table.evaluate(2.0), 0.4, "a step takes its left value");
        assert_eq!(table.evaluate(f64::NAN), 1.0);
        let plain = Yield::Tabulated { x, y };
        assert_eq!(plain.evaluate(4.0), scan(&[3.0, 5.0], &[0.7, 0.2], 4.0));
    }
}
