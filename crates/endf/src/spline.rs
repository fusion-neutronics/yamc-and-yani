//! Not-a-knot cubic spline interpolation.
//!
//! The Seltzer-Berger bremsstrahlung cross sections are tabulated on 57
//! electron energies and resampled onto a 200-point grid before use. The curve
//! is the not-a-knot spline: of all the piecewise cubics with a continuous
//! second derivative, the one whose first two segments are a single cubic, and
//! whose last two are. Setting the curvature or the slope at the ends instead
//! would give visibly different values there.
//!
//! The unknowns are the second derivatives `m` at the points (C. de Boor,
//! *A Practical Guide to Splines*, chapter IV). With `h` the length of a
//! segment and `s` the slope of its chord, a continuous first derivative asks
//! of every inner point that
//!
//! ```text
//! h[i-1] m[i-1] + 2 (h[i-1] + h[i]) m[i] + h[i] m[i+1] = 6 (s[i] - s[i-1])
//! ```
//!
//! A single cubic over two segments has its second derivative on a straight
//! line through all three points, which gives `m` at each end from the two next
//! to it. Put into the first and last equations, that leaves a tridiagonal
//! system in the inner points alone. Its diagonal outweighs the rest of every
//! row, so elimination needs no pivoting.

use crate::error::{Error, Result};

/// A cubic spline through a set of points: the points, and the second
/// derivative of the curve at each.
#[derive(Debug, Clone, PartialEq)]
pub struct CubicSpline {
    x: Vec<f64>,
    y: Vec<f64>,
    curvature: Vec<f64>,
}

impl CubicSpline {
    /// Fit a not-a-knot cubic spline through `(x, y)`: a straight line through
    /// two points, a parabola through three.
    ///
    /// `x` must be strictly increasing and the two slices the same length,
    /// with at least two points.
    pub fn new(x: &[f64], y: &[f64]) -> Result<CubicSpline> {
        if x.len() != y.len() {
            return Err(Error::Mismatched {
                what: "the abscissae and ordinates of a cubic spline",
            });
        }
        if x.len() < 2 {
            return Err(Error::Unsupported {
                what: "a cubic spline through fewer than two points",
            });
        }
        if x.windows(2).any(|w| w[1] <= w[0]) {
            return Err(Error::Unsupported {
                what: "a cubic spline whose abscissae are not strictly increasing",
            });
        }
        Ok(CubicSpline {
            curvature: curvature(x, y),
            x: x.to_vec(),
            y: y.to_vec(),
        })
    }

    /// Evaluate at one point. Outside the fitted range the cubic of the
    /// nearest end segment is continued.
    pub fn eval(&self, x: f64) -> f64 {
        let last = self.x.len() - 2;
        let i = self.x[1..=last].partition_point(|&inner| inner <= x);
        let h = self.x[i + 1] - self.x[i];
        // How far along the segment `x` is, and how far from its end. The
        // chord, less a cubic that is zero at both ends.
        let u = (x - self.x[i]) / h;
        let v = (self.x[i + 1] - x) / h;
        let chord = v * self.y[i] + u * self.y[i + 1];
        let bend = (1.0 + v) * self.curvature[i] + (1.0 + u) * self.curvature[i + 1];
        chord - h * h / 6.0 * u * v * bend
    }
}

/// The second derivative at each point.
fn curvature(x: &[f64], y: &[f64]) -> Vec<f64> {
    let h: Vec<f64> = x.windows(2).map(|w| w[1] - w[0]).collect();
    let chord: Vec<f64> = y
        .windows(2)
        .zip(&h)
        .map(|(w, h)| (w[1] - w[0]) / h)
        .collect();
    let segments = h.len();
    match segments {
        1 => return vec![0.0; 2],
        2 => return vec![2.0 * (chord[1] - chord[0]) / (h[0] + h[1]); 3],
        _ => {}
    }

    // An end's second derivative is `(1 + r)` of its neighbour's less `r` of
    // the next one's, with `r` the ratio of the two segments' lengths.
    let first = h[0] / h[1];
    let last = h[segments - 1] / h[segments - 2];

    // Eliminate downwards: `m[i] = reduced[i] - above[i] * m[i + 1]`.
    let mut above = vec![0.0; segments];
    let mut reduced = vec![0.0; segments];
    for i in 1..segments {
        let (mut below, mut diagonal, mut next) = (h[i - 1], 2.0 * (h[i - 1] + h[i]), h[i]);
        if i == 1 {
            diagonal += (1.0 + first) * h[0];
            next -= first * h[0];
            below = 0.0;
        }
        if i == segments - 1 {
            diagonal += (1.0 + last) * h[i];
            below -= last * h[i];
            next = 0.0;
        }
        let pivot = diagonal - below * above[i - 1];
        above[i] = next / pivot;
        reduced[i] = (6.0 * (chord[i] - chord[i - 1]) - below * reduced[i - 1]) / pivot;
    }

    let mut m = vec![0.0; segments + 1];
    for i in (1..segments).rev() {
        m[i] = reduced[i] - above[i] * m[i + 1];
    }
    m[0] = (1.0 + first) * m[1] - first * m[2];
    m[segments] = (1.0 + last) * m[segments - 1] - last * m[segments - 2];
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference values from `scipy.interpolate.CubicSpline`, which is what
    /// the Python package uses. Generated with, and reproducible by:
    ///
    /// ```text
    /// from scipy.interpolate import CubicSpline
    /// CubicSpline([0.0, 0.5, 2.0, 3.0], [1.0, 2.5, 0.5, 3.0])(q)
    /// ```
    #[test]
    fn matches_scipy_on_a_four_point_fit() {
        let x = [0.0, 0.5, 2.0, 3.0];
        let y = [1.0, 2.5, 0.5, 3.0];
        let spline = CubicSpline::new(&x, &y).unwrap();

        // Including two points outside the range, since SciPy extrapolates
        // with the end cubics rather than clamping.
        let q = [-0.5, 0.0, 0.25, 0.5, 1.25, 2.0, 2.5, 3.0, 3.5];
        let expected = [
            -3.125, 1.0, 2.0203125, 2.5, 1.8515625, 0.5, 0.75, 3.0, 8.175,
        ];
        for (&qi, &want) in q.iter().zip(&expected) {
            let got = spline.eval(qi);
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "at x={qi}: got {got}, want {want}"
            );
        }
    }

    /// The knots are reproduced exactly: a spline interpolates.
    #[test]
    fn passes_through_every_point() {
        let x = [1.0, 2.0, 4.0, 8.0, 16.0, 32.0];
        let y = [0.5, 1.5, 1.0, 3.0, 2.0, 2.5];
        let spline = CubicSpline::new(&x, &y).unwrap();
        for (&xi, &yi) in x.iter().zip(&y) {
            assert_eq!(
                spline.eval(xi),
                yi,
                "the spline must pass through ({xi}, {yi})"
            );
        }
    }

    /// A cubic is reproduced exactly, which not-a-knot guarantees and the
    /// natural boundary condition does not, so this fails if the boundary
    /// rows are wrong.
    #[test]
    fn reproduces_a_cubic_exactly() {
        let f = |x: f64| 2.0 * x * x * x - 3.0 * x * x + x - 5.0;
        let x: Vec<f64> = (0..8).map(|i| i as f64 * 0.37).collect();
        let y: Vec<f64> = x.iter().map(|&xi| f(xi)).collect();
        let spline = CubicSpline::new(&x, &y).unwrap();

        for i in 0..60 {
            let q = -0.4 + i as f64 * 0.05;
            let (got, want) = (spline.eval(q), f(q));
            assert!(
                (got - want).abs() <= 1e-10 * want.abs().max(1.0),
                "at x={q}: got {got}, want {want}"
            );
        }
    }

    #[test]
    fn two_points_give_the_line_through_them() {
        let spline = CubicSpline::new(&[0.0, 2.0], &[1.0, 5.0]).unwrap();
        assert_eq!(spline.eval(0.0), 1.0);
        assert_eq!(spline.eval(1.0), 3.0);
        assert_eq!(spline.eval(2.0), 5.0);
        // Extrapolation continues the line.
        assert_eq!(spline.eval(3.0), 7.0);
    }

    /// Three points with not-a-knot are one parabola, which is exact.
    #[test]
    fn three_points_give_the_parabola_through_them() {
        let f = |x: f64| 1.5 * x * x - 2.0 * x + 0.25;
        let x = [0.0, 1.0, 3.0];
        let y = [f(x[0]), f(x[1]), f(x[2])];
        let spline = CubicSpline::new(&x, &y).unwrap();
        for i in 0..20 {
            let q = -1.0 + i as f64 * 0.3;
            assert!((spline.eval(q) - f(q)).abs() < 1e-12, "at x={q}");
        }
    }

    #[test]
    fn bad_input_is_refused() {
        assert!(CubicSpline::new(&[0.0, 1.0], &[1.0]).is_err());
        assert!(CubicSpline::new(&[0.0], &[1.0]).is_err());
        // Not strictly increasing.
        assert!(CubicSpline::new(&[0.0, 1.0, 1.0], &[1.0, 2.0, 3.0]).is_err());
        assert!(CubicSpline::new(&[0.0, 2.0, 1.0], &[1.0, 2.0, 3.0]).is_err());
    }
}
