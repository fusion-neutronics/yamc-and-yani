//! Functions given as tables or coefficients, and ENDF's laws for the values between the
//! points of a table (ENDF-102 section 0.5.2).

/// A function given at points: a TAB1 record.
///
/// The points are in ranges, each with its own interpolation law.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Tabulated1D {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
    /// The last point of each range, counted from one (NBT).
    pub breakpoints: Vec<i32>,
    /// The law of each range (INT): 1 constant, 2 linear, 3 linear in ln(x), 4 ln(y)
    /// linear in x, 5 ln(y) linear in ln(x).
    pub interpolation: Vec<i32>,
    /// Where this function starts on the nuclide's own energy grid.
    ///
    /// A processed cross section begins at its threshold rather than at the
    /// bottom of the grid, and summing several of them needs to know where
    /// each one began. `None` for anything not read from an ACE table.
    pub threshold_idx: Option<usize>,
}

impl Tabulated1D {
    /// A function that is linear between its points.
    pub fn new(x: Vec<f64>, y: Vec<f64>) -> Self {
        let last = x.len() as i32;
        Tabulated1D::with_regions(x, y, vec![last], vec![2])
    }

    /// A function with the given ranges and laws. Without any it is linear between its
    /// points.
    pub fn with_regions(
        x: Vec<f64>,
        y: Vec<f64>,
        breakpoints: Vec<i32>,
        interpolation: Vec<i32>,
    ) -> Self {
        if breakpoints.is_empty() || interpolation.is_empty() {
            return Tabulated1D::new(x, y);
        }
        Tabulated1D {
            x,
            y,
            breakpoints,
            interpolation,
            threshold_idx: None,
        }
    }

    /// The value at `x`, or at the nearest end of the table if `x` is outside it.
    pub fn eval(&self, x: f64) -> f64 {
        let next = self.x.partition_point(|&point| point <= x);
        if next == 0 || next == self.x.len() {
            return self.y.get(next.max(1) - 1).copied().unwrap_or(0.0);
        }
        self.between(next).eval(x)
    }

    /// The function between point `next` and the one before it.
    fn between(&self, next: usize) -> Between {
        // A range that ends at `next` has it as its point number `next + 1`.
        let range = self
            .breakpoints
            .partition_point(|&last| last <= next as i32);
        let law = self.interpolation.get(range).or(self.interpolation.last());
        Between {
            law: law.copied().unwrap_or(2),
            from: (self.x[next - 1], self.y[next - 1]),
            to: (self.x[next], self.y[next]),
        }
    }

    /// The integral from the first point to each point.
    pub fn integral(&self) -> Vec<f64> {
        let mut sum = 0.0;
        (0..self.x.len())
            .map(|point| {
                if point > 0 {
                    sum += self.between(point).integral();
                }
                sum
            })
            .collect()
    }
}

/// A function between two points of a table.
struct Between {
    law: i32,
    from: (f64, f64),
    to: (f64, f64),
}

impl Between {
    /// Whether the law takes the logarithm of x, and of y. Zero has none, so next to one
    /// the function is linear.
    fn logarithms(&self) -> (bool, bool) {
        let (from, to) = (self.from, self.to);
        (
            matches!(self.law, 3 | 5) && from.0 > 0.0,
            matches!(self.law, 4 | 5) && from.1 > 0.0 && to.1 > 0.0,
        )
    }

    fn eval(&self, x: f64) -> f64 {
        let ((x0, y0), (x1, y1)) = (self.from, self.to);
        let (log_x, log_y) = self.logarithms();
        if self.law == 1 {
            return y0;
        }
        let share = if log_x {
            (x / x0).ln() / (x1 / x0).ln()
        } else {
            (x - x0) / (x1 - x0)
        };
        if log_y {
            y0 * (y1 / y0).powf(share)
        } else {
            y0 + share * (y1 - y0)
        }
    }

    fn integral(&self) -> f64 {
        let ((x0, y0), (x1, y1)) = (self.from, self.to);
        let width = x1 - x0;
        if self.law == 1 || width == 0.0 {
            return y0 * width;
        }
        match self.logarithms() {
            (false, false) => width * (y0 + y1) / 2.0,
            // The integral of ln(x / x0) by parts.
            (true, false) => width * (y0 + (y1 - y0) * (x1 / width - 1.0 / (x1 / x0).ln())),
            (false, true) => width * logarithmic_mean(y0, y1),
            // y dx is x y d(ln x), and ln(x y) is linear in ln(x) as well.
            (true, true) => (x1 / x0).ln() * logarithmic_mean(x0 * y0, x1 * y1),
        }
    }
}

/// The mean of a function whose logarithm goes linearly from ln(a) to ln(b).
fn logarithmic_mean(a: f64, b: f64) -> f64 {
    let more = (b - a) / a;
    if more == 0.0 {
        a
    } else {
        (b - a) / more.ln_1p()
    }
}

/// A Legendre series, `sum_l c_l P_l(x)`.
///
/// The angular distributions of MF=4 are given this way. The coefficients are
/// the series' own, not those of the equivalent power polynomial, so this is a
/// different type from [`Polynomial`] rather than a conversion of it.
///
/// Evaluation and integration follow `numpy.polynomial.legendre` step for
/// step: Clenshaw recurrence for the value, the three-term relation for the
/// antiderivative. The goldens were made that way, so another order of
/// operations would differ from them in the last bit.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Legendre {
    /// Coefficients in ascending order of degree.
    pub coefficients: Vec<f64>,
}

impl Legendre {
    /// A series with the given coefficients, kept exactly as passed.
    ///
    /// Trailing zeros are not dropped, matching `numpy.polynomial`, whose
    /// constructor takes `trim=False`. It matters: the Clenshaw recurrence
    /// takes one step per coefficient, so a trailing zero moves the last bits
    /// of every value the series produces.
    pub fn new(coefficients: Vec<f64>) -> Self {
        Legendre { coefficients }
    }

    /// Evaluate the series at `x` by Clenshaw recurrence, as `legval` does.
    ///
    /// The two ratios are formed before they multiply `c1`, which is how
    /// NumPy 2 spells the recurrence. Associating the other way, as NumPy 1
    /// did, changes the last bit or two of the result.
    pub fn eval(&self, x: f64) -> f64 {
        legval(x, &self.coefficients)
    }
}

/// `numpy.polynomial.legendre.legval`: a Legendre series at one point.
///
/// A free function because [`Legendre::integ`] has to evaluate coefficients
/// that have not been trimmed yet, exactly as `legint` does.
fn legval(x: f64, c: &[f64]) -> f64 {
    match c.len() {
        0 => 0.0,
        1 => c[0],
        2 => c[0] + c[1] * x,
        len => {
            let mut nd = len;
            let mut c0 = c[len - 2];
            let mut c1 = c[len - 1];
            for i in 3..=len {
                let tmp = c0;
                nd -= 1;
                let nd_f = nd as f64;
                c0 = c[len - i] - c1 * ((nd_f - 1.0) / nd_f);
                c1 = tmp + c1 * x * ((2.0 * nd_f - 1.0) / nd_f);
            }
            c0 + c1 * x
        }
    }
}

/// The ranges and laws for interpolation between the records after a TAB2 record.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Tabulated2D {
    pub breakpoints: Vec<i32>,
    pub interpolation: Vec<i32>,
}

/// A sum of powers, given by their coefficients from the zeroth up.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Polynomial {
    pub coefficients: Vec<f64>,
}

impl Polynomial {
    pub fn new(coefficients: Vec<f64>) -> Self {
        Polynomial { coefficients }
    }

    pub fn eval(&self, x: f64) -> f64 {
        let downwards = self.coefficients.iter().rev();
        downwards.fold(0.0, |sum, coefficient| sum * x + coefficient)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table of two points with one law.
    fn two(law: i32, from: (f64, f64), to: (f64, f64)) -> Tabulated1D {
        let (x, y) = (vec![from.0, to.0], vec![from.1, to.1]);
        Tabulated1D::with_regions(x, y, vec![2], vec![law])
    }

    /// Each law on a function it holds exactly: 7 for the constant, then 3 + 2x,
    /// 3 + 2 ln(x), 5 exp(x / 2) and 5 / x^1.5.
    #[test]
    fn each_law_gives_the_function_it_is_for() {
        let functions: [fn(f64) -> f64; 5] = [
            |_| 7.0,
            |x| 3.0 + 2.0 * x,
            |x| 3.0 + 2.0 * x.ln(),
            |x| 5.0 * (x / 2.0).exp(),
            |x| 5.0 / (x * x.sqrt()),
        ];
        for (law, f) in (1..).zip(functions) {
            let table = two(law, (0.5, f(0.5)), (4.0, f(4.0)));
            for x in [0.5, 0.6, 1.0, 2.5, 3.9, 4.0] {
                assert!((table.eval(x) / f(x) - 1.0).abs() < 1e-14, "INT={law} {x}");
            }
        }
    }

    /// The integral of each law is that of its own values, by Simpson's rule on ten
    /// thousand intervals.
    #[test]
    fn the_integral_is_that_of_the_values() {
        let points = [
            ((0.5, 3.0), (4.0, 11.0)),
            ((2.0, 9.0), (2.001, 9.0001)),
            ((1.0, 6.0), (3.0, 2.0)),
            ((1.0, 6.0), (3.0, 6.0)),
            ((0.0, 6.0), (3.0, 2.0)),
            ((1.0, 0.0), (3.0, 2.0)),
        ];
        for law in 2..=5 {
            for (from, to) in points {
                let table = two(law, from, to);
                let n = 10_000;
                let step = (to.0 - from.0) / n as f64;
                let sum: f64 = (0..=n)
                    .map(|i| {
                        let weight = [2.0, 4.0][i % 2] - f64::from(i == 0 || i == n);
                        weight * table.eval(from.0 + step * i as f64)
                    })
                    .sum();
                let (got, want) = (table.integral()[1], sum * step / 3.0);
                assert!(
                    (got / want - 1.0).abs() < 1e-11,
                    "INT={law} {from:?} {to:?}: {got} {want}"
                );
            }
        }
    }

    /// Three ranges, the middle one of a single interval, and a step where x is given
    /// twice, as in the manual's Figure 2.
    #[test]
    fn each_range_has_its_own_law() {
        let x = vec![1.0, 2.0, 3.0, 3.0, 4.0, 5.0];
        let y = vec![1.0, 2.0, 4.0, 10.0, 20.0, 40.0];
        let table = Tabulated1D::with_regions(x, y, vec![3, 5, 6], vec![1, 2, 4]);
        assert_eq!(table.eval(1.5), 1.0);
        assert_eq!(table.eval(2.9), 2.0);
        assert_eq!(table.eval(3.0), 10.0);
        assert_eq!(table.eval(3.5), 15.0);
        assert!((table.eval(4.5) - 800f64.sqrt()).abs() < 1e-13);
        let last = 20.0 / 2f64.ln();
        let want = [0.0, 1.0, 3.0, 3.0, 18.0, 18.0 + last];
        for (got, want) in table.integral().iter().zip(want) {
            assert!((got - want).abs() < 1e-13, "{got} {want}");
        }
    }

    #[test]
    fn outside_the_table_is_its_nearest_end() {
        let table = two(5, (1.0, 10.0), (2.0, 20.0));
        assert_eq!((table.eval(-5.0), table.eval(99.0)), (10.0, 20.0));
        assert_eq!(Tabulated1D::default().eval(1.0), 0.0);
        assert!(Tabulated1D::default().integral().is_empty());
    }

    #[test]
    fn legendre_evaluates_the_series() {
        // P_2(x) = (3x^2 - 1)/2, so P_2(0.5) = -0.125 exactly.
        let l = Legendre::new(vec![0.0, 0.0, 1.0]);
        assert_eq!(l.eval(0.5), -0.125);
        assert_eq!(Legendre::new(vec![3.0]).eval(7.0), 3.0);
        assert_eq!(Legendre::new(vec![1.0, 2.0]).eval(0.25), 1.5);
    }

    #[test]
    fn legendre_keeps_trailing_zeros() {
        // numpy's constructor does not trim, and the recurrence takes a step
        // per coefficient, so the length is part of the answer.
        let l = Legendre::new(vec![1.0, 0.0, 0.0]);
        assert_eq!(l.coefficients.len(), 3);
    }

    #[test]
    fn polynomial_evaluates_in_ascending_powers() {
        // 1 + 2x + 3x^2 at x = 2 -> 17
        let p = Polynomial::new(vec![1.0, 2.0, 3.0]);
        assert_eq!(p.eval(2.0), 17.0);
    }
}
