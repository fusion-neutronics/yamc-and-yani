//! Drawing from distributions tabulated at a grid of incident energies.
//!
//! An outgoing energy or a cosine is tabulated as a density and its cumulative
//! probability, one table for each incident energy (ENDF-6 Formats Manual, File
//! 4, File 5 LF=1 and File 6 LAW=1). Every law of that kind is drawn from here,
//! by the scalar samplers and by the flat ones the GPU kernels are matched to:
//!
//! 1. [`Bracket`]: which incident energies apply, and one of the two at random.
//! 2. [`Table::at`]: the value at a random cumulative probability.
//! 3. [`Bracket::on_unit_base`]: that value moved to the range of outgoing
//!    energies at the incident energy itself.

/// The two tabulated incident energies either side of one.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bracket {
    pub below: usize,
    /// The same as `below` outside the grid, where its end applies.
    pub above: usize,
    /// How far from `below` to `above`, from 0 to 1.
    pub fraction: f64,
}

impl Bracket {
    /// The bracket of `energy` on `grid`, which is sorted and not empty.
    #[inline]
    pub fn of(grid: &[f64], energy: f64) -> Self {
        let above = grid.partition_point(|&e| e <= energy);
        if above == 0 || above == grid.len() {
            let end = above.saturating_sub(1);
            return Self {
                below: end,
                above: end,
                fraction: 0.0,
            };
        }
        let (low, high) = (grid[above - 1], grid[above]);
        Self {
            below: above - 1,
            above,
            fraction: (energy - low) / (high - low),
        }
    }

    /// One of the two, `above` with probability `fraction`.
    #[inline]
    pub fn pick(&self, xi: f64) -> usize {
        if xi < self.fraction {
            self.above
        } else {
            self.below
        }
    }

    /// Interpolation on a unit base: `value`, drawn from the table `drawn`, at
    /// the same position in the range that lies `fraction` of the way between
    /// the two tables' own. It stays as it is if any of the ranges is missing.
    #[inline]
    pub fn on_unit_base<'a>(
        &self,
        value: f64,
        drawn: usize,
        table: impl Fn(usize) -> Table<'a>,
    ) -> f64 {
        let ranges = (table(self.below).continuum(), table(self.above).continuum());
        let (Some(below), Some(above)) = ranges else {
            return value;
        };
        let own = if drawn == self.below { below } else { above };
        if own.1 <= own.0 {
            return value;
        }
        let low = below.0 + self.fraction * (above.0 - below.0);
        let high = below.1 + self.fraction * (above.1 - below.1);
        low + (value - own.0) / (own.1 - own.0) * (high - low)
    }
}

/// The distribution at one incident energy: points `x`, the density `p` there and
/// the cumulative probability `c`, which ends at 1.
///
/// The first `n_lines` points are discrete lines, `c` at a line counting the line
/// itself, and the rest is a continuum.
#[derive(Debug, Clone, Copy)]
pub struct Table<'a> {
    pub x: &'a [f64],
    pub p: &'a [f64],
    pub c: &'a [f64],
    /// Whether the density is linear between points, or that of the lower point.
    pub linear: bool,
    pub n_lines: usize,
}

/// Where a cumulative probability lands in a [`Table`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Landing {
    /// The value at that probability.
    pub x: f64,
    /// The line it is, or the point below it.
    pub lower: usize,
    /// How far from that point to the next, from 0 to 1.
    pub fraction: f64,
    /// The point whose own data apply where they are not interpolated: the line
    /// it is, or the point nearer in cumulative probability. The lower one when
    /// the density is a histogram.
    pub nearer: usize,
    pub is_line: bool,
}

impl Table<'_> {
    /// The value at cumulative probability `xi`. The table is not empty.
    ///
    /// In an interval of the continuum with a constant density, the value is as
    /// far along as the probability is. With a linear density the probability
    /// gathered a distance `t` past the lower point is `p t + s t^2 / 2`, with
    /// `s` the slope of the density. The root of that is taken as
    /// `2 q / (p + sqrt(p^2 + 2 s q))`, which holds for any slope, zero included,
    /// and subtracts no nearly equal numbers.
    #[inline]
    pub fn at(&self, xi: f64) -> Landing {
        let (x, p, c, n_lines) = (self.x, self.p, self.c, self.n_lines);
        let line = |point: usize| Landing {
            x: x[point],
            lower: point,
            fraction: 0.0,
            nearer: point,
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
        let share = |part: f64, whole: f64| {
            if whole > 0.0 {
                (part / whole).min(1.0)
            } else {
                0.0
            }
        };
        let fraction = if self.linear && width > 0.0 {
            let slope = (p[upper] - p[lower]) / width;
            let root = (p[lower] * p[lower] + 2.0 * slope * gathered)
                .max(0.0)
                .sqrt();
            share(2.0 * gathered, (p[lower] + root) * width)
        } else {
            share(gathered, c[upper] - start)
        };
        let nearer_upper = self.linear && xi - start >= c[upper] - xi;
        Landing {
            x: x[lower] + fraction * width,
            lower,
            fraction,
            nearer: if nearer_upper { upper } else { lower },
            is_line: false,
        }
    }

    /// The lowest and highest values of the continuum, or `None` without one.
    #[inline]
    pub fn continuum(&self) -> Option<(f64, f64)> {
        Some((*self.x.get(self.n_lines)?, *self.x.last()?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table<'a>(x: &'a [f64], p: &'a [f64], c: &'a [f64], linear: bool) -> Table<'a> {
        Table {
            x,
            p,
            c,
            linear,
            n_lines: 0,
        }
    }

    /// A density of `2 x` on [0, 1] has cumulative probability `x^2`.
    #[test]
    fn a_linear_density_inverts_to_the_square_root() {
        let rising = table(&[0.0, 1.0], &[0.0, 2.0], &[0.0, 1.0], true);
        for xi in [0.0, 1e-12, 0.1, 0.5, 0.9, 0.999_999] {
            let x = rising.at(xi).x;
            assert!((x - xi.sqrt()).abs() < 1e-14, "xi {xi} gave {x}");
        }
        // Falling to zero, where `1 - x` is the square root.
        let falling = table(&[0.0, 1.0], &[2.0, 0.0], &[0.0, 1.0], true);
        for xi in [0.0, 0.3, 0.99] {
            let x = falling.at(xi).x;
            assert!((x - (1.0 - (1.0 - xi).sqrt())).abs() < 1e-14);
        }
    }

    #[test]
    fn a_flat_density_inverts_linearly_in_both_interpolations() {
        let (x, p, c) = ([1.0, 3.0, 7.0], [0.25, 0.125, 0.125], [0.0, 0.5, 1.0]);
        for (linear, p) in [(false, p), (true, [1.0 / 6.0; 3])] {
            let c = if linear { [0.0, 1.0 / 3.0, 1.0] } else { c };
            let table = table(&x, &p, &c, linear);
            for (xi, lower, along) in [(0.25 * c[1], 0, 0.25), (0.5 * (c[1] + 1.0), 1, 0.5)] {
                let landing = table.at(xi);
                assert_eq!(landing.lower, lower);
                assert!((landing.fraction - along).abs() < 1e-14);
                let want = x[lower] + along * (x[lower + 1] - x[lower]);
                assert!((landing.x - want).abs() < 1e-14);
            }
        }
    }

    /// Two lines ahead of a continuum that holds the last 0.4.
    #[test]
    fn lines_come_before_the_continuum() {
        for start in [0.6, 0.0] {
            // The continuum's first point can repeat the lines' sum or not.
            let table = Table {
                x: &[5.0, 7.0, 1.0, 2.0],
                p: &[0.2, 0.4, 0.4, 0.4],
                c: &[0.2, 0.6, start, 1.0],
                linear: true,
                n_lines: 2,
            };
            assert_eq!((table.at(0.1).x, table.at(0.1).is_line), (5.0, true));
            assert_eq!((table.at(0.2).x, table.at(0.2).is_line), (7.0, true));
            let middle = table.at(0.8);
            assert!(!middle.is_line && (middle.x - 1.5).abs() < 1e-14);
            assert_eq!(table.continuum(), Some((1.0, 2.0)));
        }
    }

    #[test]
    fn a_table_of_lines_alone_gives_one_of_them_and_has_no_continuum() {
        let table = Table {
            x: &[5.0, 7.0],
            p: &[0.5, 0.5],
            c: &[0.5, 1.0 - 1e-12],
            linear: true,
            n_lines: 2,
        };
        assert_eq!(table.at(0.7).x, 7.0);
        assert_eq!(table.at(1.0 - 1e-13).x, 7.0);
        assert_eq!(table.continuum(), None);
    }

    /// In every interval, the last one included. A histogram interval belongs to
    /// its lower point throughout.
    #[test]
    fn the_nearer_point_is_the_one_nearer_in_probability() {
        let (x, p, c) = ([0.0, 1.0, 2.0], [0.5; 3], [0.0, 0.5, 1.0]);
        let nearer =
            |linear| [0.1, 0.4, 0.6, 0.9].map(|xi| table(&x, &p, &c, linear).at(xi).nearer);
        assert_eq!(nearer(true), [0, 1, 1, 2]);
        assert_eq!(nearer(false), [0, 0, 1, 1]);
    }

    #[test]
    fn no_probability_lands_where_there_is_none() {
        // Nothing between 1 and 2, and a point given twice.
        let x = [0.0, 1.0, 2.0, 2.0, 3.0];
        let p = [0.5, 0.0, 0.0, 0.5, 0.5];
        let c = [0.0, 0.5, 0.5, 0.5, 1.0];
        let table = table(&x, &p, &c, false);
        for i in 0..1000 {
            let landed = table.at(f64::from(i) / 1000.0).x;
            assert!((0.0..=1.0).contains(&landed) || (2.0..=3.0).contains(&landed));
        }
    }

    #[test]
    fn a_bracket_holds_its_energy_and_ends_at_the_grid() {
        let grid = [1.0, 2.0, 4.0];
        let bracket = |below, above, fraction| Bracket {
            below,
            above,
            fraction,
        };
        assert_eq!(Bracket::of(&grid, 3.0), bracket(1, 2, 0.5));
        assert_eq!(Bracket::of(&grid, 2.0), bracket(1, 2, 0.0));
        assert_eq!(Bracket::of(&grid, 0.5), bracket(0, 0, 0.0));
        assert_eq!(Bracket::of(&grid, 4.0), bracket(2, 2, 0.0));
        assert_eq!(Bracket::of(&grid, 9.0), bracket(2, 2, 0.0));
        assert_eq!(Bracket::of(&[1.0], 9.0), bracket(0, 0, 0.0));
        let b = Bracket::of(&grid, 2.5);
        assert_eq!((b.pick(0.2), b.pick(0.25), b.pick(0.9)), (2, 1, 1));
    }

    /// The range at 2.5, a quarter of the way, is 1.5 to 5, and the lines do not
    /// belong to it.
    #[test]
    fn the_unit_base_is_the_continuum() {
        let x = [vec![90.0, 1.0, 4.0], vec![95.0, 3.0, 8.0], vec![7.0]];
        let table = |i: usize| Table {
            x: &x[i],
            p: &[],
            c: &[],
            linear: true,
            n_lines: 1,
        };
        let b = Bracket::of(&[2.0, 4.0, 5.0], 2.5);
        for (value, drawn, want) in [(1.0, 0, 1.5), (4.0, 0, 5.0), (2.5, 0, 3.25), (5.5, 1, 3.25)] {
            assert!((b.on_unit_base(value, drawn, table) - want).abs() < 1e-14);
        }
        let without = Bracket::of(&[2.0, 4.0, 5.0], 4.5);
        assert_eq!(without.on_unit_base(6.0, 1, table), 6.0);
    }
}
