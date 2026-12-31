//! Finding an energy on a sorted grid without searching the whole of it.
//!
//! The grid's range is cut into bins of equal width in `log(E)`, and a table
//! holds the last grid point at or below each bin's lower edge. An energy's bin
//! follows from its logarithm, and the few points in that bin are all there is
//! to search. The idea is F. B. Brown's: "New Hash-based Energy Lookup Algorithm
//! for Monte Carlo Codes", LA-UR-14-24530 (2014).

/// Bins in the table, whatever the grid: 8192 `u32`s are small next to any grid
/// with enough points to need them.
const BINS: usize = 8192;

/// Below this the logarithm of the lowest energy is no longer useful, and is not
/// finite at zero. Energies are in eV.
const LOWEST: f64 = 1e-11;

/// How far the edges are moved down, relative to themselves. An energy is given
/// its bin through a logarithm that is rounded, by some 1e-14 at the most, so
/// one next to an edge can be put above it when it is below.
const MARGIN: f64 = 1e-12;

/// The table for one grid, which the caller keeps and passes back in.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct LogGrid {
    /// For each bin's lower edge, and the last bin's upper one, the index of the
    /// last grid point at or below it, by [`MARGIN`].
    at_edge: Vec<u32>,
    log_e_min: f64,
    bins_per_log_e: f64,
}

impl LogGrid {
    /// The table for `grid`, which has to be sorted. Neighbours may be equal.
    pub fn new(grid: &[f64]) -> Self {
        let (Some(&lowest), Some(&highest)) = (grid.first(), grid.last()) else {
            return Self::default();
        };
        let log_e_min = lowest.max(LOWEST).ln();
        let width = (highest.ln() - log_e_min) / BINS as f64;
        let mut at = 0;
        let mut at_edge: Vec<u32> = (0..=BINS)
            .map(|bin| {
                let edge = (log_e_min + bin as f64 * width).exp() * (1.0 - MARGIN);
                while at + 1 < grid.len() && grid[at + 1] <= edge {
                    at += 1;
                }
                at as u32
            })
            .collect();
        // The first bin also gets every energy below its edge.
        at_edge[0] = 0;
        Self {
            at_edge,
            log_e_min,
            bins_per_log_e: 1.0 / width,
        }
    }

    /// The interval of `grid` that `energy` is in, as the index of its lower
    /// point, and how far along it, from 0 to 1. Where the grid holds an energy
    /// twice, that energy is in the interval above. Below the grid this is
    /// `(0, 0.0)`, and at its end or above `(grid.len() - 1, 0.0)`.
    ///
    /// # Panics
    ///
    /// When `grid` is empty.
    #[inline]
    pub fn locate(&self, grid: &[f64], energy: f64) -> (usize, f64) {
        let last = grid.len() - 1;
        if energy <= grid[0] {
            return (0, 0.0);
        }
        if energy >= grid[last] {
            return (last, 0.0);
        }
        let bin = ((energy.ln() - self.log_e_min) * self.bins_per_log_e) as usize;
        let bin = bin.min(BINS - 1);
        let from = self.at_edge[bin] as usize;
        let to = self.at_edge[bin + 1] as usize + 1;
        let mut i = from + grid[from..to].partition_point(|&e| e <= energy).max(1) - 1;
        // Points within the margin of the upper edge are not in `from..to`.
        while grid[i + 1] <= energy {
            i += 1;
        }
        (i, (energy - grid[i]) / (grid[i + 1] - grid[i]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, RngExt, SeedableRng};

    fn full_search(grid: &[f64], energy: f64) -> (usize, f64) {
        let last = grid.len() - 1;
        if energy <= grid[0] {
            return (0, 0.0);
        }
        if energy >= grid[last] {
            return (last, 0.0);
        }
        let i = grid.partition_point(|&e| e <= energy) - 1;
        (i, (energy - grid[i]) / (grid[i + 1] - grid[i]))
    }

    /// At every point, next to it on both sides, and between it and the next.
    fn agrees_everywhere(grid: &[f64]) {
        let table = LogGrid::new(grid);
        let between = grid.windows(2).map(|w| 0.5 * (w[0] + w[1]));
        for e in grid.iter().copied().chain(between) {
            for energy in [e.next_down(), e, e.next_up(), 0.5 * e, 2.0 * e] {
                assert_eq!(
                    table.locate(grid, energy),
                    full_search(grid, energy),
                    "{energy:e} on {} points from {:e} to {:e}",
                    grid.len(),
                    grid[0],
                    grid[grid.len() - 1]
                );
            }
        }
    }

    #[test]
    fn it_finds_what_a_full_search_does() {
        let mut rng = StdRng::seed_from_u64(24530);
        for n in [2usize, 3, 50, 20_000] {
            let mut grid: Vec<f64> = (0..n)
                .map(|_| 10f64.powf(rng.random_range(-5.0..8.0)))
                .collect();
            // Some energies twice, as at the ends of a resonance range.
            for i in (0..n).step_by(7) {
                grid.push(grid[i]);
            }
            grid.sort_by(f64::total_cmp);
            agrees_everywhere(&grid);
        }
    }

    /// Where rounding decides which bin an energy gets.
    #[test]
    fn it_finds_points_on_the_edges_of_the_bins() {
        let (low, high) = (1e-5f64, 2e7f64);
        let width = (high.ln() - low.ln()) / BINS as f64;
        let mut grid: Vec<f64> = (0..=BINS)
            .map(|bin| (low.ln() + bin as f64 * width).exp())
            .collect();
        agrees_everywhere(&grid);
        for (i, e) in grid.iter_mut().enumerate() {
            *e = match i % 3 {
                0 => e.next_down(),
                1 => *e,
                _ => e.next_up(),
            };
        }
        agrees_everywhere(&grid);
    }

    /// All in one bin, and from zero.
    #[test]
    fn it_finds_energies_on_uneven_grids() {
        let mut grid: Vec<f64> = (0..500).map(|i| 1.0 + f64::from(i) * 1e-9).collect();
        grid.insert(0, 1e-5);
        grid.push(2e7);
        agrees_everywhere(&grid);
        agrees_everywhere(&[0.0, 1e-13, 1e-12, 1.0, 1e6]);
        agrees_everywhere(&[5.0]);
    }
}
