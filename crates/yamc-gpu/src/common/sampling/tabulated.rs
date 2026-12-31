//! Drawing from distributions tabulated at a grid of incident energies: the
//! kernel form of [`yamc_nuclide::tables`], which has the method. The tables lie
//! back to back in flat arrays.

use crate::common::pcg32::draw_uniform;
use crate::neutron::xs::constants::ANGLE_INTERP_LINLIN;
use cubecl::prelude::*;

/// The two tabulated incident energies either side of one, as rows of the grid's
/// array. They are the same row, and `fraction` is 0, outside the grid.
#[derive(CubeType, Clone, Copy)]
pub struct Bracket {
    pub below: u32,
    pub above: u32,
    pub fraction: f64,
}

/// A row, and the random state after drawing it.
#[derive(CubeType, Clone, Copy)]
pub struct Picked {
    pub row: u32,
    pub state: u64,
}

/// Where the table of one row lies.
#[derive(CubeType, Clone, Copy)]
pub struct Row {
    pub first: u32,
    pub n: u32,
    /// How many of the points, from the first, are discrete lines.
    pub n_lines: u32,
    /// Whether the density is linear between points, or that of the lower one.
    pub linear: bool,
}

/// Where a cumulative probability lands in a table. `lower` and `nearer` are
/// places in the flat arrays.
#[derive(CubeType, Clone, Copy)]
pub struct Landing {
    pub x: f64,
    /// The line it is, or the point below it.
    pub lower: u32,
    /// How far from that point to the next, from 0 to 1.
    pub fraction: f64,
    /// The line it is, or the point nearer in cumulative probability.
    pub nearer: u32,
    pub is_line: bool,
}

/// How many of the `n` rising values from `first` are no higher than `value`.
#[cube]
fn count_up_to(values: &[f64], first: u32, n: u32, value: f64) -> u32 {
    let mut low = 0u32;
    let mut high = n;
    while low < high {
        let middle: u32 = (low + high) / 2u32;
        if values[(first + middle) as usize] <= value {
            low = middle + 1u32;
        } else {
            high = middle;
        }
    }
    low
}

/// The bracket of `energy` on the `n` grid energies from `first`, `n` not 0.
#[cube]
pub fn bracket(grid: &[f64], first: u32, n: u32, energy: f64) -> Bracket {
    let count = count_up_to(grid, first, n, energy);
    let mut below = first;
    let mut above = first;
    let mut fraction = 0.0_f64;
    if count >= n {
        below = first + n - 1u32;
        above = first + n - 1u32;
    } else if count > 0u32 {
        below = first + count - 1u32;
        above = first + count;
        let low = grid[below as usize];
        fraction = (energy - low) / (grid[above as usize] - low);
    }
    Bracket {
        below,
        above,
        fraction,
    }
}

/// One of the two rows, `above` with probability `fraction`. One draw.
#[cube]
pub fn pick(at: &Bracket, state: u64) -> Picked {
    let draw = draw_uniform(state);
    let mut row = at.below;
    if draw.xi < at.fraction {
        row = at.above;
    }
    Picked {
        row,
        state: draw.state,
    }
}

/// Where row `row` lies, by the arrays that say so for every row.
#[cube]
pub fn table_row(offset: &[u32], n: &[u32], n_lines: &[u32], interp: &[u32], row: u32) -> Row {
    Row {
        first: offset[row as usize],
        n: n[row as usize],
        n_lines: n_lines[row as usize],
        linear: interp[row as usize] == ANGLE_INTERP_LINLIN,
    }
}

/// The value at cumulative probability `xi` in a table that is not empty.
#[cube]
pub fn land(x: &[f64], p: &[f64], c: &[f64], table: &Row, xi: f64) -> Landing {
    let mut lower = table.first + count_up_to(c, table.first, table.n_lines, xi);
    let mut is_line = lower < table.first + table.n_lines;
    if !is_line && table.n < table.n_lines + 2u32 {
        is_line = true;
        lower = table.first;
        if table.n_lines > 0u32 {
            lower = table.first + table.n_lines - 1u32;
        }
    }

    let mut value = x[lower as usize];
    let mut fraction = 0.0_f64;
    let mut nearer = lower;
    if !is_line {
        let continuum = table.first + table.n_lines;
        let inner = table.n - table.n_lines - 2u32;
        lower = continuum + count_up_to(c, continuum + 1u32, inner, xi);
        nearer = lower;
        let upper = lower + 1u32;
        // The continuum starts from what the lines add up to.
        let mut start = c[lower as usize];
        if lower == continuum && table.n_lines > 0u32 {
            start = c[(continuum - 1u32) as usize];
        }
        let mut gathered = xi - start;
        if gathered < 0.0 {
            gathered = 0.0;
        }
        let width = x[upper as usize] - x[lower as usize];
        let mut part = gathered;
        let mut whole = c[upper as usize] - start;
        if table.linear && width > 0.0 {
            let low = p[lower as usize];
            let slope = (p[upper as usize] - low) / width;
            let mut square = low * low + 2.0 * slope * gathered;
            if square < 0.0 {
                square = 0.0;
            }
            part = 2.0 * gathered;
            whole = (low + square.sqrt()) * width;
        }
        if whole > 0.0 {
            fraction = part / whole;
            if fraction > 1.0 {
                fraction = 1.0;
            }
        }
        value = x[lower as usize] + fraction * width;
        if table.linear && xi - start >= c[upper as usize] - xi {
            nearer = upper;
        }
    }
    Landing {
        x: value,
        lower,
        fraction,
        nearer,
        is_line,
    }
}

/// `value`, drawn from row `drawn` of the bracket `at`, moved to the same
/// position in the range between those of the two rows' continua, `below` and
/// `above`. It stays as it is if either has none.
#[cube]
pub fn on_unit_base(
    value: f64,
    at: &Bracket,
    drawn: u32,
    x: &[f64],
    below: &Row,
    above: &Row,
) -> f64 {
    let mut moved = value;
    if below.n > below.n_lines && above.n > above.n_lines {
        let below_low = x[(below.first + below.n_lines) as usize];
        let below_high = x[(below.first + below.n - 1u32) as usize];
        let above_low = x[(above.first + above.n_lines) as usize];
        let above_high = x[(above.first + above.n - 1u32) as usize];
        let mut own_low = below_low;
        let mut own_high = below_high;
        if drawn != at.below {
            own_low = above_low;
            own_high = above_high;
        }
        if own_high > own_low {
            let low = below_low + at.fraction * (above_low - below_low);
            let high = below_high + at.fraction * (above_high - below_high);
            moved = low + (value - own_low) / (own_high - own_low) * (high - low);
        }
    }
    moved
}

/// Every step in turn, one draw of an outgoing energy per thread.
#[cfg(test)]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn tabulated_test_kernel(
    energies: &[f64],
    seeds: &[u32],
    grid: &[f64],
    offset: &[u32],
    n: &[u32],
    n_lines: &[u32],
    interp: &[u32],
    x: &[f64],
    p: &[f64],
    c: &[f64],
    out_rows: &mut [u32],
    out_values: &mut [f64],
) {
    if ABSOLUTE_POS >= energies.len() {
        terminate!();
    }
    let at = bracket(grid, 0u32, grid.len() as u32, energies[ABSOLUTE_POS]);
    let picked = pick(&at, crate::common::pcg32::expand_seed(seeds[ABSOLUTE_POS]));
    let table = table_row(offset, n, n_lines, interp, picked.row);
    let landing = land(x, p, c, &table, draw_uniform(picked.state).xi);
    let below = table_row(offset, n, n_lines, interp, at.below);
    let above = table_row(offset, n, n_lines, interp, at.above);
    let rows = ABSOLUTE_POS * 5;
    out_rows[rows] = at.below;
    out_rows[rows + 1] = at.above;
    out_rows[rows + 2] = picked.row;
    out_rows[rows + 3] = landing.lower - table.first;
    out_rows[rows + 4] = landing.nearer - table.first;
    let values = ABSOLUTE_POS * 4;
    out_values[values] = at.fraction;
    out_values[values + 1] = landing.x;
    out_values[values + 2] = landing.fraction;
    out_values[values + 3] = on_unit_base(landing.x, &at, picked.row, x, &below, &above);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::launch::Buffer;
    use crate::common::pcg32::draw_uniform_cpu;
    use crate::common::rng::expand_seed;
    use crate::{GpuContext, GpuInitError};
    use yamc_nuclide::tables::{Bracket as CpuBracket, Table};

    /// One table for each energy of the grid.
    struct Spectrum {
        x: &'static [f64],
        p: &'static [f64],
        c: &'static [f64],
        linear: bool,
        n_lines: usize,
    }

    const GRID: [f64; 6] = [1.0, 2.0, 4.0, 4.5, 6.0, 9.0];
    const SPECTRA: [Spectrum; 6] = [
        // Rising and falling linear densities.
        Spectrum {
            x: &[0.0, 1.0, 3.0],
            p: &[0.0, 0.6666666666666666, 0.0],
            c: &[0.0, 0.3333333333333333, 1.0],
            linear: true,
            n_lines: 0,
        },
        // A flat linear one, with an interval of no width.
        Spectrum {
            x: &[1.0, 2.0, 2.0, 5.0],
            p: &[0.25, 0.25, 0.25, 0.25],
            c: &[0.0, 0.25, 0.25, 1.0],
            linear: true,
            n_lines: 0,
        },
        // A histogram whose density was not given.
        Spectrum {
            x: &[0.5, 1.5, 4.0],
            p: &[0.0, 0.0, 0.0],
            c: &[0.0, 0.6, 1.0],
            linear: false,
            n_lines: 0,
        },
        // Two lines before a continuum.
        Spectrum {
            x: &[5.0, 7.0, 1.0, 2.0],
            p: &[0.3, 0.3, 0.4, 0.4],
            c: &[0.3, 0.6, 0.6, 1.0],
            linear: true,
            n_lines: 2,
        },
        // Lines only.
        Spectrum {
            x: &[3.0, 4.0],
            p: &[0.5, 0.5],
            c: &[0.5, 1.0],
            linear: false,
            n_lines: 2,
        },
        // One point.
        Spectrum {
            x: &[2.5],
            p: &[1.0],
            c: &[1.0],
            linear: false,
            n_lines: 0,
        },
    ];

    /// Every row drawn, place landed on and value agrees with the CPU's.
    #[test]
    fn gpu_tables_match_the_cpu() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };
        let column = |of: fn(&Spectrum) -> &'static [f64]| -> Vec<f64> {
            SPECTRA.iter().flat_map(of).copied().collect()
        };
        let (x, p, c) = (column(|s| s.x), column(|s| s.p), column(|s| s.c));
        let n: Vec<u32> = SPECTRA.iter().map(|s| s.x.len() as u32).collect();
        let offset: Vec<u32> = (0..n.len()).map(|i| n[..i].iter().sum()).collect();
        let n_lines: Vec<u32> = SPECTRA.iter().map(|s| s.n_lines as u32).collect();
        let interp: Vec<u32> = SPECTRA.iter().map(|s| u32::from(s.linear)).collect();
        // Below, on, between and above the grid's points.
        let at = [0.5, 1.0, 1.3, 2.0, 3.9, 4.2, 4.5, 5.1, 6.0, 7.0, 9.0, 12.0];
        let (mut energies, mut seeds) = (Vec::new(), Vec::new());
        for energy in at {
            for seed in 0..300u32 {
                energies.push(energy);
                seeds.push(seed.wrapping_mul(2_654_435_761));
            }
        }

        let client = ctx.client();
        let rows = Buffer::uninit::<u32>(&client, 5 * seeds.len());
        let values = Buffer::uninit::<f64>(&client, 4 * seeds.len());
        const WG: u32 = 64;
        tabulated_test_kernel::launch(
            &client,
            CubeCount::Static((seeds.len() as u32).div_ceil(WG), 1, 1),
            CubeDim::new_1d(WG),
            Buffer::of(&client, &energies).arg(),
            Buffer::of(&client, &seeds).arg(),
            Buffer::of(&client, &GRID).arg(),
            Buffer::of(&client, &offset).arg(),
            Buffer::of(&client, &n).arg(),
            Buffer::of(&client, &n_lines).arg(),
            Buffer::of(&client, &interp).arg(),
            Buffer::of(&client, &x).arg(),
            Buffer::of(&client, &p).arg(),
            Buffer::of(&client, &c).arg(),
            rows.arg(),
            values.arg(),
        );
        let (rows, values) = (rows.read::<u32>(&client), values.read::<f64>(&client));

        let table = |i: usize| Table {
            x: SPECTRA[i].x,
            p: SPECTRA[i].p,
            c: SPECTRA[i].c,
            linear: SPECTRA[i].linear,
            n_lines: SPECTRA[i].n_lines,
        };
        for (i, (&energy, &seed)) in energies.iter().zip(&seeds).enumerate() {
            let (xi_row, state) = draw_uniform_cpu(expand_seed(seed));
            let (xi, _) = draw_uniform_cpu(state);
            let bracket = CpuBracket::of(&GRID, energy);
            let drawn = bracket.pick(xi_row);
            let landing = table(drawn).at(xi);
            let moved = bracket.on_unit_base(landing.x, drawn, table);
            assert_eq!(
                rows[5 * i..5 * i + 5],
                [
                    bracket.below as u32,
                    bracket.above as u32,
                    drawn as u32,
                    landing.lower as u32,
                    landing.nearer as u32,
                ],
                "energy {energy}, seed {seed}"
            );
            let expected = [bracket.fraction, landing.x, landing.fraction, moved];
            for (gpu, cpu) in values[4 * i..4 * i + 4].iter().zip(expected) {
                assert!(
                    (gpu - cpu).abs() <= 1e-12 * cpu.abs().max(1.0),
                    "energy {energy}, seed {seed}: {gpu} against {cpu}"
                );
            }
        }
    }
}
