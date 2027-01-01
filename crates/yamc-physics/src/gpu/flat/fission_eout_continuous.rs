//! Fission outgoing-energy sampler for the per-material tabulated
//! ContinuousTabular distribution (`EOUT_KIND_CONTINUOUS_TABULAR`
//! on the fission branch).
//!
//! The table of one of the two incident energies either side is drawn from, and
//! the energy moved to the range between theirs ([`yamc_nuclide::tables`]), as
//! `tabulated_continuous_eout` does but without discrete lines. Matches the
//! cubecl kernel's fission branch draw for draw.

use super::packed::Packed;
use yamc_nuclide::tables::Bracket;
use yamc_rng::next_xi;

/// Sample an outgoing CM-frame fission energy from a per-material
/// tabulated `(E_in, x, CDF)` distribution.
///
/// # Arguments
/// * `e_in` -- incident energy.
/// * `energy_grid` -- sorted per-material incident-energy grid of
///   length `n_e`.
/// * `n_x_per_i` -- number of `(x, cdf)` points at each incident-energy
///   bracket, length `n_e`.
/// * `x_table`, `cdf_table`, `p_table` -- flat tables packed
///   variable-length: row `i` occupies `x_offset[i] ..
///   x_offset[i] + n_x_per_i[i]`. Rows are stored back-to-back with no
///   padding. `p_table` is the PDF normalized like `cdf_table`; it is not
///   read in a histogram row, which can leave it at zero.
/// * `x_offset` -- start index of each incident-energy row in the flat
///   `x_table` / `cdf_table` / `p_table`, length `n_e`.
/// * `interp_per_i` -- per-row interpolation code, length `n_e`:
///   `0` histogram, `1` lin-lin.
/// * `state` -- inline PCG RNG state, advanced 2× (one for the
///   bracket pick `ξ_feeb`, one for the CDF inversion `ξ_fx`).
///
/// # Returns
/// `Some(e_out)` when the slot has data and the inversion produces
/// a valid positive energy (clamped to `1e-6` if the table itself
/// is all zeros at this bracket). `None` when the slot is empty
/// (`n_e == 0`) or the chosen bracket has fewer than 2 (x, cdf)
/// points -- callers fall back to the Watt rejection branch.
#[allow(clippy::too_many_arguments)]
pub fn sample_fission_eout_continuous(
    e_in: f64,
    energy_grid: &[f64],
    n_x_per_i: &[u32],
    x_table: &[f64],
    cdf_table: &[f64],
    p_table: &[f64],
    x_offset: &[u32],
    interp_per_i: &[u32],
    state: &mut u64,
) -> Option<f64> {
    if energy_grid.is_empty() {
        return None;
    }
    let tables = Packed {
        x: x_table,
        p: p_table,
        c: cdf_table,
        offset: x_offset,
        len: n_x_per_i,
        interp: interp_per_i,
        n_lines: None,
    };
    let bracket = Bracket::of(energy_grid, e_in);
    let drawn = bracket.pick(next_xi(state));
    let table = tables.table(drawn);
    if table.x.len() < 2 {
        return None;
    }
    let e_out = bracket.on_unit_base(table.at(next_xi(state)).x, drawn, |i| tables.table(i));
    Some(if e_out > 0.0 { e_out } else { 1.0e-6 })
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Histogram-consistent PDF for the strided test tables: within each
    /// row, `p[k] = (c[k+1] - c[k]) / (x[k+1] - x[k])` and the last point
    /// repeats the last bin's value. With `interp == 0` the inversion
    /// never reads it, but keeping the tables self-consistent mirrors
    /// production packing.
    fn dcdx_pdf(
        x_table: &[f64],
        cdf_table: &[f64],
        x_offset: &[u32],
        n_x_per_i: &[u32],
    ) -> Vec<f64> {
        let mut p = vec![0.0; x_table.len()];
        for (i, &off) in x_offset.iter().enumerate() {
            let off = off as usize;
            let n = n_x_per_i[i] as usize;
            if n < 2 {
                continue;
            }
            for k in 0..n - 1 {
                let dx = x_table[off + k + 1] - x_table[off + k];
                if dx > 0.0 {
                    p[off + k] = (cdf_table[off + k + 1] - cdf_table[off + k]) / dx;
                }
            }
            p[off + n - 1] = p[off + n - 2];
        }
        p
    }

    /// Empty grid → `None`, no state advance.
    #[test]
    fn fission_eout_returns_none_for_empty_slot() {
        let empty_f: [f64; 0] = [];
        let empty_u: [u32; 0] = [];
        let mut state: u64 = 0xC0FFEE;
        let before = state;
        let r = sample_fission_eout_continuous(
            5.0e6, &empty_f, &empty_u, &empty_f, &empty_f, &empty_f, &empty_u, &empty_u, &mut state,
        );
        assert!(r.is_none());
        assert_eq!(state, before, "empty slot must not advance RNG state");
    }

    /// Single-point grid where the chosen bracket has `n_x < 2`
    /// → `None`, RNG advances exactly once (the bracket pick draw)
    /// before the early return.
    #[test]
    fn fission_eout_returns_none_when_chosen_bracket_too_narrow() {
        // 2 brackets, second has only 1 point.
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [4u32, 1u32];
        let max_x: usize = 8;
        let mut x_table = vec![0.0; 2 * max_x];
        let mut cdf_table = vec![0.0; 2 * max_x];
        // Bracket 0: x = [1e5, 5e5, 1e6, 2e6], cdf = [0, 0.3, 0.7, 1.0]
        for (j, &(x, c)) in [(1.0e5, 0.0), (5.0e5, 0.3), (1.0e6, 0.7), (2.0e6, 1.0)]
            .iter()
            .enumerate()
        {
            x_table[j] = x;
            cdf_table[j] = c;
        }
        // Bracket 1: only x[0] populated -- degenerate.
        x_table[max_x] = 1.0e5;
        // Force E_in into bracket 1 with r_eb = 1.0 so the stochastic
        // pick always lands on bin_e = 1 (`r_eb > xi` always true
        // since xi ∈ (0, 1]).
        let e_in = 2.0e7; // above e_last → r_eb = 1.0, i_eb = 0
        let x_off = [0u32, max_x as u32];
        let p_table = dcdx_pdf(&x_table, &cdf_table, &x_off, &n_x_per_i);
        let interp = [0u32, 0u32];
        let mut state: u64 = 42;
        let r = sample_fission_eout_continuous(
            e_in,
            &energy_grid,
            &n_x_per_i,
            &x_table,
            &cdf_table,
            &p_table,
            &x_off,
            &interp,
            &mut state,
        );
        assert!(
            r.is_none(),
            "expected None on degenerate bracket, got {r:?}"
        );
    }

    /// Happy path: with both adjacent brackets carrying valid data,
    /// the sampled CM energy lies within the interpolated bracket
    /// bounds `[e_1, e_k]` (after the stretch step). Drives 4k
    /// samples through a 2-bracket synthetic distribution where
    /// bracket 0 covers `[1e5, 2e6]` and bracket 1 covers
    /// `[2e5, 3e6]`; at midpoint E_in the stretched bounds are
    /// `[1.5e5, 2.5e6]`.
    #[test]
    fn fission_eout_samples_within_stretched_bounds() {
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [4u32, 4u32];
        let max_x: usize = 8;
        let mut x_table = vec![0.0; 2 * max_x];
        let mut cdf_table = vec![0.0; 2 * max_x];
        // Bracket 0: x = [1e5, 6e5, 1.4e6, 2e6], cdf = [0, 0.3, 0.7, 1.0]
        for (j, &(x, c)) in [(1.0e5, 0.0), (6.0e5, 0.3), (1.4e6, 0.7), (2.0e6, 1.0)]
            .iter()
            .enumerate()
        {
            x_table[j] = x;
            cdf_table[j] = c;
        }
        // Bracket 1: x = [2e5, 8e5, 2.2e6, 3e6], cdf = [0, 0.3, 0.7, 1.0]
        for (j, &(x, c)) in [(2.0e5, 0.0), (8.0e5, 0.3), (2.2e6, 0.7), (3.0e6, 1.0)]
            .iter()
            .enumerate()
        {
            x_table[max_x + j] = x;
            cdf_table[max_x + j] = c;
        }

        // E_in = 5.0005e6 → r_eb ≈ 0.5; stretched bounds:
        //   e_1 = 1e5 + 0.5·(2e5 - 1e5) = 1.5e5
        //   e_k = 2e6 + 0.5·(3e6 - 2e6) = 2.5e6
        let e_in = 5.0005e6;
        let lo = 1.5e5;
        let hi = 2.5e6;
        let x_off = [0u32, max_x as u32];
        let p_table = dcdx_pdf(&x_table, &cdf_table, &x_off, &n_x_per_i);
        let interp = [0u32, 0u32];
        let mut state: u64 = 0xBEEFCAFE;
        let n = 4_000usize;
        let mut sum = 0.0;
        for _ in 0..n {
            let e_out = sample_fission_eout_continuous(
                e_in,
                &energy_grid,
                &n_x_per_i,
                &x_table,
                &cdf_table,
                &p_table,
                &x_off,
                &interp,
                &mut state,
            )
            .expect("happy path should always return Some");
            assert!(
                (lo..=hi).contains(&e_out),
                "e_out {e_out} fell outside stretched bounds [{lo}, {hi}]"
            );
            sum += e_out;
        }
        // Mean should lie in the middle of the stretched range
        // (CDF is symmetric in this construction).
        let mean = sum / n as f64;
        let mid = 0.5 * (lo + hi);
        let rel_err = ((mean - mid) / mid).abs();
        assert!(
            rel_err < 0.10,
            "mean {mean:.4e} differs from midpoint {mid:.4e} by {rel_err:.3} (>10%)"
        );
    }

    /// Below-range E_in clamps to the first bracket (`i_eb = 0`,
    /// `r_eb = 0.0`); the stochastic pick always lands on
    /// `bin_e = 0` (no second bracket reachable with `r_eb = 0`).
    #[test]
    fn fission_eout_below_range_clamps_to_first_bracket() {
        let energy_grid = [1.0e6, 1.0e7];
        let n_x_per_i = [3u32, 3u32];
        let max_x: usize = 8;
        let mut x_table = vec![0.0; 2 * max_x];
        let mut cdf_table = vec![0.0; 2 * max_x];
        // Bracket 0: x = [10, 20, 30], cdf = [0, 0.5, 1.0]
        for (j, &(x, c)) in [(10.0, 0.0), (20.0, 0.5), (30.0, 1.0)].iter().enumerate() {
            x_table[j] = x;
            cdf_table[j] = c;
        }
        // Bracket 1: x = [1000, 2000, 3000] -- easy to detect if
        // anything leaks through.
        for (j, &(x, c)) in [(1000.0, 0.0), (2000.0, 0.5), (3000.0, 1.0)]
            .iter()
            .enumerate()
        {
            x_table[max_x + j] = x;
            cdf_table[max_x + j] = c;
        }
        // E_in = 1 eV -- well below grid[0]; with the stretch step
        // off (only `bin_e = 0` reachable and `r_eb = 0`), e_sampled
        // must lie in [10, 30].
        let x_off = [0u32, max_x as u32];
        let p_table = dcdx_pdf(&x_table, &cdf_table, &x_off, &n_x_per_i);
        let interp = [0u32, 0u32];
        let mut state: u64 = 7;
        for _ in 0..200 {
            let e_out = sample_fission_eout_continuous(
                1.0,
                &energy_grid,
                &n_x_per_i,
                &x_table,
                &cdf_table,
                &p_table,
                &x_off,
                &interp,
                &mut state,
            )
            .unwrap();
            assert!(
                (10.0..=30.0).contains(&e_out),
                "below-range E_in should sample bracket 0 only, got {e_out}"
            );
        }
    }

    /// Interp-aware inversion: a single-bracket row whose PDF rises
    /// linearly from 0 (`x = [0, 1e6]`, `p = [0, 2e-6]`, `c = [0, 1]`)
    /// sampled with `interp = 1` (lin-lin) must reproduce the triangular
    /// distribution's mean `2/3 · 1e6`; the SAME table with `interp = 0`
    /// must keep the legacy linear-in-c behaviour (uniform in x, mean
    /// `1/2 · 1e6`). Guards both directions.
    #[test]
    fn fission_eout_linlin_row_uses_pdf_quadratic_inversion() {
        let energy_grid = [1.0e6];
        let n_x_per_i = [2u32];
        let x_table = [0.0, 1.0e6];
        let p_table = [0.0, 2.0e-6];
        let cdf_table = [0.0, 1.0];
        let x_off = [0u32];
        let n = 200_000usize;

        // Lin-lin: E[x] of p(x) = 2x/(1e6)^2 on [0, 1e6] is 2/3 · 1e6.
        let interp_linlin = [1u32];
        let mut state: u64 = 0xF15510;
        let mut sum = 0.0;
        for _ in 0..n {
            sum += sample_fission_eout_continuous(
                1.0e6,
                &energy_grid,
                &n_x_per_i,
                &x_table,
                &cdf_table,
                &p_table,
                &x_off,
                &interp_linlin,
                &mut state,
            )
            .expect("lin-lin row should always sample");
        }
        let mean = sum / n as f64;
        let expect = 2.0 / 3.0 * 1.0e6;
        let rel = ((mean - expect) / expect).abs();
        assert!(
            rel < 0.01,
            "lin-lin mean {mean:.4e} differs from {expect:.4e} by {rel:.4} (>1%)"
        );

        // Histogram code on the same table: legacy linear-in-c, mean 0.5e6.
        let interp_hist = [0u32];
        let mut state: u64 = 0xF15511;
        let mut sum = 0.0;
        for _ in 0..n {
            sum += sample_fission_eout_continuous(
                1.0e6,
                &energy_grid,
                &n_x_per_i,
                &x_table,
                &cdf_table,
                &p_table,
                &x_off,
                &interp_hist,
                &mut state,
            )
            .expect("histogram row should always sample");
        }
        let mean = sum / n as f64;
        let expect = 0.5e6;
        let rel = ((mean - expect) / expect).abs();
        assert!(
            rel < 0.01,
            "histogram mean {mean:.4e} differs from {expect:.4e} by {rel:.4} (>1%)"
        );
    }
}
