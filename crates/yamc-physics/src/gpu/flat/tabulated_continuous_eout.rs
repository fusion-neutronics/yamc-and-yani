//! Tabulated continuous E_out sampler (the GPU kernel's
//! `EOUT_KIND_CONTINUOUS_TABULAR` on the inelastic branch).
//!
//! The table of one of the two incident energies either side is drawn from, and
//! the energy moved to the range between theirs ([`yamc_nuclide::tables`]). The
//! global `histogram_outer` flag, for a histogram in incident energy, takes the
//! lower table as it is.
//!
//! Returns `e_cm` in the laboratory units used by the kernel. Bit-
//! identical to the cubecl kernel's `EOUT_KIND_CONTINUOUS_TABULAR`
//! inelastic branch.

use super::packed::Packed;
use yamc_nuclide::tables::Bracket;
use yamc_rng::next_xi;

/// Interpolation flag for the per-bracket `(x, p, c)` table --
/// `0` selects histogram (linear-in-c on the continuous tail),
/// `1` selects linear-linear (quadratic-in-c on the continuous
/// tail). Mirrors the kernel's u32 codes.
pub const INTERP_HISTOGRAM: u32 = 0;
pub const INTERP_LINLIN: u32 = 1;

/// Sample an outgoing CM-frame energy from a per-slot tabulated
/// continuous distribution with optional discrete head.
///
/// # Arguments
/// * `e_in` -- incident energy.
/// * `energy_grid` -- sorted per-slot incident-energy grid, length `n_e`.
/// * `n_x_per_i` -- number of `(x, p, c)` points at each
///   incident-energy bracket, length `n_e`.
/// * `interp_per_i` -- interpolation flag per bracket, length `n_e`.
/// * `n_discrete_per_i` -- number of discrete points at each bracket
///   (followed by `n_x − n_discrete` continuous points), length `n_e`.
/// * `histogram_outer` -- global flag (`true` ≙ kernel's `u32 == 1`)
///   that disables the stochastic bracket pick AND the bracket-bound
///   stretch. The kernel always draws the bracket-pick `xi_eeb`
///   regardless of this flag, so callers don't need to special-case
///   it to keep RNG schedules aligned.
/// * `x_table`, `p_table`, `c_table` -- flat tables packed
///   variable-length: row `i` occupies `x_offset[i] ..
///   x_offset[i] + n_x_per_i[i]`. Rows are stored back-to-back with no
///   padding.
/// * `x_offset` -- start index of each incident-energy row in the flat
///   `x_table` / `p_table` / `c_table`, length `n_e`.
/// * `state` -- inline PCG RNG state. Advanced 0× when the slot is
///   empty (`n_e == 0`), 1× when the chosen bracket has `n_x < 2`
///   (`xi_eeb` is still drawn), 2× on the happy path
///   (`xi_eeb` + `xi_x`).
///
/// # Returns
/// `Some(e_out)` (clamped to ≥ 0) on success, the row's only point when the
/// chosen bracket has one; `None` when the slot is empty or the chosen
/// bracket has no points.
#[allow(clippy::too_many_arguments)]
pub fn sample_tabulated_continuous_eout(
    e_in: f64,
    energy_grid: &[f64],
    n_x_per_i: &[u32],
    interp_per_i: &[u32],
    n_discrete_per_i: &[u32],
    histogram_outer: bool,
    x_table: &[f64],
    p_table: &[f64],
    c_table: &[f64],
    x_offset: &[u32],
    state: &mut u64,
) -> Option<f64> {
    if energy_grid.is_empty() {
        return None;
    }
    let tables = Packed {
        x: x_table,
        p: p_table,
        c: c_table,
        offset: x_offset,
        len: n_x_per_i,
        interp: interp_per_i,
        n_lines: Some(n_discrete_per_i),
    };
    let bracket = Bracket::of(energy_grid, e_in);
    // Always draw -- the kernel does, so the RNG schedule must too.
    let xi_row = next_xi(state);
    let drawn = if histogram_outer {
        bracket.below
    } else {
        bracket.pick(xi_row)
    };
    let table = tables.table(drawn);
    match table.x {
        [] => return None,
        // One tabulated outgoing energy (e.g. a fixed gamma line stored as a
        // one-point row): all the probability is there. No draw.
        [only] => return Some(*only),
        _ => {}
    }
    let landing = table.at(next_xi(state));
    let e_out = if histogram_outer || landing.is_line {
        landing.x
    } else {
        bracket.on_unit_base(landing.x, drawn, |i| tables.table(i))
    };
    Some(e_out.max(0.0))
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Empty grid → `None`, no RNG advance.
    #[test]
    fn empty_slot_returns_none() {
        let empty_f: [f64; 0] = [];
        let empty_u: [u32; 0] = [];
        let mut state: u64 = 0xC0FFEE;
        let before = state;
        let r = sample_tabulated_continuous_eout(
            5.0e6, &empty_f, &empty_u, &empty_u, &empty_u, false, &empty_f, &empty_f, &empty_f,
            &empty_u, &mut state,
        );
        assert!(r.is_none());
        assert_eq!(state, before);
    }

    /// A one-point row (e.g. a fixed gamma line) emits its point, not `None`
    /// (which would leave the caller's default energy in place), and draws
    /// only the bracket pick, as the GPU kernel does.
    #[test]
    fn one_point_row_emits_its_point_and_empty_row_none() {
        let (grid, n_x, interp, n_disc) = ([1.0e6], [1u32], [0u32], [0u32]);
        let (x, p, c, offset) = ([3.0e4], [0.0], [1.0], [0u32]);
        for e_in in [1.0e5, 1.0e6, 1.406e7] {
            let mut state: u64 = 0xC0FFEE;
            let mut one_draw = state;
            yamc_rng::next_xi(&mut one_draw);
            let r = sample_tabulated_continuous_eout(
                e_in, &grid, &n_x, &interp, &n_disc, false, &x, &p, &c, &offset, &mut state,
            );
            assert_eq!(r, Some(3.0e4), "e_in {e_in}");
            assert_eq!(
                state, one_draw,
                "e_in {e_in}: draws other than the bracket pick"
            );
        }
        // A row with no points has nothing to sample.
        let mut state: u64 = 0xC0FFEE;
        let r = sample_tabulated_continuous_eout(
            1.0e6,
            &grid,
            &[0u32],
            &interp,
            &n_disc,
            false,
            &x,
            &p,
            &c,
            &offset,
            &mut state,
        );
        assert_eq!(r, None);
    }

    /// Return type of [`build_continuous`]: (energy_grid, n_x_per_i,
    /// n_discrete_per_i, interp_per_i, x_table, p_table, c_table, max_x).
    type ContinuousFixture = (
        [f64; 2],
        [u32; 2],
        [u32; 2],
        [u32; 2],
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        usize,
    );

    /// Build a 2-bracket continuous-only synthetic with uniform CDFs
    /// over `[1e5, 2e6]` (bracket 0) and `[2e5, 3e6]` (bracket 1).
    /// At mid-incident-energy the stretched bounds are `[1.5e5, 2.5e6]`.
    fn build_continuous() -> ContinuousFixture {
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [4u32, 4u32];
        let interp_per_i = [INTERP_LINLIN, INTERP_LINLIN];
        let n_discrete_per_i = [0u32, 0u32];
        let max_x: usize = 8;
        let mut x_table = vec![0.0; 2 * max_x];
        let mut p_table = vec![0.0; 2 * max_x];
        let mut c_table = vec![0.0; 2 * max_x];
        let xs0 = [1.0e5, 7.0e5, 1.4e6, 2.0e6];
        let cs0 = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let xs1 = [2.0e5, 8.0e5, 2.2e6, 3.0e6];
        let cs1 = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        x_table[..4].copy_from_slice(&xs0);
        c_table[..4].copy_from_slice(&cs0);
        x_table[max_x..max_x + 4].copy_from_slice(&xs1);
        c_table[max_x..max_x + 4].copy_from_slice(&cs1);
        for j in 0..3 {
            p_table[j] = (cs0[j + 1] - cs0[j]) / (xs0[j + 1] - xs0[j]);
            p_table[max_x + j] = (cs1[j + 1] - cs1[j]) / (xs1[j + 1] - xs1[j]);
        }
        (
            energy_grid,
            n_x_per_i,
            interp_per_i,
            n_discrete_per_i,
            x_table,
            p_table,
            c_table,
            max_x,
        )
    }

    /// With `histogram_outer = false`, the stretched bounds hold and
    /// the empirical mean lies near the midpoint.
    #[test]
    fn continuous_samples_within_stretched_bounds() {
        let (e_grid, n_x, interp, n_disc, x_t, p_t, c_t, max_x) = build_continuous();
        let x_off = [0u32, max_x as u32];
        let mut state: u64 = 0x1234_5678;
        let n = 4_000usize;
        let lo = 1.5e5;
        let hi = 2.5e6;
        let mut sum = 0.0;
        for _ in 0..n {
            let e = sample_tabulated_continuous_eout(
                5.0005e6, &e_grid, &n_x, &interp, &n_disc, false, &x_t, &p_t, &c_t, &x_off,
                &mut state,
            )
            .unwrap();
            assert!((lo..=hi).contains(&e), "e_out {e} outside [{lo}, {hi}]");
            sum += e;
        }
        let mean = sum / n as f64;
        let mid = 0.5 * (lo + hi);
        assert!(
            ((mean - mid) / mid).abs() < 0.10,
            "mean {mean:.4e} should be near midpoint {mid:.4e}"
        );
    }

    /// `histogram_outer = true` suppresses the bracket pick and the
    /// stretch -- the samples must stay within the i_eb bracket's own
    /// bounds, not the stretched interpolated bounds.
    #[test]
    fn histogram_outer_suppresses_stretch() {
        let (e_grid, n_x, interp, n_disc, x_t, p_t, c_t, max_x) = build_continuous();
        let x_off = [0u32, max_x as u32];
        let mut state: u64 = 0xC1A551C5;
        // At E_in = 5e6 we land in bracket 0 (i_eb = 0). With
        // hist_outer = true, bin_e stays at i_eb and no stretch
        // happens -- samples must be in bracket 0's own range
        // [1e5, 2e6].
        for _ in 0..200 {
            let e = sample_tabulated_continuous_eout(
                5.0e6, &e_grid, &n_x, &interp, &n_disc, true, &x_t, &p_t, &c_t, &x_off, &mut state,
            )
            .unwrap();
            assert!(
                (1.0e5..=2.0e6).contains(&e),
                "hist_outer should keep e_out in bracket-0 range, got {e}"
            );
        }
    }

    /// Parity vs the CPU reference `TabulatedProbability::sample`
    /// over a MULTI-line discrete head. A single unified scan would collapse
    /// every discrete line onto index 0, so line 1+ would never be selected and
    /// the first continuous bin's mass would be misattributed to the delta at
    /// x[0]. With `histogram_outer = true` the flat sampler reduces to the
    /// within-bracket CDF inversion, so it must reproduce the CPU's
    /// per-discrete-line probabilities and continuous spectrum (statistically;
    /// the two use different RNGs).
    #[test]
    fn discrete_head_matches_the_scalar_sampler() {
        use rand::{rngs::StdRng, SeedableRng};
        use yamc_nuclide::reaction_product::{TabulatedInterp, TabulatedProbability};

        // 2 discrete lines (1, 2 MeV) + 3-point continuous tail (3, 5, 10 MeV).
        // CDF: line0 owns [0,0.2), line1 [0.2,0.5); continuous starts at 0.5
        // (c[n_disc] == c[n_disc-1], the well-formed convention).
        let x = vec![1.0e6, 2.0e6, 3.0e6, 5.0e6, 1.0e7];
        let c = vec![0.2, 0.5, 0.5, 0.75, 1.0];
        let n_discrete = 2usize;
        // Continuous histogram PDF on the tail; discrete entries unused for
        // selection (CPU returns the exact x[k]).
        let mut p = vec![0.0; 5];
        for k in n_discrete..4 {
            p[k] = (c[k + 1] - c[k]) / (x[k + 1] - x[k]);
        }

        const N: usize = 400_000;
        let cpu_dist = TabulatedProbability::Tabulated {
            x: x.clone(),
            p: p.clone(),
            c: c.clone(),
            interp: TabulatedInterp::Histogram,
            n_discrete,
        };
        let mut rng = StdRng::seed_from_u64(0x103_0103);
        let cpu: Vec<f64> = (0..N).map(|_| cpu_dist.sample(&mut rng)).collect();

        // Flat buffers: single bracket exercised via histogram_outer = true.
        let max_x = 8usize;
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [5u32, 5u32];
        let interp_per_i = [INTERP_HISTOGRAM, INTERP_HISTOGRAM];
        let n_discrete_per_i = [n_discrete as u32, n_discrete as u32];
        let mut x_table = vec![0.0; 2 * max_x];
        let mut p_table = vec![0.0; 2 * max_x];
        let mut c_table = vec![0.0; 2 * max_x];
        for row in 0..2 {
            let off = row * max_x;
            x_table[off..off + 5].copy_from_slice(&x);
            p_table[off..off + 5].copy_from_slice(&p);
            c_table[off..off + 5].copy_from_slice(&c);
        }
        let x_off = [0u32, max_x as u32];
        let mut state: u64 = 0x0103_5EED;
        let flat: Vec<f64> = (0..N)
            .map(|_| {
                sample_tabulated_continuous_eout(
                    5.0e6,
                    &energy_grid,
                    &n_x_per_i,
                    &interp_per_i,
                    &n_discrete_per_i,
                    true, // histogram_outer: suppress bracket pick + stretch
                    &x_table,
                    &p_table,
                    &c_table,
                    &x_off,
                    &mut state,
                )
                .unwrap()
            })
            .collect();

        // Per-discrete-line selection probability, both paths.
        let frac = |v: &[f64], e: f64| {
            v.iter().filter(|&&x| (x - e).abs() < 1.0).count() as f64 / v.len() as f64
        };
        let (c0, f0) = (frac(&cpu, 1.0e6), frac(&flat, 1.0e6));
        let (c1, f1) = (frac(&cpu, 2.0e6), frac(&flat, 2.0e6));
        eprintln!("discrete line0: cpu {c0:.4} flat {f0:.4} | line1: cpu {c1:.4} flat {f1:.4}");
        // Both lines must be selected near their true weights (0.2, 0.3). A
        // single unified scan gives line0 ~= 0.5 and line1 ~= 0.0.
        assert!(
            (c0 - 0.2).abs() < 0.01 && (f0 - 0.2).abs() < 0.01,
            "line0 prob off"
        );
        assert!(
            (c1 - 0.3).abs() < 0.01 && (f1 - 0.3).abs() < 0.01,
            "line1 prob off"
        );
        assert!((c0 - f0).abs() < 0.01, "line0 cpu-vs-flat differ");
        assert!((c1 - f1).abs() < 0.01, "line1 cpu-vs-flat differ");

        // Continuous-tail mean (samples not on a discrete line) must agree.
        let cont_mean = |v: &[f64]| {
            let s: Vec<f64> = v
                .iter()
                .copied()
                .filter(|&x| (x - 1.0e6).abs() >= 1.0 && (x - 2.0e6).abs() >= 1.0)
                .collect();
            s.iter().sum::<f64>() / s.len() as f64
        };
        let (cm, fm) = (cont_mean(&cpu), cont_mean(&flat));
        eprintln!("continuous mean: cpu {cm:.4e} flat {fm:.4e}");
        assert!(
            ((cm - fm) / cm).abs() < 0.02,
            "continuous-tail mean cpu {cm:.4e} vs flat {fm:.4e} differ >2%"
        );
    }

    /// Discrete head: a single discrete line at `x = 1.5e6` samples
    /// exactly that energy, with no stretch.
    #[test]
    fn discrete_line_samples_exactly() {
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [2u32, 2u32];
        let interp_per_i = [INTERP_HISTOGRAM, INTERP_HISTOGRAM];
        let n_discrete_per_i = [1u32, 1u32];
        let max_x: usize = 4;
        let mut x_table = vec![0.0; 2 * max_x];
        let mut p_table = vec![0.0; 2 * max_x];
        let mut c_table = vec![0.0; 2 * max_x];
        for row in 0..2 {
            let off = row * max_x;
            x_table[off] = 1.5e6;
            x_table[off + 1] = 1.5e6;
            p_table[off] = 1.0;
            c_table[off] = 1.0;
            c_table[off + 1] = 1.0;
        }
        let x_off = [0u32, max_x as u32];
        let mut state: u64 = 0xABCDEF;
        for _ in 0..100 {
            let e = sample_tabulated_continuous_eout(
                5.0e6,
                &energy_grid,
                &n_x_per_i,
                &interp_per_i,
                &n_discrete_per_i,
                false,
                &x_table,
                &p_table,
                &c_table,
                &x_off,
                &mut state,
            )
            .unwrap();
            assert!(
                (e - 1.5e6).abs() < 1.0,
                "discrete line should sample 1.5e6 exactly, got {e}"
            );
        }
    }
}
