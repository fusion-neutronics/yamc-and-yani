//! Correlated angle-energy sampler (the GPU kernel's
//! `EOUT_KIND_CORRELATED`).
//!
//! Joint `(E_out, μ)` distribution: the energy as in
//! `tabulated_continuous_eout`, without its `histogram_outer` flag, and the
//! angle from a table of its own at the nearer outgoing energy.
//!
//! Matches the cubecl kernel's `EOUT_KIND_CORRELATED` branch draw for draw: the
//! row, the energy, the angle.

use super::packed::Packed;
use yamc_nuclide::tables::Bracket;
use yamc_rng::next_xi;

/// Interpolation flag for both the `(x, p, c)` and `(mu, pdf, cdf)`
/// sub-tables -- `0` selects histogram (linear-in-c), `1` selects
/// linear-linear (quadratic-in-c on the continuous tail).
pub const INTERP_HISTOGRAM: u32 = 0;
pub const INTERP_LINLIN: u32 = 1;

/// Sample a coupled `(E_out, μ)` pair from a correlated angle-energy
/// distribution.
///
/// # Arguments
/// * `e_in` -- incident energy.
/// * `energy_grid` -- sorted per-slot incident-energy grid, length
///   `n_e`.
/// * `n_x_per_i` -- number of `(x, p, c)` E_out points at each
///   incident-energy bracket, length `n_e`.
/// * `interp_per_i` -- E_out interpolation flag per bracket,
///   length `n_e`.
/// * `n_discrete_per_i` -- number of discrete E_out points at each
///   bracket (followed by `n_x − n_discrete` continuous points),
///   length `n_e`.
/// * `x_table`, `p_table`, `c_table` -- tight, full E_out tables
///   (one entry per global x-point). Row `i`'s points
///   start at `x_offset[i]`.
/// * `n_mu_per_j` -- number of `(mu, pdf, cdf)` points at each
///   `(bracket, E_out)` bin, one entry per global x-point.
/// * `mu_interp_per_j` -- μ interpolation flag at each
///   `(bracket, E_out)` bin, one entry per global x-point.
/// * `mu_table`, `mu_pdf_table`, `mu_cdf_table` -- tight, full μ
///   sub-tables (one entry per global mu point). The sub-table for
///   global x-point `g` starts at `mu_offset[g]`.
/// * `x_offset` -- per-E_in-row CSR base: global x-point
///   index where row `i`'s `(x, p, c)` points start. Length `n_e`.
/// * `mu_offset` -- per-x-point CSR base: global mu-point
///   index where x-point `g`'s `(mu, pdf, cdf)` sub-table starts.
///   Indexed by the global x-point index `x_offset[bin_e] + j`.
/// * `state` -- inline PCG RNG state.
///
/// # Returns
/// `Some((e_out, Some(mu)))` when both E_out and μ are sampled.
/// `Some((e_out, None))` when E_out is sampled but the chosen
/// `(bin_e, j)` bin has no μ sub-table -- the caller keeps its
/// existing μ value (typically the per-MT angular-table sample or the
/// isotropic fallback). `None` when the slot is empty or the chosen E_out
/// bracket has fewer than 2 `(x, c)` points.
#[allow(clippy::too_many_arguments)]
pub fn sample_correlated_angle_energy(
    e_in: f64,
    energy_grid: &[f64],
    n_x_per_i: &[u32],
    interp_per_i: &[u32],
    n_discrete_per_i: &[u32],
    x_table: &[f64],
    p_table: &[f64],
    c_table: &[f64],
    n_mu_per_j: &[u32],
    mu_interp_per_j: &[u32],
    mu_table: &[f64],
    mu_pdf_table: &[f64],
    mu_cdf_table: &[f64],
    x_offset: &[u32],
    mu_offset: &[u32],
    state: &mut u64,
) -> Option<(f64, Option<f64>)> {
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
    let drawn = bracket.pick(next_xi(state));
    let table = tables.table(drawn);
    if table.x.len() < 2 {
        return None;
    }
    let landing = table.at(next_xi(state));
    let e_out = if landing.is_line {
        landing.x
    } else {
        bracket.on_unit_base(landing.x, drawn, |i| tables.table(i))
    };

    // The law tabulates μ AT the outgoing energies, so the nearer one supplies
    // it. Taking the lower one throughout is not a rounding difference: the
    // sub-tables at adjacent points differ most exactly where the spectrum falls
    // off, so on W184 MT91 at 14.06 MeV it would double the population above
    // 12.84 MeV and cut the bin below it by 4.6%.
    let cosines = Packed {
        x: mu_table,
        p: mu_pdf_table,
        c: mu_cdf_table,
        offset: mu_offset,
        len: n_mu_per_j,
        interp: mu_interp_per_j,
        n_lines: None,
    }
    .table(x_offset[drawn] as usize + landing.nearer);
    let mu = (cosines.x.len() >= 2).then(|| cosines.at(next_xi(state)).x.clamp(-1.0, 1.0));
    Some((e_out.max(0.0), mu))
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
        let mut state: u64 = 0xDEADBEEF;
        let before = state;
        let r = sample_correlated_angle_energy(
            5.0e6, &empty_f, &empty_u, &empty_u, &empty_u, &empty_f, &empty_f, &empty_f, &empty_u,
            &empty_u, &empty_f, &empty_f, &empty_f, &empty_u, &empty_u, &mut state,
        );
        assert!(r.is_none());
        assert_eq!(state, before);
    }

    /// 2-bracket synthetic with uniform E_out CDFs and a forward-
    /// peaked μ sub-table at every (i, j). Mean μ over many draws
    /// must be > 0; mean e_out lies within the stretched bounds.
    #[test]
    fn correlated_samples_forward_peak() {
        let max_x = 4usize;
        let max_mu = 4usize;
        let n_e = 2usize;
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [3u32, 3u32];
        let interp_per_i = [INTERP_LINLIN, INTERP_LINLIN];
        let n_discrete_per_i = [0u32, 0u32];

        let mut x_table = vec![0.0; n_e * max_x];
        let mut p_table = vec![0.0; n_e * max_x];
        let mut c_table = vec![0.0; n_e * max_x];
        // Bracket 0: x = [1e5, 1e6, 2e6]; uniform CDF.
        // Bracket 1: x = [2e5, 1.5e6, 3e6]; uniform CDF.
        let xs0 = [1.0e5, 1.0e6, 2.0e6];
        let xs1 = [2.0e5, 1.5e6, 3.0e6];
        let cs = [0.0, 0.5, 1.0];
        x_table[..3].copy_from_slice(&xs0);
        c_table[..3].copy_from_slice(&cs);
        x_table[max_x..max_x + 3].copy_from_slice(&xs1);
        c_table[max_x..max_x + 3].copy_from_slice(&cs);
        for j in 0..2 {
            p_table[j] = (cs[j + 1] - cs[j]) / (xs0[j + 1] - xs0[j]);
            p_table[max_x + j] = (cs[j + 1] - cs[j]) / (xs1[j + 1] - xs1[j]);
        }

        // Forward-peaked μ sub-table at every (i, j) bin: μ uniform
        // on [0.5, 1.0] with CDF [0, 1]. 2 points each.
        let n_mu_per_j = vec![2u32; n_e * max_x];
        let mu_interp_per_j = vec![INTERP_LINLIN; n_e * max_x];
        let mut mu_table = vec![0.0; n_e * max_x * max_mu];
        let mut mu_pdf_table = vec![0.0; n_e * max_x * max_mu];
        let mut mu_cdf_table = vec![0.0; n_e * max_x * max_mu];
        for ij in 0..n_e * max_x {
            let off = ij * max_mu;
            mu_table[off] = 0.5;
            mu_table[off + 1] = 1.0;
            mu_pdf_table[off] = 2.0;
            mu_pdf_table[off + 1] = 2.0;
            mu_cdf_table[off] = 0.0;
            mu_cdf_table[off + 1] = 1.0;
        }
        // CSR offsets for the dense fixture: row `i` starts at `i * max_x`,
        // and x-point `g`'s mu sub-table at `g * max_mu`.
        let x_offset: Vec<u32> = (0..n_e).map(|i| (i * max_x) as u32).collect();
        let mu_offset: Vec<u32> = (0..n_e * max_x).map(|g| (g * max_mu) as u32).collect();

        let mut state: u64 = 0xCAFEBABE;
        let n = 4_000usize;
        let mut sum_mu = 0.0;
        let mut sum_e = 0.0;
        for _ in 0..n {
            let (e, mu_opt) = sample_correlated_angle_energy(
                5.0e6,
                &energy_grid,
                &n_x_per_i,
                &interp_per_i,
                &n_discrete_per_i,
                &x_table,
                &p_table,
                &c_table,
                &n_mu_per_j,
                &mu_interp_per_j,
                &mu_table,
                &mu_pdf_table,
                &mu_cdf_table,
                &x_offset,
                &mu_offset,
                &mut state,
            )
            .unwrap();
            let mu = mu_opt.expect("μ sub-table is populated everywhere");
            assert!((0.5..=1.0).contains(&mu), "μ {mu} should be in [0.5, 1]");
            sum_e += e;
            sum_mu += mu;
        }
        let mean_mu = sum_mu / n as f64;
        let mean_e = sum_e / n as f64;
        // Mean μ should be ≈ 0.75 (midpoint of [0.5, 1.0]).
        assert!(
            (0.70..=0.80).contains(&mean_mu),
            "mean μ {mean_mu} should be ≈ 0.75 (forward peak [0.5, 1])"
        );
        // Stretched E_out bounds at midpoint: [1.5e5, 2.5e6].
        assert!(
            (5.0e5..=2.5e6).contains(&mean_e),
            "mean e_out {mean_e} should fall in stretched bounds"
        );
    }

    /// The angular sub-table comes from the NEARER of the two
    /// bracketing E_out points, not always the lower one.
    ///
    /// The law tabulates μ AT the E_out grid points, so a sample landing
    /// strictly inside `[x_j, x_j+1]` has two candidates, and the reference
    /// (`CorrelatedAngleEnergy::sample`) takes whichever the sampled CDF
    /// value is closer to.
    ///
    /// Every other test in this module uses the SAME μ sub-table at every
    /// `(i, j)`, which cannot tell this rule from always taking `j`. Here the
    /// two ends of the single E_out bracket disagree completely: μ = -1 at
    /// point 0, μ = +1 at point 1. The sign of the sampled μ then reports
    /// which end was used, and the CDF is uniform, so the lower half of the
    /// draws must take point 0 and the upper half point 1.
    #[test]
    fn mu_sub_table_comes_from_the_nearer_e_out_point() {
        let n_e = 2usize;
        let max_x = 2usize;
        let max_mu = 2usize;
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [2u32, 2u32];
        let interp_per_i = [INTERP_LINLIN, INTERP_LINLIN];
        let n_discrete_per_i = [0u32, 0u32];

        // One E_out bracket per incident point, uniform CDF 0 -> 1.
        let x_table = vec![1.0e6, 2.0e6, 1.0e6, 2.0e6];
        let p_table = vec![1.0e-6, 1.0e-6, 1.0e-6, 1.0e-6];
        let c_table = vec![0.0, 1.0, 0.0, 1.0];

        // μ sub-tables: point 0 is a hard backward delta-ish table on
        // [-1, -0.9], point 1 a forward one on [0.9, 1].
        let n_mu_per_j = vec![2u32; n_e * max_x];
        let mu_interp_per_j = vec![INTERP_LINLIN; n_e * max_x];
        let mut mu_table = vec![0.0; n_e * max_x * max_mu];
        let mut mu_pdf_table = vec![0.0; n_e * max_x * max_mu];
        let mut mu_cdf_table = vec![0.0; n_e * max_x * max_mu];
        for g in 0..n_e * max_x {
            let off = g * max_mu;
            let backward = g % max_x == 0;
            mu_table[off] = if backward { -1.0 } else { 0.9 };
            mu_table[off + 1] = if backward { -0.9 } else { 1.0 };
            mu_pdf_table[off] = 10.0;
            mu_pdf_table[off + 1] = 10.0;
            mu_cdf_table[off] = 0.0;
            mu_cdf_table[off + 1] = 1.0;
        }
        let x_offset: Vec<u32> = (0..n_e).map(|i| (i * max_x) as u32).collect();
        let mu_offset: Vec<u32> = (0..n_e * max_x).map(|g| (g * max_mu) as u32).collect();

        let mut state: u64 = 0x5EED_1234;
        let n = 20_000usize;
        let mut forward = 0usize;
        for _ in 0..n {
            let (_e, mu) = sample_correlated_angle_energy(
                5.0e6,
                &energy_grid,
                &n_x_per_i,
                &interp_per_i,
                &n_discrete_per_i,
                &x_table,
                &p_table,
                &c_table,
                &n_mu_per_j,
                &mu_interp_per_j,
                &mu_table,
                &mu_pdf_table,
                &mu_cdf_table,
                &x_offset,
                &mu_offset,
                &mut state,
            )
            .unwrap();
            if mu.expect("mu table present") > 0.0 {
                forward += 1;
            }
        }
        let frac = forward as f64 / n as f64;
        // Uniform CDF: half the draws sit nearer the upper E_out point.
        // Taking `j` unconditionally gives 0.0 here.
        assert!(
            (0.47..=0.53).contains(&frac),
            "forward fraction {frac} should be ~0.5; taking the lower E_out \
             point unconditionally gives 0.0"
        );
    }

    /// When the chosen `(bin_e, j)` bin has no μ table, the sampler
    /// returns `mu = None` so the caller can keep its existing μ
    /// value (e.g. the per-MT angular-table sample or the isotropic
    /// fallback).
    #[test]
    fn returns_none_mu_when_no_mu_table() {
        let max_x = 4usize;
        let max_mu = 4usize;
        let n_e = 2usize;
        let energy_grid = [1.0e3, 1.0e7];
        let n_x_per_i = [3u32, 3u32];
        let interp_per_i = [INTERP_LINLIN, INTERP_LINLIN];
        let n_discrete_per_i = [0u32, 0u32];

        let mut x_table = vec![0.0; n_e * max_x];
        let mut p_table = vec![0.0; n_e * max_x];
        let mut c_table = vec![0.0; n_e * max_x];
        let xs = [1.0e5, 1.0e6, 2.0e6];
        let cs = [0.0, 0.5, 1.0];
        for row in 0..n_e {
            let off = row * max_x;
            x_table[off..off + 3].copy_from_slice(&xs);
            c_table[off..off + 3].copy_from_slice(&cs);
            for j in 0..2 {
                p_table[off + j] = (cs[j + 1] - cs[j]) / (xs[j + 1] - xs[j]);
            }
        }
        // No μ data anywhere -- n_mu_per_j all zero.
        let n_mu_per_j = vec![0u32; n_e * max_x];
        let mu_interp_per_j = vec![INTERP_LINLIN; n_e * max_x];
        let mu_table = vec![0.0; n_e * max_x * max_mu];
        let mu_pdf_table = vec![0.0; n_e * max_x * max_mu];
        let mu_cdf_table = vec![0.0; n_e * max_x * max_mu];
        // CSR offsets for the dense fixture.
        let x_offset: Vec<u32> = (0..n_e).map(|i| (i * max_x) as u32).collect();
        let mu_offset: Vec<u32> = (0..n_e * max_x).map(|g| (g * max_mu) as u32).collect();

        let mut state: u64 = 1;
        let (_e, mu_opt) = sample_correlated_angle_energy(
            5.0e6,
            &energy_grid,
            &n_x_per_i,
            &interp_per_i,
            &n_discrete_per_i,
            &x_table,
            &p_table,
            &c_table,
            &n_mu_per_j,
            &mu_interp_per_j,
            &mu_table,
            &mu_pdf_table,
            &mu_cdf_table,
            &x_offset,
            &mu_offset,
            &mut state,
        )
        .unwrap();
        assert!(
            mu_opt.is_none(),
            "expected None for μ when no sub-table data is present, got {mu_opt:?}"
        );
    }
}
