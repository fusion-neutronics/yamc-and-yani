//! Shared correlated angle-energy outgoing-energy sampler (ENDF File-6 Law-1,
//! `CorrelatedAngleEnergy`).
//!
//! The energy half of `yamc_physics::gpu::flat::correlated_angle_energy`, on the
//! steps in [`super::tabulated`]. The caller draws the angle, from the table of
//! the outgoing energy at the `mu_idx_off` returned, with
//! [`invert_angle_cdf`](super::angle_cdf_invert::invert_angle_cdf()). When the
//! chosen row has fewer than two points `valid` is 0 and only the row has been
//! drawn. Matches the CPU draw for draw, and in value to a few ULPs
//! (`gpu_correlated_angle_energy_matches_flat`).

use super::tabulated::{bracket, land, on_unit_base, pick, table_row};
#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
use cubecl::prelude::*;

/// Result of [`sample_correlated_eout()`]: the sampled outgoing energy, the flat
/// offset into the `corr_mu_*` buffers' index dimension for the matching
/// angular sub-table (`x_off + j`, valid only when `valid == 1`), a `valid`
/// flag (`1` when the chosen E_in slice had >= 2 outgoing points and both
/// `e_out` and `mu_idx_off` are meaningful), and the advanced PCG-32 state.
#[derive(CubeType)]
pub struct CorrelatedEoutSample {
    pub e_out: f64,
    pub mu_idx_off: u32,
    pub valid: u32,
    pub state: u64,
}

/// Sample a correlated (File-6 Law-1) outgoing energy. `eg_off_c` is the slot's
/// global base ae-row into the per-incident-energy buffers
/// (`corr_ae_offset[mat_slot]` with tight CSR storage);
/// `corr_x_offset` gives the global x-point start of each ae-row's
/// `(x, cdf, p)` points in the flat `corr_x` / `corr_cdf` / `corr_p` arrays
/// (row `eg_off_c + bin_e` starts at `corr_x_offset[eg_off_c + bin_e]`). The
/// flat buffers (`corr_energy_grid`, `corr_n_x`, `corr_x`, `corr_cdf`,
/// `corr_p`, `corr_interp`, `corr_n_discrete`) are the kernel's corr_*
/// outgoing-energy buffers. Returns the sampled energy, the `mu_idx_off` (the
/// global x-point index of the chosen E_out bin, used by the caller to read
/// the matching mu sub-table via `corr_mu_offset[mu_idx_off]`), the `valid`
/// flag, and the advanced `state`.
#[cube]
pub fn sample_correlated_eout(
    energy: f64,
    eg_off_c: u32,
    n_corr: u32,
    corr_x_offset: &[u32],
    corr_energy_grid: &[f64],
    corr_n_x: &[u32],
    corr_x: &[f64],
    corr_cdf: &[f64],
    corr_p: &[f64],
    corr_interp: &[u32],
    corr_n_discrete: &[u32],
    state_in: u64,
) -> CorrelatedEoutSample {
    let mut e_out = 0.0_f64;
    let mut mu_idx_off = 0u32;
    let mut valid = 0u32;
    let at = bracket(corr_energy_grid, eg_off_c, n_corr, energy);
    let picked = pick(&at, state_in);
    let mut state = picked.state;
    let table = table_row(
        corr_x_offset,
        corr_n_x,
        corr_n_discrete,
        corr_interp,
        picked.row,
    );
    if table.n >= 2u32 {
        valid = 1u32;
        let draw = draw_uniform(state);
        state = draw.state;
        let landing = land(corr_x, corr_p, corr_cdf, &table, draw.xi);
        e_out = landing.x;
        if !landing.is_line {
            let below = table_row(
                corr_x_offset,
                corr_n_x,
                corr_n_discrete,
                corr_interp,
                at.below,
            );
            let above = table_row(
                corr_x_offset,
                corr_n_x,
                corr_n_discrete,
                corr_interp,
                at.above,
            );
            e_out = on_unit_base(landing.x, &at, picked.row, corr_x, &below, &above);
        }
        if e_out <= 0.0 {
            e_out = 0.0;
        }
        // The angle is tabulated at the outgoing energies, so the nearer one
        // supplies it.
        mu_idx_off = landing.nearer;
    }

    CorrelatedEoutSample {
        e_out,
        mu_idx_off,
        valid,
        state,
    }
}

/// `mu` a test sample reports when no angular sub-table was drawn from.
#[cfg(test)]
const MU_NOT_DRAWN: f64 = 7.0;

/// Test/validation kernel: one sample per thread, using a fixed small layout
/// (`max_corr_ae = 4`, `max_corr_x = 8`) so the buffers stay tiny. Each sample
/// carries its own incident energy, slot offset, `n_corr`, and PCG seed
/// (expanded in-kernel via
/// [`expand_seed`](crate::common::pcg32::expand_seed)). After the E_out sample it draws
/// `mu` from the chosen E_out point's angular sub-table with
/// [`invert_angle_cdf`](crate::common::sampling::angle_cdf_invert::invert_angle_cdf),
/// exactly as the transport kernel's correlated branch does.
#[cfg(test)]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn eout_corr_test_kernel(
    energy_in: &[f64],
    eg_off_c: &[u32],
    n_corr: &[u32],
    corr_x_offset: &[u32],
    corr_energy_grid: &[f64],
    corr_n_x: &[u32],
    corr_x: &[f64],
    corr_cdf: &[f64],
    corr_p: &[f64],
    corr_interp: &[u32],
    corr_n_discrete: &[u32],
    corr_n_mu: &[u32],
    corr_mu_interp: &[u32],
    corr_mu_offset: &[u32],
    corr_mu: &[f64],
    corr_mu_cdf: &[f64],
    corr_mu_pdf: &[f64],
    seeds: &[u32],
    out_e: &mut [f64],
    out_mu: &mut [f64],
    out_valid: &mut [u32],
    out_state: &mut [u64],
) {
    if ABSOLUTE_POS >= out_e.len() {
        terminate!();
    }
    let r = sample_correlated_eout(
        energy_in[ABSOLUTE_POS],
        eg_off_c[ABSOLUTE_POS],
        n_corr[ABSOLUTE_POS],
        corr_x_offset,
        corr_energy_grid,
        corr_n_x,
        corr_x,
        corr_cdf,
        corr_p,
        corr_interp,
        corr_n_discrete,
        crate::common::pcg32::expand_seed(seeds[ABSOLUTE_POS]),
    );
    let mut state = r.state;
    let mut mu = energy_in[ABSOLUTE_POS] * 0.0 + MU_NOT_DRAWN;
    if r.valid == 1u32 {
        let g = r.mu_idx_off as usize;
        let ang = crate::common::sampling::angle_cdf_invert::invert_angle_cdf(
            mu,
            corr_mu_offset[g],
            corr_n_mu[g],
            corr_mu_interp[g],
            corr_mu,
            corr_mu_cdf,
            corr_mu_pdf,
            state,
        );
        state = ang.state;
        mu = ang.mu;
    }
    out_e[ABSOLUTE_POS] = r.e_out;
    out_mu[ABSOLUTE_POS] = mu;
    out_valid[ABSOLUTE_POS] = r.valid;
    out_state[ABSOLUTE_POS] = state;
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neutron::xs::constants::ANGLE_INTERP_LINLIN;
    use crate::{GpuContext, GpuInitError};

    // Fixed test layout (kept tiny; the kernel hardcodes max_corr_x = 8).
    const AE: usize = 4; // max_corr_ae for the test
    const MX: usize = 8; // max_corr_x for the test

    /// Build a 2-slot corr eout fixture. Slot 0: two incident energies, each a
    /// 4-point LinLin continuous spectrum. Slot 1: a single incident energy
    /// with a 3-point histogram spectrum plus a leading discrete line.
    #[allow(clippy::type_complexity)]
    fn fixture() -> (
        Vec<f64>,
        Vec<u32>,
        Vec<f64>,
        Vec<f64>,
        Vec<f64>,
        Vec<u32>,
        Vec<u32>,
    ) {
        let n_slots = 2usize;
        let mut energy_grid = vec![0.0_f64; n_slots * AE];
        let mut n_x = vec![0u32; n_slots * AE];
        let mut x = vec![0.0_f64; n_slots * AE * MX];
        let mut cdf = vec![0.0_f64; n_slots * AE * MX];
        let mut p = vec![0.0_f64; n_slots * AE * MX];
        let mut interp = vec![0u32; n_slots * AE];
        let mut n_disc = vec![0u32; n_slots * AE];

        // Slot 0, incident energy index 0 and 1.
        energy_grid[0] = 1.0e6;
        energy_grid[1] = 2.0e6;
        for (ae, scale) in [(0usize, 1.0_f64), (1usize, 1.4_f64)] {
            n_x[ae] = 4;
            interp[ae] = ANGLE_INTERP_LINLIN;
            let off = ae * MX;
            let xs = [0.1e6 * scale, 0.4e6 * scale, 0.8e6 * scale, 1.0e6 * scale];
            let cs = [0.0, 0.35, 0.8, 1.0];
            x[off..off + 4].copy_from_slice(&xs);
            cdf[off..off + 4].copy_from_slice(&cs);
            for k in 0..3 {
                let dxk = xs[k + 1] - xs[k];
                p[off + k] = if dxk > 0.0 {
                    (cs[k + 1] - cs[k]) / dxk
                } else {
                    0.0
                };
            }
            p[off + 3] = p[off + 2];
        }

        // Slot 1, single incident energy: discrete line then histogram.
        let s1 = AE; // slot 1 base in the per-ae arrays
        energy_grid[s1] = 5.0e5;
        n_x[s1] = 3;
        interp[s1] = 0; // histogram
        n_disc[s1] = 1; // first point is a discrete line
        let off = s1 * MX;
        let xs = [3.0e5, 6.0e5, 1.2e6];
        let cs = [0.4, 0.7, 1.0];
        x[off..off + 3].copy_from_slice(&xs);
        cdf[off..off + 3].copy_from_slice(&cs);
        p[off] = 0.0; // discrete
        p[off + 1] = (cs[2] - cs[1]) / (xs[2] - xs[1]);
        p[off + 2] = p[off + 1];

        (energy_grid, n_x, x, cdf, p, interp, n_disc)
    }

    /// Points per angular sub-table in [`mu_tables`].
    const MM: usize = 3;

    /// Angular sub-tables, one per global E_out point `g` at `g * MM`. They
    /// differ from each neighbour (so taking the wrong E_out point's table
    /// changes the result), mix LinLin and histogram, and every fifth point
    /// has none (`n_mu = 0`, so no `mu` is drawn). Returns
    /// `(n_mu, interp, offset, mu, cdf, pdf)`.
    #[allow(clippy::type_complexity)]
    fn mu_tables(n_points: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut n_mu = vec![0u32; n_points];
        let mut interp = vec![0u32; n_points];
        let offset: Vec<u32> = (0..n_points).map(|g| (g * MM) as u32).collect();
        let mut mu = vec![0.0_f64; n_points * MM];
        let mut cdf = vec![0.0_f64; n_points * MM];
        let mut pdf = vec![0.0_f64; n_points * MM];
        for g in 0..n_points {
            if g % 5 == 4 {
                continue;
            }
            let n = if g % 2 == 0 { 3 } else { 2 };
            let linlin = g % 3 != 0;
            n_mu[g] = n as u32;
            interp[g] = if linlin { ANGLE_INTERP_LINLIN } else { 0 };
            let gf = (g % 10) as f64;
            let pts: Vec<f64> = if n == 3 {
                vec![-1.0, -0.5 + 0.1 * gf, 1.0]
            } else {
                vec![-1.0, 1.0]
            };
            let raw: Vec<f64> = (0..n)
                .map(|k| 0.2 + 0.15 * ((g + 2 * k) % 7) as f64)
                .collect();
            let mut c = vec![0.0_f64; n];
            for k in 0..n - 1 {
                let dx = pts[k + 1] - pts[k];
                let area = if linlin {
                    0.5 * (raw[k] + raw[k + 1]) * dx
                } else {
                    raw[k] * dx
                };
                c[k + 1] = c[k] + area;
            }
            let total = c[n - 1];
            for k in 0..n {
                mu[g * MM + k] = pts[k];
                pdf[g * MM + k] = raw[k] / total;
                cdf[g * MM + k] = c[k] / total;
            }
        }
        (n_mu, interp, offset, mu, cdf, pdf)
    }

    /// The GPU correlated angle-energy sample (E_out, then `mu` from the
    /// chosen E_out point's sub-table, as the transport kernel draws them) must
    /// match `flat::correlated_angle_energy`, the sampler the CPU transport
    /// uses: the PCG state advances bit-for-bit (pure u64 integer math), the
    /// `valid` flag and whether `mu` was drawn agree exactly, and E_out and
    /// `mu` agree to a few ULPs (one `sqrt` in each LinLin inversion). Sweeps
    /// incident energies below / inside / above the grid, both slots, and many
    /// seeds.
    #[test]
    fn gpu_correlated_angle_energy_matches_flat() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };

        let (energy_grid, n_x, x, cdf, p, interp, n_disc) = fixture();
        // CSR x-offsets for the dense (MX-strided) fixture: ae-row `r` starts
        // at `r * MX` in the per-x-point arrays (the sampler takes per-row
        // offsets rather than a `max_corr_x` stride).
        let x_offset: Vec<u32> = (0..n_x.len()).map(|r| (r * MX) as u32).collect();

        // (eg_off_c, n_corr, incident energies) per case. Slot 0 (eg_off=0,
        // n_corr=2) swept around [1,2] MeV; slot 1 (eg_off=AE, n_corr=1) around
        // 0.5 MeV. Each (slot, energy) crossed with many seeds.
        let cases: &[(u32, u32, &[f64])] = &[
            (0, 2, &[0.5e6, 1.0e6, 1.5e6, 2.0e6, 3.0e6]),
            (AE as u32, 1, &[0.5e6]),
        ];

        let mut energy_in = Vec::new();
        let mut eg_off = Vec::new();
        let mut n_corr = Vec::new();
        let mut seeds = Vec::new();
        let n_seeds = 200u32;
        for &(off, ne, energies) in cases {
            for &e in energies {
                for s in 0..n_seeds {
                    energy_in.push(e);
                    eg_off.push(off);
                    n_corr.push(ne);
                    seeds.push((off.wrapping_mul(7919) + s).wrapping_mul(2_654_435_761));
                }
            }
        }
        let n = seeds.len();

        let (n_mu, mu_interp, mu_offset, mu, mu_cdf, mu_pdf) = mu_tables(x.len());

        // Reference: the `flat` sampler, on this slot's rows of the same buffers.
        let mut cpu_e = vec![0.0_f64; n];
        let mut cpu_mu = vec![MU_NOT_DRAWN; n];
        let mut cpu_valid = vec![0u32; n];
        let mut cpu_state = vec![0u64; n];
        for i in 0..n {
            let rows = eg_off[i] as usize..(eg_off[i] + n_corr[i]) as usize;
            let mut state = crate::common::rng::expand_seed(seeds[i]);
            let sampled =
                yamc_physics::gpu::flat::correlated_angle_energy::sample_correlated_angle_energy(
                    energy_in[i],
                    &energy_grid[rows.clone()],
                    &n_x[rows.clone()],
                    &interp[rows.clone()],
                    &n_disc[rows.clone()],
                    &x,
                    &p,
                    &cdf,
                    &n_mu,
                    &mu_interp,
                    &mu,
                    &mu_pdf,
                    &mu_cdf,
                    &x_offset[rows],
                    &mu_offset,
                    &mut state,
                );
            if let Some((e, m)) = sampled {
                cpu_e[i] = e;
                cpu_valid[i] = 1;
                if let Some(m) = m {
                    cpu_mu[i] = m;
                }
            }
            cpu_state[i] = state;
        }

        // GPU run.
        let client = ctx.client();
        let ein_h = Buffer::of(&client, &energy_in);
        let off_h = Buffer::of(&client, &eg_off);
        let nc_h = Buffer::of(&client, &n_corr);
        let xoff_h = Buffer::of(&client, &x_offset);
        let eg_h = Buffer::of(&client, &energy_grid);
        let nx_h = Buffer::of(&client, &n_x);
        let x_h = Buffer::of(&client, &x);
        let cdf_h = Buffer::of(&client, &cdf);
        let p_h = Buffer::of(&client, &p);
        let interp_h = Buffer::of(&client, &interp);
        let nd_h = Buffer::of(&client, &n_disc);
        let nmu_h = Buffer::of(&client, &n_mu);
        let muint_h = Buffer::of(&client, &mu_interp);
        let muoff_h = Buffer::of(&client, &mu_offset);
        let mu_h = Buffer::of(&client, &mu);
        let mucdf_h = Buffer::of(&client, &mu_cdf);
        let mupdf_h = Buffer::of(&client, &mu_pdf);
        let seed_h = Buffer::of(&client, &seeds);
        let oute_h = Buffer::uninit::<f64>(&client, n);
        let outmu_h = Buffer::uninit::<f64>(&client, n);
        let outv_h = Buffer::uninit::<u32>(&client, n);
        let outs_h = Buffer::uninit::<u64>(&client, n);

        const WG: u32 = 64;
        let groups = (n as u32).div_ceil(WG);
        eout_corr_test_kernel::launch(
            &client,
            CubeCount::Static(groups, 1, 1),
            CubeDim::new_1d(WG),
            ein_h.arg(),
            off_h.arg(),
            nc_h.arg(),
            xoff_h.arg(),
            eg_h.arg(),
            nx_h.arg(),
            x_h.arg(),
            cdf_h.arg(),
            p_h.arg(),
            interp_h.arg(),
            nd_h.arg(),
            nmu_h.arg(),
            muint_h.arg(),
            muoff_h.arg(),
            mu_h.arg(),
            mucdf_h.arg(),
            mupdf_h.arg(),
            seed_h.arg(),
            oute_h.arg(),
            outmu_h.arg(),
            outv_h.arg(),
            outs_h.arg(),
        );
        let gpu_e = oute_h.read::<f64>(&client);
        let gpu_mu = outmu_h.read::<f64>(&client);
        let gpu_valid = outv_h.read::<u32>(&client);
        let gpu_state = outs_h.read::<u64>(&client);

        for i in 0..n {
            assert_eq!(
                gpu_state[i], cpu_state[i],
                "sample {i}: PCG state diverged (gpu {} cpu {}, energy {}, off {}, seed {})",
                gpu_state[i], cpu_state[i], energy_in[i], eg_off[i], seeds[i]
            );
            assert_eq!(
                gpu_valid[i], cpu_valid[i],
                "sample {i}: valid flag diverged (gpu {} cpu {}, off {}, seed {})",
                gpu_valid[i], cpu_valid[i], eg_off[i], seeds[i]
            );
            assert!(
                (gpu_mu[i] - cpu_mu[i]).abs() <= 1e-12,
                "sample {i}: mu diverged (gpu {} flat {}, energy {}, off {}, seed {})",
                gpu_mu[i],
                cpu_mu[i],
                energy_in[i],
                eg_off[i],
                seeds[i]
            );
            let tol = 1e-9 * cpu_e[i].abs().max(1.0);
            assert!(
                (gpu_e[i] - cpu_e[i]).abs() <= tol,
                "sample {i}: energy diverged (gpu {} cpu {}, tol {tol}, energy {}, off {}, seed {})",
                gpu_e[i],
                cpu_e[i],
                energy_in[i],
                eg_off[i],
                seeds[i]
            );
            // Slot 0 (n_corr=2, n_x>=2) must be valid.
            if eg_off[i] == 0 {
                assert_eq!(cpu_valid[i], 1, "sample {i}: slot 0 not valid");
            }
        }
        println!(
            "correlated angle-energy: {n} samples ({} drew mu), GPU state+valid bit-exact, energy within 1e-9 rel, mu within 1e-12",
            cpu_mu.iter().filter(|&&m| m != MU_NOT_DRAWN).count()
        );
    }
}
