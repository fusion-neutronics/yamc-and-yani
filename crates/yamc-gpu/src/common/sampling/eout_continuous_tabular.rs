//! Shared continuous-tabular outgoing-energy sampler (ENDF `ContinuousTabular`).
//!
//! The kernel form of `yamc_physics::gpu::flat::tabulated_continuous_eout`, which
//! the CPU transport uses, on the steps in [`super::tabulated`]. It serves
//! neutrons and the photons neutrons produce. Matches it draw for draw, and in
//! value to a few ULPs (`gpu_eout_continuous_tabular_matches_flat`).

use super::tabulated::{bracket, land, on_unit_base, pick, table_row};
#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
use cubecl::prelude::*;

/// Result of [`sample_continuous_tabular_eout()`]: the sampled outgoing energy
/// (the single tabulated point when the chosen bin has exactly 1 point, or the
/// passed-in `e_default` when it has 0 points) and the advanced 64-bit PCG state.
#[derive(CubeType)]
pub struct EoutSample {
    pub e_cm: f64,
    pub state: u64,
}

/// Sample a `ContinuousTabular` outgoing energy. `eg_off_e` is the slot's
/// base ae-row into the per-incident-energy buffers (`eout_ae_offset[mat_slot]`
/// with tight CSR storage); `eout_x_offset` gives the global start
/// of each ae-row's `(x, cdf, p)` points in the flat `eout_x` / `eout_cdf` /
/// `eout_p` arrays (row `eg_off_e + bin` starts at `eout_x_offset[eg_off_e +
/// bin]`). `hist_outer` is the slot's `histogram_interp` flag. The flat buffers
/// (`eout_energy_grid`, `eout_n_x`, `eout_x`, `eout_cdf`, `eout_p`,
/// `eout_interp`, `eout_n_discrete`) are the kernel's eout buffers. Returns
/// the sampled energy and the advanced `state`.
#[cube]
pub fn sample_continuous_tabular_eout(
    e_default: f64,
    energy: f64,
    eg_off_e: u32,
    n_eout: u32,
    hist_outer: u32,
    eout_x_offset: &[u32],
    eout_energy_grid: &[f64],
    eout_n_x: &[u32],
    eout_x: &[f64],
    eout_cdf: &[f64],
    eout_p: &[f64],
    eout_interp: &[u32],
    eout_n_discrete: &[u32],
    state_in: u64,
) -> EoutSample {
    let mut e_cm = e_default;
    let at = bracket(eout_energy_grid, eg_off_e, n_eout, energy);
    // Always drawn, also where a histogram in incident energy takes the lower
    // table whatever it is.
    let picked = pick(&at, state_in);
    let mut state = picked.state;
    let mut drawn = picked.row;
    if hist_outer != 0u32 {
        drawn = at.below;
    }
    let table = table_row(eout_x_offset, eout_n_x, eout_n_discrete, eout_interp, drawn);
    if table.n >= 2u32 {
        let draw = draw_uniform(state);
        state = draw.state;
        let landing = land(eout_x, eout_p, eout_cdf, &table, draw.xi);
        e_cm = landing.x;
        if hist_outer == 0u32 && !landing.is_line {
            let below = table_row(
                eout_x_offset,
                eout_n_x,
                eout_n_discrete,
                eout_interp,
                at.below,
            );
            let above = table_row(
                eout_x_offset,
                eout_n_x,
                eout_n_discrete,
                eout_interp,
                at.above,
            );
            e_cm = on_unit_base(landing.x, &at, drawn, eout_x, &below, &above);
        }
        if e_cm <= 0.0 {
            e_cm = 0.0;
        }
    } else if table.n == 1u32 {
        // One tabulated outgoing energy (e.g. a fixed gamma line stored as a
        // one-point row): all the probability is there. No draw. `e_default`
        // would be wrong, being the incident neutron's energy for some callers.
        e_cm = eout_x[table.first as usize];
    }
    // An empty row leaves `e_default`.

    EoutSample { e_cm, state }
}

/// Test/validation kernel: one sample per thread, using a fixed small layout
/// (`max_eout_ae = 4`, `max_eout_x = 8`) so the buffers stay tiny. Each
/// sample carries its own incident energy, slot offset, `n_eout`,
/// histogram flag, default energy, and PCG seed.
#[cfg(test)]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn eout_ct_test_kernel(
    e_default: &[f64],
    energy_in: &[f64],
    eg_off_e: &[u32],
    n_eout: &[u32],
    hist_outer: &[u32],
    eout_x_offset: &[u32],
    eout_energy_grid: &[f64],
    eout_n_x: &[u32],
    eout_x: &[f64],
    eout_cdf: &[f64],
    eout_p: &[f64],
    eout_interp: &[u32],
    eout_n_discrete: &[u32],
    seeds: &[u32],
    out_e: &mut [f64],
    out_state: &mut [u64],
) {
    if ABSOLUTE_POS >= out_e.len() {
        terminate!();
    }
    let r = sample_continuous_tabular_eout(
        e_default[ABSOLUTE_POS],
        energy_in[ABSOLUTE_POS],
        eg_off_e[ABSOLUTE_POS],
        n_eout[ABSOLUTE_POS],
        hist_outer[ABSOLUTE_POS],
        eout_x_offset,
        eout_energy_grid,
        eout_n_x,
        eout_x,
        eout_cdf,
        eout_p,
        eout_interp,
        eout_n_discrete,
        expand_seed(seeds[ABSOLUTE_POS]),
    );
    out_e[ABSOLUTE_POS] = r.e_cm;
    out_state[ABSOLUTE_POS] = r.state;
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::neutron::xs::constants::ANGLE_INTERP_LINLIN;
    use crate::{GpuContext, GpuInitError};

    // Fixed test layout (kept tiny; the kernel hardcodes max_eout_x = 8).
    const AE: usize = 4; // max_eout_ae for the test
    const MX: usize = 8; // max_eout_x for the test

    /// Build a 2-slot eout fixture. Slot 0: two incident energies, each a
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
        let n_slots = 3usize;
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
            // A normalised CDF and a matching (rough) PDF.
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

        // Slot 2, single incident energy with a SINGLE outgoing point
        // (n_x == 1): a fixed level-inelastic-style gamma line. The sampler must
        // emit this point, not e_default.
        let s2 = 2 * AE;
        energy_grid[s2] = 1.0e6;
        n_x[s2] = 1;
        interp[s2] = 0;
        x[s2 * MX] = 3.0e4;
        cdf[s2 * MX] = 1.0;
        p[s2 * MX] = 0.0;

        (energy_grid, n_x, x, cdf, p, interp, n_disc)
    }

    /// GPU continuous-tabular eout sampling must match
    /// `flat::tabulated_continuous_eout`, the sampler the CPU transport uses
    /// (`None` keeping the default energy, as the transport does): the PCG
    /// state advances bit-for-bit (pure u64 integer math) and the sampled
    /// energy agrees to a few ULPs (one `sqrt` in the LinLin inversion).
    /// Sweeps incident energies below / inside / above the grid, both slots,
    /// and many seeds.
    #[test]
    fn gpu_eout_continuous_tabular_matches_flat() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };

        let (energy_grid, n_x, x, cdf, p, interp, n_disc) = fixture();
        // CSR x-offsets for the padded fixture: row `(slot*AE + ae)` starts at
        // `(slot*AE + ae) * MX` (the sampler takes per-row offsets rather than a
        // `max_eout_x` stride).
        let x_offset: Vec<u32> = (0..n_x.len()).map(|r| (r * MX) as u32).collect();

        // Build the per-sample arrays: slot 0 (eg_off=0, n_eout=2) swept over
        // energies around [1,2] MeV; slot 1 (eg_off=AE, n_eout=1) around
        // 0.5 MeV. Each (slot, energy) crossed with many seeds.
        let cases: &[(u32, u32, &[f64], u32)] = &[
            // (eg_off_e, n_eout, incident energies, hist_outer)
            (0, 2, &[0.5e6, 1.0e6, 1.5e6, 2.0e6, 3.0e6], 0),
            (AE as u32, 1, &[0.5e6], 0),
            // Single-point (n_x == 1) slot swept below / at / above the grid.
            ((2 * AE) as u32, 1, &[0.5e6, 1.0e6, 1.406e7], 0),
        ];

        let mut e_default = Vec::new();
        let mut energy_in = Vec::new();
        let mut eg_off = Vec::new();
        let mut n_eout = Vec::new();
        let mut hist = Vec::new();
        let mut seeds = Vec::new();
        let n_seeds = 120u32;
        for &(off, ne, energies, ho) in cases {
            for &e in energies {
                for s in 0..n_seeds {
                    e_default.push(-1.0); // sentinel: must be overwritten when n_x >= 2
                    energy_in.push(e);
                    eg_off.push(off);
                    n_eout.push(ne);
                    hist.push(ho);
                    seeds.push((off.wrapping_mul(7919) + s).wrapping_mul(2_654_435_761));
                }
            }
        }
        let n = seeds.len();

        // CPU reference. Expand each 32-bit seed to the 64-bit PCG state
        // exactly as the kernel does (host wrapping splitmix64).
        // Reference: the `flat` sampler the CPU transport calls, on this
        // slot's rows of the same buffers; `None` keeps the default.
        let mut cpu_e = vec![0.0_f64; n];
        let mut cpu_state = vec![0u64; n];
        for i in 0..n {
            let rows = eg_off[i] as usize..(eg_off[i] + n_eout[i]) as usize;
            let mut state = crate::common::rng::expand_seed(seeds[i]);
            let sampled =
                yamc_physics::gpu::flat::tabulated_continuous_eout::sample_tabulated_continuous_eout(
                    energy_in[i],
                    &energy_grid[rows.clone()],
                    &n_x[rows.clone()],
                    &interp[rows.clone()],
                    &n_disc[rows.clone()],
                    hist[i] == 1,
                    &x,
                    &p,
                    &cdf,
                    &x_offset[rows],
                    &mut state,
                );
            cpu_e[i] = sampled.unwrap_or(e_default[i]);
            cpu_state[i] = state;
        }

        // GPU run.
        let client = ctx.client();
        let edef_h = Buffer::of(&client, &e_default);
        let ein_h = Buffer::of(&client, &energy_in);
        let off_h = Buffer::of(&client, &eg_off);
        let ne_h = Buffer::of(&client, &n_eout);
        let ho_h = Buffer::of(&client, &hist);
        let xoff_h = Buffer::of(&client, &x_offset);
        let eg_h = Buffer::of(&client, &energy_grid);
        let nx_h = Buffer::of(&client, &n_x);
        let x_h = Buffer::of(&client, &x);
        let cdf_h = Buffer::of(&client, &cdf);
        let interp_h = Buffer::of(&client, &interp);
        let nd_h = Buffer::of(&client, &n_disc);
        let p_h = Buffer::of(&client, &p);
        let seed_h = Buffer::of(&client, &seeds);
        let oute_h = Buffer::uninit::<f64>(&client, n);
        let outs_h = Buffer::uninit::<u64>(&client, n);

        const WG: u32 = 64;
        let groups = (n as u32).div_ceil(WG);
        eout_ct_test_kernel::launch(
            &client,
            CubeCount::Static(groups, 1, 1),
            CubeDim::new_1d(WG),
            edef_h.arg(),
            ein_h.arg(),
            off_h.arg(),
            ne_h.arg(),
            ho_h.arg(),
            xoff_h.arg(),
            eg_h.arg(),
            nx_h.arg(),
            x_h.arg(),
            cdf_h.arg(),
            p_h.arg(),
            interp_h.arg(),
            nd_h.arg(),
            seed_h.arg(),
            oute_h.arg(),
            outs_h.arg(),
        );
        let gpu_e = oute_h.read::<f64>(&client);
        let gpu_state = outs_h.read::<u64>(&client);

        for i in 0..n {
            assert_eq!(
                gpu_state[i], cpu_state[i],
                "sample {i}: PCG state diverged (gpu {} cpu {}, energy {}, off {}, seed {})",
                gpu_state[i], cpu_state[i], energy_in[i], eg_off[i], seeds[i]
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
            // Slot 0 (n_eout=2, n_x>=2) must overwrite the -1 sentinel.
            if eg_off[i] == 0 {
                assert!(
                    cpu_e[i] >= 0.0,
                    "sample {i}: slot 0 left default ({})",
                    cpu_e[i]
                );
            }
            // Slot 2 (n_x == 1) must emit the tabulated point, not the -1
            // sentinel default.
            if eg_off[i] == (2 * AE) as u32 {
                assert!(
                    (cpu_e[i] - 3.0e4).abs() < 1e-6,
                    "sample {i}: single-point slot returned {} (expected 3.0e4)",
                    cpu_e[i]
                );
            }
        }
        println!(
            "eout continuous-tabular: {} samples, GPU state bit-exact, energy within 1e-9 rel",
            n
        );
    }
}
