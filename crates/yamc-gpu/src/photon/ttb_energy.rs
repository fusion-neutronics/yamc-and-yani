//! Thick-target-bremsstrahlung per-photon energy sampler.
//!
//! Shared by the photon transport kernel's photoelectron / Auger / positron
//! TTB loops. Given a uniform draw `c` in `[c_l, c_max]` and the bracketing
//! log-energy grid points plus the PDF/CDF values for the chosen
//! incident-energy row, [`ttb_photon_energy`] returns the sampled photon
//! energy (linear eV) via the same inverse-CDF interpolation the CPU uses.
//!
//! The CPU reference is
//! [`yamc_physics::photon::bremsstrahlung::sample_ttb_photon_energy`]; the
//! `gpu_ttb_energy_matches_cpu` test pins the GPU `#[cube]` form against it.
//! The two cannot be bit-identical (the GPU uses the `ln_f64` / `exp_f64`
//! polyfills and `exp(ln(x)/a)` where the CPU uses `std` `ln`/`exp` and
//! `powf`), but they agree to well within Monte-Carlo noise.
//!
//! [`ttb_photon_energy`]: crate::photon::ttb_energy::ttb_photon_energy()

use crate::common::polyfills::{exp_f64, ln_f64};
use crate::photon::transport::PHOTON_CASCADE_STACK_CAP;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// Inverse-CDF TTB photon energy (linear eV). `w_l_log`/`w_r_log` are the
/// bracketing log-space photon-energy grid points; `p_l`/`p_r` the PDF at
/// those points and `c_l` the CDF at the lower point, for the chosen
/// incident-energy row. The `inside <= 0` guard avoids `ln` of a
/// non-positive argument (the CPU `powf` would return a NaN that the
/// caller's `w > cutoff` check already rejects, so this is behaviourally
/// equivalent and just keeps the GPU result finite).
#[cube]
pub fn ttb_photon_energy(c: f64, w_l_log: f64, w_r_log: f64, p_l: f64, p_r: f64, c_l: f64) -> f64 {
    let a = ln_f64(p_r / p_l) / (w_r_log - w_l_log) + 1.0;
    let exp_wl = exp_f64(w_l_log);
    let inside = a * (c - c_l) / (exp_wl * p_l) + 1.0;
    let mut w = 0.0_f64;
    if inside > 0.0 {
        w = exp_wl * exp_f64(ln_f64(inside) / a);
    }
    w
}

/// Test kernel: one TTB-energy sample per thread from a stride-6 input
/// buffer laid out as `[c, w_l_log, w_r_log, p_l, p_r, c_l]`.
#[cfg(test)]
#[cube(launch)]
fn ttb_energy_kernel(inputs: &[f64], out: &mut [f64]) {
    if ABSOLUTE_POS >= out.len() {
        terminate!();
    }
    let i = ABSOLUTE_POS * 6;
    out[ABSOLUTE_POS] = ttb_photon_energy(
        inputs[i],
        inputs[i + 1],
        inputs[i + 2],
        inputs[i + 3],
        inputs[i + 4],
        inputs[i + 5],
    );
}

/// Run [`ttb_photon_energy()`] on the GPU for each stride-6 input tuple
/// (`[c, w_l_log, w_r_log, p_l, p_r, c_l]`). For test/validation use.
#[cfg(test)]
pub fn run_ttb_photon_energy(ctx: &GpuContext, inputs: &[f64]) -> Vec<f64> {
    assert!(inputs.len().is_multiple_of(6));
    let n = inputs.len() / 6;
    let client = ctx.client();
    let in_h = client.create_from_slice(bytemuck::cast_slice(inputs));
    let out_h = client.empty(n * core::mem::size_of::<f64>());
    const WG: u32 = 64;
    let groups = (n as u32).div_ceil(WG);
    launch!(
        ttb_energy_kernel,
        &client,
        CubeCount::Static(groups, 1, 1),
        CubeDim::new_1d(WG),
        BufferArg::from_raw_parts(in_h, inputs.len()),
        BufferArg::from_raw_parts(out_h.clone(), n),
    );
    bytemuck::cast_slice(&client.read_one(out_h).unwrap()).to_vec()
}

// ----------------------------- Tests -----------------------------

/// The random state and photon stack after [`bank_ttb_photons()`].
#[derive(CubeType)]
pub struct TtbBanked {
    pub state: u64,
    pub stack_size: u32,
}

/// Stack the thick-target bremsstrahlung of one electron or positron, which
/// the caller has checked is above the cutoff in a material with tables. The
/// photons start at the collision with the charged particle's direction.
/// Mirrors the CPU's `thick_target_bremsstrahlung`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn bank_ttb_photons(
    rng: u64,
    electron_ke: f64,
    photon_cutoff: f64,
    mat_idx: u32,
    n_ttb_e: u32,
    ttb_e_grid_log: &[f64],
    ttb_yield: &[f64],
    ttb_pdf: &[f64],
    ttb_cdf: &[f64],
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    weight: f64,
    current_depth: u32,
    stack_e: &mut Array<f64>,
    stack_dx: &mut Array<f64>,
    stack_dy: &mut Array<f64>,
    stack_dz: &mut Array<f64>,
    stack_px: &mut Array<f64>,
    stack_py: &mut Array<f64>,
    stack_pz: &mut Array<f64>,
    stack_depth: &mut Array<u32>,
    stack_w: &mut Array<f64>,
    n_stacked: u32,
) -> TtbBanked {
    let mut state = rng;
    let mut stack_size = n_stacked;
    let log_ke = ln_f64(electron_ke);
    // Binary search for largest j with
    // ttb_e_grid_log[j] <= log_ke (matches the
    // CPU's `lower_bound_index`).
    let mut j_lo = 0u32;
    let mut j_hi = n_ttb_e;
    let mut j_iter = 0u32;
    while j_iter < 16u32 && j_lo + 1u32 < j_hi {
        let j_mid = (j_lo + j_hi) / 2u32;
        if ttb_e_grid_log[j_mid as usize] <= log_ke {
            j_lo = j_mid;
        } else {
            j_hi = j_mid;
        }
        j_iter += 1u32;
    }
    let mut j_idx = j_lo;
    if j_idx >= n_ttb_e - 1u32 {
        j_idx = n_ttb_e - 2u32;
    }

    let e_l_log = ttb_e_grid_log[j_idx as usize];
    let e_r_log = ttb_e_grid_log[(j_idx + 1u32) as usize];
    let denom_e = e_r_log - e_l_log;
    let mut f_int = 0.0_f64;
    if denom_e > 1e-30 {
        f_int = (log_ke - e_l_log) / denom_e;
    }
    let yield_off = mat_idx * n_ttb_e;
    let y_l = ttb_yield[(yield_off + j_idx) as usize];
    let y_r = ttb_yield[(yield_off + j_idx + 1u32) as usize];
    // y in log space; exponentiate after interp.
    let y = exp_f64(y_l + (y_r - y_l) * f_int);

    // Sample N = floor(y) + Bernoulli(frac).
    let d_n = crate::common::pcg32::draw_uniform(state);
    state = d_n.state;
    let xi_n = d_n.xi;
    let n_int = y as u32;
    let frac_y = y - (n_int as f64);
    let mut n_photons = n_int;
    if xi_n < frac_y {
        n_photons += 1u32;
    }

    // Choose CDF row (j or j+1) -- matches the
    // CPU sampler's branch where it picks j+1
    // with probability f_int (and always j+1
    // when j == 0).
    let d_ie = crate::common::pcg32::draw_uniform(state);
    state = d_ie.state;
    let xi_ie = d_ie.xi;

    let slab_off = mat_idx * n_ttb_e * n_ttb_e;
    let upper = xi_ie <= f_int || j_idx == 0u32;
    let i_e = if upper { j_idx + 1u32 } else { j_idx };
    let row = slab_off + i_e * n_ttb_e;
    let c_max = if upper {
        let p_l = ttb_pdf[(row + (i_e - 1u32)) as usize];
        let p_r = ttb_pdf[(row + i_e) as usize];
        let c_l = ttb_cdf[(row + (i_e - 1u32)) as usize];
        let a_int = ln_f64(p_r / p_l) / denom_e + 1.0;
        let exp_term = exp_f64(a_int * (log_ke - e_l_log)) - 1.0;
        c_l + exp_f64(e_l_log) * p_l / a_int * exp_term
    } else {
        ttb_cdf[(row + i_e) as usize]
    };

    // Sample n_photons photon energies via
    // inverse CDF, push to per-thread stack.
    let mut e_lost = electron_ke * 0.0_f64;
    let mut k_photon = 0u32;
    while k_photon < n_photons && stack_size < PHOTON_CASCADE_STACK_CAP && i_e >= 2u32 {
        let d_c = crate::common::pcg32::draw_uniform(state);
        state = d_c.state;
        let xi_c = d_c.xi;
        let c = xi_c * c_max;

        // Binary search row [0..i_e] for the
        // largest i_w with cdf[i_w] <= c.
        let mut iw_lo = 0u32;
        let mut iw_hi = i_e;
        let mut iw_iter = 0u32;
        while iw_iter < 16u32 && iw_lo + 1u32 < iw_hi {
            let iw_mid = (iw_lo + iw_hi) / 2u32;
            if ttb_cdf[(row + iw_mid) as usize] <= c {
                iw_lo = iw_mid;
            } else {
                iw_hi = iw_mid;
            }
            iw_iter += 1u32;
        }
        // No clamp on i_w. CPU's
        // `lower_bound_index(cdf[..i_e], c)` returns
        // i_w in [0, i_e-1]. When `i_w == i_e - 1`
        // (the partial last-bin case where the
        // photon energy lands between grid[i_e-1]
        // and log_ke), the inverse-CDF formula
        // pairs the real PDF at i_e-1 with the
        // sentinel `pdf[i_e][i_e] = exp(-500)` --
        // matches the c_max calculation above
        // (very-negative `a` gives a steep
        // exponential decay sample). Forcing
        // i_w down to i_e-2 broke that branch
        // and produced wildly inflated TTB
        // contributions for the partial bin.
        let i_w = iw_lo;

        let w_l_log = ttb_e_grid_log[i_w as usize];
        let w_r_log = ttb_e_grid_log[(i_w + 1u32) as usize];
        let p_l_w = ttb_pdf[(row + i_w) as usize];
        let p_r_w = ttb_pdf[(row + i_w + 1u32) as usize];
        let c_l_w = ttb_cdf[(row + i_w) as usize];
        let mut w = ttb_photon_energy(c, w_l_log, w_r_log, p_l_w, p_r_w, c_l_w);

        if w > photon_cutoff && stack_size < PHOTON_CASCADE_STACK_CAP {
            if e_lost + w > electron_ke {
                w = electron_ke - e_lost;
            }
            if w > photon_cutoff {
                stack_e[stack_size as usize] = w;
                stack_dx[stack_size as usize] = dx;
                stack_dy[stack_size as usize] = dy;
                stack_dz[stack_size as usize] = dz;
                stack_px[stack_size as usize] = px;
                stack_py[stack_size as usize] = py;
                stack_pz[stack_size as usize] = pz;
                stack_depth[stack_size as usize] = current_depth + 1u32;
                stack_w[stack_size as usize] = weight;
                stack_size += 1u32;
                e_lost += w;
            }
        }
        k_photon += 1u32;
    }
    TtbBanked { state, stack_size }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuContext, GpuInitError};
    use yamc_physics::photon::bremsstrahlung::sample_ttb_photon_energy;

    /// The GPU `#[cube]` TTB energy sampler must match the CPU reference
    /// (`yamc_physics::...::sample_ttb_photon_energy`) for the same inputs.
    /// Sweeps the inverse-CDF formula across realistic photon-energy
    /// windows and PDF ratios (so the slope `a` spans `a<1`, `a≈1`,
    /// `a>1`) with the draw `c` walking across the bin. The two backends
    /// differ only in the transcendental implementation, so they agree to
    /// far tighter than Monte-Carlo noise.
    #[test]
    fn gpu_ttb_energy_matches_cpu() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };

        // Build a battery of (c, w_l_log, w_r_log, p_l, p_r, c_l) tuples.
        // p_l is chosen so exp(w_l)*p_l = 1, giving inside = a*(c-c_l)+1;
        // c walks above c_l so `inside` stays positive across the sweep.
        let mut inputs: Vec<f64> = Vec::new();
        for &e_lo in &[1.0e3_f64, 1.0e4, 1.0e5, 1.0e6] {
            let w_l_log = e_lo.ln();
            let w_r_log = (e_lo * 3.0).ln();
            let exp_wl = w_l_log.exp();
            let p_l = 1.0 / exp_wl;
            for &ratio in &[0.25_f64, 0.6, 1.0, 1.7, 4.0] {
                let p_r = p_l * ratio;
                let c_l = 0.3;
                for k in 0..8 {
                    let c = c_l + 0.18 * k as f64;
                    inputs.extend_from_slice(&[c, w_l_log, w_r_log, p_l, p_r, c_l]);
                }
            }
        }

        let gpu = run_ttb_photon_energy(&ctx, &inputs);
        let mut max_rel = 0.0_f64;
        let n = inputs.len() / 6;
        for (i, t) in inputs.as_chunks::<6>().0.iter().enumerate() {
            let cpu = sample_ttb_photon_energy(t[0], t[1], t[2], t[3], t[4], t[5]);
            let g = gpu[i];
            assert!(
                cpu.is_finite() && g.is_finite(),
                "sample {i}: non-finite (gpu {g}, cpu {cpu}) for inputs {t:?}"
            );
            let rel = (g - cpu).abs() / cpu.abs().max(1.0);
            if rel > max_rel {
                max_rel = rel;
            }
        }
        println!("TTB photon energy: {n} samples, max relative GPU-vs-CPU drift = {max_rel}");
        assert!(
            max_rel < 1e-9,
            "GPU vs CPU TTB energy drift {max_rel} exceeds 1e-9"
        );
    }
}
