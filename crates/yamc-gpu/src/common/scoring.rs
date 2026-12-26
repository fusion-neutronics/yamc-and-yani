//! One history's own tally totals, which the per-history variance squares when
//! the history ends. Both transport kernels score into them.

use crate::common::geometry::region_eval::surface_crossing_mu;
use crate::neutron::transport::{energy_function_weight_kernel, PERHIST_K};
use cubecl::prelude::*;

/// How many bins a history has touched: in the kernel's private list, and past
/// [`PERHIST_K`] in its slice of the global spill buffers.
#[derive(CubeType)]
pub struct Touched {
    pub listed: u32,
    pub spilled: u32,
}

/// Add `value` to bin `idx` of this history, and return the counts after it.
/// A bin the full list has no room for goes to the spill, so none is dropped.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn add_to_history(
    bins: &mut Array<u32>,
    vals: &mut Array<f64>,
    spill_bin: &mut [u32],
    spill_val: &mut [f64],
    spill_base: usize,
    listed: u32,
    spilled: u32,
    idx: u32,
    value: f64,
) -> Touched {
    let mut n = listed;
    let mut n_spilled = spilled;
    let mut found = false;
    let mut j = 0u32;
    while j < n {
        if bins[j as usize] == idx {
            vals[j as usize] += value;
            found = true;
        }
        j += 1u32;
    }
    if !found {
        if n < PERHIST_K {
            bins[n as usize] = idx;
            vals[n as usize] = value;
            n += 1u32;
        } else {
            let mut spill_found = false;
            let mut k = 0u32;
            while k < n_spilled {
                if spill_bin[spill_base + k as usize] == idx {
                    spill_val[spill_base + k as usize] += value;
                    spill_found = true;
                }
                k += 1u32;
            }
            if !spill_found {
                spill_bin[spill_base + n_spilled as usize] = idx;
                spill_val[spill_base + n_spilled as usize] = value;
                n_spilled += 1u32;
            }
        }
    }
    Touched {
        listed: n,
        spilled: n_spilled,
    }
}

/// Score every surface-current tally the crossing of `winner_surface` counts
/// in, and return the history's counts after it. The particle sits on the
/// surface, with the flight's energy, weight and direction, which is what the
/// CPU scores with.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn score_surface_crossing(
    n_tallies: u32,
    winner_surface: u32,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    energy: f64,
    log_e: f64,
    weight: f64,
    surface_types: &[u32],
    surface_params: &[f64],
    tally_surface_to_bin: &[u32],
    tally_is_collision: &[u32],
    tally_n_bins: &[u32],
    tally_edges_offsets: &[u32],
    tally_log_edges: &[f64],
    tally_score_data: &[u32],
    tally_efunc_offsets: &[u32],
    tally_efunc_params: &[f64],
    tally_fixed_point_scales: &[f64],
    tally_out_offsets: &[u32],
    tally_out: &mut [Atomic<u64>],
    #[comptime] mesh_direct: bool,
    src_acc: &mut [Atomic<u64>],
    src_base: usize,
    #[comptime] per_history_var: bool,
    bins: &mut Array<u32>,
    vals: &mut Array<f64>,
    spill_bin: &mut [u32],
    spill_val: &mut [f64],
    spill_base: usize,
    listed: u32,
    spilled: u32,
) -> Touched {
    let mut n = listed;
    let mut n_spilled = spilled;
    let n_surfaces = surface_types.len() as u32;
    let mut mu = 0.0_f64;
    let mut have_mu = false;
    let mut ts = 0u32;
    while ts < n_tallies {
        let sbin = tally_surface_to_bin[(ts * n_surfaces + winner_surface) as usize];
        if tally_is_collision[ts as usize] == 2u32 && sbin != 4_294_967_295u32 {
            if !have_mu {
                mu = surface_crossing_mu(
                    surface_types,
                    surface_params,
                    winner_surface,
                    px,
                    py,
                    pz,
                    dx,
                    dy,
                    dz,
                );
                have_mu = true;
            }
            // Energy bin: the same search, bounds and edge
            // convention as the per-step block.
            let n_bins_s = tally_n_bins[ts as usize];
            let edges_off_s = tally_edges_offsets[ts as usize];
            let lo_edge_s = tally_log_edges[edges_off_s as usize];
            let hi_edge_s = tally_log_edges[(edges_off_s + n_bins_s) as usize];
            let mut counts = log_e >= lo_edge_s && log_e <= hi_edge_s;
            let mut lo_s = 0u32;
            let mut hi_s = n_bins_s;
            let mut iter_s = 0u32;
            while iter_s < 16u32 && lo_s + 1u32 < hi_s {
                let mid_s: u32 = (lo_s + hi_s) / 2u32;
                if log_e <= tally_log_edges[(edges_off_s + mid_s) as usize] {
                    hi_s = mid_s;
                } else {
                    lo_s = mid_s;
                }
                iter_s += 1u32;
            }
            let mut bin_s = lo_s;
            if bin_s >= n_bins_s {
                bin_s = n_bins_s - 1u32;
            }
            // Direction: CPU `CurrentScore::contribution`.
            // `mu >= 0` is above (a crossing along the
            // surface counts as above, and positive in net).
            let direction = tally_score_data[ts as usize];
            let above = mu >= 0.0;
            let mut value = weight;
            if direction == 0u32 && !above {
                counts = false;
            }
            if direction == 1u32 && above {
                counts = false;
            }
            if direction == 2u32 && !above {
                value = -weight;
            }
            // Energy-function weight, or no score off its table.
            let ef_lo_s = tally_efunc_offsets[ts as usize];
            let ef_hi_s = tally_efunc_offsets[(ts + 1u32) as usize];
            if ef_hi_s > ef_lo_s {
                let n_ef_s = tally_efunc_params[ef_lo_s as usize] as u32;
                let e_first_s = tally_efunc_params[(ef_lo_s + 2u32) as usize];
                let e_last_s = tally_efunc_params[(ef_lo_s + n_ef_s + 1u32) as usize];
                if energy < e_first_s || energy > e_last_s {
                    counts = false;
                } else {
                    value *= energy_function_weight_kernel(tally_efunc_params, ef_lo_s, energy);
                }
            }
            if counts {
                let scale_s = tally_fixed_point_scales[ts as usize];
                let scaled_fs = value * scale_s;
                let scaled_s = if scaled_fs >= 0.0 {
                    (scaled_fs + 0.5) as i64
                } else {
                    -((-scaled_fs + 0.5) as i64)
                };
                let idx_s = tally_out_offsets[ts as usize] + sbin * n_bins_s + bin_s;
                if mesh_direct {
                    src_acc[src_base + idx_s as usize].fetch_add(u64::reinterpret(scaled_s));
                } else if per_history_var {
                    let touched = add_to_history(
                        bins, vals, spill_bin, spill_val, spill_base, n, n_spilled, idx_s, value,
                    );
                    n = touched.listed;
                    n_spilled = touched.spilled;
                } else {
                    tally_out[idx_s as usize].fetch_add(u64::reinterpret(scaled_s));
                }
            }
        }
        ts += 1u32;
    }
    Touched {
        listed: n,
        spilled: n_spilled,
    }
}
