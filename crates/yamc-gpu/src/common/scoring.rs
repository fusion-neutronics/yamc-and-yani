//! How a history scores: which bin an event lands in, and where the score goes.
//! Both transport kernels score through here.
//!
//! A score goes to one of three places, by the launch's variance mode: straight
//! into the bin (per step), into the history's own totals, which are squared
//! when it ends (per history), or into its source's row (mesh models).

use crate::common::geometry::region_eval::surface_crossing_mu;
use crate::common::launch::{Geometry, Paused, Scores, Tallies};
use crate::common::mesh_scoring::{
    cyl_mesh_bin_at_kernel, cyl_mesh_score_src_acc, mesh_rect_score_src_acc,
    rect_mesh_bin_at_kernel,
};
use crate::common::polyfills::{exp_f64, ln_f64};
use crate::common::sum_sq::flush_square;
use crate::common::tallies::MESH_CYLINDRICAL;
use crate::common::walk::Walk;
use cubecl::prelude::*;

/// Thread-private touched-list capacity for batch-free per-history
/// variance. A history accumulates each distinct
/// `(tally, cell, energy)` bin it touches into this register array,
/// then flushes `sum` + `sum_sq` once at history end. `32` entries
/// (`u32` bin index + `f64` running total) cover essentially every
/// realistic GPU history (few cells + modest energy bins) with zero
/// global-memory traffic. A history that touches MORE than `PERHIST_K`
/// distinct bins spills the overflow into a per-history global buffer
/// (`spill_bin` / `spill_val`), so the variance is EXACT for any number
/// of distinct bins -- no cap, no fallback, no under-count. `pub` so the
/// dispatch layer can size the per-history spill buffer / launch chunk.
pub const PERHIST_K: u32 = 32;

/// "In no bin", of a cell, surface or mesh.
const NO_BIN: u32 = u32::MAX;

/// `value` at `scale`, rounded to nearest away from zero, as the bits to add to
/// a tally (twin: `round_fixed_point_bits`).
#[cube]
fn fixed_point(value: f64, scale: f64) -> u64 {
    let scaled = value * scale;
    let rounded = if scaled >= 0.0 {
        (scaled + 0.5) as i64
    } else {
        -((-scaled + 0.5) as i64)
    };
    u64::reinterpret(rounded)
}

/// One history's own tally totals, and where its scores go.
#[derive(CubeType)]
pub(crate) struct History {
    /// The bins touched and their totals. The first [`PERHIST_K`] are here, the
    /// rest in this history's slice of the global spill buffers, so none is
    /// dropped.
    bins: Array<u32>,
    vals: Array<f64>,
    listed: RuntimeCell<u32>,
    spilled: RuntimeCell<u32>,
    /// The source particle it descends from, where the variance is by source.
    pub source_idx: u32,
    /// Its slice of the spill buffers.
    spill_base: usize,
    /// Its source's row of `Scores::src_acc`.
    src_base: usize,
}

/// History `pos` of the launch, which has scored nothing.
///
/// Its arrays are declared whatever the variance mode: a conditional
/// `Array::new` does not compile for every driver.
#[cube]
pub(crate) fn new_history(
    pos: usize,
    scores: &Scores,
    #[comptime] spill_cap: u32,
    #[comptime] total_bins: u32,
    #[comptime] by_source: bool,
    #[comptime] resumable: bool,
) -> History {
    let mut spill_base = pos * spill_cap as usize;
    if resumable {
        spill_base = ABSOLUTE_POS * spill_cap as usize;
    }
    let mut source_idx = 0u32;
    if by_source {
        source_idx = scores.source_idx[pos];
    }
    History {
        bins: Array::<u32>::new(PERHIST_K as usize),
        vals: Array::<f64>::new(PERHIST_K as usize),
        listed: RuntimeCell::<u32>::new(0u32),
        spilled: RuntimeCell::<u32>::new(0u32),
        source_idx,
        spill_base,
        src_base: source_idx as usize * total_bins as usize,
    }
}

/// Keep `history` for the dispatch that resumes it: its two counts from `u32s`
/// at `counts`, its bins from `bins` and their totals from `f64s` at `vals`.
#[cube]
pub(crate) fn pause_history(
    history: &History,
    paused: &mut Paused,
    counts: usize,
    bins: usize,
    vals: usize,
) {
    let listed = history.listed.read();
    paused.u32s[counts] = listed;
    paused.u32s[counts + 1] = history.spilled.read();
    let mut i = 0u32;
    while i < listed {
        let e = i as usize;
        paused.f64s[vals + e] = history.vals[e];
        paused.u32s[bins + e] = history.bins[e];
        i += 1u32;
    }
}

/// Undo [`pause_history()`].
#[cube]
pub(crate) fn resume_history(
    history: &mut History,
    paused: &Paused,
    counts: usize,
    bins: usize,
    vals: usize,
) {
    let listed = paused.u32s[counts];
    history.listed.store(listed);
    history.spilled.store(paused.u32s[counts + 1]);
    let mut i = 0u32;
    while i < listed {
        let e = i as usize;
        history.vals[e] = paused.f64s[vals + e];
        history.bins[e] = paused.u32s[bins + e];
        i += 1u32;
    }
}

/// Add `value` to the history's total in flat bin `bin`.
#[cube]
fn add_to_history(history: &mut History, scores: &mut Scores, bin: u32, value: f64) {
    let n = history.listed.read();
    let mut found = false;
    let mut j = 0u32;
    while j < n {
        if history.bins[j as usize] == bin {
            history.vals[j as usize] += value;
            found = true;
        }
        j += 1u32;
    }
    if !found {
        if n < PERHIST_K {
            history.bins[n as usize] = bin;
            history.vals[n as usize] = value;
            history.listed.store(n + 1u32);
        } else {
            let n_spilled = history.spilled.read();
            let spill = history.spill_base;
            let mut spill_found = false;
            let mut k = 0u32;
            while k < n_spilled {
                if scores.spill_bin[spill + k as usize] == bin {
                    scores.spill_val[spill + k as usize] += value;
                    spill_found = true;
                }
                k += 1u32;
            }
            if !spill_found {
                scores.spill_bin[spill + n_spilled as usize] = bin;
                scores.spill_val[spill + n_spilled as usize] = value;
                history.spilled.store(n_spilled + 1u32);
            }
        }
    }
}

/// Hand in the history's totals at its end, as history `pos` of the launch: a
/// few atomic adds per bin touched, the only ones the per-history modes make.
#[cube]
pub(crate) fn flush_history(
    history: &History,
    tallies: &Tallies,
    scores: &mut Scores,
    pos: usize,
    #[comptime] per_source_var: bool,
) {
    let mut j = 0u32;
    while j < history.listed.read() {
        let bin = history.bins[j as usize];
        let total = history.vals[j as usize];
        flush_bin(history, tallies, scores, pos, bin, total, per_source_var);
        j += 1u32;
    }
    let mut k = 0u32;
    while k < history.spilled.read() {
        let bin = scores.spill_bin[history.spill_base + k as usize];
        let total = scores.spill_val[history.spill_base + k as usize];
        flush_bin(history, tallies, scores, pos, bin, total, per_source_var);
        k += 1u32;
    }
}

/// Hand in one bin's `total`. Per source it goes to the source's row, where the
/// source's other descendants add theirs and the host squares the sum. Per
/// history the sum, its square and the history's total in the tally go now.
#[cube]
fn flush_bin(
    history: &History,
    tallies: &Tallies,
    scores: &mut Scores,
    pos: usize,
    bin: u32,
    total: f64,
    #[comptime] per_source_var: bool,
) {
    // The tally the flat bin belongs to.
    let n_tallies = tallies.score_kinds.len() as u32;
    let mut t = 0u32;
    let mut tt = 0u32;
    while tt < n_tallies {
        if bin >= tallies.out_offsets[tt as usize] {
            t = tt;
        }
        tt += 1u32;
    }
    let scale = tallies.fixed_point_scales[t as usize];
    let bits = fixed_point(total, scale);
    if per_source_var {
        scores.src_acc[history.src_base + bin as usize].fetch_add(bits);
    } else {
        let row = pos * n_tallies as usize + t as usize;
        scores.hist_total[row] += total;
        scores.tally_out[bin as usize].fetch_add(bits);
        flush_square(&mut scores.tally_out, bin, total, scale);
    }
}

/// Where an event's energy puts it in a tally.
#[derive(CubeType)]
pub(crate) struct EnergySlot {
    /// The bin of the tally's energy filter.
    pub bin: u32,
    /// The tally's energy function there, 1 without one.
    pub weight: f64,
    /// False outside the filter's edges or off the function's table, where the
    /// event does not score.
    pub counts: bool,
}

/// The slot of tally `t` an event at `energy`, whose logarithm is `log_e`, is
/// in. An energy on an interior edge is in the bin below it, and one on either
/// end is in, as in the CPU's `EnergyFilter::get_bin`.
#[cube]
pub(crate) fn energy_slot(tallies: &Tallies, t: u32, log_e: f64, energy: f64) -> EnergySlot {
    let n_bins = tallies.n_bins[t as usize];
    let edges = tallies.edges_offsets[t as usize];
    let lowest = tallies.log_edges[edges as usize];
    let highest = tallies.log_edges[(edges + n_bins) as usize];
    let mut counts = log_e >= lowest && log_e <= highest;
    let mut lo = 0u32;
    let mut hi = n_bins;
    let mut iter = 0u32;
    while iter < 16u32 && lo + 1u32 < hi {
        let mid: u32 = (lo + hi) / 2u32;
        if log_e <= tallies.log_edges[(edges + mid) as usize] {
            hi = mid;
        } else {
            lo = mid;
        }
        iter += 1u32;
    }
    let mut bin = lo;
    if bin >= n_bins {
        bin = n_bins - 1u32;
    }

    let mut weight = 1.0_f64;
    let table = tallies.efunc_offsets[t as usize];
    if tallies.efunc_offsets[(t + 1u32) as usize] > table {
        let n = tallies.efunc_params[table as usize] as u32;
        let first = tallies.efunc_params[(table + 2u32) as usize];
        let last = tallies.efunc_params[(table + n + 1u32) as usize];
        if energy < first || energy > last {
            counts = false;
        } else {
            weight = energy_function_weight_kernel(&tallies.efunc_params, table, energy);
        }
    }
    EnergySlot {
        bin,
        weight,
        counts,
    }
}

/// Energy-function weight for the table packed at `off` in
/// `TalliesPack::efunc_params` (`energy_function=` / `dose_coefficients=`).
/// `#[cube]` twin of `common::tallies::energy_function_weight`.
///
/// Callers MUST range-test before calling: the CPU drops the whole scoring
/// event when the energy falls outside the table, which is a different
/// outcome from a zero weight, and a cubecl fn cannot return the `Option`
/// that would carry that. The test is two comparisons against
/// `params[off + 2]` and `params[off + n + 1]` (after the point-count and
/// mode header words), so it costs nothing at the call site and keeps this fn
/// a pure evaluator.
///
/// It does not fit anything: the four words per interval arrive precomputed
/// from `EnergyFunctionFilter::new`, and this applies the same rule
/// (`yamc_tallies::filter::energy_function::evaluate_interval`). Polynomial
/// tables (cubic, linear) are evaluated in LINEAR energy and agree with the
/// CPU bit for bit. Log-log intervals use the `ln_f64` / `exp_f64` polyfills,
/// since native f64 log and exp do not lower on every backend, so they agree
/// with the CPU to about an ulp rather than exactly.
#[cube]
fn energy_function_weight_kernel(params: &[f64], off: u32, energy: f64) -> f64 {
    let n = params[off as usize] as u32;
    let mode = params[(off + 1u32) as usize];
    let e0 = off + 2u32;
    let c0 = e0 + n;
    // First index with `e[idx] > energy`; the bracket is the one below it.
    // Phrased as a lower bound rather than an upper one so the midpoint stays a
    // plain `(lo + hi) / 2`, like the other binary searches in this kernel.
    // Callers range-test before calling, so `e[0] <= energy` and `lo >= 1`
    // here: the decrement cannot underflow.
    //
    // This mirrors the CPU `binary_search_by` tie-breaking: on an exact knot
    // hit both land on that knot (so `dx == 0`), and at the top edge both fall
    // back to the final interval evaluated at its right end.
    let mut lo = 0u32;
    let mut hi = n;
    let mut iter = 0u32;
    while iter < 32u32 && lo < hi {
        let mid: u32 = (lo + hi) / 2u32;
        if params[(e0 + mid) as usize] <= energy {
            lo = mid + 1u32;
        } else {
            hi = mid;
        }
        iter += 1u32;
    }
    let mut idx = lo - 1u32;
    if idx > n - 2u32 {
        idx = n - 2u32;
    }
    let w0 = params[(c0 + 4u32 * idx) as usize];
    let w1 = params[(c0 + 4u32 * idx + 1u32) as usize];
    let w2 = params[(c0 + 4u32 * idx + 2u32) as usize];
    let w3 = params[(c0 + 4u32 * idx + 3u32) as usize];
    // EFUNC_KIND_STEP above the edge, unless a branch below says otherwise.
    let mut weight = w1;
    if mode == 0.0f64 {
        // EFUNC_MODE_POLYNOMIAL: [a, b, c, d] on linear dx.
        let dx = energy - params[(e0 + idx) as usize];
        weight = w0 + dx * (w1 + dx * (w2 + dx * w3));
    } else if w3 == 0.0f64 {
        // EFUNC_KIND_LOG_LOG
        weight = exp_f64(w0 + w1 * (ln_f64(energy) - w2));
    } else if w3 == 1.0f64 {
        // EFUNC_KIND_LINEAR
        weight = w0 + w1 * (energy - w2);
    } else if energy <= w2 {
        // EFUNC_KIND_STEP, below or at the edge
        weight = w0;
    }
    weight
}

/// Score `value` in flat bin `bin` of tally `t`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn score_bin(
    tallies: &Tallies,
    t: u32,
    bin: u32,
    value: f64,
    scores: &mut Scores,
    history: &mut History,
    #[comptime] mesh_direct: bool,
    #[comptime] per_history_var: bool,
) {
    if mesh_direct {
        let bits = fixed_point(value, tallies.fixed_point_scales[t as usize]);
        scores.src_acc[history.src_base + bin as usize].fetch_add(bits);
    } else if per_history_var {
        add_to_history(history, scores, bin, value);
    } else {
        let bits = fixed_point(value, tallies.fixed_point_scales[t as usize]);
        scores.tally_out[bin as usize].fetch_add(bits);
    }
}

/// Score a flight's track length in tally `t`: `score` per unit length, over
/// the `d` it flies from the point given. `bin` counts the tally's bins but for
/// the mesh's, which vary fastest.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_track(
    tallies: &Tallies,
    t: u32,
    bin: u32,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    d: f64,
    score: f64,
    weight: f64,
    scores: &mut Scores,
    history: &mut History,
    #[comptime] mesh_direct: bool,
    #[comptime] per_history_var: bool,
) {
    let first = tallies.out_offsets[t as usize];
    let value = d * score * weight;
    if mesh_direct {
        let kind = tallies.mesh_kind[t as usize];
        if kind == 0u32 {
            score_bin(
                tallies,
                t,
                first + bin,
                value,
                scores,
                history,
                mesh_direct,
                per_history_var,
            );
        } else {
            let base = first + bin * tallies.n_mesh[t as usize];
            let mesh = tallies.mesh_params_offsets[t as usize];
            let scale = tallies.fixed_point_scales[t as usize];
            if kind == MESH_CYLINDRICAL {
                cyl_mesh_score_src_acc(
                    &tallies.mesh_params,
                    mesh,
                    px,
                    py,
                    pz,
                    dx,
                    dy,
                    dz,
                    d,
                    score,
                    weight,
                    base,
                    history.src_base as u32,
                    scale,
                    &mut scores.src_acc,
                );
            } else {
                mesh_rect_score_src_acc(
                    &tallies.mesh_params,
                    mesh,
                    px,
                    py,
                    pz,
                    dx,
                    dy,
                    dz,
                    d,
                    score,
                    weight,
                    base,
                    history.src_base as u32,
                    scale,
                    &mut scores.src_acc,
                );
            }
        }
    } else {
        score_bin(
            tallies,
            t,
            first + bin,
            value,
            scores,
            history,
            mesh_direct,
            per_history_var,
        );
    }
}

/// Score `value` at a point in tally `t`, with `bin` as in [`score_track()`]. A
/// point outside the tally's mesh does not score.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_point(
    tallies: &Tallies,
    t: u32,
    bin: u32,
    px: f64,
    py: f64,
    pz: f64,
    value: f64,
    scores: &mut Scores,
    history: &mut History,
    #[comptime] mesh_direct: bool,
    #[comptime] per_history_var: bool,
) {
    let mut flat = tallies.out_offsets[t as usize] + bin;
    let mut inside = true;
    if mesh_direct {
        let kind = tallies.mesh_kind[t as usize];
        if kind != 0u32 {
            let mesh = tallies.mesh_params_offsets[t as usize];
            let voxel = if kind == MESH_CYLINDRICAL {
                cyl_mesh_bin_at_kernel(&tallies.mesh_params, mesh, px, py, pz)
            } else {
                rect_mesh_bin_at_kernel(&tallies.mesh_params, mesh, px, py, pz)
            };
            inside = voxel != NO_BIN;
            flat = tallies.out_offsets[t as usize] + bin * tallies.n_mesh[t as usize] + voxel;
        }
    }
    if inside {
        score_bin(
            tallies,
            t,
            flat,
            value,
            scores,
            history,
            mesh_direct,
            per_history_var,
        );
    }
}

/// Score every surface-current tally the crossing of `surface` counts in. The
/// particle sits on the surface, with the flight's energy, weight and direction,
/// as the CPU's does. A crossing out through a vacuum surface counts too, so
/// this comes before `walk::cross` ends the particle there.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(crate) fn score_surface_crossing(
    geometry: &Geometry,
    tallies: &Tallies,
    surface: u32,
    walk: &Walk,
    log_e: f64,
    scores: &mut Scores,
    history: &mut History,
    #[comptime] mesh_direct: bool,
    #[comptime] per_history_var: bool,
) {
    let weight = walk.weight.read();
    let n_tallies = tallies.score_kinds.len() as u32;
    let n_surfaces = geometry.surface_types.len() as u32;
    let mut mu = 0.0_f64;
    let mut have_mu = false;
    let mut t = 0u32;
    while t < n_tallies {
        let surface_bin = tallies.surface_to_bin[(t * n_surfaces + surface) as usize];
        if tallies.is_collision[t as usize] == 2u32 && surface_bin != NO_BIN {
            if !have_mu {
                mu = surface_crossing_mu(
                    &geometry.surface_types,
                    &geometry.surface_params,
                    surface,
                    walk.px.read(),
                    walk.py.read(),
                    walk.pz.read(),
                    walk.dx.read(),
                    walk.dy.read(),
                    walk.dz.read(),
                );
                have_mu = true;
            }
            let slot = energy_slot(tallies, t, log_e, walk.energy.read());
            // Direction: CPU `CurrentScore::contribution`. `mu >= 0` is above
            // (a crossing along the surface counts as above, and positive in
            // net).
            let direction = tallies.score_data[t as usize];
            let above = mu >= 0.0;
            let mut counts = slot.counts;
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
            if counts {
                let bin = surface_bin * tallies.n_bins[t as usize] + slot.bin;
                score_bin(
                    tallies,
                    t,
                    tallies.out_offsets[t as usize] + bin,
                    value * slot.weight,
                    scores,
                    history,
                    mesh_direct,
                    per_history_var,
                );
            }
        }
        t += 1u32;
    }
}
