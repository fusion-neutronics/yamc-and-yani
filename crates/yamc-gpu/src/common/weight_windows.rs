//! The weight windows' part of a step, the same in both transport kernels: stop
//! a flight at a window face, check the particle against its window, and keep
//! the copies of a split until they fly. The windows themselves are read in
//! `neutron::transport::windows`; the plain-Rust reference of a check is
//! `neutron::variance_reduction::window_action`.

use cubecl::prelude::*;

use super::dispatch_slices::{PAUSED_SPLITS, PAUSED_STACK_F64S, PAUSED_STACK_U32S};
use super::launch::Paused;
use super::pcg32::{draw, secondary_seed};
use super::walk::{set_off, Walk};
use crate::neutron::transport::roulette::weight_cutoff_roulette;
use crate::neutron::transport::windows::{
    crossing_acts_kernel, next_window_stop_kernel, window_bin_kernel, window_bounds_kernel,
    window_decision_kernel,
};
use crate::neutron::transport::REGION_CROSS_EPS;
use crate::neutron::variance_reduction::{WW_SPLIT_COPIES_PER_HISTORY, WW_STACK, WW_STACK_U32};

/// The checks due at the start of a step: after a collision, where the flight
/// was stopped at a window face, or on a cell surface just crossed.
pub(crate) const WW_DUE_COLLISION: u32 = 1;
pub(crate) const WW_DUE_STOP: u32 = 2;
pub(crate) const WW_DUE_SURFACE: u32 = 3;

/// The copies the windows have split off a history, and the check that is due.
///
/// The copies of one split differ only in the random stream each starts, so one
/// entry of the stack holds them all with how many are left, and the stack need
/// only be as deep as splits nest. A split with no entry free is not made: the
/// particle goes on whole, which loses no weight. The entries live in this
/// thread's slot of the pause buffers, so a pause need not copy them and the
/// thread's private memory stays small.
#[derive(CubeType)]
pub(crate) struct Splits {
    /// Entries on the stack.
    pub len: RuntimeCell<u32>,
    /// Copies held, against the history's split budget (`vr_params[7]`), as the
    /// CPU's bank counts them: each one made adds one, and each particle a
    /// window's roulette kills gives one back.
    pub held: RuntimeCell<u32>,
    /// Copies made in all, against [`WW_SPLIT_COPIES_PER_HISTORY`].
    pub made: RuntimeCell<u32>,
    /// The check due at the start of the next step, one of `WW_DUE_*` or 0, and
    /// the bin whose window it is at a stop.
    pub due: RuntimeCell<u32>,
    pub due_bin: RuntimeCell<u32>,
    /// Where this thread's blocks of [`Paused`] start. The entries are in them,
    /// each field [`WW_STACK`] words after the last: the copies left, the
    /// parent's seed, the first copy's place among what the parent made, the
    /// surface it was on and two of the kernel's own, then the eight `f64`s of a
    /// paused walk.
    pub u32s: usize,
    pub f64s: usize,
}

/// No splits yet, for the thread whose blocks of [`Paused`] are at `u32s` and
/// `f64s`.
#[cube]
pub(crate) fn no_splits(u32s: usize, f64s: usize) -> Splits {
    Splits {
        len: RuntimeCell::<u32>::new(0u32),
        held: RuntimeCell::<u32>::new(0u32),
        made: RuntimeCell::<u32>::new(0u32),
        due: RuntimeCell::<u32>::new(0u32),
        due_bin: RuntimeCell::<u32>::new(0u32),
        u32s,
        f64s,
    }
}

/// Whether the windows act between collisions too. Without windows the buffer
/// ends before that flag.
#[cube]
pub(crate) fn checks_crossings(vr_params: &[f64]) -> bool {
    let mut on = false;
    if vr_params[3] != 0.0 {
        on = vr_params[12] != 0.0;
    }
    on
}

/// How far a flight goes before a window face stops it.
#[derive(CubeType)]
pub(crate) struct WindowStop {
    /// The flight's own length unless `stops`.
    pub distance: f64,
    pub stops: bool,
}

/// The first window face within `distance` at which the windows act. The flight
/// stops there, and the rest of it is sampled afresh (flights are memoryless).
/// One on the cell's surface, `to_surface` away, is left to the check that the
/// crossing makes. `may_split` is false in a void.
#[cube]
pub(crate) fn window_stop(
    vr_params: &[f64],
    walk: &Walk,
    splits: &Splits,
    distance: f64,
    to_surface: f64,
    may_split: bool,
) -> WindowStop {
    let mut flown = distance;
    let mut stops = false;
    if checks_crossings(vr_params) {
        let face = next_window_stop_kernel(
            vr_params,
            walk.px.read(),
            walk.py.read(),
            walk.pz.read(),
            walk.dx.read(),
            walk.dy.read(),
            walk.dz.read(),
            walk.energy.read(),
            walk.weight.read(),
            distance,
            may_split,
        );
        if face.bin != u32::MAX && face.distance < to_surface - REGION_CROSS_EPS {
            flown = face.distance;
            stops = true;
            splits.due.store(WW_DUE_STOP);
            splits.due_bin.store(face.bin);
        }
    }
    WindowStop {
        distance: flown,
        stops,
    }
}

/// Play the roulette the particle survives with the weight `survive`, on
/// average keeping its own (one draw).
#[cube]
pub(crate) fn roulette(walk: &Walk, survive: f64) {
    let weight = weight_cutoff_roulette(walk.weight.read(), survive, draw(&walk.rng));
    walk.weight.store(weight);
    if weight == 0.0 {
        walk.alive.store(0u32);
    }
}

/// Check the particle against its window: at or below it, or below the floor,
/// it plays roulette (one draw); above it, it splits into copies of itself,
/// each on a stream of its own. It waits until the next step has found the
/// cell, since whether a particle may split at a crossing (`may_split`, false in
/// a void) depends on the cell entered.
#[cube]
pub(crate) fn apply_window(
    vr_params: &[f64],
    may_split: bool,
    walk: &Walk,
    splits: &Splits,
    paused: &mut Paused,
) {
    let due = splits.due.read();
    let px = walk.px.read();
    let py = walk.py.read();
    let pz = walk.pz.read();
    let dx = walk.dx.read();
    let dy = walk.dy.read();
    let dz = walk.dz.read();
    let mut bin = splits.due_bin.read();
    if due != WW_DUE_STOP {
        bin = window_bin_kernel(vr_params, px, py, pz, walk.energy.read());
    }
    if bin != u32::MAX {
        let window = window_bounds_kernel(vr_params, bin, px, py, pz, dx, dy, dz);
        let weight = walk.weight.read();
        // At a crossing the window acts only on a weight far enough outside it.
        if window.lower >= 0.0
            && (due == WW_DUE_COLLISION
                || crossing_acts_kernel(vr_params, window.lower, window.upper, weight, may_split))
        {
            let act = window_decision_kernel(
                vr_params,
                window.lower,
                window.upper,
                weight,
                splits.held.read(),
            );
            if act.survive > 0.0 {
                roulette(walk, act.survive);
                if walk.alive.read() == 0u32 {
                    splits.held.store(splits.held.read().saturating_sub(1u32));
                }
            }
            let n = splits.len.read();
            let made = splits.made.read();
            if act.copies >= 2u32
                && n < WW_STACK_U32
                && made + act.copies <= WW_SPLIT_COPIES_PER_HISTORY
            {
                let more = act.copies - 1u32;
                walk.weight.store(weight / (act.copies as f64));
                splits.held.store(splits.held.read() + more);
                splits.made.store(made + more);
                let u = splits.u32s + PAUSED_STACK_U32S + n as usize;
                paused.u32s[u] = more;
                paused.u32s[u + WW_STACK] = walk.seed.read();
                paused.u32s[u + 2 * WW_STACK] = walk.n_made.read();
                paused.u32s[u + 3 * WW_STACK] = walk.on_surface.read();
                let f = splits.f64s + PAUSED_STACK_F64S + n as usize;
                paused.f64s[f] = walk.energy.read();
                paused.f64s[f + WW_STACK] = px;
                paused.f64s[f + 2 * WW_STACK] = py;
                paused.f64s[f + 3 * WW_STACK] = pz;
                paused.f64s[f + 4 * WW_STACK] = dx;
                paused.f64s[f + 5 * WW_STACK] = dy;
                paused.f64s[f + 6 * WW_STACK] = dz;
                paused.f64s[f + 7 * WW_STACK] = walk.weight.read();
                splits.len.store(n + 1u32);
                walk.n_made.store(walk.n_made.read() + more);
            }
        }
    }
}

/// Take up the next copy of the latest split, of which there is one.
#[cube]
pub(crate) fn next_copy(walk: &Walk, splits: &Splits, paused: &mut Paused) {
    let e = (splits.len.read() - 1u32) as usize;
    let u = splits.u32s + PAUSED_STACK_U32S + e;
    let left = paused.u32s[u] - 1u32;
    paused.u32s[u] = left;
    let f = splits.f64s + PAUSED_STACK_F64S + e;
    walk.energy.store(paused.f64s[f]);
    walk.px.store(paused.f64s[f + WW_STACK]);
    walk.py.store(paused.f64s[f + 2 * WW_STACK]);
    walk.pz.store(paused.f64s[f + 3 * WW_STACK]);
    walk.dx.store(paused.f64s[f + 4 * WW_STACK]);
    walk.dy.store(paused.f64s[f + 5 * WW_STACK]);
    walk.dz.store(paused.f64s[f + 6 * WW_STACK]);
    walk.weight.store(paused.f64s[f + 7 * WW_STACK]);
    walk.on_surface.store(paused.u32s[u + 3 * WW_STACK]);
    set_off(
        walk,
        secondary_seed(
            paused.u32s[u + WW_STACK],
            paused.u32s[u + 2 * WW_STACK] + left,
        ),
    );
    splits.due.store(0u32);
    // Below it, entries whose copies went to other threads.
    let mut empty = true;
    while empty {
        empty = false;
        let n = splits.len.read();
        if n > 0u32 {
            let left = paused.u32s[splits.u32s + PAUSED_STACK_U32S + (n - 1u32) as usize];
            if left == 0u32 {
                splits.len.store(n - 1u32);
                empty = true;
            }
        }
    }
}

/// Keep the counters in the thread's block of [`Paused`], where the entries are
/// already.
#[cube]
pub(crate) fn pause_splits(splits: &Splits, paused: &mut Paused) {
    let u = splits.u32s + PAUSED_SPLITS;
    paused.u32s[u] = splits.len.read();
    paused.u32s[u + 1] = splits.held.read();
    paused.u32s[u + 2] = splits.made.read();
    paused.u32s[u + 3] = splits.due.read();
    paused.u32s[u + 4] = splits.due_bin.read();
}

/// Undo [`pause_splits()`].
#[cube]
pub(crate) fn resume_splits(splits: &Splits, paused: &Paused) {
    let u = splits.u32s + PAUSED_SPLITS;
    splits.len.store(paused.u32s[u]);
    splits.held.store(paused.u32s[u + 1]);
    splits.made.store(paused.u32s[u + 2]);
    splits.due.store(paused.u32s[u + 3]);
    splits.due_bin.store(paused.u32s[u + 4]);
}
