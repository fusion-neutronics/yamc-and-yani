//! Which history a thread runs, and how it pauses one at its dispatch's step
//! limit and takes it up again, the same in both transport kernels (the host's
//! side of it is [`super::dispatch_slices`]).

use cubecl::prelude::*;

use super::dispatch_slices::{
    PAUSED_STACK_F64S, PAUSED_STACK_U32S, SPLIT_F64S, SPLIT_U32S, THREAD_PAUSED,
};
use super::launch::Paused;
use super::scoring::{pause_history, resume_history, History, PERHIST_K};
use super::walk::{pause_walk, resume_walk, Walk};
use super::weight_windows::{pause_splits, resume_splits, Splits};
use crate::neutron::variance_reduction::WW_STACK;

/// Where [`pause_history`]'s two counters are in a thread's block of `u32`s,
/// between what `dispatch_slices` lays out.
const PAUSED_COUNTS: usize = 14;
/// Where the bins the history has touched and their totals are in a thread's
/// blocks of [`Paused`], and after them what a kernel keeps of its own.
const PAUSED_BINS: usize = PAUSED_STACK_U32S + SPLIT_U32S * WW_STACK;
const PAUSED_VALS: usize = PAUSED_STACK_F64S + SPLIT_F64S * WW_STACK;
pub(crate) const PAUSED_OWN_U32S: usize = PAUSED_BINS + PERHIST_K as usize;
pub(crate) const PAUSED_OWN_F64S: usize = PAUSED_VALS + PERHIST_K as usize;

/// The history a thread runs.
#[derive(CubeType)]
pub(crate) struct Claim {
    /// Its place in the launch, past the last for a thread with none.
    pub history: usize,
    /// 1 when an earlier dispatch left it paused.
    pub resumed: u32,
}

/// Which of the launch's `n` histories this thread runs.
///
/// `launch_range` is this dispatch's slice of the launch, `[start, end)`. When
/// `resumable` it is the steps a thread may take, then for each thread its
/// history (`u32::MAX` for none) and whether that is paused rather than new.
#[cube]
pub(crate) fn claim_history(
    n: usize,
    launch_range: &mut [u32],
    #[comptime] resumable: bool,
) -> Claim {
    let mut history = n;
    let mut resumed = 0u32;
    if resumable {
        let entry = 1 + 2 * ABSOLUTE_POS;
        if entry + 1 < launch_range.len() {
            history = launch_range[entry] as usize;
            resumed = launch_range[entry + 1];
            // Until this dispatch leaves it paused.
            launch_range[entry + 1] = 0u32;
        }
    } else {
        let place = ABSOLUTE_POS + launch_range[0] as usize;
        if place < launch_range[1] as usize {
            history = place;
        }
    }
    Claim { history, resumed }
}

/// Keep what both kernels carry from step to step in the thread's blocks of
/// [`Paused`], and tell the host that the history is not done.
#[cube]
pub(crate) fn pause(
    walk: &Walk,
    splits: &Splits,
    history: &History,
    paused: &mut Paused,
    launch_range: &mut [u32],
) {
    pause_walk(walk, paused, splits.u32s, splits.f64s);
    pause_splits(splits, paused);
    pause_history(
        history,
        paused,
        splits.u32s + PAUSED_COUNTS,
        splits.u32s + PAUSED_BINS,
        splits.f64s + PAUSED_VALS,
    );
    launch_range[2 + 2 * ABSOLUTE_POS] = THREAD_PAUSED;
}

/// Undo [`pause()`].
#[cube]
pub(crate) fn resume(walk: &Walk, splits: &Splits, history: &mut History, paused: &Paused) {
    resume_walk(walk, paused, splits.u32s, splits.f64s);
    resume_splits(splits, paused);
    resume_history(
        history,
        paused,
        splits.u32s + PAUSED_COUNTS,
        splits.u32s + PAUSED_BINS,
        splits.f64s + PAUSED_VALS,
    );
}
