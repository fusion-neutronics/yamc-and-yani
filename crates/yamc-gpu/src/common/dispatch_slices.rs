//! One logical launch, dispatched to the GPU in slices short enough for the
//! driver's watchdog.
//!
//! A launch's histories are fixed by the host (its seed band and its sampled
//! source particles), and each history is one thread whose work does not
//! depend on any other thread. So the kernel can run the launch in several
//! dispatches over consecutive ranges of histories, `[start, end)`, and give
//! exactly the result one dispatch would: every per-history output is indexed
//! by the history, and every tally is a fixed-point atomic sum, which does not
//! depend on the order the histories finish in.
//!
//! That makes the slice size free to follow wall time. A driver resets a
//! context whose job runs past its watchdog (10 s for amdgpu, 2 s for the
//! default Windows TDR), so each dispatch is sized to take about
//! [`TARGET_DISPATCH_SECS`]: the first from what the run's previous launches
//! of the same kernel achieved (`FIRST_SLICE` in its first launch), the rest
//! from the rate the last slice measured. A
//! launch of short histories goes in one dispatch; a launch of long ones goes
//! in several, and the results are the same either way.
//!
//! `YAMC_GPU_DISPATCH_SLICE` fixes the slice size, for exercising the slicing
//! in tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

#[cfg(not(target_os = "macos"))]
use super::launch::{Buffer, PausedLaunch};
use crate::neutron::variance_reduction::WW_STACK;

/// Wall time each dispatch aims for, half the strictest watchdog (Windows'
/// 2 s TDR).
///
/// A dispatch lasts as long as its slowest history, so its time is not
/// proportional to its slice: on a model with a long tail of slow histories a
/// slice four times larger takes barely longer, until the GPU is full. Below
/// that knee the GPU spends most of each dispatch waiting on a few threads.
/// On a 101-cell graphite model the knee sits near 0.6 s per dispatch, and a
/// target of 0.5 s held the slice under it at half the throughput.
pub const TARGET_DISPATCH_SECS: f64 = 1.0;

/// The first slice a kernel has no measurement for.
const FIRST_SLICE: usize = 4096;

/// The smallest slice: a few waves, so a pathologically slow launch still
/// advances.
const MIN_SLICE: usize = 256;

/// The most a slice grows or shrinks from one dispatch to the next.
const MAX_STEP: f64 = 4.0;

/// The slice size the neutron transport kernel last settled on.
pub static NEUTRON_SLICE: AtomicUsize = AtomicUsize::new(FIRST_SLICE);
/// The slice size the photon transport kernel last settled on.
pub static PHOTON_SLICE: AtomicUsize = AtomicUsize::new(FIRST_SLICE);

/// Start the next run's kernels from `FIRST_SLICE` again. A slice learned
/// on one model says nothing about another's histories: a model whose
/// histories end quickly teaches a slice that takes a model of long ones far
/// past the watchdog on its first dispatch (a thin beryllium sphere before a
/// thick one, or a source on a plane before a 35 cm hydrogen sphere, did in
/// one test process), and the driver then resets the context. So each run
/// learns its slice from its own launches.
pub fn forget_learned_slices() {
    forget(&NEUTRON_SLICE);
    forget(&PHOTON_SLICE);
}

fn forget(learned: &AtomicUsize) {
    learned.store(FIRST_SLICE, Ordering::Relaxed);
}

/// Walks one launch of `n` histories in slices.
pub struct DispatchSlices<'a> {
    learned: &'a AtomicUsize,
    fixed: Option<usize>,
    n: usize,
    start: usize,
    slice: usize,
}

impl<'a> DispatchSlices<'a> {
    /// A launch of `n` histories for the kernel whose learned slice is
    /// `learned`.
    pub fn new(learned: &'a AtomicUsize, n: usize) -> Self {
        let fixed = std::env::var("YAMC_GPU_DISPATCH_SLICE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|s| s.max(1));
        let slice = fixed.unwrap_or_else(|| learned.load(Ordering::Relaxed).max(MIN_SLICE));
        DispatchSlices {
            learned,
            fixed,
            n,
            start: 0,
            slice,
        }
    }

    /// The next range of histories to dispatch, `[start, end)`, or `None`
    /// when the launch is done.
    pub fn next_range(&mut self) -> Option<(usize, usize)> {
        if self.start >= self.n {
            return None;
        }
        let end = (self.start + self.slice).min(self.n);
        let range = (self.start, end);
        self.start = end;
        Some(range)
    }

    /// Record that a dispatch of `len` histories took `elapsed`, and size the
    /// next one from it.
    pub fn record(&mut self, len: usize, elapsed: Duration) {
        if self.fixed.is_some() || len == 0 {
            return;
        }
        let secs = elapsed.as_secs_f64().max(1e-6);
        let ideal = len as f64 * TARGET_DISPATCH_SECS / secs;
        // A short last slice says little about the rate at full size, so it
        // may only shrink the slice, never grow it.
        let current = self.slice as f64;
        let mut next = ideal.clamp(current / MAX_STEP, current * MAX_STEP);
        if len < self.slice {
            next = next.min(current);
        }
        self.slice = (next as usize).max(MIN_SLICE);
        self.learned.store(self.slice, Ordering::Relaxed);
    }
}

/// Threads a [`Relay`] keeps flying.
const RELAY_THREADS: usize = 16_384;
/// Wall time each of a relay's dispatches aims for. Much shorter than
/// [`TARGET_DISPATCH_SECS`]: most histories end well inside a dispatch, and
/// their threads wait for its end before they get new work. At 1 s, fewer than
/// a quarter of the threads were still flying when a dispatch ended, and the
/// same histories took twice as long as at 0.1 s; shorter gains no more.
const RELAY_DISPATCH_SECS: f64 = 0.1;
/// The share of its threads a relay lets stand idle before it gives them the
/// split copies waiting in other threads' histories.
const IDLE_SHARE: f64 = 0.25;
/// Steps per thread of a relay's first dispatch.
const FIRST_STEPS: u32 = 256;
/// No history of this launch, for a thread with nothing to fly.
const NO_HISTORY: u32 = u32::MAX;

/// Walks one launch whose histories may each outlast the watchdog, by limiting
/// the steps of each dispatch.
///
/// Every dispatch runs the same threads. A history that reaches the step limit
/// is paused, its state kept in its thread's slot, and goes on in the same
/// thread next time; a thread whose history ended is given the next one, so
/// the threads stay busy until the launch runs out of histories. The step
/// limit follows wall time towards `RELAY_DISPATCH_SECS`. Neither changes a
/// result: a history takes the same steps wherever it is paused.
///
/// Then the longest histories are left, and [`Relay::share`] hands the split
/// copies waiting in them to the threads that stand idle: on a dogleg duct
/// under generated windows, two thirds of a run went on fewer than a fifth of
/// the threads without it. Each copy flies on a stream of its own, fixed by
/// its place in the history, and scores to the history's source particle, so
/// it does the same wherever it flies. Only a history that reaches its split
/// budget can tell: each thread flying part of it counts the copies of its
/// own part.
///
/// `YAMC_GPU_DISPATCH_STEPS` fixes the step limit, for tests.
pub struct Relay {
    fixed: Option<u32>,
    n: usize,
    next: usize,
    steps: u32,
    /// Each thread's history and whether it is paused.
    threads: Vec<(u32, bool)>,
}

impl Relay {
    /// A launch of `n` histories.
    pub fn new(n: usize) -> Self {
        let fixed = std::env::var("YAMC_GPU_DISPATCH_STEPS")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .map(|s| s.max(1));
        Relay {
            fixed,
            n,
            next: 0,
            steps: fixed.unwrap_or(FIRST_STEPS),
            threads: vec![(NO_HISTORY, false); n.min(RELAY_THREADS)],
        }
    }

    /// How many threads each dispatch runs.
    pub fn threads(&self) -> usize {
        self.threads.len()
    }

    /// What the next dispatch runs: its step limit, then each thread's history
    /// and whether it is paused (1) or new (0). `None` when the launch is done.
    pub fn next_dispatch(&mut self) -> Option<Vec<u32>> {
        for thread in &mut self.threads {
            if thread.0 == NO_HISTORY && self.next < self.n {
                *thread = (self.next as u32, false);
                self.next += 1;
            }
        }
        if self.threads.iter().all(|t| t.0 == NO_HISTORY) {
            return None;
        }
        let mut list = Vec::with_capacity(1 + 2 * self.threads.len());
        list.push(self.steps);
        for &(history, paused) in &self.threads {
            list.push(history);
            list.push(u32::from(paused));
        }
        Some(list)
    }

    /// Record that the dispatch took `elapsed` and which threads it left
    /// paused: `list` is [`Self::next_dispatch`]'s, as the kernel left it.
    pub fn record(&mut self, elapsed: Duration, list: &[u32]) {
        for (thread, entry) in self.threads.iter_mut().zip(list[1..].chunks(2)) {
            if thread.0 != NO_HISTORY {
                if entry[1] == THREAD_PAUSED {
                    thread.1 = true;
                } else {
                    *thread = (NO_HISTORY, false);
                }
            }
        }
        if self.fixed.is_none() {
            let rate = RELAY_DISPATCH_SECS / elapsed.as_secs_f64().max(1e-6);
            let next = f64::from(self.steps) * rate.clamp(1.0 / MAX_STEP, MAX_STEP);
            self.steps = next.clamp(1.0, 1e9) as u32;
        }
    }

    /// Whether enough threads stand idle, with no history left to start, for
    /// [`Self::share`] to be worth reading the paused state back.
    pub fn wants_share(&self) -> bool {
        let idle = self.threads.iter().filter(|t| t.0 == NO_HISTORY).count();
        self.next >= self.n
            && idle < self.threads.len()
            && idle as f64 >= IDLE_SHARE * self.threads.len() as f64
    }

    /// Give the idle threads split copies that wait in paused histories.
    /// `ints` is what the kernel paused in `u32`s, laid out as `layout`; what
    /// is to be copied between the threads' `f64`s is returned as (from thread,
    /// to thread, stack entry), empty when no copy waits.
    ///
    /// The entries a history's copies leave behind stay in its stack with no
    /// copies left, and a copy keeps its entry's place in the stack it moves
    /// to, so how deep a history's splits may nest does not depend on where
    /// they fly.
    pub fn share(&mut self, layout: &PausedLayout, ints: &mut [u32]) -> Vec<(usize, usize, usize)> {
        let mut idle: Vec<usize> = (0..self.threads.len())
            .filter(|&t| self.threads[t].0 == NO_HISTORY)
            .collect();
        // Every entry's copies, less one for a thread with nothing else to do.
        let mut waiting = Vec::new();
        for (t, _) in self.threads.iter().enumerate().filter(|(_, t)| t.1) {
            let u = &ints[t * layout.u32s..][..layout.u32s];
            let depth = u[PAUSED_SPLITS] as usize;
            let busy = u[PAUSED_ALIVE] == 1 || u[PAUSED_QUEUED] > 0;
            for e in 0..depth {
                let own = u32::from(!busy && e + 1 == depth);
                let spare = u[PAUSED_STACK_U32S + e].saturating_sub(own);
                if spare > 0 {
                    waiting.push((t, e, spare));
                }
            }
        }
        let copies: u64 = waiting.iter().map(|w| u64::from(w.2)).sum();
        if copies == 0 || idle.is_empty() {
            return Vec::new();
        }
        let most = copies.div_ceil(idle.len() as u64).min(u64::from(u32::MAX)) as u32;
        let mut moves = Vec::new();
        'entries: for (from, e, mut spare) in waiting {
            while spare > 0 {
                let Some(to) = idle.pop() else {
                    break 'entries;
                };
                let take = spare.min(most);
                spare -= take;
                let (a, b) = (from * layout.u32s, to * layout.u32s);
                let left = a + PAUSED_STACK_U32S + e;
                ints[left] -= take;
                // The new thread holds this entry and nothing else.
                ints[b..b + layout.u32s].fill(0);
                ints[b + PAUSED_SPLITS] = e as u32 + 1;
                for word in [PAUSED_SPLITS + 1, PAUSED_SPLITS + 2] {
                    ints[b + word] = ints[a + word];
                }
                for k in 0..SPLIT_U32S {
                    let word = PAUSED_STACK_U32S + k * WW_STACK + e;
                    ints[b + word] = ints[a + word];
                }
                // Copies fly from the entry's last to its first.
                ints[b + PAUSED_STACK_U32S + e] = take;
                ints[b + PAUSED_STACK_U32S + 2 * WW_STACK + e] += ints[left];
                self.threads[to] = (self.threads[from].0, true);
                moves.push((from, to, e));
            }
            // An entry on top with no copies left is off the stack.
            let u = &mut ints[from * layout.u32s..][..layout.u32s];
            while u[PAUSED_SPLITS] > 0 && u[PAUSED_STACK_U32S + u[PAUSED_SPLITS] as usize - 1] == 0
            {
                u[PAUSED_SPLITS] -= 1;
            }
        }
        moves
    }
}

/// What a kernel writes to a thread's entry of a relay's dispatch list, in
/// place of whether its history was paused, when it leaves it paused.
pub const THREAD_PAUSED: u32 = 2;

/// Where a kernel keeps a paused history in its thread's block of `u32`s: the
/// particle being flown (`common::walk`), the counters of its split copies
/// (`common::weight_windows`), how many other secondaries wait, how many tally
/// bins it has touched and the stack of split copies. The block of `f64`s is the
/// particle, then the stack. After those, `common::resume` puts the bins and
/// the kernel its own.
pub(crate) const PAUSED_ALIVE: usize = 4;
/// Entries in the stack, copies the history holds and copies it has made, then
/// the window check that is due.
pub(crate) const PAUSED_SPLITS: usize = 8;
pub(crate) const PAUSED_QUEUED: usize = 13;
pub(crate) const PAUSED_COUNTS: usize = 14;
pub(crate) const PAUSED_STACK_U32S: usize = 16;
pub(crate) const PAUSED_STACK_F64S: usize = 8;
/// The fields of an entry of the stack, each [`WW_STACK`] words after the last.
/// The first `u32` is the copies left, the third the first copy's place in the
/// emission tree and the last two the kernel's own.
pub(crate) const SPLIT_U32S: usize = 6;
pub(crate) const SPLIT_F64S: usize = 8;

/// Words of paused state a kernel keeps per thread.
pub struct PausedLayout {
    pub u32s: usize,
    pub f64s: usize,
}

impl PausedLayout {
    /// Copy the `f64` fields of [`Relay::share`]'s moved entries.
    pub fn copy_f64s(&self, moves: &[(usize, usize, usize)], floats: &mut [f64]) {
        for &(from, to, e) in moves {
            for k in 0..SPLIT_F64S {
                let word = PAUSED_STACK_F64S + k * WW_STACK + e;
                floats[to * self.f64s + word] = floats[from * self.f64s + word];
            }
        }
    }
}

/// The paused histories' state on the device.
#[cfg(not(target_os = "macos"))]
pub(crate) struct PausedState {
    pub(crate) f64s: Buffer,
    pub(crate) u32s: Buffer,
}

#[cfg(not(target_os = "macos"))]
impl PausedState {
    /// Room for `threads` paused histories of `layout`.
    pub(crate) fn new(client: &crate::Client, layout: &PausedLayout, threads: usize) -> Self {
        PausedState {
            f64s: Buffer::uninit::<f64>(client, threads * layout.f64s),
            u32s: Buffer::uninit::<u32>(client, threads * layout.u32s),
        }
    }

    pub(crate) fn args(&self) -> PausedLaunch {
        PausedLaunch::new(self.f64s.arg(), self.u32s.arg())
    }

    /// Give `relay`'s idle threads the split copies that wait in this state,
    /// when enough of them stand idle (see [`Relay::share`]).
    pub(crate) fn share(
        &mut self,
        client: &crate::Client,
        layout: &PausedLayout,
        relay: &mut Relay,
    ) {
        if !relay.wants_share() {
            return;
        }
        let mut ints: Vec<u32> = self.u32s.read(client);
        let moves = relay.share(layout, &mut ints);
        if moves.is_empty() {
            return;
        }
        let mut floats: Vec<f64> = self.f64s.read(client);
        layout.copy_f64s(&moves, &mut floats);
        self.u32s = Buffer::of(client, &ints);
        self.f64s = Buffer::of(client, &floats);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_relay_runs_every_history_to_its_end() {
        let n = RELAY_THREADS + 100;
        // History `h` needs `h % 7 + 1` dispatches.
        let mut left: Vec<usize> = (0..n).map(|h| h % 7 + 1).collect();
        let mut started = vec![false; n];
        let mut relay = Relay::new(n);
        while let Some(list) = relay.next_dispatch() {
            assert_eq!(list.len(), 1 + 2 * relay.threads());
            for thread in list[1..].chunks(2) {
                if thread[0] != NO_HISTORY {
                    let h = thread[0] as usize;
                    assert_eq!(thread[1] == 1, started[h]);
                    started[h] = true;
                    left[h] -= 1;
                }
            }
            let mut list = list;
            for thread in list[1..].chunks_mut(2) {
                if thread[0] != NO_HISTORY {
                    thread[1] = if left[thread[0] as usize] > 0 {
                        THREAD_PAUSED
                    } else {
                        0
                    };
                }
            }
            relay.record(Duration::from_secs_f64(RELAY_DISPATCH_SECS), &list);
        }
        assert!(left.iter().all(|&l| l == 0));
    }

    const LAYOUT: PausedLayout = PausedLayout {
        u32s: PAUSED_STACK_U32S + SPLIT_U32S * WW_STACK,
        f64s: PAUSED_STACK_F64S + SPLIT_F64S * WW_STACK,
    };
    const LEFT: usize = PAUSED_STACK_U32S;
    const SEED: usize = LEFT + WW_STACK;
    const FIRST: usize = SEED + WW_STACK;

    /// Every copy waiting in the stacks, as (history, seed, place).
    fn waiting(relay: &Relay, ints: &[u32]) -> Vec<(u32, u32, u32)> {
        let mut out = Vec::new();
        for (t, &(history, paused)) in relay.threads.iter().enumerate() {
            let u = &ints[t * LAYOUT.u32s..][..LAYOUT.u32s];
            if paused {
                for e in 0..u[PAUSED_SPLITS] as usize {
                    let copies = 0..u[LEFT + e];
                    out.extend(copies.map(|c| (history, u[SEED + e], u[FIRST + e] + c)));
                }
            }
        }
        out.sort_unstable();
        out
    }

    #[test]
    fn idle_threads_share_the_copies_that_wait_and_none_is_lost_or_flown_twice() {
        let mut relay = Relay::new(8);
        relay.next_dispatch().unwrap();
        // Threads 0 and 1 are paused, the rest have ended.
        let mut list = vec![0; 17];
        (list[2], list[4]) = (THREAD_PAUSED, THREAD_PAUSED);
        relay.record(Duration::from_secs_f64(RELAY_DISPATCH_SECS), &list);
        assert!(relay.wants_share());
        let mut ints = vec![0; 8 * LAYOUT.u32s];
        // Thread 0 is flying a copy, with 5 and 9 more waiting; thread 1's
        // particle has ended, with 1 waiting that it flies itself.
        ints[PAUSED_ALIVE] = 1;
        ints[PAUSED_SPLITS..][..3].copy_from_slice(&[2, 30, 40]);
        ints[LAYOUT.u32s + PAUSED_SPLITS..][..3].copy_from_slice(&[1, 3, 3]);
        for (e, entry) in [
            (0, [5, 7, 100]),
            (1, [9, 8, 200]),
            (LAYOUT.u32s, [1, 6, 50]),
        ] {
            for (word, value) in [LEFT, SEED, FIRST].into_iter().zip(entry) {
                ints[word + e] = value;
            }
        }
        // The last of each entry's floats.
        let last = PAUSED_STACK_F64S + (SPLIT_F64S - 1) * WW_STACK;
        let mut floats = vec![0.0; 8 * LAYOUT.f64s];
        (floats[last], floats[last + 1]) = (1.5, 2.5);
        let before = waiting(&relay, &ints);
        assert_eq!(before.len(), 15);
        let moves = relay.share(&LAYOUT, &mut ints);
        LAYOUT.copy_f64s(&moves, &mut floats);
        assert_eq!(waiting(&relay, &ints), before);
        assert_eq!(moves.len(), 5 + 1 - 1);
        for &(from, to, e) in &moves {
            assert_eq!(from, 0);
            assert_eq!(relay.threads[to], (0, true));
            let u = &ints[to * LAYOUT.u32s..][..LAYOUT.u32s];
            // Nothing in flight, the entry where it was, its limits kept.
            assert_eq!((u[PAUSED_ALIVE], u[PAUSED_QUEUED]), (0, 0));
            assert_eq!(u[PAUSED_SPLITS..][..3], [e as u32 + 1, 30, 40]);
            assert_eq!(floats[to * LAYOUT.f64s + last + e], [1.5, 2.5][e]);
        }
        // Thread 1 keeps the only copy it has.
        assert_eq!(ints[LAYOUT.u32s + LEFT], 1);
        // Nothing idle, nothing to share.
        assert!(!relay.wants_share());
    }

    #[test]
    fn a_relay_steers_its_step_limit_by_wall_time() {
        let mut relay = Relay::new(10);
        relay.record(Duration::from_millis(1), &[0; 21]);
        assert_eq!(relay.steps, FIRST_STEPS * MAX_STEP as u32);
        relay.record(Duration::from_secs(100), &[0; 21]);
        assert_eq!(relay.steps, FIRST_STEPS);
    }

    #[test]
    fn slices_cover_the_launch_in_order_and_follow_the_measured_rate() {
        let learned = AtomicUsize::new(1000);
        let mut s = DispatchSlices::new(&learned, 10_000);
        let mut covered = 0;
        // A fast first slice grows the next, by at most MAX_STEP.
        let (a, b) = s.next_range().unwrap();
        assert_eq!((a, b), (0, 1000));
        s.record(b - a, Duration::from_millis(10));
        let (c, d) = s.next_range().unwrap();
        assert_eq!((c, d), (1000, 5000));
        covered += d;
        // A slow one shrinks it towards the target.
        s.record(d - c, Duration::from_secs(4));
        assert_eq!(learned.load(Ordering::Relaxed), 1000);
        while let Some((x, y)) = s.next_range() {
            assert_eq!(x, covered);
            covered = y;
            s.record(y - x, Duration::from_secs_f64(TARGET_DISPATCH_SECS));
        }
        assert_eq!(covered, 10_000);
    }

    #[test]
    fn a_run_starts_from_the_first_slice() {
        // A local counter: the shared ones are in use by the GPU tests
        // running beside this one.
        let learned = AtomicUsize::new(1_000_000);
        forget(&learned);
        let mut s = DispatchSlices::new(&learned, 100_000);
        assert_eq!(s.next_range(), Some((0, FIRST_SLICE)));
    }

    #[test]
    fn a_slice_never_drops_below_the_minimum() {
        let learned = AtomicUsize::new(300);
        let mut s = DispatchSlices::new(&learned, 100_000);
        let (a, b) = s.next_range().unwrap();
        s.record(b - a, Duration::from_secs(100));
        assert_eq!(learned.load(Ordering::Relaxed), MIN_SLICE);
    }
}
