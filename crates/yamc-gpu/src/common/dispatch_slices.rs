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
//! of the same kernel achieved ([`FIRST_SLICE`] in its first launch), the rest
//! from the rate the last slice measured. A
//! launch of short histories goes in one dispatch; a launch of long ones goes
//! in several, and the results are the same either way.
//!
//! `YAMC_GPU_DISPATCH_SLICE` fixes the slice size, for exercising the slicing
//! in tests.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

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

/// Start the next run's kernels from [`FIRST_SLICE`] again. A slice learned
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
/// limit follows wall time towards [`TARGET_DISPATCH_SECS`]. Neither changes a
/// result: a history takes the same steps wherever it is paused.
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

    /// Record that the dispatch took `elapsed` and which histories it left
    /// paused.
    pub fn record(&mut self, elapsed: Duration, paused: impl Fn(usize) -> bool) {
        for thread in &mut self.threads {
            if thread.0 != NO_HISTORY {
                if paused(thread.0 as usize) {
                    thread.1 = true;
                } else {
                    *thread = (NO_HISTORY, false);
                }
            }
        }
        if self.fixed.is_none() {
            let rate = TARGET_DISPATCH_SECS / elapsed.as_secs_f64().max(1e-6);
            let next = f64::from(self.steps) * rate.clamp(1.0 / MAX_STEP, MAX_STEP);
            self.steps = next.clamp(1.0, 1e9) as u32;
        }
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
            relay.record(Duration::from_secs_f64(TARGET_DISPATCH_SECS), |h| {
                left[h] > 0
            });
        }
        assert!(left.iter().all(|&l| l == 0));
    }

    #[test]
    fn a_relay_steers_its_step_limit_by_wall_time() {
        let mut relay = Relay::new(10);
        relay.record(Duration::from_millis(1), |_| false);
        assert_eq!(relay.steps, FIRST_STEPS * MAX_STEP as u32);
        relay.record(Duration::from_secs(100), |_| false);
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
