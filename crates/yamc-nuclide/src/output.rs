//! What the nuclear-data and transmutation side prints: the `verbose` module
//! setting of both packages (`yamc.verbose`, `yani.verbose`).
//!
//! A list of independent flags, named as yamc's `Model(verbose=...)` names
//! them where they mean the same thing. A process-global atomic, so loads and
//! solves on rayon worker threads see it. A `Model` run that asks for
//! `"nuclear_data"` turns that flag on for its data loads and puts back what
//! was set before ([`with_nuclear_data`]).

use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Mutex, MutexGuard};

const PROGRESS: u8 = 1;
const ETA: u8 = 2;
const SUMMARY: u8 = 4;
const NUCLEAR_DATA: u8 = 8;
const DATA_GAPS: u8 = 16;

/// The flags in canonical order, with their bits.
const FLAGS: [(&str, u8); 5] = [
    ("progress", PROGRESS),
    ("eta", ETA),
    ("summary", SUMMARY),
    ("nuclear_data", NUCLEAR_DATA),
    ("data_gaps", DATA_GAPS),
];

/// `progress`, `eta` and `summary`, as yamc's `Model` defaults to.
const DEFAULT: u8 = PROGRESS | ETA | SUMMARY;

static VERBOSE: AtomicU8 = AtomicU8::new(DEFAULT);

/// The output the `verbose` setting asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Verbose(u8);

impl Default for Verbose {
    fn default() -> Self {
        Self(DEFAULT)
    }
}

impl Verbose {
    /// Network downloads and long-run progress lines. `eta` implies it.
    pub fn progress(self) -> bool {
        self.0 & (PROGRESS | ETA) != 0
    }
    /// Elapsed time and time left on the progress lines.
    pub fn eta(self) -> bool {
        self.0 & ETA != 0
    }
    /// End-of-run summary lines, and notices about the data a run reads.
    pub fn summary(self) -> bool {
        self.0 & SUMMARY != 0
    }
    /// One line per nuclear-data file as it loads.
    pub fn nuclear_data(self) -> bool {
        self.0 & NUCLEAR_DATA != 0
    }
    /// The full report of every data gap and covariance repair, however
    /// small. Gaps that could change an answer warn whatever this is.
    pub fn data_gaps(self) -> bool {
        self.0 & DATA_GAPS != 0
    }

    /// From flag names, case-insensitive, `-` and `_` alike. An empty list
    /// prints nothing.
    pub fn from_flags<I, S>(flags: I) -> Result<Self, String>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        flags.into_iter().try_fold(Self(0), |v, flag| {
            let name = flag.as_ref().to_ascii_lowercase().replace('-', "_");
            FLAGS
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, bit)| Self(v.0 | bit))
                .ok_or_else(|| {
                    format!(
                        "unknown verbose flag {:?}; expected any of {}",
                        flag.as_ref(),
                        FLAGS.map(|(n, _)| format!("{n:?}")).join(", ")
                    )
                })
        })
    }

    /// The flag names set, in canonical order.
    pub fn flags(self) -> Vec<String> {
        FLAGS
            .iter()
            .filter(|(_, bit)| self.0 & bit != 0)
            .map(|(n, _)| n.to_string())
            .collect()
    }
}

/// `println!` when the setting has `"progress"` (or `"eta"`).
#[macro_export]
macro_rules! progress_line {
    ($($arg:tt)*) => {
        if $crate::output::verbose().progress() {
            println!($($arg)*);
        }
    };
}

/// Progress lines for a long run, with elapsed time and time left when the
/// setting has `"eta"` (no clock on wasm).
pub struct Progress {
    what: &'static str,
    #[cfg(not(target_arch = "wasm32"))]
    started: std::time::Instant,
}

impl Progress {
    pub fn start(what: &'static str) -> Self {
        Self {
            what,
            #[cfg(not(target_arch = "wasm32"))]
            started: std::time::Instant::now(),
        }
    }

    /// `done` of `total` (open-ended when `None`), then `detail` if any.
    /// Time left is estimated only against a known total.
    pub fn line(&self, done: usize, total: Option<usize>, detail: &str) {
        let v = verbose();
        if !v.progress() {
            return;
        }
        let mut line = format!("{}: {done}", self.what);
        if let Some(t) = total {
            line += &format!("/{t}");
        }
        if !detail.is_empty() {
            line += &format!(", {detail}");
        }
        #[cfg(not(target_arch = "wasm32"))]
        if v.eta() {
            let secs = self.started.elapsed().as_secs_f64();
            line += &format!(" [{}", clock(secs));
            if let Some(t) = total.filter(|_| done > 0) {
                line += &format!(
                    ", ~{} left",
                    clock(secs * (t - done.min(t)) as f64 / done as f64)
                );
            }
            line += "]";
        }
        println!("{line}");
    }
}

/// How many [`collect_warnings`] calls are running, and what they hold.
static WARNINGS: Mutex<(usize, Vec<String>)> = Mutex::new((0, Vec::new()));

fn warnings() -> MutexGuard<'static, (usize, Vec<String>)> {
    WARNINGS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Tell the user something that could change how they read a result, at every
/// verbosity. Held for the enclosing [`collect_warnings`], whose caller says
/// it (a Python `UserWarning` in the bindings), and printed to stderr when
/// there is none. Callable from any thread.
pub fn warn(message: impl Into<String>) {
    let message = message.into();
    let mut held = warnings();
    if held.0 > 0 {
        held.1.push(message);
    } else {
        drop(held);
        eprintln!("WARNING: {message}");
    }
}

/// Run `f` and return what was warned about while it ran. Two overlapping
/// calls share what is held, and the first to finish returns it.
pub fn collect_warnings<T>(f: impl FnOnce() -> T) -> (T, Vec<String>) {
    struct Scope;
    impl Drop for Scope {
        fn drop(&mut self) {
            let mut held = warnings();
            held.0 -= 1;
            // Only a panic in `f` leaves any here.
            if held.0 == 0 {
                for message in held.1.drain(..) {
                    eprintln!("WARNING: {message}");
                }
            }
        }
    }
    warnings().0 += 1;
    let scope = Scope;
    let out = f();
    let messages = std::mem::take(&mut warnings().1);
    drop(scope);
    (out, messages)
}

/// Seconds as `12.3s` or `4m 5s`, as yamc's transport progress reads.
#[cfg(not(target_arch = "wasm32"))]
fn clock(secs: f64) -> String {
    if secs < 60.0 {
        format!("{secs:.1}s")
    } else {
        let s = secs.round() as u64;
        format!("{}m {}s", s / 60, s % 60)
    }
}

/// The current setting.
pub fn verbose() -> Verbose {
    Verbose(VERBOSE.load(Ordering::Relaxed))
}

/// Replace the setting.
pub fn set_verbose(v: Verbose) {
    VERBOSE.store(v.0, Ordering::Relaxed);
}

/// Run `f` with `"nuclear_data"` on when `on`, then put back what was set
/// before, even if `f` panics. What yamc's `Model(verbose=["nuclear_data"])`
/// does around its data loads; with `on` false, `f` runs under the setting
/// as it stands.
pub fn with_nuclear_data<T>(on: bool, f: impl FnOnce() -> T) -> T {
    struct Restore(u8);
    impl Drop for Restore {
        fn drop(&mut self) {
            VERBOSE.store(self.0, Ordering::Relaxed);
        }
    }
    if !on {
        return f();
    }
    let _restore = Restore(VERBOSE.fetch_or(NUCLEAR_DATA, Ordering::Relaxed));
    f()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_round_trip_in_canonical_order() {
        let v = Verbose::from_flags(["Data-Gaps", "progress", "summary"]).unwrap();
        assert_eq!(v.flags(), ["progress", "summary", "data_gaps"]);
        assert!(v.progress() && v.summary() && v.data_gaps());
        assert!(!v.eta() && !v.nuclear_data());
        assert_eq!(Verbose::default().flags(), ["progress", "eta", "summary"]);
        assert!(Verbose::from_flags(Vec::<String>::new())
            .unwrap()
            .flags()
            .is_empty());
    }

    /// Checked by content: tests in other threads may warn at the same time.
    #[test]
    fn a_warning_from_a_worker_thread_reaches_the_caller() {
        let (out, messages) = collect_warnings(|| {
            std::thread::spawn(|| warn("from a worker")).join().unwrap();
            7
        });
        assert_eq!(out, 7);
        assert!(
            messages.iter().any(|m| m == "from a worker"),
            "{messages:?}"
        );
    }

    #[test]
    fn a_clock_reads_seconds_then_minutes() {
        assert_eq!(clock(12.34), "12.3s");
        assert_eq!(clock(245.0), "4m 5s");
    }

    #[test]
    fn eta_implies_progress() {
        assert!(Verbose::from_flags(["eta"]).unwrap().progress());
    }

    #[test]
    fn an_unknown_flag_names_the_valid_ones() {
        let e = Verbose::from_flags(["tally"]).unwrap_err();
        assert!(
            e.contains("\"tally\"") && e.contains("\"data_gaps\""),
            "{e}"
        );
    }
}
