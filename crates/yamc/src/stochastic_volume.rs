//! Volumes estimated by sampling points in boxes.
//!
//! Each volume (a "unit": a cell, or later one placed copy of a cell) is
//! sampled on one of two routes, chosen before any sampling from box volumes
//! alone:
//!
//! - **shared**: points drawn in the whole sampling box count for whichever
//!   unit they land in, so one point serves every shared unit;
//! - **own**: points drawn in the unit's own box (its bounding box within
//!   the sampling box) count for it alone.
//!
//! A unit whose own box is `r` times smaller than the shared box reaches a
//! given precision in about `r` times fewer samples there. Taking the cells
//! as filling their boxes alike, moving the `k` smallest-boxed units to their
//! own boxes costs `k` own runs plus a shared run as long as the largest ratio
//! left behind needs, and the `k` that minimises that is chosen.
//!
//! Sampling runs in rounds of fixed-size batches, each seeded from the seed,
//! the route and the batch index (and the unit's key on its own route), so
//! the result depends on the seed alone, not on the thread count, and a run
//! stopped by a sample count or a precision target is reproducible. A unit
//! stops on the first of its conditions met; the shared route runs while any
//! of its units is still going.

use crate::geo::BoundingBox;
use crate::util::fast_rng::FastRng;
use rayon::prelude::*;
use std::time::Instant;

/// Samples per independently seeded chunk.
const CHUNK: u64 = 1 << 12;
/// Chunks per route per round: the samples a route takes between checks of
/// the stop conditions, fixed so the checks never depend on the machine.
const CHUNKS_PER_ROUND: u64 = 16;
/// Samples per volume when no stop condition is given, and the cap for a
/// volume with no hits when only a precision target is.
pub const DEFAULT_SAMPLES: u64 = 100_000;

/// Why a volume stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// Exact: nothing was sampled.
    Analytical,
    /// It took the sample count asked for.
    Samples,
    /// It reached the relative error asked for.
    RelativeError,
    /// The time limit ran out.
    MaxRuntime,
    /// No sample landed in it.
    NoHits,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Analytical => "analytical",
            StopReason::Samples => "samples",
            StopReason::RelativeError => "relative_error",
            StopReason::MaxRuntime => "max_runtime",
            StopReason::NoHits => "no_hits",
        }
    }
}

/// When to stop sampling: the first condition met stops a volume. With none
/// given, each volume takes [`DEFAULT_SAMPLES`].
#[derive(Debug, Clone, Copy, Default)]
pub struct StopConditions {
    /// Samples per volume, on its route.
    pub samples: Option<u64>,
    /// Wall time (seconds) for the whole call.
    pub max_runtime: Option<f64>,
    /// Relative standard deviation each volume is to reach.
    pub relative_error: Option<f64>,
}

impl StopConditions {
    /// The sample count a volume stops at, if any.
    fn sample_cap(&self) -> Option<u64> {
        match (self.samples, self.max_runtime, self.relative_error) {
            (None, None, None) => Some(DEFAULT_SAMPLES),
            (samples, ..) => samples,
        }
    }
}

/// One estimated volume.
#[derive(Debug, Clone)]
pub struct VolumeResult {
    /// Zero for a volume with no hits.
    pub volume: f64,
    /// The standard deviation of `volume`; for a volume with no hits, the
    /// 95% upper bound on it instead (`3 / samples` of the box sampled).
    pub standard_deviation: f64,
    pub num_hits: u64,
    /// Points drawn on the volume's route.
    pub samples: u64,
    pub stop_reason: StopReason,
}

impl VolumeResult {
    fn new(hits: u64, samples: u64, box_volume: f64, stop_reason: StopReason) -> Self {
        if hits == 0 {
            let bound = if samples == 0 {
                0.0
            } else {
                3.0 / samples as f64 * box_volume
            };
            return VolumeResult {
                volume: 0.0,
                standard_deviation: bound,
                num_hits: 0,
                samples,
                stop_reason: StopReason::NoHits,
            };
        }
        let n = samples as f64;
        let p = hits as f64 / n;
        VolumeResult {
            volume: p * box_volume,
            standard_deviation: (p * (1.0 - p) / n).sqrt() * box_volume,
            num_hits: hits,
            samples,
            stop_reason,
        }
    }
}

/// A volume to estimate.
#[derive(Debug, Clone)]
pub struct Unit {
    /// Seeds the unit's own stream, so on its own route its volume does not
    /// change when other units are added, removed or reordered (a cell id,
    /// say).
    pub key: u32,
    /// Its bounding box within the sampling box, if it has a finite one.
    pub own_box: Option<BoundingBox>,
}

/// Where a unit's points come from.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Route {
    Shared,
    Own,
}

/// Each unit's route: the `k` units with the smallest own boxes relative to
/// `bbox_volume` go to their own boxes, `k` minimising
/// `k + (largest ratio left on the shared route)`.
fn routes(units: &[Unit], bbox_volume: f64) -> Vec<Route> {
    let ratio: Vec<f64> = units
        .iter()
        .map(|u| match &u.own_box {
            Some(b) if b.is_finite() && b.volume() < bbox_volume => bbox_volume / b.volume(),
            _ => 1.0,
        })
        .collect();
    let mut order: Vec<usize> = (0..units.len()).collect();
    order.sort_by(|&a, &b| ratio[b].total_cmp(&ratio[a]));
    let shared_cost = |k: usize| order.get(k).map_or(0.0, |&i| ratio[i]);
    let k = (0..=units.len())
        .min_by(|&a, &b| (a as f64 + shared_cost(a)).total_cmp(&(b as f64 + shared_cost(b))))
        .unwrap_or(0);
    let mut route = vec![Route::Shared; units.len()];
    for &i in &order[..k] {
        if ratio[i] > 1.0 {
            route[i] = Route::Own;
        }
    }
    route
}

/// Running counts of one unit.
#[derive(Clone, Copy)]
struct State {
    hits: u64,
    samples: u64,
    done: Option<StopReason>,
}

/// Estimate the volume of each unit.
///
/// `bbox` is the sampling box. `classify` maps a point to the unit it is in
/// (for the shared route; a point in no unit, or in one whose volume is
/// known, gives `None`), and `contains(i, p)` says whether unit `i` holds
/// `p` (for its own route). The two must agree.
pub fn estimate_volumes(
    bbox: &BoundingBox,
    units: &[Unit],
    stop: StopConditions,
    seed: u64,
    classify: impl Fn((f64, f64, f64)) -> Option<usize> + Sync,
    contains: impl Fn(usize, (f64, f64, f64)) -> bool + Sync,
) -> Vec<VolumeResult> {
    let bbox_volume = bbox.volume();
    let route = routes(units, bbox_volume);
    let box_of = |i: usize| match route[i] {
        Route::Shared => bbox,
        Route::Own => units[i].own_box.as_ref().unwrap(),
    };
    let cap = stop.sample_cap();
    let base = yamc_rng::fold_base_seed(seed);
    let (shared_stream, own_stream) = (
        yamc_rng::secondary_seed(base, 0),
        yamc_rng::secondary_seed(base, 1),
    );
    let mut state = vec![
        State {
            hits: 0,
            samples: 0,
            done: None,
        };
        units.len()
    ];
    // A unit with an empty own box has no volume in the sampling box.
    for (i, s) in state.iter_mut().enumerate() {
        if route[i] == Route::Own && box_of(i).volume() <= 0.0 {
            s.done = Some(StopReason::NoHits);
        }
    }
    let start = Instant::now();
    let mut shared_samples = 0u64;
    let mut round = 0u64;
    loop {
        // The routes still running this round: `None` is the shared one.
        let mut items: Vec<Option<usize>> = Vec::new();
        if (0..units.len()).any(|i| route[i] == Route::Shared && state[i].done.is_none()) {
            items.push(None);
        }
        items.extend(
            (0..units.len())
                .filter(|&i| route[i] == Route::Own && state[i].done.is_none())
                .map(Some),
        );
        if items.is_empty() {
            break;
        }
        // Samples each route takes this round, within the cap.
        let quotas: Vec<u64> = items
            .iter()
            .map(|item| {
                let taken = item.map_or(shared_samples, |i| state[i].samples);
                let round_size = CHUNK * CHUNKS_PER_ROUND;
                cap.map_or(round_size, |c| round_size.min(c.saturating_sub(taken)))
            })
            .collect();
        let tasks: Vec<(Option<usize>, u64, u64)> = items
            .iter()
            .zip(&quotas)
            .flat_map(|(&item, &n)| {
                (0..n.div_ceil(CHUNK)).map(move |c| (item, c, CHUNK.min(n - c * CHUNK)))
            })
            .collect();
        // Hits per unit on the shared route; on its own route, a unit's at 0.
        let counts: Vec<(Option<usize>, Vec<u64>)> = tasks
            .par_iter()
            .map(|&(item, c, n)| {
                let chunk = (round * CHUNKS_PER_ROUND + c) as u32;
                let stream = match item {
                    None => shared_stream,
                    Some(i) => yamc_rng::secondary_seed(own_stream, units[i].key),
                };
                let mut rng = FastRng::new(yamc_rng::expand_seed(yamc_rng::secondary_seed(
                    stream, chunk,
                )));
                let b = item.map_or(bbox, box_of);
                let (ll, w) = (b.lower_left, b.width());
                let mut hits = vec![0u64; if item.is_some() { 1 } else { units.len() }];
                for _ in 0..n {
                    let p = (
                        ll[0] + w[0] * rng.random(),
                        ll[1] + w[1] * rng.random(),
                        ll[2] + w[2] * rng.random(),
                    );
                    match item {
                        None => {
                            if let Some(u) = classify(p).filter(|&u| route[u] == Route::Shared) {
                                hits[u] += 1;
                            }
                        }
                        Some(i) => hits[0] += u64::from(contains(i, p)),
                    }
                }
                (item, hits)
            })
            .collect();
        for (&item, &n) in items.iter().zip(&quotas) {
            match item {
                None => {
                    shared_samples += n;
                    for (i, s) in state.iter_mut().enumerate() {
                        if route[i] == Route::Shared && s.done.is_none() {
                            s.samples += n;
                        }
                    }
                }
                Some(i) => state[i].samples += n,
            }
        }
        for (item, hits) in &counts {
            match item {
                None => {
                    for (s, &h) in state.iter_mut().zip(hits) {
                        if s.done.is_none() {
                            s.hits += h;
                        }
                    }
                }
                Some(i) => state[*i].hits += hits[0],
            }
        }
        round += 1;
        let out_of_time = stop
            .max_runtime
            .is_some_and(|t| start.elapsed().as_secs_f64() >= t);
        for s in state.iter_mut().filter(|s| s.done.is_none()) {
            let precise = stop.relative_error.is_some_and(|target| {
                let (h, n) = (s.hits as f64, s.samples as f64);
                s.hits > 0 && ((1.0 - h / n) / h).sqrt() <= target
            });
            s.done = if precise {
                Some(StopReason::RelativeError)
            } else if cap.is_some_and(|c| s.samples >= c) {
                Some(StopReason::Samples)
            } else if cap.is_none()
                && s.hits == 0
                && s.samples >= DEFAULT_SAMPLES
                && stop.max_runtime.is_none()
            {
                Some(StopReason::NoHits)
            } else if out_of_time {
                Some(StopReason::MaxRuntime)
            } else {
                None
            };
        }
    }
    state
        .iter()
        .enumerate()
        .map(|(i, s)| VolumeResult::new(s.hits, s.samples, box_of(i).volume(), s.done.unwrap()))
        .collect()
}

/// The volume of one region in `bbox`, sampled there: `contains` says
/// whether a point is in it.
pub fn estimate_volume(
    bbox: &BoundingBox,
    stop: StopConditions,
    seed: u64,
    contains: impl Fn((f64, f64, f64)) -> bool + Sync,
) -> VolumeResult {
    let unit = Unit {
        key: 0,
        own_box: None,
    };
    estimate_volumes(
        bbox,
        &[unit],
        stop,
        seed,
        |p| contains(p).then_some(0),
        |_, p| contains(p),
    )
    .pop()
    .unwrap()
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(h: f64) -> BoundingBox {
        BoundingBox::new([-h; 3], [h; 3])
    }

    fn samples(n: u64) -> StopConditions {
        StopConditions {
            samples: Some(n),
            ..Default::default()
        }
    }

    fn ball(r: f64) -> impl Fn((f64, f64, f64)) -> bool + Sync {
        move |(x, y, z)| x * x + y * y + z * z < r * r
    }

    #[test]
    fn a_box_filling_region_is_the_box() {
        let r = estimate_volume(&cube(1.0), samples(10_000), 42, |_| true);
        assert_eq!(r.volume, 8.0);
        assert_eq!(
            (r.num_hits, r.samples, r.stop_reason),
            (10_000, 10_000, StopReason::Samples)
        );
    }

    #[test]
    fn no_condition_takes_the_default_count() {
        let r = estimate_volume(&cube(1.0), StopConditions::default(), 1, ball(1.0));
        assert_eq!(r.samples, DEFAULT_SAMPLES);
        let exact = 4.0 / 3.0 * std::f64::consts::PI;
        assert!((r.volume - exact).abs() < 4.0 * r.standard_deviation);
    }

    #[test]
    fn a_region_never_hit_reports_an_upper_bound() {
        let r = estimate_volume(&cube(1.0), samples(30_000), 7, |_| false);
        assert_eq!((r.volume, r.stop_reason), (0.0, StopReason::NoHits));
        assert_eq!(r.standard_deviation, 3.0 / 30_000.0 * 8.0);
        // with only a precision target, it stops at the default count
        let only_precision = StopConditions {
            relative_error: Some(0.01),
            ..Default::default()
        };
        let r = estimate_volume(&cube(1.0), only_precision, 7, |_| false);
        assert_eq!(
            (r.samples, r.stop_reason),
            (
                DEFAULT_SAMPLES.div_ceil(CHUNK * CHUNKS_PER_ROUND) * CHUNK * CHUNKS_PER_ROUND,
                StopReason::NoHits
            )
        );
    }

    #[test]
    fn a_precision_target_is_met_and_reproducible() {
        let stop = StopConditions {
            relative_error: Some(0.002),
            ..Default::default()
        };
        let r = estimate_volume(&cube(1.0), stop, 3, ball(1.0));
        assert_eq!(r.stop_reason, StopReason::RelativeError);
        assert!(r.standard_deviation / r.volume <= 0.002);
        assert_eq!(r.samples % (CHUNK * CHUNKS_PER_ROUND), 0);
        let again = estimate_volume(&cube(1.0), stop, 3, ball(1.0));
        assert_eq!((r.num_hits, r.samples), (again.num_hits, again.samples));
    }

    #[test]
    fn a_time_limit_stops_a_run_with_no_other_condition() {
        let stop = StopConditions {
            max_runtime: Some(0.05),
            ..Default::default()
        };
        let r = estimate_volume(&cube(1.0), stop, 3, ball(1.0));
        assert_eq!(r.stop_reason, StopReason::MaxRuntime);
        assert!(r.samples > 0);
    }

    /// The result depends on the seed alone: the same on any thread count.
    #[test]
    fn same_seed_same_result_on_any_thread_count() {
        let run = |threads| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| estimate_volume(&cube(1.0), samples(300_001), 9, ball(1.0)).num_hits)
        };
        let one = run(1);
        assert_eq!(one, run(3));
        assert_eq!(one, run(8));
        assert_ne!(
            one,
            estimate_volume(&cube(1.0), samples(300_001), 10, ball(1.0)).num_hits
        );
    }

    /// A small ball in a large box goes to its own box, where it is hit far
    /// more often; a cell filling the rest stays on the shared route. Each
    /// unit's volume is unchanged when the other is removed.
    #[test]
    fn a_small_cell_is_sampled_in_its_own_box() {
        let small = BoundingBox::new([4.0; 3], [5.0; 3]);
        let units = [
            Unit {
                key: 10,
                own_box: Some(small.clone()),
            },
            Unit {
                key: 20,
                own_box: None,
            },
        ];
        let in_small = |(x, y, z): (f64, f64, f64)| {
            (x - 4.5).powi(2) + (y - 4.5).powi(2) + (z - 4.5).powi(2) < 0.25
        };
        let classify = |p| Some(if in_small(p) { 0 } else { 1 });
        let contains = |i: usize, p| (i == 0) == in_small(p);
        let r = estimate_volumes(&cube(5.0), &units, samples(50_000), 1, classify, contains);
        assert_eq!(routes(&units, 1000.0), [Route::Own, Route::Shared]);
        let exact = 4.0 / 3.0 * std::f64::consts::PI * 0.125;
        assert!((r[0].volume - exact).abs() < 4.0 * r[0].standard_deviation);
        assert!(
            r[0].standard_deviation / r[0].volume < 0.01,
            "own box: about half its points hit"
        );
        assert!((r[1].volume - (1000.0 - exact)).abs() < 4.0 * r[1].standard_deviation);
        let alone = estimate_volumes(
            &cube(5.0),
            &units[..1],
            samples(50_000),
            1,
            |p| in_small(p).then_some(0),
            contains,
        );
        assert_eq!(alone[0].num_hits, r[0].num_hits);
    }

    /// Cells of similar size share the box rather than each paying for its
    /// own.
    #[test]
    fn similar_cells_share_the_box() {
        let half = |lo: f64| Unit {
            key: 0,
            own_box: Some(BoundingBox::new([lo, -1.0, -1.0], [lo + 1.0, 1.0, 1.0])),
        };
        assert_eq!(
            routes(&[half(-1.0), half(0.0)], 8.0),
            [Route::Shared, Route::Shared]
        );
        let tiny = |lo: f64| Unit {
            key: 0,
            own_box: Some(BoundingBox::new([lo; 3], [lo + 0.1; 3])),
        };
        assert_eq!(
            routes(&[tiny(0.0), tiny(0.5)], 8.0),
            [Route::Own, Route::Own]
        );
    }
}
