//! A standalone check of a CSG geometry for overlapping cells and gaps.
//!
//! Every sampled point is tested against every cell whose bounding box holds
//! it (not just the first cell found), so each overlap at that point is seen.
//! Points are drawn in the geometry's box and in each cell's own box, so an
//! overlap involving a small cell is found about as easily as one between
//! large cells. When the geometry's envelope (the inner side of its vacuum
//! and reflective surfaces) and every cell have an exact volume, their sums are compared
//! first, and sampling is needed only to say where a mismatch is.

use crate::geo::{BoundingBox, Region};
use crate::geometry::Geometry;
use crate::util::fast_rng::FastRng;
use rayon::prelude::*;
use std::collections::{BTreeMap, HashMap};
use std::time::Instant;

/// Samples per independently seeded chunk.
const CHUNK: u64 = 1 << 14;
/// Samples per box when neither a count nor a time limit is given.
pub const DEFAULT_SAMPLES: u64 = 100_000;
/// Relative mismatch of the exact sums still read as equal.
const SUM_TOL: f64 = 1e-9;
/// Seed stream of the overlap check, apart from the volume sampler's.
const OVERLAP_STREAM: u32 = 0x0E71_A9C4;

/// A volume estimated from `hits` of `samples` points in a box of volume
/// `box_volume`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Estimate {
    pub volume: f64,
    pub standard_deviation: f64,
    pub hits: u64,
}

impl Estimate {
    fn new(hits: u64, samples: u64, box_volume: f64) -> Self {
        let n = samples as f64;
        let p = hits as f64 / n;
        Estimate {
            volume: p * box_volume,
            standard_deviation: (p * (1.0 - p) / n).sqrt() * box_volume,
            hits,
        }
    }
}

/// Why the check stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StopReason {
    /// The exact volumes of the cells add up to the envelope's: nothing
    /// was sampled.
    Analytical,
    /// Every box took the sample count asked for.
    Samples,
    /// The time limit ran out.
    MaxRuntime,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::Analytical => "analytical",
            StopReason::Samples => "samples",
            StopReason::MaxRuntime => "max_runtime",
        }
    }
}

/// What the check found.
#[derive(Debug, Clone)]
pub struct OverlapReport {
    /// Each overlapping pair of cells (indices, lower first) with the
    /// estimated volume they share.
    pub overlaps: Vec<((usize, usize), Estimate)>,
    /// Space inside the envelope that no cell holds. `None` when the
    /// geometry has no envelope to test against (no vacuum or reflective
    /// surface, or one that cells use from both sides).
    pub gap: Option<Estimate>,
    /// Overlaps or gaps smaller than this (cm³) may have gone unseen: the
    /// 95% bound for no hits, `3 / samples` of the geometry's box. Zero
    /// when the exact sums settled it.
    pub missed_volume: f64,
    /// Points sampled, over every box.
    pub samples: u64,
    pub stop_reason: StopReason,
}

/// Tallies of one box: its sample count, and hits per overlapping pair and
/// in gaps.
#[derive(Default, Clone)]
struct Tally {
    samples: u64,
    pairs: HashMap<(usize, usize), u64>,
    gap: u64,
}

impl Tally {
    fn merge(mut self, other: Tally) -> Tally {
        self.samples += other.samples;
        self.gap += other.gap;
        for (k, v) in other.pairs {
            *self.pairs.entry(k).or_insert(0) += v;
        }
        self
    }
}

/// The inner side of each surface that bounds the problem (vacuum or
/// reflective), as cells use it, or `None` if there is no such surface or
/// one is used from both sides.
fn envelope(geometry: &Geometry) -> Option<Vec<(std::sync::Arc<crate::geo::Surface>, bool)>> {
    let mut bounding: Vec<&std::sync::Arc<crate::geo::Surface>> = Vec::new();
    for (s, _) in geometry.cells.iter().flat_map(|c| c.cached_surfaces.iter()) {
        if s.boundary != crate::geo::BoundaryType::Transmission
            && !bounding.iter().any(|t| std::sync::Arc::ptr_eq(s, t))
        {
            bounding.push(s);
        }
    }
    if bounding.is_empty() {
        return None;
    }
    bounding
        .into_iter()
        .map(|s| {
            let mut senses = geometry
                .cells
                .iter()
                .flat_map(|c| c.cached_surfaces.iter())
                .filter(|(t, _)| std::sync::Arc::ptr_eq(s, t))
                .map(|(_, above)| *above);
            let first = senses.next()?;
            senses.all(|a| a == first).then(|| (s.clone(), first))
        })
        .collect()
}

/// Check `geometry` for overlapping cells and gaps.
///
/// `samples` is the number of points drawn in each box (the geometry's
/// `bbox`, and each cell's own box within it); `max_runtime` (seconds) stops
/// the check sooner. With neither, each box takes [`DEFAULT_SAMPLES`]. A run
/// stopped by `samples` alone is reproducible for a given `seed`.
pub fn check_overlaps(
    geometry: &Geometry,
    bbox: &BoundingBox,
    samples: Option<u64>,
    max_runtime: Option<f64>,
    seed: u64,
) -> OverlapReport {
    let env = envelope(geometry);
    // The exact sums first.
    if let Some(env) = &env {
        let cells: Option<f64> = geometry.cells.iter().map(|c| c.exact_volume()).sum();
        let region = env
            .iter()
            .map(|(s, above)| {
                Region::new_from_halfspace(if *above {
                    crate::geo::HalfspaceType::Above(s.clone())
                } else {
                    crate::geo::HalfspaceType::Below(s.clone())
                })
            })
            .reduce(|a, b| a.intersection(&b));
        if let (Some(cells), Some(total)) = (cells, region.and_then(|r| r.exact_volume()))
            && (cells - total).abs() <= SUM_TOL * total
        {
            return OverlapReport {
                overlaps: Vec::new(),
                gap: Some(Estimate {
                    volume: 0.0,
                    standard_deviation: 0.0,
                    hits: 0,
                }),
                missed_volume: 0.0,
                samples: 0,
                stop_reason: StopReason::Analytical,
            };
        }
    }
    let in_envelope = |p: (f64, f64, f64)| {
        env.as_ref().is_some_and(|e| {
            e.iter().all(|(s, above)| {
                let v = s.evaluate(p);
                if *above {
                    v > 0.0
                } else {
                    v < 0.0
                }
            })
        })
    };

    // Box 0 is the geometry's; box k + 1 is cell k's own, where it is finite
    // and smaller.
    let full = bbox.volume();
    let mut boxes: Vec<(Option<usize>, BoundingBox)> = vec![(None, bbox.clone())];
    for (k, cell) in geometry.cells.iter().enumerate() {
        let own = cell.region.bounding_box().intersection(bbox);
        if geometry.in_bvh(k) && own.is_finite() && own.volume() > 0.0 && own.volume() < full {
            boxes.push((Some(k), own));
        }
    }
    let target = match (samples, max_runtime) {
        (None, None) => DEFAULT_SAMPLES,
        (s, _) => s.unwrap_or(u64::MAX),
    };
    let base = yamc_rng::secondary_seed(yamc_rng::fold_base_seed(seed), OVERLAP_STREAM);
    let start = Instant::now();
    let mut tallies: Vec<Tally> = vec![Tally::default(); boxes.len()];
    let mut stop = StopReason::Samples;
    for round in 0u64.. {
        let open: Vec<usize> = (0..boxes.len())
            .filter(|&b| tallies[b].samples < target)
            .collect();
        if open.is_empty() {
            break;
        }
        if max_runtime.is_some_and(|t| start.elapsed().as_secs_f64() >= t) {
            stop = StopReason::MaxRuntime;
            break;
        }
        let results: Vec<(usize, Tally)> = open
            .par_iter()
            .map(|&b| {
                let (cell, bx) = &boxes[b];
                let n = CHUNK.min(target - tallies[b].samples);
                let key = match cell {
                    None => 0,
                    Some(k) => *k as u32 + 1,
                };
                let stream =
                    yamc_rng::secondary_seed(yamc_rng::secondary_seed(base, key), round as u32);
                let mut rng = FastRng::new(yamc_rng::expand_seed(stream));
                let (ll, w) = (bx.lower_left, bx.width());
                let mut t = Tally {
                    samples: n,
                    ..Tally::default()
                };
                let mut inside: Vec<usize> = Vec::new();
                for _ in 0..n {
                    let p = (
                        ll[0] + w[0] * rng.random(),
                        ll[1] + w[1] * rng.random(),
                        ll[2] + w[2] * rng.random(),
                    );
                    // A cell's own box counts only the overlaps of that cell.
                    if let Some(k) = cell
                        && !geometry.cells[*k].contains(p)
                    {
                        continue;
                    }
                    geometry.cells_containing(p, &mut inside);
                    if inside.is_empty() {
                        if cell.is_none() && in_envelope(p) {
                            t.gap += 1;
                        }
                        continue;
                    }
                    for (x, &i) in inside.iter().enumerate() {
                        for &j in &inside[x + 1..] {
                            let pair = (i.min(j), i.max(j));
                            if cell.is_none_or(|k| k == pair.0 || k == pair.1) {
                                *t.pairs.entry(pair).or_insert(0) += 1;
                            }
                        }
                    }
                }
                (b, t)
            })
            .collect();
        for (b, t) in results {
            tallies[b] = std::mem::take(&mut tallies[b]).merge(t);
        }
    }

    // Each pair's estimate from the smallest box that saw it.
    let mut best: BTreeMap<(usize, usize), (f64, Estimate)> = BTreeMap::new();
    for (b, t) in tallies.iter().enumerate() {
        let v = boxes[b].1.volume();
        for (&pair, &hits) in &t.pairs {
            let e = Estimate::new(hits, t.samples, v);
            if best.get(&pair).is_none_or(|(bv, _)| v < *bv) {
                best.insert(pair, (v, e));
            }
        }
    }
    let shared = &tallies[0];
    OverlapReport {
        overlaps: best.into_iter().map(|(k, (_, e))| (k, e)).collect(),
        gap: env
            .as_ref()
            .map(|_| Estimate::new(shared.gap, shared.samples.max(1), full)),
        missed_volume: 3.0 / shared.samples.max(1) as f64 * full,
        samples: tallies.iter().map(|t| t.samples).sum(),
        stop_reason: stop,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo::{BoundaryType, HalfspaceType, Surface};
    use crate::geometry::cell::Cell;
    use std::f64::consts::PI;
    use std::sync::Arc;

    fn sphere(x: f64, r: f64, vacuum: bool) -> Arc<Surface> {
        Arc::new(Surface::new_sphere(
            x,
            0.0,
            0.0,
            r,
            None,
            vacuum.then_some(BoundaryType::Vacuum),
        ))
    }
    fn inside(s: &Arc<Surface>) -> Region {
        Region::new_from_halfspace(HalfspaceType::Below(s.clone()))
    }
    fn outside(s: &Arc<Surface>) -> Region {
        Region::new_from_halfspace(HalfspaceType::Above(s.clone()))
    }
    fn geometry(regions: Vec<Region>) -> Geometry {
        let cells = regions
            .into_iter()
            .map(|r| Cell::new(None, r, None, None))
            .collect();
        Geometry::new(cells, Vec::new()).unwrap()
    }
    fn within(e: &Estimate, expect: f64) {
        assert!(
            (e.volume - expect).abs() <= 5.0 * e.standard_deviation + 1e-12,
            "{e:?} vs {expect}"
        );
    }

    #[test]
    fn two_overlapping_spheres() {
        let g = geometry(vec![
            inside(&sphere(0.0, 2.0, false)),
            inside(&sphere(2.0, 2.0, false)),
        ]);
        let r = check_overlaps(&g, &g.bounding_box(), Some(200_000), None, 1);
        assert_eq!(r.overlaps.len(), 1);
        assert_eq!(r.overlaps[0].0, (0, 1));
        // The lens two spheres of radius r, d apart share: pi (4r + d)(2r - d)^2 / 12.
        within(&r.overlaps[0].1, PI * 10.0 * 4.0 / 12.0);
        // No vacuum surface: no envelope to find gaps in.
        assert!(r.gap.is_none());
        assert_eq!(r.stop_reason, StopReason::Samples);
        // Reproducible for a seed.
        let again = check_overlaps(&g, &g.bounding_box(), Some(200_000), None, 1);
        assert_eq!(again.overlaps, r.overlaps);
    }

    #[test]
    fn exact_cells_filling_the_envelope_need_no_sampling() {
        let (a, b) = (sphere(0.0, 2.0, false), sphere(0.0, 5.0, true));
        let g = geometry(vec![inside(&a), outside(&a).intersection(&inside(&b))]);
        let r = check_overlaps(&g, &g.bounding_box(), None, None, 1);
        assert_eq!(r.stop_reason, StopReason::Analytical);
        assert!(r.overlaps.is_empty());
        assert_eq!(r.samples, 0);
    }

    #[test]
    fn a_gap_inside_the_envelope_is_found() {
        let (a, b, c) = (
            sphere(0.0, 1.0, false),
            sphere(0.0, 2.0, false),
            sphere(0.0, 5.0, true),
        );
        let g = geometry(vec![inside(&a), outside(&b).intersection(&inside(&c))]);
        let r = check_overlaps(&g, &g.bounding_box(), Some(400_000), None, 1);
        assert!(r.overlaps.is_empty());
        within(&r.gap.unwrap(), 4.0 / 3.0 * PI * 7.0);
    }

    #[test]
    fn a_small_cell_overlap_is_found_in_its_own_box() {
        // A small sphere inside a large one, which a sample of the large box
        // would mostly miss.
        let (big, small) = (sphere(0.0, 10.0, false), sphere(3.0, 0.2, false));
        let g = geometry(vec![inside(&big), inside(&small)]);
        let r = check_overlaps(&g, &g.bounding_box(), Some(100_000), None, 7);
        assert_eq!(r.overlaps.len(), 1);
        let e = r.overlaps[0].1;
        within(&e, 4.0 / 3.0 * PI * 0.008);
        assert!(e.standard_deviation < 0.01 * e.volume);
    }

    #[test]
    fn max_runtime_stops_the_check() {
        let g = geometry(vec![
            inside(&sphere(0.0, 2.0, false)),
            inside(&sphere(2.0, 2.0, false)),
        ]);
        let r = check_overlaps(&g, &g.bounding_box(), None, Some(0.05), 1);
        assert_eq!(r.stop_reason, StopReason::MaxRuntime);
        assert_eq!(r.overlaps.len(), 1);
    }
}
