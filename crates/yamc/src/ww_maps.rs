//! Per-voxel maps of what weight windows did in a run.
//!
//! `TransportResults.weight_window_stats` sums the window outcomes over the
//! whole problem, which says whether the windows acted but not where. A map
//! keeps the same outcomes per (energy group, voxel) of each window's mesh, so
//! a person can see in ParaView where windows split, roulette or do nothing,
//! and a program tuning windows can find the voxels that need a change.
//!
//! The counters are shared atomics, one set per window, filled from every
//! transport thread with relaxed adds: a window check is far rarer than a
//! tracking step, so the contention costs little, and one shared set keeps a
//! large mesh with many groups to one copy rather than one per thread. Maps
//! are opt-in (`TransportSettings::weight_window_maps`), since nine counters
//! per bin of a fine mesh with many energy groups is real memory.

use std::sync::atomic::{AtomicU64, Ordering};

use yamc_particle::ParticleType;

use crate::variance_reduction::WeightWindowBounds;

/// One counter of a weight-window map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MapField {
    /// Window checks: every collision in a voxel with a window.
    Checks,
    /// Checks that found the weight inside the window.
    InWindow,
    /// Checks that found the weight above the window (each asks for a split,
    /// which the split budget can refuse).
    AboveWindow,
    /// Checks that split the particle.
    SplitEvents,
    /// Copies those splits made (one fewer than the particles after a split).
    SplitCopies,
    /// Checks that found the weight at or below the window, and so played
    /// roulette.
    BelowWindow,
    /// Roulettes the particle lost.
    RouletteKills,
    /// Roulettes the particle survived.
    RouletteSurvivals,
    /// Roulettes against the weight floor, won or lost.
    WeightFloorEvents,
    /// Copies the history's split budget refused: splits that made fewer
    /// copies than the window asked for, counted in copies.
    SplitsCutShort,
    /// Checks made between collisions (a subset of `Checks`), when the
    /// windows check at crossings: as a particle crossed a voxel face, and
    /// between faces where blended windows fall steeply.
    CrossingChecks,
    /// Faces a particle crossed into this voxel more than `max_split` times
    /// above its window with no check there: between collisions, when the
    /// windows do not check at crossings (or their crossing factor lets the
    /// weight through). Through a duct or a void, the voxels that see these
    /// and few checks are where heavy particles pass uncorrected.
    UncheckedHeavyCrossings,
    /// Collisions in a voxel that has no window (a negative lower bound).
    /// Collisions outside the mesh or the energy binning have no bin, so only
    /// the run's `no_window` total counts them.
    NoWindow,
}

/// Every counter, in storage order, with the name it is reported under.
pub const MAP_FIELDS: [(MapField, &str); 13] = [
    (MapField::Checks, "checks"),
    (MapField::InWindow, "in_window"),
    (MapField::AboveWindow, "above_window"),
    (MapField::SplitEvents, "split_events"),
    (MapField::SplitCopies, "split_copies"),
    (MapField::BelowWindow, "below_window"),
    (MapField::RouletteKills, "roulette_kills"),
    (MapField::RouletteSurvivals, "roulette_survivals"),
    (MapField::WeightFloorEvents, "weight_floor_events"),
    (MapField::SplitsCutShort, "splits_cut_short"),
    (MapField::CrossingChecks, "crossing_checks"),
    (
        MapField::UncheckedHeavyCrossings,
        "unchecked_heavy_crossings",
    ),
    (MapField::NoWindow, "no_window"),
];

/// The log distances are summed as integers in these units, so the sum is an
/// exact, order-independent atomic add (a float sum is neither).
const LOG_DISTANCE_UNIT: f64 = 1.0e-6;

/// Which side of its window a check found the weight on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Above the upper bound: the particle splits.
    Above,
    /// At or below the lower bound: the particle plays roulette.
    Below,
}

/// How far `weight` sits outside its window, in e-folds, and on which side:
/// `ln(weight / upper)` above it, `ln(lower / weight)` below it. `None`
/// inside. Kept per side, since a voxel can see both at once: particles
/// arriving heavy from the source side split while particles scattering back
/// light from deeper play roulette, and one signed mean would cancel them.
pub fn log_distance_outside(weight: f64, lower: f64, upper: f64) -> Option<(Side, f64)> {
    if weight > upper && upper > 0.0 {
        Some((Side::Above, (weight / upper).ln()))
    } else if weight <= lower && weight > 0.0 {
        Some((Side::Below, (lower / weight).ln()))
    } else {
        None
    }
}

/// The shared counters of one window's map, filled during transport.
#[derive(Debug)]
pub struct WeightWindowMapAccumulator {
    particle: ParticleType,
    n_bins: usize,
    /// Field-major: `field * n_bins + bin`.
    counts: Vec<AtomicU64>,
    /// Per bin, the summed e-folds above the window over the checks that
    /// found the weight above it, in [`LOG_DISTANCE_UNIT`]s.
    log_above: Vec<AtomicU64>,
    /// The same below the window.
    log_below: Vec<AtomicU64>,
    /// On a run tracing score origins (see [`yamc_tallies::origins`]), where
    /// this window's bins start in the origins of all the run's windows.
    origin_offset: Option<u32>,
}

impl WeightWindowMapAccumulator {
    /// Empty counters for `window`'s groups and voxels.
    pub fn new(window: &WeightWindowBounds) -> Self {
        let n_bins = window.n_groups() * window.num_voxels();
        Self {
            particle: window.particle,
            n_bins,
            counts: (0..MAP_FIELDS.len() * n_bins)
                .map(|_| AtomicU64::new(0))
                .collect(),
            log_above: (0..n_bins).map(|_| AtomicU64::new(0)).collect(),
            log_below: (0..n_bins).map(|_| AtomicU64::new(0)).collect(),
            origin_offset: None,
        }
    }

    /// Trace score origins, this window's bins numbered from `offset` among
    /// the origins of all the run's windows.
    pub fn with_origin_offset(mut self, offset: u32) -> Self {
        self.origin_offset = Some(offset);
        self
    }

    /// Whether the run traces score origins.
    #[inline]
    pub fn traces_origins(&self) -> bool {
        self.origin_offset.is_some()
    }

    /// The origin a roulette survivor in `bin` takes, on a run tracing score
    /// origins.
    #[inline]
    pub fn origin(&self, bin: usize) -> Option<u32> {
        self.origin_offset.map(|o| o + bin as u32)
    }

    /// Add `n` to `field` of `bin` (a flat `group * num_voxels + voxel`).
    #[inline]
    pub fn add(&self, field: MapField, bin: usize, n: u64) {
        if n > 0 {
            self.counts[field as usize * self.n_bins + bin].fetch_add(n, Ordering::Relaxed);
        }
    }

    /// Add a check's e-folds outside the window, on `side`, to `bin`.
    #[inline]
    pub fn add_log_distance(&self, bin: usize, side: Side, efolds: f64) {
        if efolds > 0.0 && efolds.is_finite() {
            let units = (efolds / LOG_DISTANCE_UNIT).round() as u64;
            let sums = match side {
                Side::Above => &self.log_above,
                Side::Below => &self.log_below,
            };
            sums[bin].fetch_add(units, Ordering::Relaxed);
        }
    }

    /// The counts so far, as a plain map.
    pub fn snapshot(&self, window: &WeightWindowBounds) -> WeightWindowMap {
        WeightWindowMap {
            particle: self.particle,
            n_groups: window.n_groups(),
            energy_bins: window.energy_bins.clone(),
            shape: window.mesh.shape(),
            counts: self
                .counts
                .iter()
                .map(|c| c.load(Ordering::Relaxed))
                .collect(),
            log_above_sum: self
                .log_above
                .iter()
                .map(|d| d.load(Ordering::Relaxed))
                .collect(),
            log_below_sum: self
                .log_below
                .iter()
                .map(|d| d.load(Ordering::Relaxed))
                .collect(),
            score_origins: Vec::new(),
        }
    }
}

/// What one window did in a run, per (energy group, voxel) of its mesh.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct WeightWindowMap {
    /// The particle the window applies to.
    pub particle: ParticleType,
    /// Energy groups of the window.
    pub n_groups: usize,
    /// The window's energy group edges in eV, `None` for one group over all
    /// energies.
    pub energy_bins: Option<Vec<f64>>,
    /// Voxels of the window mesh along each axis, `[nx, ny, nz]`.
    pub shape: [usize; 3],
    /// Field-major counters, `field * n_bins + bin`, fields in
    /// [`MAP_FIELDS`] order.
    pub counts: Vec<u64>,
    /// Per bin, the summed e-folds above the window, in
    /// [`LOG_DISTANCE_UNIT`]s.
    pub log_above_sum: Vec<u64>,
    /// Per bin, the summed e-folds below the window, in
    /// [`LOG_DISTANCE_UNIT`]s.
    pub log_below_sum: Vec<u64>,
    /// Per tally that scored, the shares of its scores that came from
    /// particles whose weight roulette last raised in each bin (see
    /// [`yamc_tallies::origins`]).
    #[serde(default)]
    pub score_origins: Vec<ScoreOriginShares>,
}

/// One tally's shares of its scores by the window bin in which roulette last
/// raised the scoring particle's weight, over one window's bins.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct ScoreOriginShares {
    /// The tally (its name, `"id N"` or `"tally N"`).
    pub tally: String,
    /// Per bin, its share of the tally's raw second moment (the sum over
    /// histories of the squared score), which sets the tally's error.
    pub second_moment_share: Vec<f64>,
    /// Per bin, its share of the tally's mean.
    pub mean_share: Vec<f64>,
}

impl ScoreOriginShares {
    /// Every scoring tally's shares over the `n_bins` bins numbered from
    /// `offset` among `origins`; `labels` name the tallies.
    pub fn from_origins(
        origins: &yamc_tallies::origins::OriginTally,
        offset: usize,
        n_bins: usize,
        labels: &[String],
    ) -> Vec<Self> {
        let mut out = Vec::new();
        for (t, by_origin) in origins.by_tally.iter().enumerate() {
            let m1: f64 = by_origin.values().map(|v| v[0]).sum();
            let m2: f64 = by_origin.values().map(|v| v[1]).sum();
            if m2 <= 0.0 {
                continue;
            }
            let mut second_moment_share = vec![0.0; n_bins];
            let mut mean_share = vec![0.0; n_bins];
            for (&origin, &[a, b]) in by_origin {
                let o = origin as usize;
                if origin == yamc_tallies::origins::NO_ORIGIN || o < offset || o >= offset + n_bins
                {
                    continue;
                }
                second_moment_share[o - offset] = b / m2;
                if m1 != 0.0 {
                    mean_share[o - offset] = a / m1;
                }
            }
            out.push(Self {
                tally: labels
                    .get(t)
                    .cloned()
                    .unwrap_or_else(|| format!("tally {t}")),
                second_moment_share,
                mean_share,
            });
        }
        out
    }
}

impl WeightWindowMap {
    /// Bins of the map: groups times voxels.
    pub fn n_bins(&self) -> usize {
        self.log_above_sum.len()
    }

    /// The counter `name` (one of [`MAP_FIELDS`]), flat over
    /// `group * num_voxels + voxel`.
    pub fn field(&self, name: &str) -> Option<&[u64]> {
        let i = MAP_FIELDS.iter().position(|(_, n)| *n == name)?;
        let n = self.n_bins();
        Some(&self.counts[i * n..(i + 1) * n])
    }

    /// Per bin, the mean e-folds by which weights found on `side` of the
    /// window sat outside it (see [`log_distance_outside`]), 0 where none
    /// were.
    pub fn mean_log_distance(&self, side: Side) -> Vec<f64> {
        let (sums, counts) = match side {
            Side::Above => (&self.log_above_sum, self.field("above_window")),
            Side::Below => (&self.log_below_sum, self.field("below_window")),
        };
        sums.iter()
            .zip(counts.unwrap_or(&[]))
            .map(|(&sum, &n)| {
                if n == 0 {
                    0.0
                } else {
                    sum as f64 * LOG_DISTANCE_UNIT / n as f64
                }
            })
            .collect()
    }

    /// Add `other`'s counts (the same window, another MPI rank) into this one.
    pub fn merge(&mut self, other: &WeightWindowMap) -> Result<(), String> {
        if other.counts.len() != self.counts.len() || other.n_bins() != self.n_bins() {
            return Err("weight-window maps of different windows cannot be merged".to_string());
        }
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
        for (a, b) in self.log_above_sum.iter_mut().zip(&other.log_above_sum) {
            *a += b;
        }
        for (a, b) in self.log_below_sum.iter_mut().zip(&other.log_below_sum) {
            *a += b;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yamc_tallies::RegularRectangularMesh;

    fn window() -> WeightWindowBounds {
        WeightWindowBounds {
            mesh: RegularRectangularMesh::new([0.0; 3], [2.0, 1.0, 1.0], [2, 1, 1]),
            particle: ParticleType::Neutron,
            energy_bins: Some(vec![1.0, 10.0, 100.0]),
            lower_bounds: vec![0.1; 4],
            upper_bounds: vec![0.5; 4],
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1e-38,
            checks: None,
            crossing_factor: crate::variance_reduction::DEFAULT_CROSSING_FACTOR,
            interpolated: false,
            scatter_aim: true,
            direction_lobes: None,
        }
    }

    /// A field's discriminant is its place in the storage order.
    #[test]
    fn map_fields_are_in_storage_order() {
        for (i, (field, _)) in MAP_FIELDS.iter().enumerate() {
            assert_eq!(*field as usize, i);
        }
    }

    #[test]
    fn log_distance_by_side_and_none_inside() {
        let (side, d) = log_distance_outside(5.0, 0.1, 0.5).unwrap();
        assert_eq!(side, Side::Above);
        assert!((d - 10f64.ln()).abs() < 1e-12);
        let (side, d) = log_distance_outside(0.01, 0.1, 0.5).unwrap();
        assert_eq!(side, Side::Below);
        assert!((d - 10f64.ln()).abs() < 1e-12);
        assert_eq!(log_distance_outside(0.3, 0.1, 0.5), None);
        assert_eq!(
            log_distance_outside(0.1, 0.1, 0.5),
            Some((Side::Below, 0.0))
        );
    }

    #[test]
    fn counts_and_means_per_bin() {
        let w = window();
        let acc = WeightWindowMapAccumulator::new(&w);
        acc.add(MapField::Checks, 3, 3);
        acc.add(MapField::AboveWindow, 3, 2);
        acc.add(MapField::SplitEvents, 3, 1);
        acc.add(MapField::SplitCopies, 3, 9);
        acc.add_log_distance(3, Side::Above, 10f64.ln());
        acc.add_log_distance(3, Side::Above, 0.0);
        acc.add(MapField::BelowWindow, 2, 1);
        acc.add_log_distance(2, Side::Below, 2.0);
        let map = acc.snapshot(&w);
        assert_eq!(map.n_bins(), 4);
        assert_eq!(map.field("checks").unwrap(), [0, 0, 0, 3]);
        assert_eq!(map.field("split_copies").unwrap(), [0, 0, 0, 9]);
        let above = map.mean_log_distance(Side::Above);
        assert!((above[3] - 10f64.ln() / 2.0).abs() < 1e-6);
        assert_eq!(above[0], 0.0);
        let below = map.mean_log_distance(Side::Below);
        assert!((below[2] - 2.0).abs() < 1e-6);
        assert_eq!(below[3], 0.0);
        assert!(map.field("nonsense").is_none());

        let mut total = map.clone();
        total.merge(&map).unwrap();
        assert_eq!(total.field("checks").unwrap(), [0, 0, 0, 6]);
        assert_eq!(total.mean_log_distance(Side::Below)[2], below[2]);
    }
}
