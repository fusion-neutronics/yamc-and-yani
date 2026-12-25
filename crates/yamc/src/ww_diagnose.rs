//! Structured findings about weight windows, for people and for programs.
//!
//! Every check of the windows, before a run and after it, produces a
//! [`Finding`]: a stable `code` a program can act on, a severity, the numbers
//! behind it, the window bins it applies to, a message and the change it
//! suggests. The warnings a run prints are the findings' messages, so a person
//! reading the terminal and a program reading `diagnose()` see the same thing.
//!
//! Bins are flat window bins, `group * num_voxels + voxel`, the order of
//! `lower_bounds` and of the weight-window maps.

use rayon::prelude::*;
use std::collections::BTreeMap;

use yamc_particle::particle::Particle;
use yamc_particle::ParticleType;
use yamc_physics::util::bank::WeightWindowCounts;

use crate::geometry::backend::GeometryKind;
use crate::variance_reduction::{WeightWindowBounds, WindowCoverage};
use crate::ww_maps::{Side, WeightWindowMap};

/// How much a finding matters.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum Severity {
    /// Worth knowing; nothing need change.
    Info,
    /// The windows work against the run here: change them.
    Warning,
}

impl Severity {
    /// The name a finding is reported under.
    pub fn name(self) -> &'static str {
        match self {
            Severity::Info => "info",
            Severity::Warning => "warning",
        }
    }
}

/// One thing a check found about the weight windows.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Finding {
    /// Stable identifier of the check, e.g. `"split_budget"`.
    pub code: String,
    pub severity: Severity,
    /// The particle whose windows it is about, when it is about one.
    pub particle: Option<ParticleType>,
    /// The tally it is about, by name (or `"id N"`, or `"tally N"` by
    /// position), when it is about one; its `bins` then index the tally's
    /// `mean`, not the windows.
    #[serde(default)]
    pub tally: Option<String>,
    /// What was found, in a sentence or two.
    pub message: String,
    /// What to change.
    pub suggest: String,
    /// The numbers behind it, by name.
    pub values: BTreeMap<String, f64>,
    /// Window bins it applies to, worst first, at most [`MAX_BINS`]; empty
    /// when it applies to the windows as a whole or the bins are not known.
    pub bins: Vec<usize>,
}

/// The most bins a finding lists.
pub const MAX_BINS: usize = 1000;

impl Finding {
    fn new(code: &str, severity: Severity, particle: Option<ParticleType>) -> Self {
        Self {
            code: code.to_string(),
            severity,
            particle,
            tally: None,
            message: String::new(),
            suggest: String::new(),
            values: BTreeMap::new(),
            bins: Vec::new(),
        }
    }

    fn message(mut self, message: impl Into<String>) -> Self {
        self.message = message.into();
        self
    }

    fn suggest(mut self, suggest: impl Into<String>) -> Self {
        self.suggest = suggest.into();
        self
    }

    fn value(mut self, name: &str, v: f64) -> Self {
        self.values.insert(name.to_string(), v);
        self
    }

    /// Bins with a score, listed worst (largest score) first, each once.
    ///
    /// Only the worst [`MAX_BINS`] distinct bins are kept, so only the head of
    /// the order is sorted: a fine mesh can score millions of bins, and these
    /// checks run before every run.
    fn bins_by(mut self, mut scored: Vec<(usize, f64)>) -> Self {
        let order = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        let mut head = MAX_BINS;
        loop {
            if head < scored.len() {
                scored.select_nth_unstable_by(head, order);
            }
            let n = head.min(scored.len());
            let top = &mut scored[..n];
            top.sort_by(order);
            let mut seen = std::collections::HashSet::new();
            let bins: Vec<usize> = top
                .iter()
                .map(|&(b, _)| b)
                .filter(|&b| seen.insert(b))
                .take(MAX_BINS)
                .collect();
            if bins.len() == MAX_BINS || head >= scored.len() {
                self.bins = bins;
                return self;
            }
            head *= 2;
        }
    }

    /// The message and the suggestion, as a run prints them.
    pub fn printed(&self) -> String {
        if self.suggest.is_empty() {
            self.message.clone()
        } else {
            format!("{} {}", self.message, self.suggest)
        }
    }
}

fn kind(p: ParticleType) -> String {
    format!("{p:?}").to_lowercase()
}

// ---------------------------------------------------------------------------
// Before a run
// ---------------------------------------------------------------------------

/// Checks of the windows that need no transport: against the source particles
/// `births` (sampled on a stream of their own) and against the windows' own
/// shape. With the model's `geometry`, bins without a window are counted only
/// in voxels that hold material, since void and the space outside need none.
pub fn check_windows(
    windows: &[&WeightWindowBounds],
    births: &[Particle],
    geometry: Option<&GeometryKind>,
) -> Vec<Finding> {
    // One split makes at most max_split copies and one roulette raises a
    // weight at most max_split-fold, so a source particle further than this
    // from its window is still outside it after its first collision.
    const FAR: f64 = 10.0;
    let median = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    let mut out = Vec::new();
    for &ww in windows {
        let p = ww.particle;
        let k = kind(p);
        let lowest = ww
            .lower_bounds
            .iter()
            .copied()
            .filter(|&l| l > 0.0)
            .reduce(f64::min);
        if let Some(lowest) = lowest.filter(|&l| ww.weight_floor > l) {
            let below: Vec<(usize, f64)> = ww
                .lower_bounds
                .iter()
                .enumerate()
                .filter(|&(_, &l)| l > 0.0 && l < ww.weight_floor)
                .map(|(b, &l)| (b, ww.weight_floor / l))
                .collect();
            out.push(
                Finding::new("weight_floor_above_windows", Severity::Warning, Some(p))
                    .message(format!(
                        "weight_floor {:.3e} is above the lowest lower bound of the {k} windows \
                         ({lowest:.3e}), so below it the floor overrides them.",
                        ww.weight_floor
                    ))
                    .suggest("Set weight_floor below every lower bound.")
                    .value("weight_floor", ww.weight_floor)
                    .value("lowest_lower_bound", lowest)
                    .value("bins_below_floor", below.len() as f64)
                    .bins_by(below),
            );
        }
        out.extend(steep_neighbours(ww));
        out.extend(steep_groups(ww));
        out.extend(missing_windows(ww, geometry));

        let born: Vec<_> = births.iter().filter(|b| b.particle_type == p).collect();
        if born.is_empty() {
            continue;
        }
        if let Some(bins) = ww.energy_bins.as_ref() {
            let share = |n: usize| n as f64 / born.len() as f64;
            if let Some(&bottom) = bins.first() {
                let below = born.iter().filter(|b| b.energy < bottom).count();
                if 2 * below > born.len() {
                    out.push(
                        Finding::new("energy_bins_above_source", Severity::Warning, Some(p))
                            .message(format!(
                                "the {k} windows' energy bins start at {bottom:.4e} eV, above \
                                 the energy of {:.0}% of the source particles, which have no \
                                 window, and slowing down never gives them one.",
                                100.0 * share(below)
                            ))
                            .suggest("Extend the energy bins down over the source energies.")
                            .value("source_share", share(below))
                            .value("lowest_edge_eV", bottom),
                    );
                }
            }
            if let Some(&top) = bins.last() {
                let above = born.iter().filter(|b| b.energy > top).count();
                if 2 * above > born.len() {
                    out.push(
                        Finding::new("energy_bins_below_source", Severity::Warning, Some(p))
                            .message(format!(
                                "the {k} windows' energy bins end at {top:.4e} eV, below the \
                                 energy of {:.0}% of the source particles, which have no window \
                                 until they fall below it.",
                                100.0 * share(above)
                            ))
                            .suggest("Extend the energy bins up over the source energies.")
                            .value("source_share", share(above))
                            .value("highest_edge_eV", top),
                    );
                }
            }
        }
        let located: Vec<(usize, f64, f64)> = born
            .iter()
            .filter_map(|b| {
                let bin = ww.locate(b.position, b.energy)?;
                let (lower, upper) = ww.bounds_near(bin, b.position)?;
                Some((bin, b.weight / upper, lower / b.weight))
            })
            .collect();
        if located.is_empty() {
            continue;
        }
        let high = median(located.iter().map(|l| l.1).collect());
        let low = median(located.iter().map(|l| l.2).collect());
        let source_bins = |pick: fn(&(usize, f64, f64)) -> f64| {
            located.iter().map(|l| (l.0, pick(l))).collect::<Vec<_>>()
        };
        if high > FAR {
            out.push(
                Finding::new("windows_below_source_weight", Severity::Warning, Some(p))
                    .message(format!(
                        "the {k} windows where most source particles are born sit {high:.0} \
                         times below the source weight, so each is split that many times at its \
                         first collisions."
                    ))
                    .suggest(
                        "Windows are usually scaled so the source weight falls in the window at \
                         the source.",
                    )
                    .value("factor", high)
                    .bins_by(source_bins(|l| l.1)),
            );
        }
        if low > FAR {
            out.push(
                Finding::new("windows_above_source_weight", Severity::Warning, Some(p))
                    .message(format!(
                        "the {k} windows where most source particles are born sit {low:.0} \
                         times above the source weight, so most are lost to roulette at their \
                         first collision."
                    ))
                    .suggest(
                        "Windows are usually scaled so the source weight falls in the window at \
                         the source.",
                    )
                    .value("factor", low)
                    .bins_by(source_bins(|l| l.2)),
            );
        }
    }
    out
}

/// Neighbouring voxels of one group whose windows differ by more than
/// `max_split`. A particle crossing into the lower one arrives more than
/// `max_split` times too heavy, more than one split can correct.
///
/// Always [`Severity::Info`]: generated windows nearly always have such
/// steps (every one of 229 runs over eleven suite cases did, 4% to 14% of
/// neighbouring pairs, up to 1e20-fold), and removing them did not make the
/// runs more efficient. Lowering every window to within `max_split` of its
/// neighbours left the figures of merit within noise on the offset duct and
/// cost a labyrinth seed 30-fold; clamping only isolated spikes changed the
/// iron and the labyrinth by under a fifth. Whether steps cost a run shows in
/// the run: `splits_capped`, `arrive_too_heavy` and `tally_undersampled`.
fn steep_neighbours(ww: &WeightWindowBounds) -> Option<Finding> {
    let [nx, ny, nz] = ww.mesh.shape();
    let nv = nx * ny * nz;
    // A relative tolerance, so a step of exactly max_split (as computed in
    // floating point) is not counted.
    let limit = ww.max_split as f64 * (1.0 + 1e-9);
    let mut steep: Vec<(usize, f64)> = Vec::new();
    let mut pairs = 0usize;
    let mut worst = 1.0f64;
    for g in 0..ww.n_groups() {
        let base = g * nv;
        let at = |ix: usize, iy: usize, iz: usize| base + ix + nx * (iy + ny * iz);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    let a = at(ix, iy, iz);
                    let la = ww.lower_bounds[a];
                    if la <= 0.0 {
                        continue;
                    }
                    let next = [
                        (ix + 1 < nx).then(|| at(ix + 1, iy, iz)),
                        (iy + 1 < ny).then(|| at(ix, iy + 1, iz)),
                        (iz + 1 < nz).then(|| at(ix, iy, iz + 1)),
                    ];
                    for b in next.into_iter().flatten() {
                        let lb = ww.lower_bounds[b];
                        if lb <= 0.0 {
                            continue;
                        }
                        pairs += 1;
                        let ratio = la.max(lb) / la.min(lb);
                        if ratio > limit {
                            worst = worst.max(ratio);
                            steep.push((if la < lb { a } else { b }, ratio));
                        }
                    }
                }
            }
        }
    }
    if steep.is_empty() {
        return None;
    }
    let share = steep.len() as f64 / pairs.max(1) as f64;
    let k = kind(ww.particle);
    Some(
        Finding::new("steep_neighbours", Severity::Info, Some(ww.particle))
            .message(format!(
                "{} pairs of neighbouring {k} window voxels ({:.1}% of pairs) differ by more \
                 than max_split={}, up to {worst:.3e}-fold: a particle crossing into the lower \
                 one arrives too heavy for one split to correct.",
                steep.len(),
                100.0 * share,
                ww.max_split
            ))
            .suggest(
                "Usually nothing: generated windows nearly always have such steps, and \
                 smoothing them did not make runs more efficient. If the run reports \
                 splits_capped, arrive_too_heavy or tally_undersampled where they are, use a \
                 finer window mesh there.",
            )
            .value("pairs", steep.len() as f64)
            .value("share", share)
            .value("worst_ratio", worst)
            .bins_by(steep),
    )
}

/// Voxels whose windows in neighbouring energy groups differ by more than
/// `max_split`: a particle slowing down from one group to the next is split or
/// rouletted that much at its next check. Each group's windows are scaled to
/// that group's own flux, so large steps between groups are common deep in a
/// shield, where the fast flux has fallen much further than the slow.
fn steep_groups(ww: &WeightWindowBounds) -> Option<Finding> {
    let n_g = ww.n_groups();
    if n_g < 2 {
        return None;
    }
    let nv = ww.num_voxels();
    // A relative tolerance, so a step of exactly max_split (as computed in
    // floating point) is not counted.
    let limit = ww.max_split as f64 * (1.0 + 1e-9);
    let mut steep: Vec<(usize, f64)> = Vec::new();
    let mut pairs = 0usize;
    let mut worst = 1.0f64;
    for g in 0..n_g - 1 {
        for v in 0..nv {
            let (a, b) = (g * nv + v, (g + 1) * nv + v);
            let (la, lb) = (ww.lower_bounds[a], ww.lower_bounds[b]);
            if la <= 0.0 || lb <= 0.0 {
                continue;
            }
            pairs += 1;
            let ratio = la.max(lb) / la.min(lb);
            if ratio > limit {
                worst = worst.max(ratio);
                steep.push((if la < lb { a } else { b }, ratio));
            }
        }
    }
    if steep.is_empty() {
        return None;
    }
    let share = steep.len() as f64 / pairs.max(1) as f64;
    let k = kind(ww.particle);
    Some(
        Finding::new("steep_groups", Severity::Info, Some(ww.particle))
            .message(format!(
                "in {} voxels ({:.1}%) the {k} windows of neighbouring energy groups differ by \
                 more than max_split={}, up to {worst:.3e}-fold, so a particle changing group \
                 there is split or rouletted that much.",
                steep.len(),
                100.0 * share,
                ww.max_split
            ))
            .suggest(
                "Expected deep in a shield. If those voxels matter and the maps show heavy \
                 splitting or roulette there, try fewer energy groups.",
            )
            .value("voxels", steep.len() as f64)
            .value("share", share)
            .value("worst_ratio", worst)
            .bins_by(steep),
    )
}

/// Which voxels of `ww`'s mesh hold material: each is probed at its centre
/// and at the eight points halfway from it to its corners, so a voxel that a
/// material only partly fills counts.
pub fn material_voxels(ww: &WeightWindowBounds, geometry: &GeometryKind) -> Vec<bool> {
    let [nx, ny, _] = ww.mesh.shape();
    let (lo, hi) = (ww.mesh.lower_left(), ww.mesh.upper_right());
    let shape = ww.mesh.shape();
    let width: [f64; 3] = std::array::from_fn(|i| (hi[i] - lo[i]) / shape[i] as f64);
    (0..ww.num_voxels())
        .into_par_iter()
        .map(|v| {
            let index = [v % nx, (v / nx) % ny, v / (nx * ny)];
            let centre: [f64; 3] =
                std::array::from_fn(|i| lo[i] + (index[i] as f64 + 0.5) * width[i]);
            (0..9).any(|k| {
                let p: [f64; 3] = std::array::from_fn(|i| {
                    let side = if k == 0 {
                        0.0
                    } else if (k - 1) >> i & 1 == 1 {
                        0.25
                    } else {
                        -0.25
                    };
                    centre[i] + side * width[i]
                });
                geometry
                    .find_cell_index((p[0], p[1], p[2]))
                    .is_some_and(|c| geometry.material_at(c, p, || 0.5).0.is_some())
            })
        })
        .collect()
}

/// Bins without a window (a negative lower bound), where particles run
/// analog: usually voxels the generation never reached. With `geometry`, only
/// bins in voxels that hold material count.
fn missing_windows(ww: &WeightWindowBounds, geometry: Option<&GeometryKind>) -> Option<Finding> {
    let nv = ww.num_voxels();
    let material = geometry.map(|g| material_voxels(ww, g));
    let counted = |b: usize| material.as_ref().is_none_or(|m| m[b % nv]);
    let missing: Vec<(usize, f64)> = ww
        .lower_bounds
        .iter()
        .enumerate()
        .filter(|&(b, &l)| l < 0.0 && counted(b))
        .map(|(b, _)| (b, 0.0))
        .collect();
    if missing.is_empty() {
        return None;
    }
    let voxels = material
        .as_ref()
        .map_or(nv, |m| m.iter().filter(|&&x| x).count());
    let share = missing.len() as f64 / (voxels * ww.n_groups()).max(1) as f64;
    let k = kind(ww.particle);
    let mut per_group = String::new();
    if ww.n_groups() > 1 {
        let counts: Vec<String> = (0..ww.n_groups())
            .map(|g| {
                let n = missing.iter().filter(|(b, _)| b / nv == g).count();
                format!("{:.0}%", 100.0 * n as f64 / voxels.max(1) as f64)
            })
            .collect();
        per_group = format!(" (by group: {})", counts.join(", "));
    }
    let severity = if share > 0.2 {
        Severity::Warning
    } else {
        Severity::Info
    };
    let (bins, caveat) = if material.is_some() {
        ("window bins in material", "")
    } else {
        (
            "window bins",
            "Bins outside the geometry or in void need none. Inside material they are \
             usually",
        )
    };
    let advice = "where the generation never reached: run it longer, or with a lower \
                  relative_error target.";
    let mut finding = Finding::new("missing_windows", severity, Some(ww.particle))
        .message(format!(
            "{:.1}% of the {k} {bins} have no window{per_group}; particles there run analog.",
            100.0 * share
        ))
        .suggest(if caveat.is_empty() {
            format!("They are usually {advice}")
        } else {
            format!("{caveat} {advice}")
        })
        .value("bins", missing.len() as f64)
        .value("share", share);
    // Listed in bin order: the shape of the gap matters more than an order.
    finding.bins = missing.iter().take(MAX_BINS).map(|(b, _)| *b).collect();
    Some(finding)
}

// ---------------------------------------------------------------------------
// After generation
// ---------------------------------------------------------------------------

/// A window bin is noisy when its extrapolated flux is uncertain by more than
/// this relative error: more than the flux itself, so the window could as well
/// sit several times higher or lower. The default generation target (10% per
/// pass) gives about 0.5 at N = 5.
pub const NOISY_WINDOW_ERROR: f64 = 1.0;

/// Windows that pay off for one run only when it aims below this relative
/// error on a tally are flagged (`analog_break_even`): most runs aim higher.
pub const ANALOG_BREAK_EVEN_ERROR: f64 = 0.01;
/// The relative error the analog run's slowest bin of a tally must reach for
/// its rate there to be trusted; a tally the analog run barely scored is one
/// the windows are needed for.
pub const ANALOG_PILOT_MAX_ERROR: f64 = 0.3;

/// What lengthens the importance pass of the generation `report` describes,
/// for `importance_unreached`. A pass bounded by particles runs to its share
/// of them. Bounded by time, it runs as long as the flux passes took, for
/// each of its energy groups, so a smaller `relative_error` lengthens it; on
/// an automatic window mesh, though, it runs a few times as long as the
/// mesh's probe, whose flux passes stop at a fixed error, so neither that
/// nor a longer `max_runtime` changes it, while a particle budget does. On
/// an iron block, a 60-minute `max_runtime` stopped after 27 s with the
/// detectors at 74 to 114 cm unscored, as 15 minutes did, and
/// `total_particles=1e6` scored them all in 26 s.
fn unreached_suggestion(report: &crate::model::DeGVRReport) -> &'static str {
    let by_particles = report
        .importance
        .as_ref()
        .is_some_and(|p| p.stop_reason == crate::model::StopReason::TotalParticles);
    let automatic_mesh = report
        .mesh
        .as_ref()
        .is_some_and(|m| m.probe_shape.is_some());
    if by_particles {
        "Generate with more total_particles=, so the importance pass reaches them; for a \
         target behind a deep shield, give targets=[cells] for local windows instead."
    } else if automatic_mesh {
        "On an automatic window mesh a longer max_runtime or a smaller relative_error does \
         not lengthen the importance pass, which runs a few times as long as the mesh's \
         probe: generate with total_particles= instead (each pass then runs to its share of \
         the histories), or, for a target behind a deep shield, give targets=[cells] for \
         local windows."
    } else {
        "Generate with a smaller relative_error= (the importance pass runs as long as the \
         flux passes took, for each of its energy groups, within max_runtime) or with \
         total_particles=, so the importance pass reaches them; for a target behind a deep \
         shield, give targets=[cells] for local windows instead."
    }
}

/// `density_ramp_cut_short`: the first generation of a density ramp (see
/// `Model::generate_weight_windows_by_density_ramp`) stopped on its time or
/// histories before every credited tally's bins reached
/// [`crate::model::WINDOW_MESH_IMPORTANCE_TARGET`]. Every later step starts
/// from its windows, carried up. On the full-density tokamak benchmark, a
/// 30-minute generation stopped there at 0.036 and its windows read the
/// neutron dose 4x low (two seeds), while the runs' own statistics looked
/// sound. 1- and 2-hour generations reached the target and agreed.
fn density_ramp_cut_short(report: &crate::model::DeGVRReport, p: ParticleType) -> Option<Finding> {
    use crate::model::StopReason;
    let (density, first) = report.density_ramp.as_ref()?.first()?;
    if !matches!(
        first.stop_reason,
        StopReason::TotalParticles | StopReason::MaxRuntime
    ) {
        return None;
    }
    let target = crate::model::WINDOW_MESH_IMPORTANCE_TARGET;
    // The stage stops once every credited tally's bins are there, so the
    // worst tally is the one it waited on. Unscored is infinite.
    let reached = first
        .bin_relative_error
        .iter()
        .map(|&r| if r.is_nan() { f64::INFINITY } else { r })
        .fold(0.0f64, f64::max);
    if reached <= target {
        return None;
    }
    let by_particles = first.stop_reason == StopReason::TotalParticles;
    let (knob, share, unit) = if by_particles {
        ("total_particles=", "", "as many histories")
    } else {
        (
            "max_runtime=",
            " the first generation gets a fifth of it, and",
            "as long",
        )
    };
    // Relative errors fall as the square root of the histories.
    let more = if reached.is_finite() {
        format!(
            "about {:.1}x {unit} would let it reach its target",
            (reached / target).powi(2)
        )
    } else {
        "its tallies were not yet scored, so much more is needed".to_string()
    };
    let state = if reached.is_finite() {
        format!("with 95% of its tallies' bins at a relative error of {reached:.3}")
    } else {
        "before every tally it credits had scored".to_string()
    };
    let finding = Finding::new("density_ramp_cut_short", Severity::Warning, Some(p))
        .message(format!(
            "the density ramp's first generation, at {:.0}% of the model's density, stopped \
             on {} after {} histories {state}, short of its target of {target}. Every later \
             step starts from its windows. \
             On a full-density tokamak (optical depth 118), windows from such a ramp read \
             the neutron dose 4x low while the runs under them showed a 10% to 15% error \
             and a variance of the variance below 0.2.",
            100.0 * density,
            first.stop_reason.name(),
            first.n_histories,
        ))
        .suggest(format!("Generate with a larger {knob}:{share} {more}."))
        .value("density_factor", *density)
        .value("n_histories", first.n_histories as f64);
    Some(if reached.is_finite() {
        finding.value("bin_relative_error", reached)
    } else {
        finding
    })
}

/// Findings from how windows were generated: `report` is the generation's,
/// and `field` the index of `ww`'s particle in it.
pub fn check_generation(
    ww: &WeightWindowBounds,
    report: &crate::model::DeGVRReport,
    field: usize,
) -> Vec<Finding> {
    let mut out = Vec::new();
    let p = ww.particle;
    let k = kind(p);
    for (name, pass) in [
        ("fiducial", &report.fiducial),
        ("asymptotic", &report.asymptotic),
    ] {
        let reached = pass
            .bin_relative_error
            .get(field)
            .copied()
            .unwrap_or(f64::NAN);
        let cut_short = matches!(
            pass.stop_reason,
            crate::model::StopReason::TotalParticles | crate::model::StopReason::MaxRuntime
        );
        let converged = reached <= crate::variance_reduction::DEGVR_RELATIVE_ERROR;
        if cut_short && (reached.is_nan() || !converged) {
            out.push(
                Finding::new("generation_cut_short", Severity::Warning, Some(p))
                    .message(format!(
                        "the {name} pass of the {k} generation stopped on {} after {} histories \
                         with 95% of its scored bins at a relative error of {reached:.3} \
                         (target {}): the windows come from a flux field that had not \
                         converged.",
                        pass.stop_reason.name(),
                        pass.n_histories,
                        crate::variance_reduction::DEGVR_RELATIVE_ERROR,
                    ))
                    .suggest(
                        "Generate with more histories or time, or with relative_error= as the \
                         stop.",
                    )
                    .value("bin_relative_error", reached)
                    .value("n_histories", pass.n_histories as f64),
            );
        }
    }
    out.extend(density_ramp_cut_short(report, p));
    if report.importance.is_some() {
        if !report.importance_unreached.is_empty() {
            out.push(
                Finding::new("importance_unreached", Severity::Warning, Some(p))
                    .message(format!(
                        "the importance pass never scored {}: nothing they score was \
                         credited, so these windows do not aim at them and, where no \
                         other tally's importance reaches, take theirs from the weight \
                         that entered them.",
                        report
                            .importance_unreached
                            .iter()
                            .map(|n| format!("{n:?}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                    .suggest(unreached_suggestion(report))
                    .value("tallies", report.importance_unreached.len() as f64),
            );
        }
        if let Some(&share) = report.importance_known_share.get(field)
            && share < IMPORTANCE_SPARSE_SHARE
        {
            // None at all: the windows are the flux-based ones.
            let severity = if share == 0.0 {
                Severity::Warning
            } else {
                Severity::Info
            };
            out.push(
                Finding::new("importance_sparse", severity, Some(p))
                    .message(if share == 0.0 {
                        format!(
                            "the importance pass resolved no {k} window bin, so these are \
                             the flux-based windows."
                        )
                    } else {
                        format!(
                            "only {:.0}% of the {k} window bins have an importance resting on \
                             enough entries; the rest take theirs from the weight that \
                             entered them, or have none where few particles entered.",
                            100.0 * share
                        )
                    })
                    .suggest(
                        "Fine where particles that matter seldom go. If the targets sit there, \
                         generate longer so the importance pass reaches them.",
                    )
                    .value("known_share", share),
            );
        }
    }
    if report.decay_photons && p == ParticleType::Photon {
        out.push(
            Finding::new("decay_photons_not_time_corrected", Severity::Info, Some(p))
                .message(
                    "these are windows for decay photons (use_decay_photons=True). The \
                     generation aimed them at the dose of every emitter as the run scores it, \
                     before time correction, since it does not know the irradiation schedule, \
                     and its importance pass followed one decay photon per collision. Windows \
                     made for the schedule weigh each emitter by its time correction and follow \
                     several copies of each decay photon: on a 40 cm steel slab, windows from \
                     this generation ran at 25x analog at shutdown and 39x a year after it, and \
                     windows made for the schedule at 35x and 195x.",
                )
                .suggest(
                    "For a dose over a schedule, make windows for it \
                     (generate_weight_windows(schedule=schedule, tallies=tallies)) and run \
                     yamc.simulate_decay_photons(model, schedule, tallies), which gives every \
                     step's dose directly. With these windows, compare a short run \
                     against one with the neutron windows alone \
                     (variance_reduction=[w for w in windows if w.particle == \"neutron\"]).",
                ),
        );
    }
    // About the windows as a whole: once, with the first particle's.
    if field == 0 {
        out.extend(analog_break_even(report));
    }
    let Some(errors) = report
        .window_relative_error
        .get(field)
        .filter(|e| e.len() == ww.lower_bounds.len())
    else {
        return out;
    };
    let windowed: Vec<f64> = errors.iter().copied().filter(|e| e.is_finite()).collect();
    if windowed.is_empty() {
        return out;
    }
    let noisy: Vec<(usize, f64)> = errors
        .iter()
        .enumerate()
        .filter(|&(_, &e)| e > NOISY_WINDOW_ERROR)
        .map(|(b, &e)| (b, e))
        .collect();
    if !noisy.is_empty() {
        let share = noisy.len() as f64 / windowed.len() as f64;
        let mut sorted = windowed.clone();
        sorted.sort_by(f64::total_cmp);
        let median = sorted[sorted.len() / 2];
        let severity = if share > 0.1 {
            Severity::Warning
        } else {
            Severity::Info
        };
        out.push(
            Finding::new("noisy_windows", severity, Some(p))
                .message(format!(
                    "{} of the {k} window bins ({:.1}%) come from a flux the extrapolation left \
                     uncertain by more than {:.0}% (the median bin is {:.0}%): N={:.3} multiplies \
                     the passes' noise about N-fold. Noisy windows step up and down between \
                     neighbouring voxels, and split and roulette for nothing.",
                    noisy.len(),
                    100.0 * share,
                    100.0 * NOISY_WINDOW_ERROR,
                    100.0 * median,
                    report.density_reduction
                ))
                .suggest(
                    "Generate longer, or with a lower relative_error target, or use a coarser \
                     window mesh so each voxel scores more.",
                )
                .value("bins", noisy.len() as f64)
                .value("share", share)
                .value("median_relative_error", median)
                .bins_by(noisy),
        );
    }
    out
}

/// One run under the windows pays for their generation only when it aims at a
/// low enough relative error. With `report.pilots`, per tally both pilots
/// estimated: the rate `1 / (relative error^2 x seconds)` of the analog pilot
/// and of the one under the windows, in the tally's slowest bin (the one a
/// run waits on), give the error below which generating the windows and
/// running under them beats running analog,
/// `sqrt((1 / analog - 1 / windows) / generation seconds)`. A tally where
/// that error is below [`ANALOG_BREAK_EVEN_ERROR`], or where the windows are
/// no faster than analog, is flagged. Tallies the analog pilot left with a
/// bin above [`ANALOG_PILOT_MAX_ERROR`], or did not score where the windows
/// did, need the windows and are not.
pub fn analog_break_even(report: &crate::model::DeGVRReport) -> Vec<Finding> {
    // Seconds to three significant figures, however short.
    let seconds = |x: f64| {
        let decimals = (2 - x.abs().max(1e-300).log10().floor() as i32).clamp(0, 12) as usize;
        format!("{x:.decimals$}")
    };
    let Some(pilots) = &report.pilots else {
        return Vec::new();
    };
    let (secs_a, secs_w, secs_g) = (
        pilots.analog.transport_secs,
        pilots.windowed.transport_secs,
        pilots.generation_secs,
    );
    if !(secs_a > 0.0 && secs_w > 0.0 && secs_g > 0.0) {
        return Vec::new();
    }
    // Per bin, the rate of one estimate over `secs`: `None` for a bin it
    // left without a standard error.
    let rate = |e: &TallyEstimate, b: usize, secs: f64| {
        let (m, sd) = (e.mean[b], e.standard_deviation[b]);
        (m > 0.0 && sd > 0.0).then(|| (m / sd).powi(2) / secs)
    };
    let mut out = Vec::new();
    for a in &pilots.analog.tally_estimates {
        let Some(w) = pilots
            .windowed
            .tally_estimates
            .iter()
            .find(|w| w.tally == a.tally && w.mean.len() == a.mean.len())
        else {
            continue;
        };
        // The slowest bin of each run, over the bins the windows scored.
        let mut slowest_w = f64::INFINITY;
        let mut slowest_a = f64::INFINITY;
        let mut analog_missed = false;
        for b in 0..w.mean.len() {
            let Some(rw) = rate(w, b, secs_w) else {
                continue;
            };
            match rate(a, b, secs_a) {
                Some(ra) => slowest_a = slowest_a.min(ra),
                None => analog_missed = true,
            }
            slowest_w = slowest_w.min(rw);
        }
        if analog_missed || !slowest_w.is_finite() || !slowest_a.is_finite() {
            continue;
        }
        // The analog run's own error in that bin.
        if 1.0 / (slowest_a * secs_a).sqrt() > ANALOG_PILOT_MAX_ERROR {
            continue;
        }
        let gain = slowest_w / slowest_a;
        let spare = 1.0 / slowest_a - 1.0 / slowest_w;
        let break_even = (spare > 0.0).then(|| (spare / secs_g).sqrt());
        if break_even.is_some_and(|e| e >= ANALOG_BREAK_EVEN_ERROR) {
            continue;
        }
        let at_one = 1.0 / (slowest_a * ANALOG_BREAK_EVEN_ERROR.powi(2));
        let (pays, suggest) = match break_even {
            Some(e) => (
                format!(
                    "so the windows ({gain:.1}x analog) pay for their generation ({} s) in one \
                     run only when it aims below {:.2}% relative error on it",
                    seconds(secs_g),
                    100.0 * e
                ),
                format!(
                    "For one run aiming at {:.0}% or more on this tally, run analog \
                     (model.variance_reduction = None). The windows still pay off over several \
                     runs of this model, or for a finer target.",
                    100.0 * ANALOG_BREAK_EVEN_ERROR,
                ),
            ),
            None => (
                format!(
                    "so the windows, at {gain:.2}x analog, never pay for their generation ({} s)",
                    seconds(secs_g)
                ),
                "Run this tally analog (model.variance_reduction = None): the windows are \
                 slower than analog on it."
                    .to_string(),
            ),
        };
        let mut finding = Finding::new("analog_break_even", Severity::Warning, None)
            .message(format!(
                "analog runs fast on tally '{}': in its slowest bin an analog run converges at \
                 {slowest_a:.3e} and one under the windows at {slowest_w:.3e} per second (1 / \
                 (relative error^2 x s)), {pays}. An analog run reaches {:.0}% there in about \
                 {} s.",
                a.tally,
                100.0 * ANALOG_BREAK_EVEN_ERROR,
                seconds(at_one),
            ))
            .suggest(suggest)
            .value("analog_rate", slowest_a)
            .value("windowed_rate", slowest_w)
            .value("gain", gain)
            .value("generation_seconds", secs_g);
        if let Some(e) = break_even {
            finding = finding.value("break_even_error", e);
        }
        finding.tally = Some(a.tally.clone());
        out.push(finding);
    }
    out
}

/// Below this share of a field's credited score passing through window bins
/// with an importance, [`check_dose_generation`] warns. On the maintenance
/// example, generations that left the photon windows of a layout at 7% to 23%
/// gained a third as much on its steps as one that reached 79% to 87%.
pub const DOSE_PATHS_RESOLVED_SHARE: f64 = 0.5;

/// Findings from how shutdown dose windows were generated
/// ([`crate::shutdown_dose_windows::generate_decay_photon_weight_windows`]):
/// a field (a particle in one layout) whose windows rest on an importance
/// along less than [`DOSE_PATHS_RESOLVED_SHARE`] of the paths that scored in
/// the importance pass (`importance_paths_unresolved`). The share of the
/// field's bins with an importance says less: most of a large mesh is
/// rarely entered and its bins never resolve, however well the windows
/// serve the dose.
pub fn check_dose_generation(windows: &crate::shutdown_dose_windows::DoseWindows) -> Vec<Finding> {
    let mut out = Vec::new();
    let Some(importance) = windows.report.as_ref().map(|r| &r["importance"]) else {
        return out;
    };
    let shares = |key: &str| -> Vec<Option<f64>> {
        importance[key]
            .as_array()
            .map(|a| a.iter().map(|v| v.as_f64()).collect())
            .unwrap_or_default()
    };
    let (score_shares, known_shares) = (shares("resolved_score_share"), shares("known_share"));
    for (i, field) in windows.fields.iter().enumerate() {
        let Some(share) = score_shares.get(i).copied().flatten() else {
            continue;
        };
        if share >= DOSE_PATHS_RESOLVED_SHARE {
            continue;
        }
        let p = field.window.particle;
        let c = field.configuration;
        let steps: Vec<String> = windows
            .step_configurations
            .iter()
            .enumerate()
            .filter(|&(_, &sc)| sc == c)
            .map(|(s, _)| s.to_string())
            .collect();
        let (which, fallback) = match p {
            ParticleType::Neutron => (
                format!("the neutron windows of layout {c}"),
                "they keep the neutron flux windows",
            ),
            ParticleType::Photon => (
                format!(
                    "the photon windows of layout {c} (step{} {})",
                    if steps.len() == 1 { "" } else { "s" },
                    steps.join(", ")
                ),
                "they fall back on the weight that entered each bin",
            ),
        };
        let mut f = Finding::new("importance_paths_unresolved", Severity::Warning, Some(p))
            .message(format!(
                "{which} rest on an importance along only {:.0}% of the paths that scored in \
                 the importance pass; elsewhere {fallback}, and runs can be carried by a few \
                 heavy histories.",
                100.0 * share
            ))
            .suggest(
                "Generate longer (max_runtime= or total_particles=), until every layout's \
                 resolved_score_share in generation[\"importance\"] is well above half.",
            )
            .value("resolved_score_share", share)
            .value("layout", c as f64);
        if let Some(known) = known_shares.get(i).copied().flatten() {
            f = f.value("known_share", known);
        }
        out.push(f);
    }
    out
}

/// `r2s_step_without_windows`: the R2S `steps` whose photon transport ran
/// without the shutdown dose windows given, because none of the step's decay
/// photons drawn to scale its layout's photon window was born in a bin of
/// it (or the layout has none), so there was nothing to scale it by. The
/// step is then analog: its dose is right, only slower to converge. `None`
/// when every step ran under its window.
pub(crate) fn r2s_steps_without_windows(steps: &[usize]) -> Option<Finding> {
    if steps.is_empty() {
        return None;
    }
    let list: Vec<String> = steps.iter().map(usize::to_string).collect();
    Some(
        Finding::new(
            "r2s_step_without_windows",
            Severity::Warning,
            Some(ParticleType::Photon),
        )
        .message(format!(
            "the photon transport of step{} {} ran without weight windows: its layout's \
             photon window has none where the step's decay photons are born, so there is \
             nothing to scale it to them by, and the step ran analog.",
            if steps.len() == 1 { "" } else { "s" },
            list.join(", ")
        ))
        .suggest(
            "Generate the windows longer (max_runtime= or total_particles=), until \
             resolved_score_share in generation[\"importance\"] is well above half for \
             that layout's photon windows.",
        )
        .value("steps", steps.len() as f64),
    )
}

/// Why an R2S run's `standard_deviation` leaves out the noise of the neutron
/// transport that made the activation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ActivationNoise {
    /// The photons carried the data replicas instead.
    DataUncertainty,
    /// The groups' sums would have taken this many GiB.
    Memory(f64),
    /// The activation transport ran too few chunks to split into groups.
    OneBatch,
}

/// An R2S run whose `standard_deviation` is the photon transports' error
/// alone (see `r2s::NEUTRON_GROUPS`).
pub(crate) fn r2s_error_without_activation_noise(why: ActivationNoise) -> Finding {
    let (reason, suggest) = match why {
        ActivationNoise::DataUncertainty => (
            "the decay photons carried the nuclear-data replicas in place of the activation \
             transport's groups"
                .to_string(),
            "Judge the error by the dose's spread over a few seeds, or run once without \
             data_uncertainty, whose standard_deviation includes it."
                .to_string(),
        ),
        ActivationNoise::OneBatch => (
            "its activation transport ran too few chunks of histories to split into groups"
                .to_string(),
            "Run more histories.".to_string(),
        ),
        ActivationNoise::Memory(gib) => (
            format!(
                "its groups would have kept {gib:.1} GiB of sums over the photon tallies' bins \
                 and threads"
            ),
            "Score fewer tally bins or run on fewer threads, or judge the error by the dose's \
             spread over a few seeds."
                .to_string(),
        ),
    };
    let mut f = Finding::new("r2s_error_without_activation_noise", Severity::Info, None)
        .message(format!(
            "standard_deviation is the photon transports' error alone: it leaves out the noise \
             of the neutron transport that made the activation, because {reason}. On a 40 cm \
             steel slab that noise was 2x to 6x the photon error."
        ))
        .suggest(suggest);
    if let ActivationNoise::Memory(gib) = why {
        f = f.value("gib", gib);
    }
    f
}

/// The windows a shutdown dose run ran under, for [`check_dose_run`].
#[derive(Debug, Clone, Copy)]
pub enum DoseRunWindows<'a> {
    /// None: the run was analog.
    None,
    /// The model's own windows, one set for every step and layout.
    Model,
    /// Windows made for the schedule.
    Dose(&'a crate::shutdown_dose_windows::DoseWindows),
}

/// The lowest `resolved_score_share` (see [`check_dose_generation`]) of the
/// windows a step's dose rests on: the photon windows of its layout
/// `configuration`, and the neutron windows of every irradiation, with the
/// field it belongs to. `None` for windows without a generation report.
fn lowest_dose_share(
    windows: &crate::shutdown_dose_windows::DoseWindows,
    configuration: usize,
) -> Option<(f64, ParticleType, usize)> {
    let shares = windows.report.as_ref()?["importance"]["resolved_score_share"]
        .as_array()?
        .iter()
        .map(|v| v.as_f64())
        .collect::<Vec<_>>();
    windows
        .fields
        .iter()
        .zip(shares)
        .filter(|(f, _)| {
            f.window.particle == ParticleType::Neutron || f.configuration == configuration
        })
        .filter_map(|(f, s)| s.map(|s| (s, f.window.particle, f.configuration)))
        .min_by(|a, b| a.0.total_cmp(&b.0))
}

/// Findings from a shutdown dose run's tallies (`dose`, of `tallies`, the
/// steps in layouts `step_configurations`), run under `windows`:
///
/// - `step_unscored`, a step that scored nothing in a tally that scored in
///   other steps: its dose is unmeasured, not zero. Too few histories reach
///   it, or windows roulette them away on the way.
/// - `step_undersampled`, a step whose scored bins have a variance of the
///   variance above [`UNDERSAMPLED_VOV`]: a few large scores carry it, so its
///   mean can sit well below the truth however small its error looks. Under
///   windows made for the schedule, what it suggests follows from their
///   generation: where the windows the step rests on (the photon windows of
///   its layout, the neutron windows of every irradiation) had an importance
///   along under [`DOSE_PATHS_RESOLVED_SHARE`] of the dose's paths, generate
///   longer; above it they are not short of statistics on the paths their
///   generation found, so run longer (a longer generation helps only if it
///   was too short to find the paths the large scores came by).
///
/// None below [`MIN_TALLY_HISTORIES`] histories.
pub fn check_dose_run(
    dose: &crate::shutdown_dose::ShutdownDose,
    tallies: &[std::sync::Arc<yamc_tallies::Tally>],
    step_configurations: &[usize],
    windows: DoseRunWindows<'_>,
) -> Vec<Finding> {
    let mut out = Vec::new();
    if dose.histories < MIN_TALLY_HISTORIES {
        return out;
    }
    for (i, (d, t)) in dose.tallies.iter().zip(tallies).enumerate() {
        let label = t.name.clone().unwrap_or_else(|| format!("tally {i}"));
        let scored_anywhere = d.mean.iter().flatten().any(|&m| m != 0.0);
        for (s, row) in d.mean.iter().enumerate() {
            let c = step_configurations.get(s).copied().unwrap_or(0);
            if scored_anywhere && row.iter().all(|&m| m == 0.0) {
                let (why, suggest) = match windows {
                    DoseRunWindows::None => (
                        "too few histories reach it",
                        "Run longer, or with windows made for the schedule \
                         (model.generate_weight_windows(schedule=..., tallies=...)), which aim \
                         at every step's dose.",
                    ),
                    _ => (
                        "too few histories reach it, or the windows roulette them away on \
                         the way",
                        "Run longer; if it still scores nothing, run briefly without windows: \
                         if that scores, the windows are at fault.",
                    ),
                };
                let mut f = Finding::new("step_unscored", Severity::Warning, None)
                    .message(format!(
                        "tally {label:?} scored nothing at step {s} (layout {c}) in {} \
                         histories, though it scored at other steps: its dose there is \
                         unmeasured, not zero. Either {why}.",
                        dose.histories
                    ))
                    .suggest(suggest)
                    .value("step", s as f64)
                    .value("layout", c as f64)
                    .value("histories", dose.histories as f64);
                f.tally = Some(label.clone());
                out.push(f);
                continue;
            }
            let Some(vov) = d.variance_of_variance.get(s) else {
                continue;
            };
            let bad: Vec<(usize, f64)> = vov
                .iter()
                .zip(row)
                .enumerate()
                .filter(|&(_, (&v, &m))| m != 0.0 && v > UNDERSAMPLED_VOV)
                .map(|(b, (&v, _))| (b, v))
                .collect();
            if bad.is_empty() {
                continue;
            }
            let worst = bad.iter().map(|b| b.1).fold(0.0, f64::max);
            let scored = row.iter().filter(|&&m| m != 0.0).count();
            let mut f = Finding::new("step_undersampled", Severity::Warning, None);
            let suggest = match windows {
                DoseRunWindows::Dose(w) => match lowest_dose_share(w, c) {
                    Some((share, p, fc)) if share < DOSE_PATHS_RESOLVED_SHARE => {
                        f = f.value("resolved_score_share", share);
                        format!(
                            "The {} windows of layout {fc} rest on an importance along only \
                             {:.0}% of the paths that scored in their generation: generate them \
                             longer (max_runtime= or total_particles=), until every layout's \
                             resolved_score_share in generation[\"importance\"] is well above \
                             half.",
                            kind(p),
                            100.0 * share
                        )
                    }
                    Some((share, _, _)) => {
                        f = f.value("resolved_score_share", share);
                        format!(
                            "Run longer, and do not trust this step's error until the check \
                             passes. The windows it rests on have an importance along at least \
                             {:.0}% of the paths that scored in their generation, so they are \
                             not short of statistics on the paths it found: a longer generation \
                             helps only if it was too short to find the paths these large \
                             scores came by (a rare direction through or around a shield, \
                             say).",
                            100.0 * share
                        )
                    }
                    None => "Run longer, and do not trust this step's error until the check \
                             passes."
                        .to_string(),
                },
                DoseRunWindows::Model => "The model's own windows are one set for every step \
                     and layout: windows made for the schedule \
                     (model.generate_weight_windows(schedule=..., tallies=...)) aim at each \
                     step's dose. Do \
                     not trust this step's error until the check passes."
                    .to_string(),
                DoseRunWindows::None => "Too few histories reach it: windows made for the \
                     schedule (model.generate_weight_windows(schedule=..., tallies=...)) send \
                     more there. Do \
                     not trust this step's error until the check passes."
                    .to_string(),
            };
            f = f
                .message(format!(
                    "tally {label:?}, step {s} (layout {c}): {} of its {scored} scored bins \
                     have a variance of the variance above {UNDERSAMPLED_VOV} (up to \
                     {worst:.2}). A few large scores carry them, so the step's mean can sit \
                     well below the truth however small its error looks.",
                    bad.len()
                ))
                .suggest(suggest)
                .value("step", s as f64)
                .value("layout", c as f64)
                .value("bins", bad.len() as f64)
                .value("worst_variance_of_variance", worst)
                .bins_by(bad);
            f.tally = Some(label.clone());
            out.push(f);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Tallies
// ---------------------------------------------------------------------------

/// Below this share of window bins with an importance, `check_generation`
/// notes that most windows fell back on the flux.
pub const IMPORTANCE_SPARSE_SHARE: f64 = 0.1;

/// A bin's error estimate is unreliable above this relative variance of the
/// variance, as the statistical checks judge it.
pub const UNDERSAMPLED_VOV: f64 = 0.10;
/// A tally's variance is finite only when its large-score tail falls faster
/// than this slope.
pub const UNDERSAMPLED_TAIL_SLOPE: f64 = 3.0;
/// Fewest histories before a tally is judged under-sampled.
pub const MIN_TALLY_HISTORIES: u64 = 100;

/// Tallies a run with windows never scored (`tally_unscored`), and tallies
/// whose scores show signs of under-sampling: scored bins whose
/// variance of the variance is above [`UNDERSAMPLED_VOV`], or a large-score
/// tail falling slower than [`UNDERSAMPLED_TAIL_SLOPE`]. A few large scores
/// carry such bins, so their means can sit well below the truth however
/// small their errors look: with weight windows, usually because particles
/// reach them too heavy and too rarely; without (`windows` false), because
/// too few reach them at all, which windows are for.
pub fn check_tallies(
    results: &yamc_tallies::transport_results::TransportResults,
    windows: bool,
) -> Vec<Finding> {
    let mut out = Vec::new();
    for (i, r) in results.iter().enumerate() {
        if r.n_histories < MIN_TALLY_HISTORIES {
            continue;
        }
        let label = match (&r.tally.name, r.tally.tally_id) {
            (Some(name), _) => name.clone(),
            (None, Some(id)) => format!("id {id}"),
            (None, None) => format!("tally {i}"),
        };
        if windows && r.mean.iter().all(|&m| m == 0.0) {
            let mut f = Finding::new("tally_unscored", Severity::Warning, None)
                .message(format!(
                    "tally {label:?} scored nothing in {} histories run with weight windows. \
                     Windows far above the weights particles carry on the way to it roulette \
                     them away before they arrive; windows from a generation that never \
                     reached it leave it to chance.",
                    r.n_histories
                ))
                .suggest(
                    "Check the windows on the way to the tally against the source weight \
                     (windows.window(position, energy), windows.diagnose()) and the generation \
                     report: a pass cut short, or one costing far more per history than the \
                     pass before it, usually means a window mesh finer than the generation \
                     could converge. A run with weight_window_maps=True shows where particles \
                     are rouletted (arrive_too_light). If a short run without windows scores, \
                     the windows are at fault.",
                )
                .value("histories", r.n_histories as f64);
            f.tally = Some(label);
            out.push(f);
            continue;
        }
        let vov = r.variance_of_variance();
        let bad: Vec<(usize, f64)> = vov
            .iter()
            .zip(&r.mean)
            .enumerate()
            .filter(|&(_, (&v, &m))| m != 0.0 && v > UNDERSAMPLED_VOV)
            .map(|(b, (&v, _))| (b, v))
            .collect();
        let slope = r.aggregate_tail_slope();
        let tail_fails = r.statistical_checks().tail_slope_ok == Some(false);
        if bad.is_empty() && !tail_fails {
            continue;
        }
        let worst = bad.iter().map(|b| b.1).fold(0.0, f64::max);
        let scored = r.mean.iter().filter(|&&m| m != 0.0).count();
        let mut parts = Vec::new();
        if !bad.is_empty() {
            parts.push(format!(
                "{} of its {scored} scored bins have a variance of the variance above {} (up \
                 to {worst:.2})",
                bad.len(),
                UNDERSAMPLED_VOV
            ));
        }
        if tail_fails {
            parts.push(format!(
                "its large-score tail falls with slope {slope:.1}, not faster than {}",
                UNDERSAMPLED_TAIL_SLOPE
            ));
        }
        let (why, suggest) = if windows {
            (
                "With weight windows this usually means particles reach it too heavy and too \
                 rarely.",
                "Run with weight_window_maps=True to see where its large scores came from \
                 (scores_from_roulette_survivors) and where particles arrive heavy \
                 (unchecked_heavy_crossings, arrive_too_heavy). Where they arrive heavy, check \
                 the windows at voxel crossings (entry checks are the default under surface \
                 tracking; a lower crossing_factor, or exit checks too, act sooner). Run longer, \
                 and do not trust these bins until the checks pass.",
            )
        } else {
            (
                "Too few particles reach it: weight windows send more there.",
                "Generate weight windows (model.generate_weight_windows) and run again with \
                 them; or run longer; and do not trust these bins until the checks pass.",
            )
        };
        let mut f = Finding::new("tally_undersampled", Severity::Warning, None)
            .message(format!(
                "tally {label:?}: {}. A few large scores carry it, so its mean can sit well \
                 below the truth however small its error looks. {why}",
                parts.join(", and ")
            ))
            .suggest(suggest)
            .value("bins", bad.len() as f64)
            .value("worst_variance_of_variance", worst)
            .value("tail_slope", slope)
            .bins_by(bad);
        f.tally = Some(label);
        out.push(f);
    }
    out
}

/// The run's findings `run` followed by its tallies' `tallies`, with heavy
/// arrivals raised to warnings when a tally is under-sampled.
/// `arrive_too_heavy` and `unchecked_heavy_crossings` weigh their bins by
/// their share of the checks, so rare arrivals there are only info; but a
/// few particles far above their windows are what carry an under-sampled
/// tally's large scores, so with `tally_undersampled` they are the lead.
pub fn with_tallies(run: &[Finding], tallies: &[Finding]) -> Vec<Finding> {
    let undersampled = tallies.iter().any(|f| f.code == "tally_undersampled");
    run.iter()
        .cloned()
        .map(|mut f| {
            let heavy = f.code == "arrive_too_heavy" || f.code == "unchecked_heavy_crossings";
            if undersampled && heavy && f.severity == Severity::Info {
                f.severity = Severity::Warning;
                f.message.push_str(
                    " A tally is under-sampled (tally_undersampled), and rare particles far \
                     above their windows are a likely source of its large scores.",
                );
            }
            f
        })
        .chain(tallies.iter().cloned())
        .collect()
}

/// Particles the model transports and its tallies score, that none of the
/// windows is for (`particles_without_windows`): they run analog. `needed`
/// is what generation would make windows for (see
/// `Model::default_window_particles`). Nothing when there are no windows.
pub fn particles_without_windows(
    windows: &[&WeightWindowBounds],
    needed: &[ParticleType],
) -> Vec<Finding> {
    if windows.is_empty() {
        return Vec::new();
    }
    needed
        .iter()
        .filter(|&&p| !windows.iter().any(|w| w.particle == p))
        .map(|&p| {
            let k = kind(p);
            let have: Vec<String> = windows.iter().map(|w| kind(w.particle)).collect();
            Finding::new("particles_without_windows", Severity::Info, Some(p))
                .message(format!(
                    "the model transports {k}s and its tallies score them, but the windows \
                     are for {} only: {k}s run analog, so a {k} tally far from where they \
                     are made gets few of them.",
                    have.join(" and ")
                ))
                .suggest(format!(
                    "Generate windows for both (model.generate_weight_windows() makes one \
                     per particle the tallies need), or add {k} windows."
                ))
        })
        .collect()
}

/// A tally's per-bin estimate from one run or several pooled: what a window
/// generation's importance pass measured of the model's tallies, kept with
/// the windows so that a run can compare its own
/// ([`check_generation_agreement`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct TallyEstimate {
    /// The tally, by name (or `"id N"`, or `"tally N"` by position).
    pub tally: String,
    /// Per-bin mean.
    pub mean: Vec<f64>,
    /// Per-bin standard error of the mean.
    #[serde(with = "crate::variance_reduction::nan_as_null")]
    pub standard_deviation: Vec<f64>,
    pub n_histories: u64,
}

/// The most bins a tally may have for a generation to keep its estimate:
/// windows carry the estimates, and a mesh tally's would outweigh them.
pub const MAX_ESTIMATE_BINS: usize = 100_000;
/// Standard errors two estimates of a bin may differ by before they disagree.
/// Over a tally of 100,000 bins, two runs of the same model disagree by
/// chance in about one bin in twenty such tallies.
pub const AGREEMENT_Z: f64 = 5.0;
/// Largest relative error of the generation's estimate of a bin for the bin
/// to be compared: a bin the generation barely scored says little. A run is
/// held to it too, at the error the generation's spread of scores per
/// history predicts for the run's histories.
pub const AGREEMENT_MAX_RELATIVE_ERROR: f64 = 0.2;

impl TallyEstimate {
    /// `a` and `b` as one estimate, each run weighted by its histories (the
    /// mean of all their histories had they been one run).
    pub fn pooled(a: &TallyEstimate, b: &TallyEstimate) -> Option<TallyEstimate> {
        if a.tally != b.tally || a.mean.len() != b.mean.len() {
            return None;
        }
        let (na, nb) = (a.n_histories as f64, b.n_histories as f64);
        let n = na + nb;
        if n <= 0.0 {
            return Some(a.clone());
        }
        let mean = a
            .mean
            .iter()
            .zip(&b.mean)
            .map(|(&x, &y)| (na * x + nb * y) / n)
            .collect();
        let standard_deviation = a
            .standard_deviation
            .iter()
            .zip(&b.standard_deviation)
            .map(|(&x, &y)| ((na * x).powi(2) + (nb * y).powi(2)).sqrt() / n)
            .collect();
        Some(TallyEstimate {
            tally: a.tally.clone(),
            mean,
            standard_deviation,
            n_histories: a.n_histories + b.n_histories,
        })
    }
}

/// Each tally of a run against the window generation's estimate of it
/// (`tally_disagrees_with_generation`). The generation's importance pass ran
/// the same model's tallies under other windows, so both are unbiased
/// estimates of the same numbers. A bin where they differ by more than
/// [`AGREEMENT_Z`] standard errors means the model changed since the windows
/// were made, or one of the two missed contributions the other made: a heavy
/// tail, which no check of a single run sees, since the contributions it
/// missed leave nothing to count. Only tallies with the same name and number
/// of bins are compared, and in them only the bins the generation resolved
/// ([`AGREEMENT_MAX_RELATIVE_ERROR`]) and a run of this many histories would
/// resolve too, at the generation's spread of scores per history: a short
/// run in which no history reached a bin reports it as zero with no error,
/// which says nothing about the bin (a 200-history run of a deep detector
/// scores nothing more often than not).
pub fn check_generation_agreement(
    run: &[TallyEstimate],
    generation: &[TallyEstimate],
) -> Vec<Finding> {
    let mut out = Vec::new();
    for r in run {
        if r.n_histories < MIN_TALLY_HISTORIES {
            continue;
        }
        let Some(g) = generation
            .iter()
            .find(|g| g.tally == r.tally && g.mean.len() == r.mean.len())
        else {
            continue;
        };
        let mut compared = 0usize;
        let mut off: Vec<(usize, f64)> = Vec::new();
        for (b, (((&rm, &rs), &gm), &gs)) in r
            .mean
            .iter()
            .zip(&r.standard_deviation)
            .zip(&g.mean)
            .zip(&g.standard_deviation)
            .enumerate()
        {
            // The generation's relative error, scaled from its histories to
            // the run's: what the run would reach at the generation's spread.
            let run_would_reach = gs / gm * (g.n_histories as f64 / r.n_histories as f64).sqrt();
            if !(gm > 0.0 && gm.is_finite() && gs.is_finite())
                || gs > AGREEMENT_MAX_RELATIVE_ERROR * gm
                || run_would_reach.is_nan()
                || run_would_reach > AGREEMENT_MAX_RELATIVE_ERROR
                || !(rm.is_finite() && rs.is_finite())
            {
                continue;
            }
            compared += 1;
            let z = (rm - gm) / (rs * rs + gs * gs).sqrt();
            if z.abs() > AGREEMENT_Z {
                off.push((b, z));
            }
        }
        if off.is_empty() {
            continue;
        }
        let low = off.iter().filter(|(_, z)| *z < 0.0).count();
        let worst = off
            .iter()
            .map(|&(_, z)| z)
            .fold(0.0f64, |w, z| if z.abs() > w.abs() { z } else { w });
        let side = if worst < 0.0 { "below" } else { "above" };
        let label = r.tally.clone();
        let mut f = Finding::new("tally_disagrees_with_generation", Severity::Warning, None)
            .message(format!(
                "tally {label:?} disagrees with the window generation's estimate of it: in {} \
                 of the {compared} bins compared, the two differ by more than \
                 {AGREEMENT_Z} standard errors ({low} with the run lower; worst {:.1} standard \
                 errors {side}). Both estimate the same model's tally, the generation's under \
                 other windows, so either the model changed since the windows were made, or one \
                 of the two missed contributions the other made: a heavy tail, whose error \
                 understates the truth. The lower estimate is usually the one that missed them.",
                off.len(),
                worst.abs(),
            ))
            .suggest(
                "If the model is the one the windows were generated for, trust neither error: \
                 run longer, or with weight_window_maps=True to see where the tally's large \
                 scores came from (scores_from_roulette_survivors), and compare windows from \
                 another generation. If the model changed, generate windows for it.",
            )
            .value("bins_compared", compared as f64)
            .value("bins_disagreeing", off.len() as f64)
            .value("bins_run_lower", low as f64)
            .value("worst_standard_errors", worst)
            .value("generation_histories", g.n_histories as f64)
            .bins_by(off.into_iter().map(|(b, z)| (b, z.abs())).collect());
        f.tally = Some(label);
        out.push(f);
    }
    out
}

// ---------------------------------------------------------------------------
// After a run
// ---------------------------------------------------------------------------

/// Share of histories that may reach the weight-window split budget before
/// the run warns. With DeGVR windows on 3D concrete, steel and air models, up
/// to 1.5% of histories reached it. Lifting the budget a hundredfold there cut
/// the deepest tally's error per history by up to a quarter, but transported
/// up to about 80% more particles, so the run was no more efficient: below this
/// share there is nothing to change. A large share usually means windows that
/// split far more than the flux falls.
pub const SPLIT_BUDGET_WARN_SHARE: f64 = 0.05;
/// A run warns when this share of collisions of a windowed particle found no
/// window.
pub const NO_WINDOW_WARN_SHARE: f64 = 0.10;
/// A run warns when this share of splits needed more than `max_split` copies.
pub const CAPPED_WARN_SHARE: f64 = 0.20;
/// Share of split copies reaching a void before parting above which
/// `split_copies_cross_voids` is reported.
pub const VOID_COPIES_SHARE: f64 = 0.25;
/// ... and the share of particles transported those copies must be, so a
/// run that splits little is not told about it.
pub const VOID_COPIES_MIN_PARTICLE_SHARE: f64 = 0.05;
/// A voxel's particles arrive "far" too heavy when their mean excess over the
/// window is this many e-folds beyond what one `max_split` split corrects.
pub const HEAVY_MARGIN_EFOLDS: f64 = 1.0;
/// Fewest checks above (or below) the window before a voxel's mean is judged.
pub const MIN_MAP_CHECKS: u64 = 20;

/// Findings from what the windows did in a run: its totals, how much of the
/// geometry the windows covered and, when the run kept them, the per-voxel
/// maps (in the order of `windows`).
pub fn check_run(
    counts: &WeightWindowCounts,
    coverage: &[WindowCoverage],
    windows: &[&WeightWindowBounds],
    maps: &[WeightWindowMap],
) -> Vec<Finding> {
    let mut out = Vec::new();
    let c = counts;
    let map_for = |p: ParticleType| maps.iter().find(|m| m.particle == p);
    let no_maps_hint = if maps.is_empty() {
        " Run with weight_window_maps=True to see where."
    } else {
        ""
    };
    if c.histories > 0
        && c.histories_at_split_budget as f64 >= SPLIT_BUDGET_WARN_SHARE * c.histories as f64
    {
        let share = c.histories_at_split_budget as f64 / c.histories as f64;
        let mut f = Finding::new("split_budget", Severity::Warning, None)
            .message(format!(
                "{} of {} histories ({:.1}%) reached the weight-window split budget of {} \
                 split copies held (copies made less particles roulette killed), which refused \
                 {} more. Tallies stay unbiased, but what these histories \
                 reach last gets fewer, heavier particles, and this many histories at the budget \
                 usually means the windows split far more than the flux falls: they drop faster \
                 than the flux from voxel to voxel, or sit far below the source weight.",
                c.histories_at_split_budget,
                c.histories,
                100.0 * share,
                c.split_budget,
                c.splits_cut_short,
            ))
            .suggest(format!(
                "Regenerate the windows, or use a coarser window mesh.{no_maps_hint}"
            ))
            .value("share", share)
            .value("copies_refused", c.splits_cut_short as f64);
        if let Some(m) = maps.iter().find(|m| m.field("splits_cut_short").is_some()) {
            f.particle = Some(m.particle);
            let refused = m.field("splits_cut_short").unwrap_or(&[]);
            f = f.bins_by(
                refused
                    .iter()
                    .enumerate()
                    .filter(|&(_, &n)| n > 0)
                    .map(|(b, &n)| (b, n as f64))
                    .collect(),
            );
        }
        out.push(f);
    }
    if c.weight_floor_roulettes > 0 {
        out.push(
            Finding::new("weight_floor_roulettes", Severity::Warning, None)
                .message(format!(
                    "the weight floor played {} roulettes inside the windows, which killed {} \
                     particles. The roulette keeps the tallies unbiased, but a floor above the \
                     windows overrides them there.",
                    c.weight_floor_roulettes, c.weight_floor_kills,
                ))
                .suggest("Set weight_floor below every window's lower bound.")
                .value("roulettes", c.weight_floor_roulettes as f64)
                .value("kills", c.weight_floor_kills as f64),
        );
    }
    let collisions = c.checks + c.no_window;
    if c.checks == 0 && c.no_window > 0 {
        out.push(
            Finding::new("windows_never_acted", Severity::Warning, None)
                .message(format!(
                    "the weight windows acted at none of the {} collisions of their particle \
                     types: every one was outside the window mesh or energy bins, or in a voxel \
                     without a window, so the windows did nothing.",
                    c.no_window,
                ))
                .suggest("Check the window mesh and energy bins cover where particles go.")
                .value("collisions", c.no_window as f64),
        );
    } else if collisions > 0 && c.no_window as f64 > NO_WINDOW_WARN_SHARE * collisions as f64 {
        let share = c.no_window as f64 / collisions as f64;
        let mut f = Finding::new("no_window_collisions", Severity::Warning, None)
            .message(format!(
                "{:.0}% of collisions of windowed particles found no window: outside the window \
                 mesh or energy bins, or in a voxel without one. Particles there run analog.",
                100.0 * share
            ))
            .suggest(format!(
                "Extend the window mesh or energy bins, or generate longer so every voxel \
                 gets a window.{no_maps_hint}"
            ))
            .value("share", share);
        if let Some(m) = maps.iter().find(|m| m.field("no_window").is_some()) {
            let nw = m.field("no_window").unwrap_or(&[]);
            f = f.bins_by(
                nw.iter()
                    .enumerate()
                    .filter(|&(_, &n)| n > 0)
                    .map(|(b, &n)| (b, n as f64))
                    .collect(),
            );
        }
        out.push(f);
    }
    if c.split_events > 0
        && c.splits_capped_at_max_split as f64 > CAPPED_WARN_SHARE * c.split_events as f64
    {
        let share = c.splits_capped_at_max_split as f64 / c.split_events as f64;
        out.push(
            Finding::new("splits_capped", Severity::Warning, None)
                .message(format!(
                    "{:.0}% of splits needed more than max_split copies: particles arrive far \
                     heavier than their windows, because neighbouring windows differ by more \
                     than max_split, or particles stream across voxels between collisions.",
                    100.0 * share
                ))
                .suggest(format!(
                    "A finer window mesh where the windows fall steeply.{no_maps_hint}"
                ))
                .value("share", share),
        );
    }
    if c.split_copies > 0
        && c.split_copies_into_void as f64 > VOID_COPIES_SHARE * c.split_copies as f64
        && c.split_copies_into_void as f64 > VOID_COPIES_MIN_PARTICLE_SHARE * c.particles as f64
    {
        let share = c.split_copies_into_void as f64 / c.split_copies as f64;
        out.push(
            Finding::new("split_copies_cross_voids", Severity::Info, None)
                .message(format!(
                    "{:.0}% of split copies reached a void before their first collision. The \
                     copies of a split start at one point heading one way and part only where \
                     each collides, so these crossed the void together, scoring alike there: \
                     across it they cost the tracking of {} particles for the variance of \
                     fewer. The tallies are unbiased.",
                    100.0 * share,
                    c.split_copies_into_void,
                ))
                .suggest(
                    "Nothing to change if the figure of merit is good. If it is poor, the \
                     windows split particles at the edge of a void heading into it (the wall \
                     of a duct, a shield facing the gap to a detector): compare a lower \
                     max_split, or windows that do not fall across that edge.",
                )
                .value("share", share),
        );
    }
    for cov in coverage.iter().filter(|c| !c.short_on.is_empty()) {
        out.push(
            Finding::new("mesh_short_of_geometry", Severity::Info, Some(cov.particle))
                .message(format!(
                    "the {} window mesh covers {:.1}% of the geometry's bounding box and stops \
                     short on {}; particles outside it run analog.",
                    kind(cov.particle),
                    100.0 * cov.fraction,
                    cov.short_on.join(", ")
                ))
                .suggest("Extend the window mesh over the whole geometry, unless that part needs no windows.")
                .value("fraction", cov.fraction),
        );
    }
    for &ww in windows {
        if let Some(m) = map_for(ww.particle) {
            out.extend(check_map(ww, m));
        }
    }
    out
}

/// A window bin's roulette survivors are a lottery for a tally when their
/// share of its second moment is at least this many times their share of its
/// mean: their scores are that much more variable than the tally's.
pub const LOTTERY_RATIO: f64 = 5.0;
/// The share of a tally's second moment such bins must carry, together,
/// before a run reports them; at [`LOTTERY_WARN_SHARE`] it warns.
pub const LOTTERY_SHARE: f64 = 0.25;
/// See [`LOTTERY_SHARE`].
pub const LOTTERY_WARN_SHARE: f64 = 0.5;

/// Where a run's tallies drew their large scores (see
/// [`yamc_tallies::origins`]): per tally, the window bins whose roulette
/// survivors carry far more of its second moment than of its mean, when
/// together they carry at least [`LOTTERY_SHARE`] of it. `windows` in the
/// order the run numbered the origins in; `labels` name the tallies.
pub fn check_score_origins(
    origins: &yamc_tallies::origins::OriginTally,
    windows: &[&WeightWindowBounds],
    labels: &[String],
) -> Vec<Finding> {
    let mut out = Vec::new();
    // Where each window's bins start among the origins.
    let mut starts = Vec::with_capacity(windows.len());
    let mut next = 0usize;
    for w in windows {
        starts.push(next);
        next += w.n_groups() * w.num_voxels();
    }
    let window_of = |origin: u32| -> Option<(usize, usize)> {
        let o = origin as usize;
        let i = starts.iter().rposition(|&s| s <= o)?;
        let local = o - starts[i];
        (local < windows[i].n_groups() * windows[i].num_voxels()).then_some((i, local))
    };
    for (t, by_origin) in origins.by_tally.iter().enumerate() {
        let m1: f64 = by_origin.values().map(|v| v[0]).sum();
        let m2: f64 = by_origin.values().map(|v| v[1]).sum();
        if m1 <= 0.0 || m2 <= 0.0 {
            continue;
        }
        let unrouletted = by_origin
            .get(&yamc_tallies::origins::NO_ORIGIN)
            .map_or(0.0, |v| v[1] / m2);
        // The lottery bins, per window: (local bin, share of the second
        // moment, share of the mean).
        let mut per_window: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); windows.len()];
        for (&origin, &[a, b]) in by_origin {
            let Some((w, local)) = window_of(origin) else {
                continue;
            };
            let (share2, share1) = (b / m2, a / m1);
            if share2 > 0.0 && share2 >= LOTTERY_RATIO * share1.max(0.0) {
                per_window[w].push((local, share2, share1));
            }
        }
        let share2: f64 = per_window.iter().flatten().map(|x| x.1).sum();
        if share2 < LOTTERY_SHARE {
            continue;
        }
        let share1: f64 = per_window.iter().flatten().map(|x| x.2).sum();
        let n_bins: usize = per_window.iter().map(Vec::len).sum();
        // The window carrying most of it names the finding and lists its bins.
        let Some(main) = (0..windows.len()).max_by(|&a, &b| {
            let s = |w: usize| per_window[w].iter().map(|x| x.1).sum::<f64>();
            s(a).total_cmp(&s(b))
        }) else {
            continue;
        };
        let ww = windows[main];
        let k = kind(ww.particle);
        let label = labels
            .get(t)
            .cloned()
            .unwrap_or_else(|| format!("tally {t}"));
        let (worst, worst_share, _) = per_window[main]
            .iter()
            .copied()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0, 0.0));
        let nv = ww.num_voxels();
        let (group, voxel) = (worst / nv, worst % nv);
        let shape = ww.mesh.shape();
        let (ll, width) = (ww.mesh.lower_left(), ww.mesh.width());
        let ijk = [
            voxel % shape[0],
            (voxel / shape[0]) % shape[1],
            voxel / (shape[0] * shape[1]),
        ];
        let centre: [f64; 3] = std::array::from_fn(|a| ll[a] + (ijk[a] as f64 + 0.5) * width[a]);
        let energy = match &ww.energy_bins {
            Some(e) if e.len() > group + 1 => {
                format!(", between {:.3e} and {:.3e} eV", e[group], e[group + 1])
            }
            _ => String::new(),
        };
        let others = if per_window.iter().filter(|v| !v.is_empty()).count() > 1 {
            format!(
                " ({:.0}% from these {k} bins, the rest from the other windows'),",
                100.0 * per_window[main].iter().map(|x| x.1).sum::<f64>()
            )
        } else {
            ",".to_string()
        };
        let severity = if share2 >= LOTTERY_WARN_SHARE {
            Severity::Warning
        } else {
            Severity::Info
        };
        let mut f = Finding::new(
            "scores_from_roulette_survivors",
            severity,
            Some(ww.particle),
        )
        .message(format!(
            "tally {label:?}: {:.0}% of its second moment (which sets its error) came from \
                 particles whose weight roulette last raised in {n_bins} window bins{others} \
                 though they made only {:.1}% of its mean. Roulette gives a survivor the \
                 window's weight: right on average there, but far too heavy for the few that go \
                 on to score, so the tally is a lottery drawn there. The worst bin, with {:.0}%, \
                 is the {k} window around ({:.1}, {:.1}, {:.1}) cm{energy}.",
            100.0 * share2,
            100.0 * share1,
            100.0 * worst_share,
            centre[0],
            centre[1],
            centre[2],
        ))
        .suggest(match ww.lobe(worst) {
            Some(lobe) => format!(
                "The particles there that go on to score are worth far more than the rest, \
                 and the windows cannot tell them apart, though that bin's windows depend on \
                 direction (a lobe of concentration {:.0} toward ({:.2}, {:.2}, {:.2})). A \
                 longer generation sharpens the lobe; if the particles differ by where they \
                 are or their energy, a finer window mesh or more energy groups there \
                 separates them. Until then, run longer and do not trust the tally's error \
                 until its checks pass.",
                lobe.concentration, lobe.mean[0], lobe.mean[1], lobe.mean[2],
            ),
            None => "The particles there that go on to score are worth far more than the \
                 rest, and the windows cannot tell them apart. If they differ by where they \
                 are or their energy, a finer window mesh or more energy groups there \
                 separates them. If by where they head (the mouth of a duct, a streaming \
                 path), windows generated from the tallies' importances learn it: the bin \
                 gets a direction lobe once enough scores credit it, so a longer generation \
                 gives one. Until then, run longer and do not trust the tally's error until \
                 its checks pass."
                .to_string(),
        })
        .value("second_moment_share", share2)
        .value("mean_share", share1)
        .value("bins", n_bins as f64)
        .value("unrouletted_share", unrouletted)
        .value("worst_bin_share", worst_share)
        .bins_by(per_window[main].iter().map(|x| (x.0, x.1)).collect());
        f.tally = Some(label);
        out.push(f);
    }
    out
}

/// Per-voxel findings from one window's map.
fn check_map(ww: &WeightWindowBounds, m: &WeightWindowMap) -> Vec<Finding> {
    let mut out = Vec::new();
    let k = kind(ww.particle);
    let one_split = (ww.max_split as f64).ln();
    let above = m.mean_log_distance(Side::Above);
    let below = m.mean_log_distance(Side::Below);
    let n_above = m.field("above_window").unwrap_or(&[]);
    let n_below = m.field("below_window").unwrap_or(&[]);
    let checks = m.field("checks").unwrap_or(&[]);
    let total_checks: u64 = checks.iter().sum();

    // Heavy particles crossing voxels with no check: through a duct or void,
    // what collision checks cannot see.
    let unchecked = m.field("unchecked_heavy_crossings").unwrap_or(&[]);
    let passed: Vec<(usize, f64)> = unchecked
        .iter()
        .zip(checks)
        .enumerate()
        .filter(|&(_, (&u, &c))| u >= MIN_MAP_CHECKS && u > c / 10)
        .map(|(b, (&u, _))| (b, u as f64))
        .collect();
    if !passed.is_empty() {
        let total: u64 = passed.iter().map(|(b, _)| unchecked[*b]).sum();
        let unseen = passed
            .iter()
            .filter(|(b, _)| unchecked[*b] > checks[*b])
            .count();
        let severity = if unseen > 0 {
            Severity::Warning
        } else {
            Severity::Info
        };
        out.push(
            Finding::new("unchecked_heavy_crossings", severity, Some(ww.particle))
                .message(format!(
                    "{k} particles crossed into {} window bins {total} times more than \
                     max_split={} times above the window with no check there, in {unseen} of \
                     them more often than any check was made: they cross several voxels between \
                     collisions (a duct, a void, thin material) and arrive far too heavy. What \
                     lies beyond is under-sampled: a few heavy particles carry it, and a run can \
                     read low with a small error.",
                    passed.len(),
                    ww.max_split
                ))
                .suggest(
                    "Check the windows as particles enter voxels, under surface tracking: leave \
                     checks unset (collision and entry) or include \"entry\", with a \
                     crossing_factor no larger than max_split.",
                )
                .value("bins", passed.len() as f64)
                .value("crossings", total as f64)
                .value("bins_with_more_crossings_than_checks", unseen as f64)
                .bins_by(passed),
        );
    }

    // Too heavy: particles arrive more e-folds above the window than one
    // split corrects, plus a margin.
    let heavy: Vec<(usize, f64)> = above
        .iter()
        .zip(n_above)
        .enumerate()
        .filter(|&(_, (&a, &n))| n >= MIN_MAP_CHECKS && a > one_split + HEAVY_MARGIN_EFOLDS)
        .map(|(b, (&a, _))| (b, a))
        .collect();
    if !heavy.is_empty() {
        let worst = heavy.iter().map(|h| h.1).fold(0.0, f64::max);
        let heavy_checks: u64 = heavy.iter().map(|(b, _)| checks[*b]).sum();
        let share = heavy_checks as f64 / total_checks.max(1) as f64;
        let severity = if share > 0.01 {
            Severity::Warning
        } else {
            Severity::Info
        };
        out.push(
            Finding::new("arrive_too_heavy", severity, Some(ww.particle))
                .message(format!(
                    "in {} {k} window bins (with {:.1}% of the checks) particles arrive on \
                     average more than {:.1} e-folds above their window, up to {worst:.1} \
                     ({:.3e}-fold): more than one split corrects. The windows fall faster than \
                     particles can follow there, or particles cross several voxels between \
                     collisions.",
                    heavy.len(),
                    100.0 * share,
                    one_split + HEAVY_MARGIN_EFOLDS,
                    worst.exp()
                ))
                .suggest(
                    "A finer window mesh there, smoother windows, or (for streaming paths) \
                     checks as particles cross voxels: entry checks (the default under surface \
                     tracking) with a lower crossing_factor, or exit checks too. Where windows \
                     fall through a thick shield faster than one split can follow, a larger \
                     max_split (100) lets each check correct more; it can cost elsewhere, so \
                     compare runs.",
                )
                .value("bins", heavy.len() as f64)
                .value("check_share", share)
                .value("worst_efolds", worst)
                .bins_by(heavy),
        );
    }

    // Split on the way in, rouletted on the way back: particles arrive far
    // below their window.
    let light: Vec<(usize, f64)> = below
        .iter()
        .zip(n_below)
        .enumerate()
        .filter(|&(_, (&d, &n))| n >= MIN_MAP_CHECKS && d > one_split + HEAVY_MARGIN_EFOLDS)
        .map(|(b, (&d, _))| (b, d))
        .collect();
    if !light.is_empty() {
        let worst = light.iter().map(|l| l.1).fold(0.0, f64::max);
        let kills: u64 = m.field("roulette_kills").unwrap_or(&[]).iter().sum();
        let copies: u64 = m.field("split_copies").unwrap_or(&[]).iter().sum();
        out.push(
            Finding::new("arrive_too_light", Severity::Info, Some(ww.particle))
                .message(format!(
                    "in {} {k} window bins particles arrive on average more than {:.1} e-folds \
                     below their window, up to {worst:.1}, typically scattering back from deeper \
                     voxels with lighter windows. The run rouletted {kills} particles and split \
                     off {copies} copies.",
                    light.len(),
                    one_split + HEAVY_MARGIN_EFOLDS,
                ))
                .suggest(
                    "Expected behind a steep window gradient. If it costs much (many kills \
                     against copies), the windows fall faster than the flux.",
                )
                .value("bins", light.len() as f64)
                .value("worst_efolds", worst)
                .value("roulette_kills", kills as f64)
                .value("split_copies", copies as f64)
                .bins_by(light),
        );
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use yamc_tallies::RegularRectangularMesh;

    fn window(lower: Vec<f64>, groups: Option<Vec<f64>>) -> WeightWindowBounds {
        let n = lower.len() / groups.as_ref().map_or(1, |g| g.len() - 1);
        WeightWindowBounds {
            mesh: RegularRectangularMesh::new([0.0; 3], [n as f64, 1.0, 1.0], [n, 1, 1]),
            particle: ParticleType::Neutron,
            energy_bins: groups,
            upper_bounds: lower.iter().map(|l| l * 5.0).collect(),
            lower_bounds: lower,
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

    fn codes(f: &[Finding]) -> Vec<&str> {
        f.iter().map(|f| f.code.as_str()).collect()
    }

    #[test]
    fn heavy_arrivals_are_warnings_when_a_tally_is_undersampled() {
        let run = vec![
            Finding::new(
                "arrive_too_heavy",
                Severity::Info,
                Some(ParticleType::Neutron),
            ),
            Finding::new("unchecked_heavy_crossings", Severity::Info, None),
            Finding::new("arrive_too_light", Severity::Info, None),
        ];
        let undersampled = vec![Finding::new("tally_undersampled", Severity::Warning, None)];
        let severities = |f: &[Finding]| f.iter().map(|f| f.severity).collect::<Vec<_>>();

        // Without an under-sampled tally the run's findings pass unchanged.
        let quiet = with_tallies(&run, &[]);
        assert_eq!(quiet, run);

        let both = with_tallies(&run, &undersampled);
        assert_eq!(
            codes(&both),
            [
                "arrive_too_heavy",
                "unchecked_heavy_crossings",
                "arrive_too_light",
                "tally_undersampled"
            ]
        );
        use Severity::{Info, Warning};
        assert_eq!(severities(&both), [Warning, Warning, Info, Warning]);
        assert!(both[0].message.contains("tally_undersampled"));
        assert!(!both[2].message.contains("tally_undersampled"));
    }

    /// A steel ball in a void sphere, under a 8x8x8 box of 5 cm window voxels
    /// that has windows only near the ball: the bins in the void and in the
    /// box's corners outside the geometry need none, so with the geometry the
    /// check is silent, and a bin in the steel without a window is reported
    /// out of the voxels that hold material alone.
    #[test]
    fn bins_without_material_need_no_window() {
        use crate::geo::{BoundaryType, HalfspaceType, Region, Surface};
        use crate::geometry::cell::Cell;
        use crate::geometry::Geometry;
        use std::collections::HashMap;
        use std::sync::Arc;
        let sphere = |r: f64, id: usize, b: Option<BoundaryType>| {
            Arc::new(Surface::sphere(0.0, 0.0, 0.0, r, Some(id), b))
        };
        let (inner, outer) = (
            sphere(10.0, 1, None),
            sphere(20.0, 2, Some(BoundaryType::Vacuum)),
        );
        let steel = yamc_materials::material::Material::new(
            HashMap::from([("Fe56".into(), 1.0)]),
            "atom",
            "g/cm3",
            Some(7.87),
        )
        .unwrap();
        let cells = vec![
            Cell::new(
                Some(1),
                Region::new_from_halfspace(HalfspaceType::Below(inner.clone())),
                None,
                Some(0),
            ),
            Cell::new(
                Some(2),
                Region::new_from_halfspace(HalfspaceType::Above(inner))
                    .intersection(&Region::new_from_halfspace(HalfspaceType::Below(outer))),
                None,
                None,
            ),
        ];
        let geometry = GeometryKind::Csg(Geometry::new(cells, vec![Arc::new(steel)]).unwrap());
        let mut ww = window(vec![1.0; 512], None);
        ww.mesh = RegularRectangularMesh::new([-20.0; 3], [20.0; 3], [8, 8, 8]);
        let centre = |v: usize| [v % 8, (v / 8) % 8, v / 64].map(|i| -17.5 + 5.0 * i as f64);
        for (v, l) in ww.lower_bounds.iter_mut().enumerate() {
            if centre(v).iter().map(|c| c * c).sum::<f64>().sqrt() > 15.0 {
                *l = -1.0;
            }
        }
        let held = material_voxels(&ww, &geometry);
        assert!(held
            .iter()
            .enumerate()
            .all(|(v, &h)| !h || ww.lower_bounds[v] > 0.0));
        assert!(held.iter().filter(|&&h| h).count() < 512 / 4);
        // Without the geometry most of the box looks unwindowed.
        assert_eq!(
            codes(&check_windows(&[&ww], &[], None)),
            ["missing_windows"]
        );
        assert!(check_windows(&[&ww], &[], Some(&geometry)).is_empty());
        // A voxel of steel without a window is counted against the steel alone.
        let steel_voxel = (0..512).find(|&v| held[v]).unwrap();
        ww.lower_bounds[steel_voxel] = -1.0;
        let f = check_windows(&[&ww], &[], Some(&geometry));
        assert_eq!(codes(&f), ["missing_windows"]);
        assert!(
            f[0].message.contains("bins in material"),
            "{}",
            f[0].message
        );
        let share = 1.0 / held.iter().filter(|&&h| h).count() as f64;
        assert!((f[0].values["share"] - share).abs() < 1e-12);
    }

    #[test]
    fn a_tally_drawn_from_a_few_roulette_survivors_is_named_with_the_bin() {
        use yamc_tallies::origins::{OriginTally, NO_ORIGIN};
        // Two windows of four bins each: the photon's bins are origins 4..8.
        let neutron = window(vec![1.0; 4], None);
        let mut photon = window(vec![1.0; 4], None);
        photon.particle = ParticleType::Photon;
        let labels = ["detector".to_string(), "flux".to_string()];
        let mut origins = OriginTally::new(2);
        // Tally 0: the unrouletted tracks make 90% of the mean and 20% of the
        // second moment; photon bin 2 (origin 6) 5% and 70%: a lottery.
        // Neutron bin 1 5% and 10%, not one.
        origins.by_tally[0].insert(NO_ORIGIN, [0.90, 0.20]);
        origins.by_tally[0].insert(6, [0.05, 0.70]);
        origins.by_tally[0].insert(1, [0.05, 0.10]);
        // Tally 1: second moment in proportion to the mean everywhere.
        origins.by_tally[1].insert(NO_ORIGIN, [0.5, 0.5]);
        origins.by_tally[1].insert(6, [0.5, 0.5]);
        let f = check_score_origins(&origins, &[&neutron, &photon], &labels);
        assert_eq!(codes(&f), ["scores_from_roulette_survivors"]);
        let f = &f[0];
        assert_eq!(f.severity, Severity::Warning);
        assert_eq!(f.particle, Some(ParticleType::Photon));
        assert_eq!(f.tally.as_deref(), Some("detector"));
        assert_eq!(f.bins, [2]);
        assert!((f.values["second_moment_share"] - 0.70).abs() < 1e-12);
        assert!((f.values["mean_share"] - 0.05).abs() < 1e-12);
        assert!((f.values["unrouletted_share"] - 0.20).abs() < 1e-12);
        // The worst bin's centre: voxel 2 of a 4 cm row of 1 cm voxels.
        assert!(f.message.contains("(2.5, 0.5, 0.5) cm"), "{}", f.message);
        // Without a lobe in the bin it says how to get one; with one, it
        // names it.
        assert!(
            f.suggest.contains("a longer generation gives one"),
            "{}",
            f.suggest
        );
        let mut lobes = vec![None; 4];
        lobes[2] = Some(crate::variance_reduction::DirectionLobe {
            mean: [1.0, 0.0, 0.0],
            concentration: 40.0,
            scale: 1.5,
            share: 0.5,
        });
        photon.direction_lobes = Some(lobes);
        let f = check_score_origins(&origins, &[&neutron, &photon], &labels);
        assert!(
            f[0].suggest
                .contains("a lobe of concentration 40 toward (1.00, 0.00, 0.00)"),
            "{}",
            f[0].suggest
        );
        photon.direction_lobes = None;
        // Below a quarter of the second moment it is not reported, and below
        // a half it is only information.
        origins.by_tally[0].insert(6, [0.05, 0.20]);
        origins.by_tally[0].insert(NO_ORIGIN, [0.90, 0.70]);
        assert!(check_score_origins(&origins, &[&neutron, &photon], &labels).is_empty());
        origins.by_tally[0].insert(6, [0.05, 0.40]);
        origins.by_tally[0].insert(NO_ORIGIN, [0.90, 0.50]);
        let f = check_score_origins(&origins, &[&neutron, &photon], &labels);
        assert_eq!(f[0].severity, Severity::Info);
    }

    #[test]
    fn bins_by_lists_the_worst_distinct_bins_as_a_full_sort_would() {
        // Several thousand scores over fewer bins, with ties and repeats; the
        // worst bins fill MAX_BINS only after the duplicates are dropped.
        let mut rng = 0x2545_f491_4f6c_dd1du64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        for (n, bins) in [(10, 5), (5000, 1500), (40_000, 3000), (40_000, 900)] {
            let scored: Vec<(usize, f64)> = (0..n)
                .map(|_| ((next() % bins) as usize, (next() % 50) as f64))
                .collect();
            let mut full = scored.clone();
            full.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            let mut seen = std::collections::HashSet::new();
            let want: Vec<usize> = full
                .iter()
                .map(|&(b, _)| b)
                .filter(|&b| seen.insert(b))
                .take(MAX_BINS)
                .collect();
            let got = Finding::new("x", Severity::Info, None).bins_by(scored).bins;
            assert_eq!(got, want, "{n} scores over {bins} bins");
        }
    }

    #[test]
    fn steep_neighbours_names_the_lower_voxel() {
        let ww = window(vec![1.0, 0.5, 0.001, 0.0005], None);
        let f = check_windows(&[&ww], &[], None);
        assert_eq!(codes(&f), ["steep_neighbours"]);
        assert_eq!(f[0].bins, [2]);
        assert!((f[0].values["worst_ratio"] - 500.0).abs() < 1e-9);
        assert_eq!(f[0].severity, Severity::Info);
    }

    #[test]
    fn steep_groups_and_missing_windows() {
        // Two voxels, two groups; voxel 1 of group 1 has no window.
        let ww = window(vec![1.0, 0.5, 1e-3, -1.0], Some(vec![1.0, 10.0, 100.0]));
        let f = check_windows(&[&ww], &[], None);
        assert_eq!(codes(&f), ["steep_groups", "missing_windows"]);
        assert_eq!(f[0].bins, [2]);
        assert_eq!(f[1].bins, [3]);
        assert!((f[1].values["share"] - 0.25).abs() < 1e-12);
        assert!(f[1].message.contains("by group: 0%, 50%"));
        assert_eq!(f[1].severity, Severity::Warning);
    }

    #[test]
    fn source_weight_far_from_the_windows() {
        let ww = window(vec![1e-3, 1e-3], None);
        let births: Vec<Particle> = (0..10)
            .map(|_| Particle::new([0.5, 0.5, 0.5], [1.0, 0.0, 0.0], 1e6))
            .collect();
        let f = check_windows(&[&ww], &births, None);
        assert_eq!(codes(&f), ["windows_below_source_weight"]);
        assert_eq!(f[0].bins, [0]);
        assert!((f[0].values["factor"] - 200.0).abs() < 1e-9);
    }

    #[test]
    fn run_totals_give_findings() {
        let counts = WeightWindowCounts {
            histories: 100,
            histories_at_split_budget: 10,
            split_budget: 10_000,
            split_events: 100,
            splits_capped_at_max_split: 50,
            checks: 80,
            no_window: 20,
            ..Default::default()
        };
        let f = check_run(&counts, &[], &[], &[]);
        assert_eq!(
            codes(&f),
            ["split_budget", "no_window_collisions", "splits_capped"]
        );
        assert!(f[0].suggest.contains("weight_window_maps=True"));
        let quiet = WeightWindowCounts {
            histories: 100,
            checks: 10,
            ..Default::default()
        };
        assert!(check_run(&quiet, &[], &[], &[]).is_empty());
    }

    #[test]
    fn split_copies_crossing_voids_together_are_reported() {
        let counts = |into_void| WeightWindowCounts {
            histories: 100,
            particles: 1_000,
            checks: 500,
            split_events: 100,
            split_copies: 400,
            split_copies_into_void: into_void,
            ..Default::default()
        };
        let f = check_run(&counts(200), &[], &[], &[]);
        assert_eq!(codes(&f), ["split_copies_cross_voids"]);
        assert_eq!(f[0].severity, Severity::Info);
        assert!((f[0].values["share"] - 0.5).abs() < 1e-12);
        // A quarter of the copies or fewer, or too few to matter to the run,
        // say nothing.
        assert!(check_run(&counts(100), &[], &[], &[]).is_empty());
        let few = WeightWindowCounts {
            particles: 100_000,
            ..counts(200)
        };
        assert!(check_run(&few, &[], &[], &[]).is_empty());
    }

    #[test]
    fn unchecked_heavy_crossings_name_the_voxels_collisions_miss() {
        use crate::ww_maps::{MapField, WeightWindowMapAccumulator};
        let ww = window(vec![1.0, 0.1], None);
        let acc = WeightWindowMapAccumulator::new(&ww);
        // Voxel 1: 50 heavy crossings and 3 checks, a void; voxel 0: 50
        // crossings but 1,000 checks, material where collisions catch them.
        acc.add(MapField::UncheckedHeavyCrossings, 1, 50);
        acc.add(MapField::Checks, 1, 3);
        acc.add(MapField::UncheckedHeavyCrossings, 0, 50);
        acc.add(MapField::Checks, 0, 1000);
        let f = check_run(
            &WeightWindowCounts::default(),
            &[],
            &[&ww],
            &[acc.snapshot(&ww)],
        );
        assert_eq!(codes(&f), ["unchecked_heavy_crossings"]);
        assert_eq!(f[0].bins, [1]);
        assert_eq!(f[0].severity, Severity::Warning);
        assert!(f[0].suggest.contains("entry"));
    }

    #[test]
    fn maps_locate_heavy_and_light_arrivals() {
        use crate::ww_maps::{MapField, WeightWindowMapAccumulator};
        let ww = window(vec![1.0, 0.1], None);
        let acc = WeightWindowMapAccumulator::new(&ww);
        for _ in 0..30 {
            acc.add(MapField::Checks, 1, 1);
            acc.add(MapField::AboveWindow, 1, 1);
            acc.add_log_distance(1, Side::Above, 5.0);
            acc.add(MapField::Checks, 0, 1);
            acc.add(MapField::BelowWindow, 0, 1);
            acc.add_log_distance(0, Side::Below, 6.0);
        }
        let map = acc.snapshot(&ww);
        let f = check_run(&WeightWindowCounts::default(), &[], &[&ww], &[map]);
        assert_eq!(codes(&f), ["arrive_too_heavy", "arrive_too_light"]);
        assert_eq!(f[0].bins, [1]);
        assert_eq!(f[1].bins, [0]);
        assert!((f[0].values["worst_efolds"] - 5.0).abs() < 1e-6);
    }

    #[test]
    fn a_run_that_disagrees_with_its_generation_is_named() {
        let est = |tally: &str, mean: Vec<f64>, standard_deviation: Vec<f64>| TallyEstimate {
            tally: tally.to_string(),
            mean,
            standard_deviation,
            n_histories: 10_000,
        };
        // Bin 0 agrees, bin 1 sits 10 errors below, bin 2 the generation
        // barely resolved (50%), bin 3 the run never scored.
        let generation = [est(
            "detector",
            vec![1.0, 1.0, 1.0, 1.0],
            vec![0.01, 0.01, 0.5, 0.01],
        )];
        let run = [est(
            "detector",
            vec![1.02, 0.9, 0.1, 0.0],
            vec![0.01, 0.0071, 0.01, 0.0],
        )];
        let f = check_generation_agreement(&run, &generation);
        assert_eq!(codes(&f), ["tally_disagrees_with_generation"]);
        assert_eq!(f[0].tally.as_deref(), Some("detector"));
        assert_eq!(f[0].bins, [3, 1]);
        assert_eq!(f[0].values["bins_compared"], 3.0);
        assert_eq!(f[0].values["bins_run_lower"], 2.0);
        assert!((f[0].values["worst_standard_errors"] + 100.0).abs() < 1e-9);
        assert!(!f[0].message.contains("  ") && !f[0].suggest.contains("  "));
        // The same estimates agree; another tally, or another binning, is
        // not compared.
        assert!(check_generation_agreement(&generation, &generation).is_empty());
        let other = [est("other", vec![0.0; 4], vec![0.0; 4])];
        assert!(check_generation_agreement(&other, &generation).is_empty());
        let rebinned = [est("detector", vec![0.0; 2], vec![0.0; 2])];
        assert!(check_generation_agreement(&rebinned, &generation).is_empty());
        // Pooling weighs each run by its histories.
        let mut a = est("detector", vec![1.0], vec![0.1]);
        let mut b = est("detector", vec![2.0], vec![0.1]);
        a.n_histories = 100;
        b.n_histories = 300;
        let p = TallyEstimate::pooled(&a, &b).unwrap();
        assert!((p.mean[0] - 1.75).abs() < 1e-12);
        assert!(
            (p.standard_deviation[0] - (10.0f64 * 10.0 + 30.0 * 30.0).sqrt() / 400.0).abs() < 1e-12
        );
        assert_eq!(p.n_histories, 400);
    }

    #[test]
    fn a_run_too_short_to_resolve_a_bin_is_not_compared_on_it() {
        // The generation resolved the bin to 1% over a million histories: a
        // history's score spreads 10 times its mean, so a run reaches 20%
        // from 2,500 histories on.
        let generation = [TallyEstimate {
            tally: "detector".to_string(),
            mean: vec![1.0],
            standard_deviation: vec![0.01],
            n_histories: 1_000_000,
        }];
        // In which no history scored: zero with no error.
        let run_of = |n_histories| {
            [TallyEstimate {
                tally: "detector".to_string(),
                mean: vec![0.0],
                standard_deviation: vec![0.0],
                n_histories,
            }]
        };
        assert!(check_generation_agreement(&run_of(200), &generation).is_empty());
        assert!(check_generation_agreement(&run_of(2_000), &generation).is_empty());
        let f = check_generation_agreement(&run_of(3_000), &generation);
        assert_eq!(codes(&f), ["tally_disagrees_with_generation"]);
        assert_eq!(f[0].values["bins_compared"], 1.0);
    }

    #[test]
    fn particles_the_windows_leave_analog_are_named() {
        let ww = window(vec![1.0, 0.1], None);
        let f = particles_without_windows(&[&ww], &[ParticleType::Neutron, ParticleType::Photon]);
        assert_eq!(codes(&f), ["particles_without_windows"]);
        assert_eq!(f[0].particle, Some(ParticleType::Photon));
        assert_eq!(f[0].severity, Severity::Info);
        assert!(!f[0].message.contains("  ") && !f[0].suggest.contains("  "));
        assert!(particles_without_windows(&[&ww], &[ParticleType::Neutron]).is_empty());
        assert!(particles_without_windows(&[], &[ParticleType::Photon]).is_empty());
    }

    #[test]
    fn unreached_tallies_get_the_remedy_that_lengthens_their_pass() {
        let pass = |stop: crate::model::StopReason| crate::model::DeGVRPass {
            n_histories: 1000,
            stop_reason: stop,
            transport_secs: 1.0,
            bin_relative_error: Vec::new(),
            weight_window_counts: None,
        };
        let report = |stop, probe: Option<[usize; 3]>| {
            let mut r = break_even_report((&[1.0], &[0.01]), 1.0, None, 1.0);
            r.importance = Some(pass(stop));
            r.mesh = Some(crate::model::WindowMeshAdaptation {
                probe_shape: probe,
                probe_seconds: if probe.is_some() { 4.0 } else { 0.0 },
                gradient: None,
                widths: [5.0; 3],
                probe_guided: probe.is_some(),
            });
            r
        };
        use crate::model::StopReason::{MaxRuntime, TotalParticles};
        let particles = unreached_suggestion(&report(TotalParticles, Some([21, 21, 19])));
        assert!(particles.starts_with("Generate with more total_particles="));
        let automatic = unreached_suggestion(&report(MaxRuntime, Some([21, 21, 19])));
        assert!(automatic.contains("does not lengthen") && automatic.contains("total_particles="));
        let given = unreached_suggestion(&report(MaxRuntime, None));
        assert!(given.starts_with("Generate with a smaller relative_error="));
        for s in [particles, automatic, given] {
            assert!(!s.contains("  "), "{s}");
        }
    }

    /// A generation's report with only what [`analog_break_even`] reads: the
    /// estimate of one tally `t` by a pilot under the windows over `secs_w`
    /// seconds, and by an analog one over `secs_a`, after a `secs_g`
    /// generation.
    fn break_even_report(
        windowed: (&[f64], &[f64]),
        secs_w: f64,
        analog: Option<(&[f64], &[f64], f64)>,
        secs_g: f64,
    ) -> crate::model::DeGVRReport {
        let run = |mean: &[f64], sd: &[f64], secs: f64| crate::model::PilotRun {
            n_histories: 1000,
            transport_secs: secs,
            tally_estimates: vec![TallyEstimate {
                tally: "t".to_string(),
                mean: mean.to_vec(),
                standard_deviation: sd.to_vec(),
                n_histories: 1000,
            }],
        };
        let pass = crate::model::DeGVRPass {
            n_histories: 1000,
            stop_reason: crate::model::StopReason::TotalParticles,
            transport_secs: 1.0,
            bin_relative_error: Vec::new(),
            weight_window_counts: None,
        };
        let mut report: crate::model::DeGVRReport = serde_json::from_value(serde_json::json!({
            "density_reduction": 4.0,
            "optical_depth": null,
            "fiducial": serde_json::to_value(&pass).unwrap(),
            "asymptotic": serde_json::to_value(&pass).unwrap(),
        }))
        .unwrap();
        report.pilots = analog.map(|(mean, sd, secs_a)| crate::model::GenerationPilots {
            generation_secs: secs_g,
            analog: run(mean, sd, secs_a),
            windowed: run(windowed.0, windowed.1, secs_w),
        });
        report
    }

    /// A density ramp's report whose first generation's importance pass
    /// stopped on `stop` with its tallies at `errors`.
    fn ramp_report(stop: crate::model::StopReason, errors: &[f64]) -> crate::model::DeGVRReport {
        let mut report = break_even_report((&[1.0], &[0.01]), 1.0, None, 1.0);
        let pass = |stop, errors: &[f64]| crate::model::DeGVRPass {
            n_histories: 659_770,
            stop_reason: stop,
            transport_secs: 210.0,
            bin_relative_error: errors.to_vec(),
            weight_window_counts: None,
        };
        report.density_ramp = Some(vec![
            (0.255, pass(stop, errors)),
            (
                0.505,
                pass(crate::model::StopReason::MaxRuntime, &[1.0, 1.0]),
            ),
            (1.0, pass(crate::model::StopReason::MaxRuntime, &[1.0, 1.0])),
        ]);
        report
    }

    #[test]
    fn density_ramp_cut_short_flags_a_first_generation_short_of_its_target() {
        use crate::model::StopReason::{ConvergenceTargets, MaxRuntime, TotalParticles};
        // The tokamak benchmark's 30-minute generation: the first step stopped
        // on time with its worst tally at 0.0356.
        let f = density_ramp_cut_short(
            &ramp_report(MaxRuntime, &[0.0356, 0.02]),
            ParticleType::Neutron,
        )
        .expect("a first generation short of its target");
        assert_eq!(f.code, "density_ramp_cut_short");
        assert_eq!(f.severity, Severity::Warning);
        assert!((f.values["bin_relative_error"] - 0.0356).abs() < 1e-12);
        assert!((f.values["density_factor"] - 0.255).abs() < 1e-12);
        assert!(
            f.message.contains("at 26% of the model's density"),
            "{}",
            f.message
        );
        assert!(
            f.message
                .contains("stopped on max_runtime after 659770 histories"),
            "{}",
            f.message
        );
        assert!(
            f.message
                .contains("relative error of 0.036, short of its target of 0.03"),
            "{}",
            f.message
        );
        // (0.0356 / 0.03)^2 = 1.41.
        assert!(f.suggest.contains("max_runtime="), "{}", f.suggest);
        assert!(
            f.suggest
                .contains("gets a fifth of it, and about 1.4x as long"),
            "{}",
            f.suggest
        );
        assert!(!f.message.contains("  ") && !f.suggest.contains("  "));

        // A history budget: the first generation gets all of it, and an
        // unscored tally leaves no error to scale from.
        let f = density_ramp_cut_short(
            &ramp_report(TotalParticles, &[f64::INFINITY, 0.02]),
            ParticleType::Photon,
        )
        .expect("an unscored first generation");
        assert!(!f.values.contains_key("bin_relative_error"));
        assert!(
            f.message
                .contains("before every tally it credits had scored"),
            "{}",
            f.message
        );
        assert!(
            f.suggest
                .starts_with("Generate with a larger total_particles=: its tallies"),
            "{}",
            f.suggest
        );
        assert!(!f.suggest.contains("fifth"), "{}", f.suggest);
        assert!(!f.message.contains("  ") && !f.suggest.contains("  "));

        // Reached its target, or stopped there on time: nothing to say.
        assert!(density_ramp_cut_short(
            &ramp_report(ConvergenceTargets, &[0.0297]),
            ParticleType::Neutron
        )
        .is_none());
        assert!(density_ramp_cut_short(
            &ramp_report(MaxRuntime, &[0.03, 0.01]),
            ParticleType::Neutron
        )
        .is_none());
        // No ramp.
        let plain = break_even_report((&[1.0], &[0.01]), 1.0, None, 1.0);
        assert!(density_ramp_cut_short(&plain, ParticleType::Neutron).is_none());
    }

    #[test]
    fn analog_break_even_flags_windows_that_pay_off_only_for_fine_targets() {
        // Windows at 1% in 10 s converge at 1e4 / 10 = 1000 per second, analog
        // at 2% in 5 s at 2500 / 5 = 500: a 2x gain, which pays for a 100 s
        // generation only below sqrt((1/500 - 1/1000) / 100) = 0.316%.
        let r = break_even_report((&[1.0], &[0.01]), 10.0, Some((&[1.0], &[0.02], 5.0)), 100.0);
        let f = analog_break_even(&r);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].code, "analog_break_even");
        assert_eq!(f[0].severity, Severity::Warning);
        assert_eq!(f[0].tally.as_deref(), Some("t"));
        assert!((f[0].values["break_even_error"] - 1e-5_f64.sqrt()).abs() < 1e-12);
        assert!((f[0].values["gain"] - 2.0).abs() < 1e-12);
        assert!(
            f[0].message.contains("below 0.32% relative error"),
            "{}",
            f[0].message
        );
        // An analog run reaches 1% in 1 / (500 x 1e-4) = 20 s.
        assert!(
            f[0].message.contains("generation (100 s)"),
            "{}",
            f[0].message
        );
        assert!(f[0].message.contains("in about 20.0 s"), "{}", f[0].message);
        assert!(!f[0].message.contains("  ") && !f[0].suggest.contains("  "));
        // A 1 s generation pays off down to 3.2%: nothing to say.
        let r = break_even_report((&[1.0], &[0.01]), 10.0, Some((&[1.0], &[0.02], 5.0)), 1.0);
        assert!(analog_break_even(&r).is_empty());
    }

    #[test]
    fn analog_break_even_flags_windows_no_faster_than_analog() {
        let r = break_even_report((&[1.0], &[0.03]), 10.0, Some((&[1.0], &[0.02], 5.0)), 1.0);
        let f = analog_break_even(&r);
        assert_eq!(f.len(), 1);
        assert!(!f[0].values.contains_key("break_even_error"));
        assert!(f[0].message.contains("never pay"), "{}", f[0].message);
        assert!(
            f[0].message.contains("generation (1.00 s)"),
            "{}",
            f[0].message
        );
        assert!(
            f[0].suggest.contains("slower than analog"),
            "{}",
            f[0].suggest
        );
    }

    #[test]
    fn analog_break_even_waits_on_the_slowest_bin() {
        // The second bin is the one a run waits on: there analog is 100x slower
        // than the windows, and they pay off.
        let r = break_even_report(
            (&[1.0, 1.0], &[0.01, 0.01]),
            10.0,
            Some((&[1.0, 1.0], &[0.01, 0.1], 10.0)),
            100.0,
        );
        assert!(analog_break_even(&r).is_empty());
    }

    #[test]
    fn analog_break_even_trusts_only_an_analog_run_that_scored() {
        // A bin the windows scored and analog did not, an analog bin above
        // 30%, and no pilots at all: the windows are needed, or there is
        // nothing to weigh them against.
        let missed = break_even_report(
            (&[1.0, 1.0], &[0.01, 0.01]),
            10.0,
            Some((&[1.0, 0.0], &[0.01, 0.0], 5.0)),
            100.0,
        );
        assert!(analog_break_even(&missed).is_empty());
        let noisy = break_even_report((&[1.0], &[0.5]), 10.0, Some((&[1.0], &[0.4], 5.0)), 100.0);
        assert!(analog_break_even(&noisy).is_empty());
        let none = break_even_report((&[1.0], &[0.01]), 10.0, None, 100.0);
        assert!(analog_break_even(&none).is_empty());
    }
}
