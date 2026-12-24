//! Variance-reduction runtime parameters for the neutron transport kernel:
//! survival biasing (implicit capture and the weight-cutoff roulette) and
//! mesh weight windows checked at collisions and crossings, in one `f64` buffer so the
//! kernel's storage-descriptor budget carries both in one binding.
//!
//! Each technique has a gate flag, so with both off the kernel takes the
//! analog branches with the same random-number schedule as before either
//! existed. With survival biasing on, the kernel never terminates on
//! capture: at every collision the scatter/fission selection is
//! renormalised over the scatter+fission mass and the weight is multiplied by
//! `(sigma_e + sigma_i + sigma_f) / sigma_t`, the GPU twin of the CPU's
//! `weight *= xs.scatter / xs.total`, and a particle below `weight_cutoff`
//! after a collision plays roulette to `weight_survive`. With weight windows
//! on, a particle still alive after a collision is checked against the
//! window of its voxel and energy group, as the CPU's `apply_window_at` does:
//! below `weight_floor` it plays roulette to the floor, above `upper` it
//! splits into `min(ceil(w / upper), max_split)` copies within the history's
//! split budget, at or below `lower` it plays roulette to
//! `min(w * max_split, survival_factor * lower)`.
//!
//! Layout of [`VarianceReductionInputs::params`]:
//!   - `[0]` survival biasing on (`1.0`) or off (`0.0`), read as `!= 0.0`;
//!     `[1]` `weight_cutoff`; `[2]` `weight_survive`.
//!   - `[3]` weight windows on or off. With them off the buffer ends here.
//!   - `[4]` `survival_factor`, `[5]` `max_split`, `[6]` `weight_floor`,
//!     `[7]` the split budget per history (copies held), `[8]` the number of
//!     energy groups `G`, `[9]` the number of voxels `V`.
//!   - `[10]` where the logarithms of the bounds start, or 0 when the windows
//!     are not interpolated; `[11]` where the direction lobes start, or 0 when
//!     there are none; `[12]` the crossing factor, or 0 when the windows are
//!     checked at collisions only.
//!   - `[13..28)` the window mesh, packed as a rectangular tally mesh is:
//!     `lower_left[3]`, `upper_right[3]`, `inv_width[3]`, `width[3]`,
//!     `shape[3]`.
//!   - `[28..29 + G)` the `G + 1` group edges in eV, ascending.
//!   - Then `lower[G * V]` and `upper[G * V]`, flat `group * V + voxel`; a
//!     negative lower bound means the bin has no window.
//!   - Interpolated windows then hold `ln(lower)[G * V]` and
//!     `ln(upper)[G * V]`, so the kernel blends them without a logarithm.
//!   - Windows with direction lobes end with [`VR_WW_LOBE_WORDS`] words per
//!     bin (see [`WindowLobe::pack`]).

#[cfg(not(target_os = "macos"))]
use crate::common::polyfills::cpu::exp_f64;
use crate::common::tallies::rect_mesh_bin_at;

/// The kernel's `exp`, which macOS builds leave out with the kernel.
#[cfg(target_os = "macos")]
fn exp_f64(x: f64) -> f64 {
    x.exp()
}

/// Index of the survival-biasing gate flag.
pub const VR_SURVIVAL_ON: usize = 0;
/// Index of the weight cutoff below which survival biasing plays roulette.
pub const VR_WEIGHT_CUTOFF: usize = 1;
/// Index of the weight a survival-biasing roulette survivor continues at.
pub const VR_WEIGHT_SURVIVE: usize = 2;
/// Index of the weight-window gate flag.
pub const VR_WW_ON: usize = 3;
/// Index of the windows' survival factor.
pub const VR_WW_SURVIVAL_FACTOR: usize = 4;
/// Index of the windows' `max_split`.
pub const VR_WW_MAX_SPLIT: usize = 5;
/// Index of the windows' weight floor.
pub const VR_WW_WEIGHT_FLOOR: usize = 6;
/// Index of the split budget per history.
pub const VR_WW_SPLIT_BUDGET: usize = 7;
/// Index of the number of energy groups.
pub const VR_WW_GROUPS: usize = 8;
/// Index of the number of voxels.
pub const VR_WW_VOXELS: usize = 9;
/// Index of the offset of the bounds' logarithms (0: not interpolated).
pub const VR_WW_LOGS: usize = 10;
/// Index of the offset of the direction lobes (0: none).
pub const VR_WW_LOBES: usize = 11;
/// Index of the crossing factor (0: checked at collisions only).
pub const VR_WW_CROSSING: usize = 12;
/// Offset of the window mesh descriptor.
pub const VR_WW_MESH: usize = 13;
/// Offset of the group edges, after the 15-word mesh descriptor.
pub const VR_WW_EDGES: usize = VR_WW_MESH + 15;

/// Words per bin of the packed direction lobes.
pub const VR_WW_LOBE_WORDS: usize = 7;

/// Device bank slots per source neutron a run with weight windows adds for
/// split copies that do not fit their thread's stack, beside the one per
/// source the dispatch keeps for (n,xn) spills. The kernel lets copies fill
/// the bank only up to `WW_BANK_SLOTS_PER_SOURCE` of every
/// `WW_BANK_SLOTS_PER_SOURCE + 1` slots, so the (n,xn) head-room stays; a copy
/// with no room left stays with its parent, whose weight it adds back, as the
/// CPU leaves a particle whole once its split budget is spent. Either way no
/// weight is lost, so the tallies stay unbiased; only the variance can gain
/// less than the CPU's from the same windows.
pub const WW_BANK_SLOTS_PER_SOURCE: u64 = 16;

/// A window bin's direction lobe, as the CPU's `DirectionLobe` holds it: a
/// von Mises-Fisher lobe about `mean` carrying `share` of the importance.
#[derive(Debug, Clone, Copy)]
pub struct WindowLobe {
    pub mean: [f64; 3],
    pub concentration: f64,
    pub scale: f64,
    pub share: f64,
    /// The most the window is raised away from the lobe, whatever its share
    /// (the CPU's `LOBE_MAX_RAISE`).
    pub max_raise: f64,
}

impl WindowLobe {
    /// The lobe as the kernel reads it: `mean[3]`, the concentration `k`,
    /// `a`, `b` and the cap, with the window's factor toward `u` being
    /// `min(1 / (b + a * exp(k * (mean . u - 1))), cap)`: the CPU's
    /// `DirectionLobe::window_factor` with its constants worked out once.
    fn pack(&self) -> [f64; VR_WW_LOBE_WORDS] {
        let k = self.concentration;
        let peak = 2.0 * k / (1.0 - (-2.0 * k).exp());
        [
            self.mean[0],
            self.mean[1],
            self.mean[2],
            k,
            self.share * peak / self.scale,
            (1.0 - self.share) / self.scale,
            (1.0 / (1.0 - self.share)).min(self.max_raise),
        ]
    }
}

/// A rectangular weight-window map for one particle type, as the CPU's
/// `WeightWindowBounds` holds it, ready to pack.
#[derive(Debug, Clone)]
pub struct KernelWeightWindows {
    /// The mesh: `lower_left[3]`, `upper_right[3]`, `inv_width[3]`,
    /// `width[3]`, `shape[3]`.
    pub mesh: [f64; 15],
    /// The `G + 1` energy-group edges in eV, ascending.
    pub edges: Vec<f64>,
    /// Lower bounds, flat `group * V + voxel`, negative for no window.
    pub lower: Vec<f64>,
    /// Upper bounds, same layout.
    pub upper: Vec<f64>,
    /// Whether the bounds are blended between voxel centres.
    pub interpolated: bool,
    /// Each bin's direction lobe, same layout, or empty for none.
    pub lobes: Vec<Option<WindowLobe>>,
    /// The factor outside a window at which a particle entering its voxel is
    /// checked against it, or `None` to check at collisions only.
    pub crossing_factor: Option<f64>,
    pub survival_factor: f64,
    pub max_split: u32,
    pub weight_floor: f64,
    /// The most split copies one history may hold: the copies it has made,
    /// less the particles window roulette has killed (the CPU's
    /// `WW_SPLIT_BUDGET_PER_HISTORY`).
    pub split_budget: u32,
}

/// Packed variance-reduction parameters, ready to upload as one `&[f64]`
/// kernel buffer (see the module docs for the layout).
#[derive(Debug, Clone)]
pub struct VarianceReductionInputs {
    pub params: Vec<f64>,
}

impl VarianceReductionInputs {
    /// Neither survival biasing nor weight windows: the kernel and the CPU
    /// twin take the analog branches unchanged.
    pub fn off() -> Self {
        Self {
            params: vec![0.0; VR_WW_ON + 1],
        }
    }

    /// Survival biasing on: implicit capture plus the weight-cutoff roulette.
    /// `weight_cutoff` is the post-collision weight below which a
    /// still-alive particle is rouletted; `weight_survive` is the survivor
    /// weight.
    pub fn survival(weight_cutoff: f64, weight_survive: f64) -> Self {
        Self {
            params: vec![1.0, weight_cutoff, weight_survive, 0.0],
        }
    }

    /// These inputs with neutron weight windows checked at collisions.
    ///
    /// # Panics
    /// When the bounds, or lobes where there are any, do not hold one value
    /// per (group, voxel).
    pub fn with_weight_windows(mut self, w: &KernelWeightWindows) -> Self {
        let groups = w.edges.len().saturating_sub(1);
        let voxels = (w.mesh[12] * w.mesh[13] * w.mesh[14]) as usize;
        assert!(groups >= 1, "weight windows need at least two group edges");
        assert_eq!(w.lower.len(), groups * voxels, "one lower bound per bin");
        assert_eq!(w.upper.len(), groups * voxels, "one upper bound per bin");
        let bins = groups * voxels;
        let logs = VR_WW_EDGES + groups + 1 + 2 * bins;
        let lobes = logs + if w.interpolated { 2 * bins } else { 0 };
        self.params.truncate(VR_WW_ON);
        self.params.extend_from_slice(&[
            1.0,
            w.survival_factor,
            w.max_split as f64,
            w.weight_floor,
            w.split_budget as f64,
            groups as f64,
            voxels as f64,
            if w.interpolated { logs as f64 } else { 0.0 },
            if w.lobes.is_empty() {
                0.0
            } else {
                lobes as f64
            },
            w.crossing_factor.unwrap_or(0.0),
        ]);
        self.params.extend_from_slice(&w.mesh);
        self.params.extend_from_slice(&w.edges);
        self.params.extend_from_slice(&w.lower);
        self.params.extend_from_slice(&w.upper);
        if w.interpolated {
            // Only bins with a positive lower bound are ever blended; the
            // others hold 0 in place of a logarithm that is not a number.
            let ln = |x: &f64| if *x > 0.0 { x.ln() } else { 0.0 };
            self.params.extend(w.lower.iter().map(ln));
            self.params.extend(w.upper.iter().map(ln));
        }
        if !w.lobes.is_empty() {
            assert_eq!(w.lobes.len(), bins, "one lobe slot per bin");
            for lobe in &w.lobes {
                // A cap of 0 marks a bin without a lobe.
                let words = lobe.map_or([0.0; VR_WW_LOBE_WORDS], |l| l.pack());
                self.params.extend_from_slice(&words);
            }
        }
        self
    }

    /// `true` when survival biasing is enabled.
    pub fn survival_enabled(&self) -> bool {
        self.params[VR_SURVIVAL_ON] != 0.0
    }

    /// Weight-cutoff roulette trigger.
    pub fn weight_cutoff(&self) -> f64 {
        self.params[VR_WEIGHT_CUTOFF]
    }

    /// Roulette survivor weight.
    pub fn weight_survive(&self) -> f64 {
        self.params[VR_WEIGHT_SURVIVE]
    }

    /// `true` when weight windows are enabled.
    pub fn weight_windows_enabled(&self) -> bool {
        self.params[VR_WW_ON] != 0.0
    }
}

impl Default for VarianceReductionInputs {
    fn default() -> Self {
        Self::off()
    }
}

/// What a weight window does to a particle of weight `weight` after a
/// collision: the plain-Rust reference the kernel's `#[cube]` twin and the
/// CPU twin of the kernel follow, draw for draw.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowAction {
    /// No window here (outside the mesh or the groups, or no window in the
    /// bin), or the weight is inside it.
    Leave,
    /// Play roulette toward this survivor weight (one uniform drawn).
    Roulette(f64),
    /// Split into this many copies (the particle and `n - 1` more) of
    /// weight `weight / n`, `n >= 2`.
    Split(u32),
}

/// The energy group of `energy` among `groups + 1` ascending edges starting
/// at `params[VR_WW_EDGES]`, or `None` outside them, as the CPU's
/// `WeightWindowBounds::group` finds it.
pub fn window_group(params: &[f64], energy: f64) -> Option<usize> {
    let groups = params[VR_WW_GROUPS] as usize;
    let edges = &params[VR_WW_EDGES..VR_WW_EDGES + groups + 1];
    if energy < edges[0] || energy > edges[groups] {
        return None;
    }
    let below = edges.iter().filter(|&&e| e <= energy).count().max(1);
    Some((below - 1).min(groups - 1))
}

/// The flat bin (`group * voxels + voxel`) of a particle at `position` with
/// `energy`, or `None` outside the mesh or the groups.
pub fn window_bin(params: &[f64], position: [f64; 3], energy: f64) -> Option<usize> {
    let voxel = rect_mesh_bin_at(&params[VR_WW_MESH..VR_WW_MESH + 15], position)?;
    let group = window_group(params, energy)?;
    Some(group * params[VR_WW_VOXELS] as usize + voxel as usize)
}

/// The window a particle at `position` in bin `bin`, heading in `direction`,
/// is checked against, or `None` when the bin has none: the CPU's
/// `WeightWindowBounds::bounds_toward`, blended between voxel centres when the
/// windows are interpolated and turned by the bin's direction lobe when it has
/// one. The exponentials are the kernel's own, so the two agree.
pub fn window_bounds(
    params: &[f64],
    bin: usize,
    position: [f64; 3],
    direction: [f64; 3],
) -> Option<(f64, f64)> {
    let voxels = params[VR_WW_VOXELS] as usize;
    let bins = params[VR_WW_GROUPS] as usize * voxels;
    let lo_off = VR_WW_EDGES + params[VR_WW_GROUPS] as usize + 1;
    let mut lower = params[lo_off + bin];
    let mut upper = params[lo_off + bins + bin];
    if lower < 0.0 {
        return None;
    }
    let logs = params[VR_WW_LOGS] as usize;
    if logs != 0 && lower > 0.0 {
        let mesh = &params[VR_WW_MESH..VR_WW_MESH + 15];
        let shape = [mesh[12] as usize, mesh[13] as usize, mesh[14] as usize];
        let base = bin - bin % voxels;
        // Per axis, the lower of the two voxel centres around the position
        // and how far toward the upper one it is (0 at or beyond the ends).
        let mut lo = [0usize; 3];
        let mut t = [0.0f64; 3];
        for a in 0..3 {
            let u = (position[a] - mesh[a]) / mesh[9 + a] - 0.5;
            if u > 0.0 {
                let k = u as usize;
                if k >= shape[a] - 1 {
                    lo[a] = shape[a] - 1;
                } else {
                    lo[a] = k;
                    t[a] = u - k as f64;
                }
            }
        }
        let (mut sum_lower, mut sum_upper, mut sum_weight) = (0.0, 0.0, 0.0);
        for corner in 0..8usize {
            let up = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
            let f = |a: usize| if up[a] == 1 { t[a] } else { 1.0 - t[a] };
            let weight = f(0) * f(1) * f(2);
            if weight > 0.0 {
                let b =
                    base + ((lo[2] + up[2]) * shape[1] + lo[1] + up[1]) * shape[0] + lo[0] + up[0];
                if params[lo_off + b] > 0.0 {
                    sum_lower += weight * params[logs + b];
                    sum_upper += weight * params[logs + bins + b];
                    sum_weight += weight;
                }
            }
        }
        if sum_weight > 0.0 {
            lower = exp_f64(sum_lower / sum_weight);
            upper = exp_f64(sum_upper / sum_weight);
        }
    }
    let lobes = params[VR_WW_LOBES] as usize;
    if lobes != 0 {
        let l = &params[lobes + bin * VR_WW_LOBE_WORDS..][..VR_WW_LOBE_WORDS];
        if l[6] > 0.0 {
            let c = l[0] * direction[0] + l[1] * direction[1] + l[2] * direction[2];
            // At most 1000 * -2: below -700 the lobe's part is 0 to an f64.
            let x = l[3] * (c - 1.0);
            let g = if x > -700.0 { exp_f64(x) } else { 0.0 };
            let factor = (1.0 / (l[5] + l[4] * g)).min(l[6]);
            lower *= factor;
            if factor > 1.0 {
                upper *= factor;
            }
        }
    }
    Some((lower, upper))
}

/// Whether a check at a crossing acts on `weight` under bounds `lower` and
/// `upper`: it is more than the crossing factor outside them, or below the
/// weight floor. Without `split` (in a void) only a weight that would play
/// roulette counts. The CPU's `WeightWindowBounds::crossing_acts`.
fn crossing_acts(params: &[f64], (lower, upper): (f64, f64), weight: f64, split: bool) -> bool {
    let f = params[VR_WW_CROSSING];
    (split && weight > upper * f) || weight <= lower / f || weight < params[VR_WW_WEIGHT_FLOOR]
}

/// Halvings of a steep stretch when looking for where a check between faces
/// acts, and how far past acting it is placed: the CPU's own two constants.
const BETWEEN_FACES_HALVINGS: u32 = 24;
const BETWEEN_FACES_MARGIN: f64 = 1.0 + 1e-9;

/// The first place within `max_distance` along a flight where the windows are
/// checked between collisions and would act, with the bin whose window is
/// checked there: the CPU's `WeightWindowBounds::next_crossing_check` for
/// windows checked on entering a voxel, and between two faces where
/// interpolated windows fall steeply. `split` is false in a void. `None` when
/// the windows are checked at collisions only.
pub fn next_window_stop(
    params: &[f64],
    position: [f64; 3],
    direction: [f64; 3],
    energy: f64,
    weight: f64,
    max_distance: f64,
    split: bool,
) -> Option<(f64, usize)> {
    const PARALLEL: f64 = 1e-14;
    const ON_FACE: f64 = 1e-9;
    let f = params[VR_WW_CROSSING];
    if f == 0.0 {
        return None;
    }
    let base = window_group(params, energy)? * params[VR_WW_VOXELS] as usize;
    let mesh = &params[VR_WW_MESH..VR_WW_MESH + 15];
    let shape = [mesh[12] as usize, mesh[13] as usize, mesh[14] as usize];
    let at = |t: f64| [0, 1, 2].map(|a| position[a] + direction[a] * t);
    let window = |bin: usize, t: f64| window_bounds(params, bin, at(t), direction);

    // Where the flight is inside the mesh's box.
    let (mut t_in, mut t_out) = (0.0f64, 1e300f64);
    for a in 0..3 {
        if direction[a].abs() < PARALLEL {
            if position[a] < mesh[a] || position[a] > mesh[3 + a] {
                return None;
            }
        } else {
            let t1 = (mesh[a] - position[a]) / direction[a];
            let t2 = (mesh[3 + a] - position[a]) / direction[a];
            t_in = t_in.max(t1.min(t2));
            t_out = t_out.min(t1.max(t2));
        }
    }
    if t_in >= t_out || t_out <= 0.0 || t_in >= max_distance {
        return None;
    }
    // The voxel the walk starts in, a face counting toward the direction of
    // travel, and the distance to the next face along each axis.
    let mut idx = [0usize; 3];
    let mut t_next = [1e300f64; 3];
    let mut t_delta = [1e300f64; 3];
    for a in 0..3 {
        let width = mesh[9 + a];
        let u = (position[a] + direction[a] * t_in - mesh[a]) / width;
        let nearest = (u.max(0.0) + 0.5) as usize;
        let k = if (u - nearest as f64).abs() < ON_FACE {
            if direction[a] < -PARALLEL {
                nearest.saturating_sub(1)
            } else {
                nearest
            }
        } else {
            u.max(0.0) as usize
        };
        idx[a] = k.min(shape[a] - 1);
        if direction[a] > PARALLEL {
            t_next[a] = (mesh[a] + (idx[a] + 1) as f64 * width - position[a]) / direction[a];
            t_delta[a] = width / direction[a];
        } else if direction[a] < -PARALLEL {
            t_next[a] = (mesh[a] + idx[a] as f64 * width - position[a]) / direction[a];
            t_delta[a] = -width / direction[a];
        }
    }
    let bin_of = |i: [usize; 3]| base + (i[2] * shape[1] + i[1]) * shape[0] + i[0];
    let mut bin = bin_of(idx);
    let mut start = t_in;
    // Entering the mesh from outside is a crossing of its own.
    if t_in > ON_FACE && window(bin, t_in).is_some_and(|w| crossing_acts(params, w, weight, split))
    {
        return Some((t_in, bin));
    }
    let between = split && params[VR_WW_LOGS] != 0.0;
    loop {
        let a = if t_next[0] <= t_next[1] && t_next[0] <= t_next[2] {
            0
        } else if t_next[1] <= t_next[2] {
            1
        } else {
            2
        };
        let t = t_next[a];
        if between {
            // Judged on the whole stretch up to the face, even one beyond
            // the flight's end: where a check falls depends on the ray
            // alone, which keeps the flight memoryless.
            if let (Some((_, upper_start)), Some((_, upper_end))) =
                (window(bin, start), window(bin, t))
            {
                let heavy = weight > upper_start * f;
                let acts = |upper: f64| {
                    if heavy {
                        upper * f * BETWEEN_FACES_MARGIN < upper_start
                    } else {
                        weight > upper * f * BETWEEN_FACES_MARGIN
                    }
                };
                if upper_start > upper_end * params[VR_WW_MAX_SPLIT] && acts(upper_end) {
                    let (mut before, mut after) = (start, t);
                    for _ in 0..BETWEEN_FACES_HALVINGS {
                        let mid = 0.5 * (before + after);
                        if window(bin, mid).is_some_and(|(_, upper)| acts(upper)) {
                            after = mid;
                        } else {
                            before = mid;
                        }
                    }
                    return (after < max_distance).then_some((after, bin));
                }
            }
        }
        if t >= max_distance {
            return None;
        }
        let leaves = if direction[a] > 0.0 {
            idx[a] + 1 == shape[a]
        } else {
            idx[a] == 0
        };
        if leaves {
            return None;
        }
        if direction[a] > 0.0 {
            idx[a] += 1;
        } else {
            idx[a] -= 1;
        }
        bin = bin_of(idx);
        if window(bin, t).is_some_and(|w| crossing_acts(params, w, weight, split)) {
            return Some((t, bin));
        }
        start = t;
        t_next[a] += t_delta[a];
    }
}

/// Where a particle is checked against its window.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WindowCheck {
    /// After a collision, against the window of the voxel it is in.
    Collision,
    /// Where [`next_window_stop`] stopped the flight, against this bin's
    /// window; splitting it only with `split` (not in a void).
    Stop { bin: usize, split: bool },
    /// Having crossed a cell surface, against the window of the voxel it is
    /// in, and only where a crossing check acts; splitting it only with
    /// `split`, when the cell it entered is not a void.
    Surface { split: bool },
}

/// The action of the windows in `params` on a particle at `position` heading
/// in `direction` with `energy` and `weight`, whose history holds `splits`
/// split copies (made, less those window roulette killed).
pub fn window_action(
    params: &[f64],
    check: WindowCheck,
    position: [f64; 3],
    direction: [f64; 3],
    energy: f64,
    weight: f64,
    splits: u32,
) -> WindowAction {
    let bin = match check {
        WindowCheck::Stop { bin, .. } => Some(bin),
        _ => window_bin(params, position, energy),
    };
    let Some((lower, upper)) = bin.and_then(|b| window_bounds(params, b, position, direction))
    else {
        return WindowAction::Leave;
    };
    match check {
        WindowCheck::Collision => {}
        WindowCheck::Stop { split, .. } | WindowCheck::Surface { split } => {
            if params[VR_WW_CROSSING] == 0.0
                || !crossing_acts(params, (lower, upper), weight, split)
            {
                return WindowAction::Leave;
            }
        }
    }
    let max_split = params[VR_WW_MAX_SPLIT];
    if weight < params[VR_WW_WEIGHT_FLOOR] {
        return WindowAction::Roulette(params[VR_WW_WEIGHT_FLOOR]);
    }
    if weight > upper {
        let needed = (weight / upper).ceil().min(max_split).max(1.0) as u32;
        let left = (params[VR_WW_SPLIT_BUDGET] as u32).saturating_sub(splits);
        let n = needed.min(1 + left);
        return if n >= 2 {
            WindowAction::Split(n)
        } else {
            WindowAction::Leave
        };
    }
    if weight <= lower {
        return WindowAction::Roulette(
            (weight * max_split).min(params[VR_WW_SURVIVAL_FACTOR] * lower),
        );
    }
    WindowAction::Leave
}

#[cfg(test)]
mod tests {
    use super::*;

    fn windows() -> VarianceReductionInputs {
        // Two voxels along x over [0, 2), two groups split at 1 MeV.
        let mesh = [
            0.0, 0.0, 0.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0, 1.0, 1.0,
        ];
        VarianceReductionInputs::off().with_weight_windows(&KernelWeightWindows {
            mesh,
            edges: vec![0.0, 1.0e6, 2.0e7],
            // group 0: voxel 0 window [0.1, 0.5], voxel 1 none;
            // group 1: voxel 0 [1, 5], voxel 1 [0.01, 0.05].
            lower: vec![0.1, -1.0, 1.0, 0.01],
            upper: vec![0.5, -1.0, 5.0, 0.05],
            interpolated: false,
            lobes: Vec::new(),
            crossing_factor: None,
            survival_factor: 3.0,
            max_split: 10,
            weight_floor: 1.0e-30,
            split_budget: 12,
        })
    }

    #[test]
    fn groups_follow_the_cpu_convention() {
        let p = windows();
        assert_eq!(window_group(&p.params, 0.0), Some(0));
        assert_eq!(window_group(&p.params, 1.0e6), Some(1));
        assert_eq!(window_group(&p.params, 2.0e7), Some(1));
        assert_eq!(window_group(&p.params, 2.1e7), None);
    }

    #[test]
    fn actions_follow_the_cpu_window() {
        let p = &windows().params;
        let z = [0.0, 0.0, 1.0];
        let (v0, v1, out) = ([0.5; 3], [1.5, 0.5, 0.5], [3.0, 0.5, 0.5]);
        // Inside the window, outside the mesh, a bin without a window.
        assert_eq!(
            window_action(p, WindowCheck::Collision, v0, z, 1.0e3, 0.3, 0),
            WindowAction::Leave
        );
        assert_eq!(
            window_action(p, WindowCheck::Collision, out, z, 1.0e3, 9.0, 0),
            WindowAction::Leave
        );
        assert_eq!(
            window_action(p, WindowCheck::Collision, v1, z, 1.0e3, 9.0, 0),
            WindowAction::Leave
        );
        // Above: ceil(2.1 / 0.5) = 5 copies; capped by max_split, then by
        // the budget left (12 - 9 = 3 more copies, so 4 in all).
        assert_eq!(
            window_action(p, WindowCheck::Collision, v0, z, 1.0e3, 2.1, 0),
            WindowAction::Split(5)
        );
        assert_eq!(
            window_action(p, WindowCheck::Collision, v0, z, 1.0e3, 90.0, 0),
            WindowAction::Split(10)
        );
        assert_eq!(
            window_action(p, WindowCheck::Collision, v0, z, 1.0e3, 90.0, 9),
            WindowAction::Split(4)
        );
        assert_eq!(
            window_action(p, WindowCheck::Collision, v0, z, 1.0e3, 90.0, 12),
            WindowAction::Leave
        );
        // Below: toward survival_factor * lower, at most max_split times up.
        assert_eq!(
            window_action(p, WindowCheck::Collision, v0, z, 1.0e3, 0.1, 0),
            WindowAction::Roulette(0.30000000000000004)
        );
        assert_eq!(
            window_action(p, WindowCheck::Collision, v1, z, 2.0e6, 1.0e-4, 0),
            WindowAction::Roulette(1.0e-3)
        );
        // Under the floor: toward the floor.
        assert_eq!(
            window_action(p, WindowCheck::Collision, v0, z, 1.0e3, 1.0e-31, 0),
            WindowAction::Roulette(1.0e-30)
        );
    }
}
