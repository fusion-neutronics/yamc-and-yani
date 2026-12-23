//! Variance-reduction runtime parameters for the neutron transport kernel:
//! survival biasing (implicit capture and the weight-cutoff roulette) and
//! mesh weight windows checked at collisions, in one `f64` buffer so the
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
//!   - `[10..25)` the window mesh, packed as a rectangular tally mesh is:
//!     `lower_left[3]`, `upper_right[3]`, `inv_width[3]`, `width[3]`,
//!     `shape[3]`.
//!   - `[25..26 + G)` the `G + 1` group edges in eV, ascending.
//!   - Then `lower[G * V]` and `upper[G * V]`, flat `group * V + voxel`; a
//!     negative lower bound means the bin has no window.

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
/// Offset of the window mesh descriptor.
pub const VR_WW_MESH: usize = 10;
/// Offset of the group edges, after the 15-word mesh descriptor.
pub const VR_WW_EDGES: usize = VR_WW_MESH + 15;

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

/// A rectangular weight-window map for neutrons, as the CPU's
/// `WeightWindowBounds` holds it, ready to pack.
#[derive(Debug, Clone)]
pub struct NeutronWeightWindows {
    /// The mesh: `lower_left[3]`, `upper_right[3]`, `inv_width[3]`,
    /// `width[3]`, `shape[3]`.
    pub mesh: [f64; 15],
    /// The `G + 1` energy-group edges in eV, ascending.
    pub edges: Vec<f64>,
    /// Lower bounds, flat `group * V + voxel`, negative for no window.
    pub lower: Vec<f64>,
    /// Upper bounds, same layout.
    pub upper: Vec<f64>,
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
    /// When the bounds do not hold one value per (group, voxel).
    pub fn with_weight_windows(mut self, w: &NeutronWeightWindows) -> Self {
        let groups = w.edges.len().saturating_sub(1);
        let voxels = (w.mesh[12] * w.mesh[13] * w.mesh[14]) as usize;
        assert!(groups >= 1, "weight windows need at least two group edges");
        assert_eq!(w.lower.len(), groups * voxels, "one lower bound per bin");
        assert_eq!(w.upper.len(), groups * voxels, "one upper bound per bin");
        self.params.truncate(VR_WW_ON);
        self.params.extend_from_slice(&[
            1.0,
            w.survival_factor,
            w.max_split as f64,
            w.weight_floor,
            w.split_budget as f64,
            groups as f64,
            voxels as f64,
        ]);
        self.params.extend_from_slice(&w.mesh);
        self.params.extend_from_slice(&w.edges);
        self.params.extend_from_slice(&w.lower);
        self.params.extend_from_slice(&w.upper);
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

/// The action of the windows in `params` on a particle in voxel `voxel`
/// (`None` outside the mesh) with `energy` and `weight`, whose history holds
/// `splits` split copies (made, less those window roulette killed).
pub fn window_action(
    params: &[f64],
    voxel: Option<usize>,
    energy: f64,
    weight: f64,
    splits: u32,
) -> WindowAction {
    let (Some(voxel), Some(group)) = (voxel, window_group(params, energy)) else {
        return WindowAction::Leave;
    };
    let groups = params[VR_WW_GROUPS] as usize;
    let voxels = params[VR_WW_VOXELS] as usize;
    let lo_off = VR_WW_EDGES + groups + 1;
    let bin = group * voxels + voxel;
    let lower = params[lo_off + bin];
    if lower < 0.0 {
        return WindowAction::Leave;
    }
    let upper = params[lo_off + groups * voxels + bin];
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
        VarianceReductionInputs::off().with_weight_windows(&NeutronWeightWindows {
            mesh,
            edges: vec![0.0, 1.0e6, 2.0e7],
            // group 0: voxel 0 window [0.1, 0.5], voxel 1 none;
            // group 1: voxel 0 [1, 5], voxel 1 [0.01, 0.05].
            lower: vec![0.1, -1.0, 1.0, 0.01],
            upper: vec![0.5, -1.0, 5.0, 0.05],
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
        // Inside the window, outside the mesh, a bin without a window.
        assert_eq!(
            window_action(p, Some(0), 1.0e3, 0.3, 0),
            WindowAction::Leave
        );
        assert_eq!(window_action(p, None, 1.0e3, 9.0, 0), WindowAction::Leave);
        assert_eq!(
            window_action(p, Some(1), 1.0e3, 9.0, 0),
            WindowAction::Leave
        );
        // Above: ceil(2.1 / 0.5) = 5 copies; capped by max_split, then by
        // the budget left (12 - 9 = 3 more copies, so 4 in all).
        assert_eq!(
            window_action(p, Some(0), 1.0e3, 2.1, 0),
            WindowAction::Split(5)
        );
        assert_eq!(
            window_action(p, Some(0), 1.0e3, 90.0, 0),
            WindowAction::Split(10)
        );
        assert_eq!(
            window_action(p, Some(0), 1.0e3, 90.0, 9),
            WindowAction::Split(4)
        );
        assert_eq!(
            window_action(p, Some(0), 1.0e3, 90.0, 12),
            WindowAction::Leave
        );
        // Below: toward survival_factor * lower, at most max_split times up.
        assert_eq!(
            window_action(p, Some(0), 1.0e3, 0.1, 0),
            WindowAction::Roulette(0.30000000000000004)
        );
        assert_eq!(
            window_action(p, Some(1), 2.0e6, 1.0e-4, 0),
            WindowAction::Roulette(1.0e-3)
        );
        // Under the floor: toward the floor.
        assert_eq!(
            window_action(p, Some(0), 1.0e3, 1.0e-31, 0),
            WindowAction::Roulette(1.0e-30)
        );
    }
}
