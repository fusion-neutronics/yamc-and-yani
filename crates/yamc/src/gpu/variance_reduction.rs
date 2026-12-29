//! Survival biasing and weight windows, packed for the kernels.

use yamc_gpu::neutron::variance_reduction::{
    KernelWeightWindows, VarianceReductionInputs, WindowLobe,
};
use yamc_particle::particle::ParticleType;

use crate::model::Model;
use crate::options::TrackingMode;
use crate::variance_reduction::{VarianceReduction, WeightWindowBounds, LOBE_MAX_RAISE};

/// Why the kernel cannot honour weight windows `w`, naming the setting to
/// change, or `None` when it can: windows checked at collisions, or
/// there and on entering a voxel, but not on leaving one (under `tracking`,
/// the model's mode, as the CPU decides it). Scatters go
/// unaimed on the GPU whatever `scatter_aim` says, as they do under delta tracking.
pub(super) fn gpu_window_refusal(w: &WeightWindowBounds, tracking: TrackingMode) -> Option<String> {
    let checks = w.checks_for(tracking);
    if !checks.collision || checks.exit {
        return Some(
            "the kernel checks at collisions, and on entering a voxel; set \
             windows.checks to [\"collision\"] or [\"collision\", \"entry\"]"
                .into(),
        );
    }
    None
}

/// Build the kernel's variance-reduction input buffer from the model's
/// config: survival biasing, and the first neutron weight windows (the
/// ones the CPU plays for a neutron). Each is off when not requested (gate
/// flags 0.0 -> the kernel is byte-identical to the analog run). The gate
/// has already refused windows the kernel cannot honour.
pub(super) fn vr_inputs(model: &Model) -> VarianceReductionInputs {
    let inputs = match model.survival_biasing() {
        Some(sb) => VarianceReductionInputs::survival(sb.weight_cutoff, sb.weight_survive),
        None => VarianceReductionInputs::off(),
    };
    with_windows(inputs, model, ParticleType::Neutron)
}

/// The photon kernel's: the first photon weight windows, or off.
pub(super) fn photon_vr_inputs(model: &Model) -> VarianceReductionInputs {
    with_windows(VarianceReductionInputs::off(), model, ParticleType::Photon)
}

/// `inputs` with the model's first weight windows for `particle`, if any.
fn with_windows(
    inputs: VarianceReductionInputs,
    model: &Model,
    particle: ParticleType,
) -> VarianceReductionInputs {
    let windows = model.variance_reduction.iter().find_map(|vr| match vr {
        VarianceReduction::WeightWindowBounds(w) if w.particle == particle => Some(w),
        _ => None,
    });
    let Some(w) = windows else {
        return inputs;
    };
    let (ll, ur, width, shape) = (
        w.mesh.lower_left(),
        w.mesh.upper_right(),
        w.mesh.width(),
        w.mesh.shape(),
    );
    let mut mesh = [0.0; 15];
    mesh[..3].copy_from_slice(&ll);
    mesh[3..6].copy_from_slice(&ur);
    mesh[6..9].copy_from_slice(&[1.0 / width[0], 1.0 / width[1], 1.0 / width[2]]);
    mesh[9..12].copy_from_slice(&width);
    mesh[12..].copy_from_slice(&[shape[0] as f64, shape[1] as f64, shape[2] as f64]);
    // One group over every energy when the windows have no binning, as
    // `WeightWindowBounds::group` puts every energy in group 0.
    let edges = match &w.energy_bins {
        Some(bins) if bins.len() >= 2 => bins.clone(),
        _ => vec![-f64::MAX, f64::MAX],
    };
    inputs.with_weight_windows(&KernelWeightWindows {
        mesh,
        edges,
        lower: w.lower_bounds.clone(),
        upper: w.upper_bounds.clone(),
        interpolated: w.interpolated,
        lobes: w.direction_lobes.as_ref().map_or_else(Vec::new, |lobes| {
            lobes
                .iter()
                .map(|lobe| {
                    lobe.map(|l| WindowLobe {
                        mean: l.mean,
                        concentration: l.concentration,
                        scale: l.scale,
                        share: l.share,
                        max_raise: LOBE_MAX_RAISE,
                    })
                })
                .collect()
        }),
        crossing_factor: w
            .checks_for(model.tracking_mode)
            .entry
            .then_some(w.crossing_factor),
        survival_factor: w.survival_factor,
        max_split: w.max_split,
        weight_floor: w.weight_floor,
        split_budget: yamc_physics::util::bank::WW_SPLIT_BUDGET_PER_HISTORY as u32,
    })
}

/// Whether `model` runs `particle` under weight windows, or either particle
/// when `None`. A run of one particle under its windows, and a run of both
/// always, accumulates each source particle in tally words of its own.
pub(super) fn windowed(model: &Model, particle: Option<ParticleType>) -> bool {
    model.variance_reduction.iter().any(|vr| match vr {
        VarianceReduction::WeightWindowBounds(w) => particle.is_none_or(|p| w.particle == p),
        _ => false,
    })
}

#[cfg(all(test, not(target_os = "macos")))]
mod tests;
