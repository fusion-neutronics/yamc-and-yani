//! Run a `Model` on the GPU: check it, prepare its nuclear data, and hand it to
//! the launch paths in `super::launch`, so the Python
//! `simulate_transport(compute='gpu')` path is a single call into yamc's Rust
//! core.
//!
//! What the kernels cannot do is refused here or in `super::tallies` with a
//! structured [`GpuDispatchError`] rather than left out of the answer.
//!
//! On macOS the kernels are compiled out (cubecl's `spirv` feature cannot
//! build there without a Vulkan SDK), so a run ends with `GpuUnavailable`.

use super::error::{GpuDispatchError, GpuTranslateError};
use crate::geometry::backend::GeometryKind;
use crate::model::{Model, TransportSettings};
use crate::options::TrackingMode;
use crate::variance_reduction::{VarianceReduction, WeightWindowBounds};

/// Aggregate result from a GPU run. Per-particle diagnostics surfaced
/// for completeness; tally outputs are written into each tally's
/// accumulator before this struct is returned (the user reads them
/// back through `TransportResults`, not from here).
#[derive(Debug, Clone, Default)]
pub struct GpuRunResult {
    pub n_particles: usize,
    pub n_cells: usize,
    pub alive: Vec<u32>,
    pub n_steps: Vec<u32>,
    pub final_energies: Vec<f64>,
    /// Particles the run lost to a geometry gap. `lost_count` is
    /// every loss the kernels saw; `lost` carries the diagnostics kept for the
    /// first losses of each launch. Zero / empty for a sound geometry.
    /// `run_on_gpu_with_device` moves `lost` onto `Model::lost_particles`, so
    /// callers see them the same way as on the CPU path.
    pub lost_count: u64,
    pub lost: Vec<crate::util::lost_particle::LostParticle>,
    /// (n,xn) secondaries this run handed to the device particle bank because
    /// the producing thread's in-thread stack was full, and which were
    /// therefore transported in a later pass, on every
    /// path: neutron-only, coupled and mixed all drain them. Rare at 14 MeV
    /// (`nxn_spill_depth_is_sufficient` bounds it below one history in a
    /// thousand) and about one in 4000 on the thick Be9 sphere at 19.9 MeV
    /// that `gpu_nxn_spill` uses to exercise it. Surfaced so a test can tell
    /// whether it exercised the spill path rather than assuming it did.
    pub n_spilled_secondaries: u64,
    /// Neutrons the host re-launched from the device bank in later passes:
    /// fission progeny and spilled (n,xn) secondaries, on every path
    /// that drains them. A test that wants to know the drain actually ran, as
    /// opposed to the spill merely being counted, checks this against
    /// `n_spilled_secondaries` (they are equal on a non-fissile model, since
    /// every banked record is relaunched exactly once).
    pub n_bank_relaunched: u64,
}

/// Run `model` on the GPU until `settings`' particle cap, time budget or the
/// model's convergence targets stop it, and write the tallies back with the
/// CPU's per-history statistics. The same model, seed and cap give the same
/// result, and a larger cap only adds histories to a smaller one's.
pub fn run_on_gpu(
    model: &mut Model,
    settings: &TransportSettings,
) -> Result<GpuRunResult, GpuDispatchError> {
    run_on_gpu_with_device(model, None, settings)
}

/// Like [`run_on_gpu`], but `device` optionally pins the GPU adapter by name
/// (the names are those from `yamc_gpu::list_vulkan_f64_adapters`). `None`
/// auto-selects (cubecl/wgpu's `HighPerformance` preference, which prefers a
/// discrete GPU). An unknown name returns `GpuDispatchError::AdapterNotFound`
/// rather than panicking.
///
/// Lost-particle diagnostics land on `model.lost_particles` here,
/// whether the run finished or aborted on `max_lost_particles`, so `compute='gpu'`
/// exposes them exactly like the CPU path does after its abort.
pub fn run_on_gpu_with_device(
    model: &mut Model,
    device: Option<&str>,
    settings: &TransportSettings,
) -> Result<GpuRunResult, GpuDispatchError> {
    // The GPU keeps no counts of what weight windows did, so no earlier CPU
    // run's counts carry over.
    model.last_weight_window_counts = None;
    // GPU runs do not record why they stopped.
    model.last_stop_reason = None;
    model.last_particles_run = 0;
    // Each run learns its dispatch slice from its own launches.
    yamc_gpu::common::dispatch_slices::forget_learned_slices();
    let result = run_on_gpu_dispatch(model, device, settings);
    match result {
        Ok(mut run) => {
            model.lost_particles = std::mem::take(&mut run.lost);
            Ok(run)
        }
        Err(err) => {
            if let GpuDispatchError::MaxLostParticlesExceeded { records, .. } = &err {
                model.lost_particles = records.clone();
            }
            Err(err)
        }
    }
}

/// Body of [`run_on_gpu_with_device`]: validates the run, picks the kernel path
/// and drives it. Split out so the wrapper owns the one place that publishes
/// lost-particle diagnostics onto the model.
fn run_on_gpu_dispatch(
    model: &mut Model,
    device: Option<&str>,
    settings: &TransportSettings,
) -> Result<GpuRunResult, GpuDispatchError> {
    // GPU stop conditions: a finite particle cap (`total_particles`), a
    // wall-time budget (`max_runtime`) and the convergence targets, all
    // checked between launches. `Some(0)` is an error (0 is not "unlimited");
    // `None` with neither `max_runtime` nor targets has no way to stop, so it
    // is rejected here rather than looping forever. Covers every kernel path
    // since they all route through this entry.
    let has_targets = !model.convergence_targets.is_empty();
    match (settings.total_particles, settings.max_runtime) {
        (Some(0), _) => {
            return Err(GpuDispatchError::Translate(GpuTranslateError::NoParticles));
        }
        (None, None) if !has_targets => return Err(GpuDispatchError::UncappedWithoutRuntime),
        _ => {}
    }
    model
        .validate_convergence_targets()
        .map_err(GpuDispatchError::InvalidConvergenceTarget)?;
    if model
        .convergence_targets
        .iter()
        .any(|t| t.metric == yamc_tallies::ConvergenceMetric::BinRelativeError)
    {
        return Err(GpuDispatchError::InvalidConvergenceTarget(
            "a 'bin_relative_error' convergence target needs per-bin statistics at each \
             checkpoint, which the GPU launch loop does not keep; use compute='cpu' or an \
             aggregate metric"
                .to_string(),
        ));
    }
    // Surface kinds the kernels cannot evaluate (flux, offset and implicit
    // surfaces), before any data loads; translation checks again as a
    // backstop.
    match &model.geometry {
        GeometryKind::Csg(geometry) => {
            super::translate::reject_unsupported_surfaces(&geometry.cells)
                .map_err(GpuDispatchError::Translate)?
        }
        #[cfg(feature = "mesh")]
        GeometryKind::Mesh(_) => {}
    }
    // An unset transmutation source a N1S run reads, before any data loads.
    model
        .check_decay_photon_sources()
        .map_err(GpuDispatchError::PhotonDataPrep)?;
    model
        .validate_source_domains()
        .map_err(GpuDispatchError::InvalidSource)?;
    model
        .check_source_in_geometry()
        .map_err(GpuDispatchError::InvalidSource)?;
    model
        .check_cell_overlaps()
        .map_err(GpuDispatchError::InvalidGeometry)?;
    // The neutron kernel plays survival biasing and neutron weight windows;
    // anything else is refused rather than silently ignored.
    for vr in &model.variance_reduction {
        match vr {
            VarianceReduction::SurvivalBiasing(_) => {}
            VarianceReduction::WeightWindowBounds(w) => {
                if let Some(reason) = gpu_window_refusal(w, model.tracking_mode) {
                    return Err(GpuDispatchError::WeightWindowsUnsupported { reason });
                }
            }
            VarianceReduction::DoseWindows(_) => {
                return Err(GpuDispatchError::VarianceReductionUnsupported)
            }
        }
    }
    // The kernel keeps no per-bin counts of what the windows did.
    if settings.weight_window_maps {
        return Err(GpuDispatchError::WeightWindowsUnsupported {
            reason: "weight_window_maps=True needs the per-bin counts only the CPU keeps; \
                     leave it off"
                .into(),
        });
    }
    if let Some(tally_index) = model.tallies.iter().position(|t| t.covariance) {
        return Err(GpuDispatchError::TallyCovarianceUnsupported { tally_index });
    }
    if model.recorded_source().is_some() || !settings.record_surfaces.is_empty() {
        return Err(GpuDispatchError::Translate(
            GpuTranslateError::SurfaceSourceUnsupported,
        ));
    }
    // The GPU kernels always surface-track. Unlike variance_reduction (a
    // hard reject), a non-Surface tracking_mode still yields an unbiased
    // flux, so warn-and-proceed rather than refuse -- a reject would drop a
    // working capability. Covers all kernel paths (neutron, photon, coupled)
    // since they share this entry. See `warn_if_tracking_mode_ignored`.
    warn_if_tracking_mode_ignored(model.tracking_mode);
    warn_if_ranks_share_one_device(device, model.verbose.summary);
    // Load any nuclide data the materials do not hold yet, from the global
    // `neutron_cross_section_data` setting when `read_nuclear_data` was never called:
    // the same step `run_internal` runs before CPU transport. Logged like the
    // CPU's data-load phase when verbose "nuclear_data" is set.
    let loaded = yamc_nuclide::output::with_nuclear_data(model.verbose.nuclear_data, || {
        model.ensure_nuclear_data_loaded(model.has_photons())
    });
    loaded.map_err(GpuDispatchError::NeutronDataPrep)?;
    // Photon models need the same photon prep the CPU runs inline in
    // `run_internal` (`init_photon_data` + `init_bremsstrahlung`).
    // Without it the GPU's TTB / Doppler / relaxation tables come up
    // empty and the kernel silently transports without the
    // bremsstrahlung photon source the CPU emits (a ~0.38x photoelectric
    // deficit). No-op for neutron-only
    // models; idempotent otherwise (`&mut Model` exists so every
    // caller gets prepared materials without a separate ensure step).
    // Same reasoning for the neutron side: the CPU gets its temperature widened
    // as a side effect of `calculate_macroscopic_xs` in `run_internal`, which
    // this path skips, so a material relabelled after its data was loaded would
    // reach `extract_material_xs` with reactions it never parsed in and fail
    // with `TemperatureNotLoaded`. No-op when nothing needs widening.
    model
        .ensure_neutron_temperatures_for_gpu()
        .map_err(GpuDispatchError::NeutronDataPrep)?;
    model
        .ensure_photon_data_for_gpu()
        .map_err(GpuDispatchError::PhotonDataPrep)?;
    #[cfg(target_os = "macos")]
    return Err(yamc_gpu::GpuInitError::NoF64Adapter.into());
    #[cfg(not(target_os = "macos"))]
    super::launch::run(model, device, settings)
}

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

/// Warn when several MPI ranks will auto-select the same GPU.
///
/// The launch chunks are partitioned across ranks, so the total
/// work is right; but every rank auto-selecting the same adapter means they
/// time-slice one device, which is SLOWER than running serially (measured on one
/// RADV adapter: 2M histories took 6.1 s at one rank and 12.6 s at two, for the
/// same total work). The speedup comes from one rank per device, which needs the
/// adapter pinned per rank via `compute='<adapter name>'` (see
/// `yamc.parallel.list_gpu_adapters()`) or by restricting each rank's visible
/// devices.
///
/// Silent when the caller already pinned an adapter, and for a single rank.
fn warn_if_ranks_share_one_device(device: Option<&str>, verbose: bool) {
    if device.is_some() {
        return;
    }
    let ctx = crate::mpi_context::MpiContext::init();
    if ctx.size() <= 1 || !ctx.is_root() || !verbose {
        return;
    }
    yamc_nuclide::output::warn(format!(
        "{} MPI ranks are each auto-selecting a GPU, so they will share \
         one device and time-slice it -- the histories are partitioned across \
         ranks, but sharing a device is slower than running on one rank. Pin one \
         adapter per rank with compute='<adapter name>' (see \
         yamc.parallel.list_gpu_adapters()), or restrict each rank's visible \
         devices.",
        ctx.size(),
    ));
}

/// Warn when the model requests a non-Surface tracking mode. The GPU
/// neutron and photon kernels always surface-track and have no Woodcock
/// (delta) / Hybrid analogue, so a `tracking_mode = Woodcock | Hybrid`
/// request is not applied. The returned flux is still unbiased (surface
/// tracking and Woodcock/Hybrid are different estimators of the same
/// quantity), so this is a notice, not a hard error: rejecting would remove
/// a working, numerically-correct capability. Printed once per run at every
/// verbosity, because `Verbose` governs progress output, not whether the
/// user is told their setting was ignored. Surface tracking (the default) is silent.
fn warn_if_tracking_mode_ignored(tracking_mode: crate::model::TrackingMode) {
    use crate::model::TrackingMode;
    if tracking_mode == TrackingMode::Surface {
        return;
    }
    yamc_nuclide::output::warn(format!(
        "GPU transport ignores tracking_mode={tracking_mode} and surface-tracks; \
         the flux is unbiased but the requested tracking method is not used. Set \
         tracking_mode=Surface to silence this, or run on CPU for true Woodcock/Hybrid \
         tracking."
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_on_gpu_accepts_survival_biasing() {
        // The neutron kernel supports survival biasing (implicit capture), so
        // it must NOT be rejected by the variance-reduction gate. The empty
        // fixture has no GPU / sources, so the run still errors -- just not
        // with `VarianceReductionUnsupported`. Checked before GPU init, so
        // this runs without hardware.
        let geometry = crate::geometry::Geometry::new(Vec::new(), Vec::new()).unwrap();
        let mut model = Model::new(geometry, Vec::new(), Vec::new());
        model.variance_reduction.push(
            crate::variance_reduction::VarianceReduction::SurvivalBiasing(Default::default()),
        );
        let err = run_on_gpu(&mut model, &crate::model::TransportSettings::default()).unwrap_err();
        assert!(
            !matches!(err, GpuDispatchError::VarianceReductionUnsupported),
            "survival biasing must be accepted by the VR gate, got {err:?}"
        );
    }
}
