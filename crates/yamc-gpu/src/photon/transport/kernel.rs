//! The photon transport kernel: one history from its source to its end, a step
//! at a time, with the secondary photons its collisions make (`collision.rs`).
//! The geometry, the scoring, the weight windows and pausing are in `common`,
//! shared with the neutron kernel.
//!
//! The kinetic energy of charged particles is deposited where they are made,
//! less the bremsstrahlung they give.

use super::collision::{
    collide, next_secondary, no_secondaries, pause_secondaries, resume_secondaries, Secondaries,
};
use super::cross_sections::{grid_point, is_void, step_xs};
use super::scoring::{score_deposit, score_flight};
use super::tables::*;
use crate::common::dispatch_slices::{PausedLayout, PAUSED_QUEUED, PAUSED_STACK_U32S, SPLIT_U32S};
use crate::common::launch::{Ends, Geometry, Lost, Paused, Scores, Tallies};
use crate::common::lost_particles::record_lost;
use crate::common::pcg32::draw;
use crate::common::polyfills::ln_f64;
use crate::common::resume::{claim_history, pause, resume, PAUSED_OWN_F64S, PAUSED_OWN_U32S};
use crate::common::scoring::{flush_history, new_history, score_surface_crossing};
use crate::common::walk::{advance, cross, end_history, locate, source_walk, surface_ahead, Walk};
use crate::common::weight_windows::{
    apply_window, next_copy, no_splits, window_stop, Splits, WW_DUE_COLLISION,
};
use crate::neutron::variance_reduction::WW_STACK;
use cubecl::prelude::*;

/// `m_e · c²` in eV (CODATA 510 998.95 eV) -- used to convert photon energy
/// to the dimensionless `α = E / m_e c²` Klein-Nishina parameter and as the
/// energy of each e+ annihilation photon. Must equal the CPU constant
/// (`yamc_element::photon::MASS_ELECTRON_EV`) so the 511 keV annihilation line
/// lands in the same tally bin on both backends.
pub const MASS_ELECTRON_EV: f64 = 0.510_998_950_00e6;

/// `h · c` in eV·angstrom -- used in the Rayleigh momentum-transfer
/// parameter `x = (m_e/hc) · α · sin(θ/2)`.
pub const PLANCK_C_EVA: f64 = 12_398.419_843_320_026;

/// `run_params` slot holding the model's `photon_cutoff_energy` in eV.
/// One buffer carries the per-run scalars so adding another costs a slot
/// rather than a descriptor binding.
pub const PHOTON_PARAM_CUTOFF: usize = 0;
/// `run_params` slot holding the atomic-relaxation tables' subshell slots
/// per element slab ([`crate::GpuAtomicRelaxation::shell_stride`]).
pub const PHOTON_PARAM_AR_SHELL_STRIDE: usize = 1;
/// `run_params` slot holding the atomic-relaxation tables' transition slots
/// per subshell ([`crate::GpuAtomicRelaxation::trans_stride`]).
pub const PHOTON_PARAM_AR_TRANS_STRIDE: usize = 2;
/// Index of the flag for photons born in neutrons' collisions, which play their
/// window at birth.
pub(super) const PHOTON_PARAM_WINDOW_AT_BIRTH: usize = 3;
/// Length of the kernel's `run_params` buffer.
pub const PHOTON_RUN_PARAMS_LEN: usize = 4;

/// Per-thread cascade stack capacity. Holds secondaries (TTB brem
/// photons, fluorescent X-rays, e+ annihilation pair) that the
/// kernel produces before the primary dies. Bounded so the array
/// fits comfortably in thread-local storage / registers; sized for
/// the worst-case event we currently handle, which is a single
/// high-energy pair-production event in a high-Z medium (~2 × 511
/// keV annihilation photons + ~5-10 brem photons each from the e+
/// and e- TTB samplers + room for one extra cascade generation).
/// 16 covers this comfortably without the 60-byte-per-slot stack
/// blowing register pressure at workgroup size 128.
pub const PHOTON_CASCADE_STACK_CAP: u32 = 16;

/// Per-material stride for the incoherent-form-factor `(x, S)`
/// table. Must match `yamc_gpu::incoherent_form_factor_xs::MAX_INCOHERENT_FF`.
pub const IFF_MAX_POINTS: u32 = 64;

/// Inverse fine-structure constant. Used by the Compton Doppler
/// sampler (same convention as CPU `yamc-element::photon`).
pub const FINE_STRUCTURE: f64 = 137.035_999_084;

/// Per-material shell-table stride for Doppler. Must match
/// `yamc_gpu::MAX_COMPTON_SHELLS` exactly.
pub const DOP_MAX_SHELLS: u32 = 32;
/// Per-(material, shell) pz-table stride. Must match
/// `yamc_gpu::MAX_COMPTON_PZ`.
pub const DOP_MAX_PZ: u32 = 64;
/// Per-(material, shell) relaxation-subshell stride. Must match
/// `yamc_gpu::MAX_COMPTON_RELAX` (the j = l +/- 1/2 doublet, so 2).
pub const DOP_MAX_RELAX: u32 = 2;

/// What a paused history keeps besides what both kernels do: its photon's parent
/// nuclide and generation, then the stack of secondaries.
pub(super) const PAUSED_LAYOUT: PausedLayout = PausedLayout {
    u32s: PAUSED_OWN_U32S + 2 + PHOTON_CASCADE_STACK_CAP as usize,
    f64s: PAUSED_OWN_F64S + 8 * PHOTON_CASCADE_STACK_CAP as usize,
};
const PAUSE_U32S: usize = PAUSED_LAYOUT.u32s;
const PAUSE_F64S: usize = PAUSED_LAYOUT.f64s;
/// Where the same two are of a split's entry, from its first field.
const SPLIT_PARENT: usize = PAUSED_STACK_U32S + (SPLIT_U32S - 2) * WW_STACK;
const SPLIT_DEPTH: usize = SPLIT_PARENT + WW_STACK;

/// Whether any of the history is left to fly: this photon, or one waiting. They
/// share one step budget.
#[cube]
fn has_more(walk: &Walk, stack: &Secondaries, splits: &Splits, max_steps: u32) -> bool {
    let alive = walk.alive.read();
    let step = walk.step.read();
    let waiting = stack.len.read() + splits.len.read();
    step < max_steps && (alive == 1u32 || waiting > 0u32)
}

#[cube(launch)]
pub(super) fn multi_cell_photon_transport_kernel(
    source: PhotonSourceTables,
    // Which histories this dispatch runs (see `resume::claim_history`).
    launch_range: &mut [u32],
    geometry: Geometry,
    materials: PhotonMaterials,
    rayleigh: Rayleigh,
    tallies: Tallies,
    parents: ParentBins,
    ttb: ThickTarget,
    dop: DopplerProfiles,
    iff: IncoherentFormFactors,
    ar: AtomicRelaxation,
    pair: PairProduction,
    // Per-run scalars the kernel needs at runtime, packed into one binding so
    // future additions do not each cost a descriptor. Slot layout:
    //   0 = `photon_cutoff_energy` (eV): photons at or below this are killed at
    //       the top of the step and never emitted as secondaries, mirroring the
    //       CPU's `photon_cutoff` threading through `transport/photon.rs`.
    run_params: &[f64],
    // Photon weight windows, packed as `neutron::variance_reduction` packs a
    // neutron's (only its window part is read here).
    vr_params: &[f64],
    mut ends: Ends,
    mut scores: Scores,
    mut lost: Lost,
    mut paused: Paused,
    #[comptime] max_steps: u32,
    // When true (PerHistory or PerSource), accumulate each history's per-bin total
    // in a thread-private touched-list (+ global spill) and flush at history end
    // instead of a per-step atomic add.
    #[comptime] per_history_var: bool,
    // Per-history spill capacity (`total_out_len - PERHIST_K`, clamped `>= 0`).
    #[comptime] spill_cap: u32,
    // PerSource: flush targets `scores.src_acc` keyed by `scores.source_idx` instead of the
    // sum/sum_sq blocks of `scores.tally_out`. Implies `per_history_var`.
    #[comptime] per_source_var: bool,
    // `scores.src_acc` row stride (= `total_out_len`).
    #[comptime] total_bins: u32,
    // Mesh-tally variance path. When true, each tally contribution
    // (each voxel crossing of a track-length mesh tally, or a single bin for a
    // non-mesh tally) is atomic-added DIRECTLY into `scores.src_acc[scores.source_idx*
    // total_bins + flat_idx]`, bypassing the touched-list (no O(distinct^2)
    // dedup for a many-voxel mesh step). Set together with the per-source host
    // layout; `spill_cap` is 0 so the history-end flush is a no-op. Mirrors the
    // neutron kernel's `mesh_direct`.
    #[comptime] mesh_direct: bool,
    // Some entry is a surface current, so each crossing is scored (mirrors
    // the neutron kernel's switch). Off => nothing compiled, byte-identical.
    #[comptime] surface_tallies: bool,
    // Weight windows are on, so one history may fly thousands of split copies,
    // more than a driver's watchdog allows one dispatch: a history pauses at
    // the dispatch's step limit and goes on in the next, exactly as it would
    // have. Off => nothing compiled.
    #[comptime] resumable: bool,
) {
    let claim = claim_history(source.seeds.len(), launch_range, resumable);
    let pos = claim.history;
    if pos >= source.seeds.len() {
        terminate!();
    }
    // More than one thread may fly parts of one history, and any of them may
    // find it did not finish.
    if resumable && claim.resumed == 0u32 {
        ends.alive[pos] = 0u32;
    }

    let n_cells = (geometry.cell_aabbs.len() / 6) as u32;
    let walk = source_walk(
        &source.energies,
        &source.positions,
        &source.directions,
        &source.weights,
        &source.seeds,
        pos,
    );
    // The radionuclide whose decay the photon is of, for the tallies' parent
    // filters: 0 for none, as of every photon made in transport.
    let parent = RuntimeCell::<u32>::new(source.parents[pos]);
    // Its generation, and the secondary photons still to fly.
    let depth = RuntimeCell::<u32>::new(0u32);
    let mut stack = no_secondaries();
    let splits = no_splits(ABSOLUTE_POS * PAUSE_U32S, ABSOLUTE_POS * PAUSE_F64S);
    if run_params[PHOTON_PARAM_WINDOW_AT_BIRTH] != 0.0 {
        splits.due.store(WW_DUE_COLLISION);
    }
    let mut history = new_history(
        pos,
        &scores,
        spill_cap,
        total_bins,
        per_source_var || mesh_direct,
        resumable,
    );

    let own_u = splits.u32s + PAUSED_OWN_U32S;
    let own_f = splits.f64s + PAUSED_OWN_F64S;
    let queued = splits.u32s + PAUSED_QUEUED;
    if resumable && claim.resumed == 1u32 {
        resume(&walk, &splits, &mut history, &paused);
        resume_secondaries(&mut stack, &paused, queued, own_u + 2, own_f);
        parent.store(paused.u32s[own_u]);
        depth.store(paused.u32s[own_u + 1]);
    }
    // The steps left in this dispatch; without a limit, never spent.
    let mut steps_left = 1u32;
    if resumable {
        steps_left = launch_range[0];
    }
    // Not called in the loop's condition (see the neutron kernel's).
    let mut flying = has_more(&walk, &stack, &splits, max_steps);
    while flying && steps_left > 0u32 {
        if resumable {
            steps_left -= 1u32;
        }
        if walk.energy.read() < run_params[PHOTON_PARAM_CUTOFF] {
            walk.alive.store(0u32);
        }
        // 1. The next photon of the history, if this one is done. Split copies
        // wait until no secondary does, and have a step budget of their own.
        if walk.alive.read() == 0u32 {
            if stack.len.read() > 0u32 {
                depth.store(next_secondary(&stack, &walk));
                parent.store(0u32);
                splits.due.store(0u32);
            } else if resumable && splits.len.read() > 0u32 {
                let entry = splits.u32s + (splits.len.read() - 1u32) as usize;
                parent.store(paused.u32s[entry + SPLIT_PARENT]);
                depth.store(paused.u32s[entry + SPLIT_DEPTH]);
                next_copy(&walk, &splits, &mut paused);
            }
        }

        // `#[cube]` has no `continue`.
        if walk.alive.read() == 1u32 {
            // 2. Where it is, and its weight window's check there if one is due.
            let cell = locate(&geometry, &walk);
            if resumable && splits.due.read() != 0u32 && cell != u32::MAX {
                let may_split = !is_void(&materials, geometry.cell_to_material[cell as usize]);
                let entries = splits.len.read();
                apply_window(vr_params, may_split, &walk, &splits, &mut paused);
                if splits.len.read() > entries {
                    let entry = splits.u32s + entries as usize;
                    paused.u32s[entry + SPLIT_PARENT] = parent.read();
                    paused.u32s[entry + SPLIT_DEPTH] = depth.read();
                }
            }
            splits.due.store(0u32);

            if cell == u32::MAX {
                record_lost(&walk, &mut lost);
            } else if walk.alive.read() == 1u32 {
                walk.last_cell.store(cell);
                // 3. The cross sections there.
                let mat_idx = geometry.cell_to_material[cell as usize];
                let energy = walk.energy.read();
                let log_e = ln_f64(energy);
                let at = grid_point(&materials, log_e);
                let xs = step_xs(&materials, &at, mat_idx);

                // 4. Fly to the first of a collision, a surface and a window
                // face.
                let xi = draw(&walk.rng);
                let ahead = surface_ahead(&geometry, &walk, cell);
                let mut collides = false;
                let mut distance = ahead.distance;
                if xs.total > 0.0 {
                    let to_collision = -ln_f64(xi) / xs.total;
                    if to_collision < distance {
                        collides = true;
                        distance = to_collision;
                    }
                }
                let stop = window_stop(
                    vr_params,
                    &walk,
                    &splits,
                    distance,
                    ahead.distance,
                    xs.total > 0.0,
                );
                if stop.stops {
                    collides = false;
                }
                score_flight(
                    &tallies,
                    &parents,
                    &xs,
                    n_cells,
                    cell,
                    parent.read(),
                    &walk,
                    stop.distance,
                    log_e,
                    &mut scores,
                    &mut history,
                    false,
                    mesh_direct,
                    per_history_var,
                );
                advance(&walk, stop.distance);
                walk.on_surface.store(u32::MAX);

                // 5. Collide or cross.
                if collides {
                    score_flight(
                        &tallies,
                        &parents,
                        &xs,
                        n_cells,
                        cell,
                        parent.read(),
                        &walk,
                        stop.distance,
                        log_e,
                        &mut scores,
                        &mut history,
                        true,
                        mesh_direct,
                        per_history_var,
                    );
                    let deposit = collide(
                        &walk,
                        &mut stack,
                        depth.read(),
                        mat_idx,
                        &at,
                        &xs,
                        &materials,
                        &rayleigh,
                        &iff,
                        &dop,
                        &ar,
                        &ttb,
                        &pair,
                        run_params,
                    );
                    if deposit != 0.0 {
                        score_deposit(
                            &tallies,
                            &parents,
                            n_cells,
                            cell,
                            parent.read(),
                            &walk,
                            energy,
                            log_e,
                            deposit,
                            &mut scores,
                            &mut history,
                            mesh_direct,
                            per_history_var,
                        );
                    }
                    splits.due.store(WW_DUE_COLLISION);
                } else if !stop.stops {
                    if surface_tallies {
                        score_surface_crossing(
                            &geometry,
                            &tallies,
                            ahead.surface,
                            &walk,
                            log_e,
                            &mut scores,
                            &mut history,
                            mesh_direct,
                            per_history_var,
                        );
                    }
                    cross(&geometry, ahead.surface, vr_params, &walk, &splits);
                }
            }
        }
        walk.step.store(walk.step.read() + 1u32);
        flying = has_more(&walk, &stack, &splits, max_steps);
    }

    if resumable && flying {
        pause(&walk, &splits, &history, &mut paused, launch_range);
        pause_secondaries(&stack, &mut paused, queued, own_u + 2, own_f);
        paused.u32s[own_u] = parent.read();
        paused.u32s[own_u + 1] = depth.read();
        terminate!();
    }

    if per_history_var {
        flush_history(&history, &tallies, &mut scores, pos, per_source_var);
    }
    // Any left waiting ran out of steps.
    let waiting = stack.len.read() + splits.len.read();
    end_history(&walk, waiting > 0u32, &mut ends, pos, resumable);
}
