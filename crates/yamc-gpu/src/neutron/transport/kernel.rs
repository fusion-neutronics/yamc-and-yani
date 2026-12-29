//! The neutron transport kernel: one history from its source to its end, a step
//! at a time. The stages of a step are functions of their own, here and in
//! `common`, where those the photon kernel has too are.
//!
//! The `twin` runs the same histories on the CPU, in the same stages, from the
//! same random numbers and through `yamc_physics`, and the tests compare the
//! two.

use cubecl::prelude::*;

use super::collision::collide;
use super::cross_sections::{
    grid_point, hold_band, in_probability_table, is_void, no_band, step_xs,
};
use super::emission::{bank_decay_photon, bank_prompt_photons};
use super::pending::{
    next_pending, none_pending, pause_pending, resume_pending, Pending, PENDING_F64S, PENDING_U32S,
};
use super::scoring::score_flight;
use super::tables::*;
use crate::common::dispatch_slices::{PausedLayout, PAUSED_QUEUED};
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

/// Bank slots kept free for each thread while histories fly, more than one
/// step banks: a collision's secondary photons, or its fission progeny.
pub(super) const BANK_SLOTS_PER_STEP: u64 = 32;

/// What a paused history keeps besides what both kernels do: whether it is
/// truncated and holds a resonance band, the band's two floats, and the stack
/// of (n,xn) secondaries.
pub(super) const PAUSED_LAYOUT: PausedLayout = PausedLayout {
    u32s: PAUSED_OWN_U32S + 2 + PENDING_U32S,
    f64s: PAUSED_OWN_F64S + 2 + PENDING_F64S,
};
const PAUSE_U32S: usize = PAUSED_LAYOUT.u32s;
const PAUSE_F64S: usize = PAUSED_LAYOUT.f64s;

/// Whether any of the history is left to fly: this particle, or one waiting.
#[cube]
fn has_more(walk: &Walk, pending: &Pending, splits: &Splits, max_steps: u32) -> bool {
    let alive = walk.alive.read();
    let step = walk.step.read();
    let waiting = pending.len.read() + splits.len.read();
    (alive == 1u32 && step < max_steps) || waiting > 0u32
}

#[cube(launch)]
pub(crate) fn multi_cell_transport_kernel(
    source: Source,
    // Which histories this dispatch runs (see `resume::claim_history`).
    launch_range: &mut [u32],
    geometry: Geometry,
    materials: Materials,
    fission_eout: FissionSpectra,
    reactions: Reactions,
    angle: AngleTables,
    eout: OutgoingEnergies,
    corr: CorrelatedTables,
    elastic_angle: AngleTables,
    km: KalbachMann,
    evap: Evaporation,
    maxwell: Maxwell,
    watt: Watt,
    urr: ProbabilityTables,
    tallies: Tallies,
    rates: ReactionRates,
    // Survival biasing and weight windows (layout in
    // `neutron::variance_reduction`), each with a flag. Off, neither reads
    // anything more or draws a random number.
    vr_params: &[f64],
    // One element: how many kT a neutron has to have for the atoms it scatters
    // off to be taken as at rest.
    free_gas_threshold: &[f64],
    coupled: PhotonProduction,
    photon_angle: AngleTables,
    photon_eout: PhotonSpectra,
    decay: DecayProduction,
    nuclides: Nuclides,
    sab: ThermalTables,
    // One element: 1 when a fission makes separate neutrons, the walk going on
    // as one and the rest banked, and 0 when the one carries the weight of all.
    fission_bank_enabled: &[u32],
    mut bank: Bank,
    mut ends: Ends,
    mut scores: Scores,
    mut lost: Lost,
    mut paused: Paused,
    #[comptime] max_steps: u32,
    // When true, accumulate each history's per-bin total in a thread-private
    // touched-list (+ global spill) and flush `sum` + `sum_sq` at history end
    // instead of a per-step atomic add. `scores.tally_out` is then sized
    // `3 * total_out_len`: the first block holds `sum` (linear fixed-point,
    // `tallies.fixed_point_scales[t]`), the other two `sum_sq` in two words
    // (`crate::common::sum_sq`). Off => byte-identical per-step path.
    #[comptime] per_history_var: bool,
    // Per-history spill capacity (`total_out_len - PERHIST_K`, clamped to
    // `>= 0`). Comptime so the per-thread base `pos * spill_cap`
    // folds to a constant stride.
    #[comptime] spill_cap: u32,
    // Per-source variance mode. When true the history flush
    // targets `scores.src_acc` keyed by `scores.source_idx` instead of the sum/sum_sq halves
    // of `scores.tally_out`. Implies `per_history_var` (the touched-list still gathers
    // each thread's own steps).
    #[comptime] per_source_var: bool,
    // Per-source accumulator row stride (= `total_out_len`). Comptime so the
    // per-source base `scores.source_idx[i] * total_bins` folds cleanly.
    #[comptime] total_bins: u32,
    // Mesh-tally variance path. When true, every tally contribution (each voxel
    // crossing of a track-length mesh tally, or a single bin for a non-mesh
    // tally) is atomic-added, in the SUM fixed-point scale, DIRECTLY into
    // `scores.src_acc[scores.source_idx[i] * total_bins + flat_idx]` -- bypassing the
    // touched-list entirely (no O(distinct^2) dedup, no per-thread spill). The
    // host squares each source's grand total at finalize (per-source variance,
    // exactly as the fissile per-source path). Set together with `per_source_var`
    // (the host uses the same scores.src_acc/scores.source_idx/finalize infrastructure);
    // `spill_cap` is 0 and the touched-list stays empty, so the history-end
    // flush is a no-op. Only mesh models use this; non-mesh launches keep the
    // per-history / per-source touched-list path (byte-identical).
    #[comptime] mesh_direct: bool,
    // Some entry is a surface current (`is_collision == ESTIMATOR_SURFACE`),
    // so each surface crossing is scored into the entries naming that surface.
    // Off => no crossing scoring is compiled at all (byte-identical).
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
    let band = no_band();
    // The rest of the history: every secondary but a fission's stays in this
    // thread, so each history's variance is of all it makes, as on the CPU.
    let mut pending = none_pending();
    let splits = no_splits(ABSOLUTE_POS * PAUSE_U32S, ABSOLUTE_POS * PAUSE_F64S);
    let mut history = new_history(
        pos,
        &scores,
        spill_cap,
        total_bins,
        per_source_var || mesh_direct,
        resumable,
    );
    // Whether any particle of the history ran out of steps.
    let mut truncated = 0u32;

    let own_u = splits.u32s + PAUSED_OWN_U32S;
    let own_f = splits.f64s + PAUSED_OWN_F64S;
    let queued = splits.u32s + PAUSED_QUEUED;
    if resumable && claim.resumed == 1u32 {
        resume(&walk, &splits, &mut history, &paused);
        resume_pending(&mut pending, &paused, queued, own_u + 2, own_f + 2);
        truncated = paused.u32s[own_u];
        band.held.store(paused.u32s[own_u + 1]);
        band.xi.store(paused.f64s[own_f]);
        band.energy.store(paused.f64s[own_f + 1]);
    }
    // The steps left in this dispatch; without a limit, never spent.
    let mut steps_left = 1u32;
    if resumable {
        steps_left = launch_range[0];
    }
    // The bank fill at which every history pauses, so the host can empty the
    // bank before it overflows: room is kept for what each thread may bank in
    // the step it is on. Only a run that banks photons or fission progeny
    // checks; the rest bank next to nothing.
    let mut bank_full = 0u64;
    if resumable
        && (coupled.enabled[0] != 0u32
            || decay.enabled[0] != 0u32
            || fission_bank_enabled[0] != 0u32)
    {
        let slots = (bank.f64s.len() / 8) as u64;
        let threads = ((launch_range.len() - 1) / 2) as u64;
        let mut reserve = threads * BANK_SLOTS_PER_STEP;
        if reserve > slots / 2u64 {
            reserve = slots / 2u64;
        }
        bank_full = slots - reserve;
    }
    // Not called in the loop's condition: cubecl branches at an `&&` that calls
    // something, and makes invalid SPIR-V of a branch there.
    let mut flying = has_more(&walk, &pending, &splits, max_steps);
    while flying && steps_left > 0u32 {
        if resumable {
            steps_left -= 1u32;
            // This step still runs, so every dispatch moves its histories on.
            if bank_full > 0u64 && bank.count[0].load() >= bank_full {
                steps_left = 0u32;
            }
        }
        // 1. The next particle of the history, if this one is done. Split copies
        // wait until no (n,xn) secondary does.
        if walk.alive.read() == 0u32 || walk.step.read() >= max_steps {
            if walk.alive.read() == 1u32 {
                truncated = 1u32;
            }
            if pending.len.read() > 0u32 {
                next_pending(&pending, &walk);
            } else if resumable {
                next_copy(&walk, &splits, &mut paused);
            }
            band.held.store(0u32);
            splits.due.store(0u32);
        }

        // 2. Where it is, and its weight window's check there if one is due.
        let cell = locate(&geometry, &walk);
        if resumable && splits.due.read() != 0u32 && cell != u32::MAX {
            let may_split = !is_void(&materials, geometry.cell_to_material[cell as usize]);
            apply_window(vr_params, may_split, &walk, &splits, &mut paused);
        }
        splits.due.store(0u32);

        if cell == u32::MAX {
            record_lost(&walk, &mut lost);
        } else if walk.alive.read() == 1u32 {
            walk.last_cell.store(cell);
            // 3. The cross sections there.
            let energy = walk.energy.read();
            let log_e = ln_f64(energy);
            let mat_idx = geometry.cell_to_material[cell as usize];
            let at = grid_point(&materials, &nuclides, mat_idx, energy, log_e);
            let in_table = in_probability_table(&urr, &at, energy);
            if in_table {
                hold_band(&band, &walk);
            }
            let urr_base = band.xi.read();
            let xs = step_xs(&materials, &nuclides, &urr, &at, energy, in_table, urr_base);

            // 4. Fly to the first of a collision, a surface and a window face.
            let to_collision = -ln_f64(draw(&walk.rng)) / xs.total;
            let ahead = surface_ahead(&geometry, &walk, cell);
            let mut collides = to_collision < ahead.distance;
            let mut distance = ahead.distance;
            if collides {
                distance = to_collision;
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
                &rates,
                &materials,
                &nuclides,
                &urr,
                &at,
                &xs,
                urr_base,
                n_cells,
                cell,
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
                    &rates,
                    &materials,
                    &nuclides,
                    &urr,
                    &at,
                    &xs,
                    urr_base,
                    n_cells,
                    cell,
                    &walk,
                    stop.distance,
                    log_e,
                    &mut scores,
                    &mut history,
                    true,
                    mesh_direct,
                    per_history_var,
                );
                if coupled.enabled[0] == 1u32 {
                    bank_prompt_photons(
                        &coupled,
                        &photon_angle,
                        &photon_eout,
                        &urr,
                        &nuclides,
                        &at,
                        &xs,
                        urr_base,
                        &walk,
                        cell,
                        history.source_idx,
                        &mut bank,
                    );
                }
                if decay.enabled[0] == 1u32 {
                    bank_decay_photon(
                        &decay,
                        &urr,
                        &nuclides,
                        &at,
                        &xs,
                        urr_base,
                        &walk,
                        cell,
                        history.source_idx,
                        &mut bank,
                    );
                }
                collide(
                    &walk,
                    &mut pending,
                    cell,
                    history.source_idx,
                    &at,
                    &xs,
                    in_table,
                    urr_base,
                    &materials,
                    &nuclides,
                    &urr,
                    &sab,
                    &elastic_angle,
                    &reactions,
                    &angle,
                    &eout,
                    &corr,
                    &km,
                    &evap,
                    &maxwell,
                    &watt,
                    &fission_eout,
                    vr_params,
                    free_gas_threshold,
                    fission_bank_enabled,
                    &mut bank,
                );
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
        walk.step.store(walk.step.read() + 1u32);
        flying = has_more(&walk, &pending, &splits, max_steps);
    }

    if resumable && flying {
        pause(&walk, &splits, &history, &mut paused, launch_range);
        pause_pending(&pending, &mut paused, queued, own_u + 2, own_f + 2);
        paused.u32s[own_u] = truncated;
        paused.u32s[own_u + 1] = band.held.read();
        paused.f64s[own_f] = band.xi.read();
        paused.f64s[own_f + 1] = band.energy.read();
        terminate!();
    }

    if per_history_var {
        flush_history(&history, &tallies, &mut scores, pos, per_source_var);
    }
    end_history(&walk, truncated == 1u32, &mut ends, pos, resumable);
}
