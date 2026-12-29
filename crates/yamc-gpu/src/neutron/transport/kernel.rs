//! The neutron transport kernel: one history from its source to its end, a step
//! at a time. The stages of a step are functions of their own, here and in
//! `common`.
//!
//! `cpu.rs` runs the same histories on the CPU, from the same random numbers and
//! through `yamc_physics`, and the tests compare the two.

use cubecl::prelude::*;

use super::cross_sections::{
    grid_point, in_probability_table, on_fine_grid, step_xs, struck_nuclide,
};
use super::elastic::scatter_elastically;
use super::emission::{bank_decay_photon, bank_particle, bank_prompt_photons, deflect};
use super::fission::{bank_progeny, fission_channel, progeny_energy, stochastic_round};
use super::inelastic::{excited_level, outgoing_neutron};
use super::scoring::score_flight;
use super::tables::*;
use super::*;
use crate::common::geometry::bvh_cell_finding::find_cell;
use crate::common::geometry::surface_distance::nearest_surface;
use crate::common::launch::{Ends, Geometry, Lost, Paused, Scores, Tallies};
use crate::common::particle_bank::{BANK_GEN_NXN_SPILL, PTYPE_NEUTRON};
use crate::common::pcg32::draw;
use crate::common::polyfills::ln_f64;
use crate::common::scoring::{
    flush_history, new_history, pause_history, resume_history, score_surface_crossing, PERHIST_K,
};
use crate::neutron::transport::roulette::weight_cutoff_roulette;
use crate::neutron::transport::windows::{WW_DUE_COLLISION, WW_DUE_STOP, WW_DUE_SURFACE};
use crate::neutron::variance_reduction::{WW_SPLIT_COPIES_PER_HISTORY, WW_STACK, WW_STACK_U32};

/// Bank slots kept free for each thread while histories fly, more than one
/// step banks: a collision's secondary photons, or its fission progeny.
pub(super) const BANK_SLOTS_PER_STEP: u64 = 32;

/// Floats and integers a history paused at its dispatch's step limit keeps:
/// its neutron and counters, the (n,xn) and window-split stacks, and the tally
/// bins it has touched. The kernel writes and reads them at the offsets its
/// pause block spells out, which the assertion below ties to the stack sizes.
pub(super) const PAUSE_F64S: usize = 10 + 8 * PEND_SLOTS + 8 * WW_STACK + PERHIST_K as usize;
pub(super) const PAUSE_U32S: usize = 19 + 2 * PEND_SLOTS + 4 * WW_STACK + PERHIST_K as usize;
const _: () = assert!(PEND_SLOTS == 4 && WW_STACK == 16);
/// Where the pause below puts what sharing a history's copies reads.
pub(super) const PAUSED_LAYOUT: crate::common::dispatch_slices::PausedLayout =
    crate::common::dispatch_slices::PausedLayout {
        u32s: PAUSE_U32S,
        f64s: PAUSE_F64S,
        alive: 6,
        queued: 9,
        held: 11,
        made: 12,
        stack_len: 10,
        stack_depth: WW_STACK,
        stack_u32s: 19 + 2 * PEND_SLOTS,
        stack_u32_fields: 4,
        first_field: 2,
        stack_f64s: 10 + 8 * PEND_SLOTS,
        stack_f64_fields: 8,
    };

// `#[cube]` lowers neither `clamp` nor every `*=` for a float.
#[allow(clippy::manual_clamp, clippy::assign_op_pattern, clippy::identity_op)]
#[cube(launch)]
pub(crate) fn multi_cell_transport_kernel(
    source: Source,
    // This dispatch's slice of the launch, `[start, end)` histories (see
    // `crate::common::dispatch_slices`).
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
    // ----------------------- variance reduction -----------------------------
    // Survival biasing and weight windows, gated each by a flag (layout in
    // `neutron::variance_reduction`):
    //   [0] survival biasing on (`1.0`) or off, [1] weight_cutoff,
    //   [2] weight_survive, [3] weight windows on or off, then the windows.
    // When `vr_params[0] == 0.0` the reaction-selection block takes the
    // analog absorption-kill branch with the SAME RNG schedule and the
    // post-collision roulette is skipped (no extra draw), and when
    // `vr_params[3] == 0.0` no window is read or drawn for, so a run without
    // either stays byte-identical. With survival biasing on:
    //   - implicit capture: capture is never a terminal event; the
    //     scatter/fission selection is renormalised over
    //     `(sigma_e + sigma_i + sigma_f)` (the capture mass dropped) and the
    //     weight is multiplied by `(sigma_e + sigma_i + sigma_f) / sigma_t`
    //     (the GPU twin of CPU `weight *= xs.scatter / xs.total`; the fission
    //     branch still applies `weight *= nu_bar` downstream, the GPU's
    //     pre-discount fission-bank equivalent). A pure absorber at this
    //     energy (`sigma_e + sigma_i + sigma_f == 0`) still terminates.
    //   - weight-cutoff roulette: after the collision is fully processed, a
    //     still-alive particle below `weight_cutoff` is rouletted (one draw,
    //     only below the cutoff) -- survive with probability
    //     `weight / weight_survive` at `weight_survive`, else killed.
    // With weight windows on, a still-alive particle is then checked against
    // its window: roulette below it (or below the floor), split above it.
    vr_params: &[f64],
    // Free-gas resonance/thermal cutoff multiplier (model option, default
    // 400.0), a single-element buffer. The free-gas branch treats the target
    // as a free Maxwell gas below `free_gas_threshold[0] * kt` and as a cold
    // target at/above it. Passed as a 1-element f64 buffer (like
    // `vr_params`) because cubecl comptime values must be `Hash` and
    // `f64` is not; the CPU twin reads the same value from `TransportInputs`.
    free_gas_threshold: &[f64],
    coupled: PhotonProduction,
    photon_angle: AngleTables,
    photon_eout: PhotonSpectra,
    decay: DecayProduction,
    nuclides: Nuclides,
    sab: ThermalTables,
    // Runtime gate for the device fission bank (1 element). When
    // `fission_bank_enabled[0] == 0` the fission branch uses the
    // `weight *= nu_bar` + `FISSION_WEIGHT_CAP` terminator. When `1` it stochastically rounds nu_bar to N, continues
    // ONE chi-sampled progeny in the current walk (weight unchanged), and
    // appends the other N-1 chi-sampled progeny to the device bank tagged as
    // neutrons -- the GPU twin of CPU `sample_fission_neutrons` + `bank_secondary`.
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
    // The history this thread runs: its place in this dispatch's slice of
    // the launch, or the one the host gave it. A launch runs every history
    // exactly as one dispatch would either way.
    let mut pos = ABSOLUTE_POS + launch_range[0] as usize;
    let mut end = launch_range[1] as usize;
    let mut resumed = 0u32;
    if resumable {
        end = source.seeds.len();
        pos = end;
        let entry = 1 + 2 * ABSOLUTE_POS;
        if entry + 1 < launch_range.len() {
            pos = launch_range[entry] as usize;
            resumed = launch_range[entry + 1];
            // Until this dispatch leaves it paused.
            launch_range[entry + 1] = 0u32;
        }
    }
    let pos = pos;
    if pos >= end || pos >= source.seeds.len() {
        terminate!();
    }
    // More than one thread may fly parts of one history, and any of them may
    // find it did not finish.
    if resumable && resumed == 0u32 {
        ends.alive[pos] = 0u32;
    }

    // Per-particle state in registers.
    let i3 = pos * 3;
    let mut energy = source.energies[pos];
    let mut px = source.positions[i3];
    let mut py = source.positions[i3 + 1];
    let mut pz = source.positions[i3 + 2];
    let mut dx = source.directions[i3];
    let mut dy = source.directions[i3 + 1];
    let mut dz = source.directions[i3 + 2];
    // Seed of the walk this thread is currently transporting: the source
    // particle's to begin with, then each popped (n,xn) secondary's own
    // identity-derived seed. It is the parent half of the key
    // `secondary_seed` uses for anything this walk queues.
    let mut walk_seed = source.seeds[pos];
    let mut state = crate::common::pcg32::expand_seed(walk_seed);
    // Secondaries this walk has queued so far == the ordinal the next one
    // takes. Reset on every pop, so each walk numbers its own secondaries
    // from 0 and the numbering does not depend on the drain order.
    let mut walk_secondaries = 0u32;

    // Held URR probability-table band for this walk. The base
    // uniform is drawn ONCE per energy, not once per step, as on the CPU
    // (`Particle.urr_energy` / `urr_random`), so the
    // same isotope keeps one resonance realisation across boundary crossings
    // and void excursions until a collision moves the neutron off that energy.
    // `urr_held` is the CPU's `NO_URR` sentinel in flag form. The two f64
    // registers are seeded from a runtime value (not a literal) because a
    // literal-initialised f64 local is comptime in cubecl and cannot take a
    // runtime assignment; both are overwritten before first use, since
    // `urr_held == 0` forces the initial draw.
    let mut urr_base = source.energies[pos];
    let mut urr_energy = source.energies[pos];
    let mut urr_held = 0u32;

    // alive: 1 = transporting, 0 = absorbed or escaped.
    let mut alive = 1u32;
    let mut n_steps = 0u32;
    // What its scores count for: 1 for a source neutron, the banked weight for
    // a relaunched one.
    let mut weight = source.weights[pos];

    let n_cells: u32 = (geometry.cell_aabbs.len() / 6) as u32;
    let n_bvh_nodes: u32 = (geometry.bvh_aabbs.len() / 6) as u32;
    let n_bvh_unbounded: u32 = geometry.bvh_unbounded.len() as u32;

    // In-thread (n,xn) pending-secondary STACK. Analog
    // multiplicity: an integral multi-neutron yield keeps the walk's weight
    // unchanged and pushes the extra secondaries here; when the current
    // particle dies the thread pops the most recent one and keeps
    // transporting. Every secondary of the history stays in this thread, so
    // per-history variance, per-source-direct mesh scoring, and every dispatch
    // path see one complete history exactly like the CPU's in-history bank.
    // Same LIFO discipline as `yamc_physics::util::bank::ParticleBank`.
    //
    // `pend_n` is the number of secondaries OUTSTANDING, and a pop reclaims its
    // slot, so `PEND_SLOTS` bounds the emission tree's DFS depth rather than
    // its size. Every (n,xn) is endothermic and splits what is left of the
    // incident energy between its products, so the chain bottoms out against
    // the reaction threshold within a few levels and the stack does not fill in
    // practice (`nxn_spill_depth_is_sufficient` measures it). A history that
    // does exceed the depth spills the extra secondary to the device particle
    // bank, tagged `PTYPE_NEUTRON` / `BANK_GEN_NXN_SPILL`, for the host to
    // drain and transport in a later pass -- nothing is dropped and nothing
    // reverts to weight multiplication.
    //
    // `pend_seed` carries each entry's identity-derived collision seed: the
    // thread re-seeds its PCG from it on pop rather than letting the parent's
    // state carry over, so where a secondary is transported (this stack, or a
    // later host pass) cannot change what it samples. 16 bytes of
    // thread-private state beside the 256 the eight f64 arrays already cost.
    let mut pend_seed = Array::<u32>::new(PEND_SLOTS);
    let mut pend_e = Array::<f64>::new(PEND_SLOTS);
    let mut pend_px = Array::<f64>::new(PEND_SLOTS);
    let mut pend_py = Array::<f64>::new(PEND_SLOTS);
    let mut pend_pz = Array::<f64>::new(PEND_SLOTS);
    let mut pend_dx = Array::<f64>::new(PEND_SLOTS);
    let mut pend_dy = Array::<f64>::new(PEND_SLOTS);
    let mut pend_dz = Array::<f64>::new(PEND_SLOTS);
    let mut pend_w = Array::<f64>::new(PEND_SLOTS);
    // The surface each entry has just crossed (`on_surface`): `u32::MAX` but for
    // a copy split where its parent crossed one.
    let mut pend_surface = Array::<u32>::new(PEND_SLOTS);
    let mut pend_n = 0u32;
    // Weight-window split copies still to fly. The copies of one split differ
    // only in the random stream each starts, so one entry holds them all with
    // how many are left, and the stack need only be as deep as splits nest. A
    // split with no entry free is not made: the neutron goes on whole, which
    // loses no weight. The entries live in this thread's slot of the pause
    // buffers, at `ww_f` and `ww_u`, not in private arrays, so a pause need
    // not copy them and the thread's private memory stays small.
    let mut ww_n = 0u32;
    let ww_f = ABSOLUTE_POS * PAUSE_F64S + 42;
    let ww_u = ABSOLUTE_POS * PAUSE_U32S + 27;
    // Weight-window split copies this history holds, against the split
    // budget per history (`vr_params[7]`), as the CPU's bank counts them:
    // each copy made adds one, and each particle a window or floor roulette
    // kills gives one back.
    let mut ww_splits = 0u32;
    // The copies it has made in all, against the limit on those.
    let mut ww_made = 0u32;
    // The window check due at the start of the next step, one of `WW_DUE_*`
    // or 0 for none, and the bin whose window it is at a stop.
    let mut ww_due = 0u32;
    let mut ww_due_bin = 0u32;
    // Per-thread base into the global spill buffers. `spill_cap` is comptime,
    // so this is a constant stride multiply. `usize` to match the kernel's
    // buffer-index type (pos).
    let mut spill_base = pos * spill_cap as usize;
    if resumable {
        spill_base = ABSOLUTE_POS * spill_cap as usize;
    }
    // Per-source variance: the source neutron this thread
    // descends from, and its base row in `scores.src_acc`. Only read/used when
    // `per_source_var` (else `scores.source_idx` is a size-1 dummy). Stamped into every
    // fission progeny this thread banks so descendants inherit it.
    let mut my_source_idx = 0u32;
    if per_source_var || mesh_direct {
        my_source_idx = scores.source_idx[pos];
    }
    let src_base = my_source_idx as usize * total_bins as usize;
    let mut history = new_history(spill_base, src_base);

    // Cell this history occupied on the previous step, for the lost-particle
    // record. `4_294_967_295` = "none yet", i.e. a source particle
    // born outside every cell. Kept as u32 (not f64) so the running
    // read-modify-write is free of the cubecl f64-literal-init quirk; widened
    // at the single record site.
    let mut last_cell = 4_294_967_295u32;

    let mut step = 0u32;
    // Sticky: set when any walk of this history (the primary or a popped
    // (n,xn) secondary) hits `max_steps` while still alive. The pop below
    // resets `alive` and `step` for the next secondary, so `alive` at loop
    // exit alone would only describe the LAST walk and a truncated primary
    // whose secondary then finished normally would go unreported.
    let mut truncated = 0u32;
    // Surface the particle has just crossed (and sits REGION_CROSS_EPS
    // past), u32::MAX for none: its torus distance treats that crossing
    // as an exact root.
    let mut on_surface = 4_294_967_295u32;
    if resumable && resumed == 1u32 {
        // The words in the order the pause below wrote them.
        let pf = ABSOLUTE_POS * PAUSE_F64S;
        let pu = ABSOLUTE_POS * PAUSE_U32S;
        energy = paused.f64s[pf + 0];
        px = paused.f64s[pf + 1];
        py = paused.f64s[pf + 2];
        pz = paused.f64s[pf + 3];
        dx = paused.f64s[pf + 4];
        dy = paused.f64s[pf + 5];
        dz = paused.f64s[pf + 6];
        weight = paused.f64s[pf + 7];
        urr_base = paused.f64s[pf + 8];
        urr_energy = paused.f64s[pf + 9];
        state = ((paused.u32s[pu + 1] as u64) << 32) | (paused.u32s[pu] as u64);
        n_steps = paused.u32s[pu + 2];
        walk_seed = paused.u32s[pu + 3];
        walk_secondaries = paused.u32s[pu + 4];
        urr_held = paused.u32s[pu + 5];
        alive = paused.u32s[pu + 6];
        resume_history(&mut history, &paused, pu + 7, pu + 91, pf + 170);
        pend_n = paused.u32s[pu + 9];
        ww_n = paused.u32s[pu + 10];
        ww_splits = paused.u32s[pu + 11];
        ww_made = paused.u32s[pu + 12];
        ww_due = paused.u32s[pu + 13];
        ww_due_bin = paused.u32s[pu + 14];
        last_cell = paused.u32s[pu + 15];
        step = paused.u32s[pu + 16];
        truncated = paused.u32s[pu + 17];
        on_surface = paused.u32s[pu + 18];
        let mut i = 0u32;
        while i < pend_n {
            let e = i as usize;
            pend_e[e] = paused.f64s[pf + 10 + e];
            pend_px[e] = paused.f64s[pf + 14 + e];
            pend_py[e] = paused.f64s[pf + 18 + e];
            pend_pz[e] = paused.f64s[pf + 22 + e];
            pend_dx[e] = paused.f64s[pf + 26 + e];
            pend_dy[e] = paused.f64s[pf + 30 + e];
            pend_dz[e] = paused.f64s[pf + 34 + e];
            pend_w[e] = paused.f64s[pf + 38 + e];
            pend_seed[e] = paused.u32s[pu + 19 + e];
            pend_surface[e] = paused.u32s[pu + 23 + e];
            i += 1u32;
        }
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
    while ((alive == 1u32 && step < max_steps) || pend_n > 0u32 || ww_n > 0u32) && steps_left > 0u32
    {
        if resumable {
            steps_left -= 1u32;
            // This step still runs, so every dispatch moves its histories on.
            if bank_full > 0u64 && bank.count[0].load() >= bank_full {
                steps_left = 0u32;
            }
        }
        if alive == 1u32 && step >= max_steps {
            truncated = 1u32;
        }
        // Current particle finished but (n,xn) secondaries are queued: pop
        // the most recent one and keep transporting inside the same history.
        // The per-history accumulators carry over; the
        // particle registers reset, and so does the RNG -- the popped
        // secondary starts on the stream its identity picked out when it
        // was queued, not on the tail of whatever the previous
        // walk left behind. Popping frees the slot for a later push.
        //
        // Window-split copies wait until no (n,xn) secondary does.
        if alive == 0u32 || step >= max_steps {
            if pend_n > 0u32 {
                pend_n -= 1u32;
                let pi = pend_n as usize;
                energy = pend_e[pi];
                px = pend_px[pi];
                py = pend_py[pi];
                pz = pend_pz[pi];
                dx = pend_dx[pi];
                dy = pend_dy[pi];
                dz = pend_dz[pi];
                weight = pend_w[pi];
                walk_seed = pend_seed[pi];
                on_surface = pend_surface[pi];
            } else if resumable {
                // The next copy of the latest split.
                let wi = (ww_n - 1u32) as usize;
                let left = paused.u32s[ww_u + wi] - 1u32;
                paused.u32s[ww_u + wi] = left;
                walk_seed = crate::common::pcg32::secondary_seed(
                    paused.u32s[ww_u + 16 + wi],
                    paused.u32s[ww_u + 32 + wi] + left,
                );
                energy = paused.f64s[ww_f + 0 + wi];
                px = paused.f64s[ww_f + 16 + wi];
                py = paused.f64s[ww_f + 32 + wi];
                pz = paused.f64s[ww_f + 48 + wi];
                dx = paused.f64s[ww_f + 64 + wi];
                dy = paused.f64s[ww_f + 80 + wi];
                dz = paused.f64s[ww_f + 96 + wi];
                weight = paused.f64s[ww_f + 112 + wi];
                on_surface = paused.u32s[ww_u + 48 + wi];
                // Below it, entries whose copies went to other threads.
                let mut empty = true;
                while empty {
                    empty = false;
                    if ww_n > 0u32 {
                        let left = paused.u32s[ww_u + (ww_n - 1u32) as usize];
                        if left == 0u32 {
                            ww_n -= 1u32;
                            empty = true;
                        }
                    }
                }
            }
            state = crate::common::pcg32::expand_seed(walk_seed);
            walk_secondaries = 0u32;
            alive = 1u32;
            step = 0u32;
            // A popped secondary is its own particle and holds no band yet,
            // matching `Particle::new`'s `NO_URR`.
            urr_held = 0u32;
            ww_due = 0u32;
        }
        // 1. Find current cell via stackless BVH traversal (rope
        // encoding: each node carries the next-in-DFS index used
        // when its AABB rejects the point).
        //
        // We don't fast-path tiny geometries here even though the
        // BVH adds ~one wasted AABB test for n_cells ≤ 4 -- adding
        // a host-driven `if n_bvh_nodes <= 1` branch in the kernel
        // bloated the SPIR-V enough to drop large-geometry
        // occupancy by ~11%, much bigger than the ~5% small-N win.
        // The CPU helper still takes the small-N fast path because
        // there's no register-pressure cost on CPU.
        //
        // A particle with no cell yet (`last_cell` unset: a source particle)
        // is located a birth step along its flight first, then at the point
        // itself, as the CPU's `GeometryKind::find_cell_index_along` does. A
        // birth exactly on a surface is in neither half-space at the point,
        // so it starts in the cell it is heading into. Every later find has
        // one attempt, at the point.
        let cell = find_cell(
            px,
            py,
            pz,
            dx,
            dy,
            dz,
            last_cell,
            n_bvh_nodes,
            &geometry.bvh_aabbs,
            &geometry.bvh_meta,
            &geometry.bvh_prim_indices,
            n_bvh_unbounded,
            &geometry.bvh_unbounded,
            &geometry.cell_aabbs,
            n_cells,
            &geometry.region_program,
            &geometry.surface_types,
            &geometry.surface_params,
        );

        // Weight windows, checked before the particle flies on from a
        // collision, a stop at a window face or a cell surface, as the CPU
        // checks them (the plain-Rust reference is
        // `neutron::variance_reduction::window_action`). It waits until here
        // so that one block serves all three, and because whether a surface
        // crossing may split depends on the cell entered. Off
        // (`vr_params[3] == 0`), nothing is due and nothing is read or drawn,
        // so the run is the one without them. Below the floor or at or below
        // the window the particle plays roulette (one draw); above it
        // it splits into copies of the same state, each on its own
        // stream keyed by its place in the emission tree, which wait on
        // the window-split stack.
        if resumable && vr_params[3] != 0.0 && ww_due != 0u32 && cell != 4_294_967_295u32 {
            let mut ww_bin = ww_due_bin;
            if ww_due != WW_DUE_STOP {
                ww_bin = super::windows::window_bin_kernel(vr_params, px, py, pz, energy);
            }
            // A void's cross sections are all zero, down to its grid's first
            // point.
            let ww_row =
                materials.fine_meta[(geometry.cell_to_material[cell as usize] * 3u32) as usize];
            let ww_sigma =
                materials.elastic[ww_row as usize] + materials.absorption[ww_row as usize];
            let ww_split = ww_sigma > 0.0;
            if ww_bin != 4_294_967_295u32 {
                let ww_win =
                    super::windows::window_bounds_kernel(vr_params, ww_bin, px, py, pz, dx, dy, dz);
                let ww_lower = ww_win.lower;
                let ww_upper = ww_win.upper;
                // At a crossing the window acts only on a weight far
                // enough outside it.
                if ww_lower >= 0.0
                    && (ww_due == WW_DUE_COLLISION
                        || super::windows::crossing_acts_kernel(
                            vr_params, ww_lower, ww_upper, weight, ww_split,
                        ))
                {
                    let ww_act = super::windows::window_decision_kernel(
                        vr_params, ww_lower, ww_upper, weight, ww_splits,
                    );
                    let ww_survive = ww_act.survive;
                    let ww_copies = ww_act.copies;
                    if ww_survive > 0.0 {
                        let d_ww = crate::common::pcg32::draw_uniform(state);
                        state = d_ww.state;
                        weight = weight_cutoff_roulette(weight, ww_survive, d_ww.xi);
                        if weight == 0.0 {
                            alive = 0u32;
                            ww_splits = ww_splits.saturating_sub(1u32);
                        }
                    }
                    // Past the limit on the copies it makes, a history splits
                    // no more.
                    let may_make = ww_made + ww_copies <= WW_SPLIT_COPIES_PER_HISTORY;
                    if ww_copies >= 2u32 && ww_n < WW_STACK_U32 && may_make {
                        let more = ww_copies - 1u32;
                        weight = weight / (ww_copies as f64);
                        ww_splits += more;
                        ww_made += more;
                        let wi = ww_n as usize;
                        paused.u32s[ww_u + 0 + wi] = more;
                        paused.u32s[ww_u + 16 + wi] = walk_seed;
                        paused.u32s[ww_u + 32 + wi] = walk_secondaries;
                        paused.u32s[ww_u + 48 + wi] = on_surface;
                        paused.f64s[ww_f + 0 + wi] = energy;
                        paused.f64s[ww_f + 16 + wi] = px;
                        paused.f64s[ww_f + 32 + wi] = py;
                        paused.f64s[ww_f + 48 + wi] = pz;
                        paused.f64s[ww_f + 64 + wi] = dx;
                        paused.f64s[ww_f + 80 + wi] = dy;
                        paused.f64s[ww_f + 96 + wi] = dz;
                        paused.f64s[ww_f + 112 + wi] = weight;
                        ww_n += 1u32;
                        walk_secondaries += more;
                    }
                }
            }
        }
        ww_due = 0u32;

        if cell == 4_294_967_295u32 {
            // Particle is in no explicit cell, i.e. the geometry does not
            // cover the space it reached. The CPU calls this a LOST particle
            // (`handle_lost_particle`): it records the diagnostic and aborts
            // the run once `max_lost_particles` is exceeded. Record it here
            // for the same treatment host-side instead of
            // silently ending the history, which would let a model with a
            // geometry gap "succeed" on GPU while refusing to run on CPU.
            //
            // A leak through a `boundary='vacuum'` surface never reaches this
            // branch: the crossing block below kills the history at the
            // surface, so the loop exits without re-locating the particle.
            crate::common::lost_particles::record_lost(
                &mut lost.count,
                &mut lost.f64s,
                px,
                py,
                pz,
                dx,
                dy,
                dz,
                energy,
                last_cell as f64,
            );
            alive = 0u32;
        } else if alive == 1u32 {
            last_cell = cell;
            // 2. Look up the material for this cell.
            let mat_idx = geometry.cell_to_material[cell as usize];
            // Packed `materials.f64_meta` columns (stride 5u32 = MAT_F64_COLS):
            //   0 = COL_TARGET_MASS
            //   1 = COL_TEMPERATURE_K
            //   2 = COL_FISSION_A
            //   3 = COL_FISSION_B
            //   4 = COL_URR_ATOM_DENSITY
            let mat_meta_off = mat_idx * 5u32;
            // `target_mass` is the density-weighted material average; for a
            // multi-nuclide material the per-collision nuclide-selection block
            // below overrides it with the struck nuclide's exact AWR.
            let mut target_mass = materials.f64_meta[(mat_meta_off + 0u32) as usize];
            // 3. Cross sections at this energy.
            let log_e = ln_f64(energy);
            let at = grid_point(&materials, &nuclides, mat_idx, energy, log_e);
            // One random number per energy picks every nuclide's band. It is
            // held until the energy changes, as the CPU's `Particle` holds it,
            // so a nuclide keeps one resonance realisation across surfaces and
            // voids: one per step would overpredict transmitted flux by ~30%.
            let in_table = in_probability_table(&urr, &at, energy);
            if in_table && (urr_held == 0u32 || urr_energy != energy) {
                let d_urr = crate::common::pcg32::draw_uniform(state);
                state = d_urr.state;
                urr_base = d_urr.xi;
                urr_energy = energy;
                urr_held = 1u32;
            }
            let xs = step_xs(&materials, &nuclides, &urr, &at, energy, in_table, urr_base);
            let mut nu_bar = on_fine_grid(&materials.nu_bar, at.fine_off, &at);
            let mut beta_delayed = on_fine_grid(&materials.beta_delayed, at.fine_off, &at);

            // 3. Free-flight sample.
            let d_xi1 = crate::common::pcg32::draw_uniform(state);
            state = d_xi1.state;
            let xi1 = d_xi1.xi;
            let d_xs = -ln_f64(xi1) / xs.total;

            // 4. Distance to the nearest surface of this cell.
            let nearest =
                nearest_surface(&geometry, n_cells, cell, on_surface, px, py, pz, dx, dy, dz);
            let d_boundary = nearest.distance;
            let winner_surface = nearest.surface;

            // 5. Take the min.
            let collide_first = d_xs < d_boundary;
            let mut d = d_boundary;
            if collide_first {
                d = d_xs;
            }
            // The first window face before that where the windows act, when
            // they are checked at crossings: the flight stops there, and the
            // rest of it is sampled afresh (flights are memoryless). A face on
            // the cell surface is left to the check the surface crossing makes.
            let mut window_stop = false;
            // With the windows off the buffer ends before `[12]`.
            let mut ww_crossing = vr_params[3];
            if ww_crossing != 0.0 {
                ww_crossing = vr_params[12];
            }
            if ww_crossing != 0.0 {
                let ww_stop = super::windows::next_window_stop_kernel(
                    vr_params,
                    px,
                    py,
                    pz,
                    dx,
                    dy,
                    dz,
                    energy,
                    weight,
                    d,
                    xs.total > 0.0,
                );
                if ww_stop.bin != 4_294_967_295u32
                    && ww_stop.distance < d_boundary - REGION_CROSS_EPS
                {
                    window_stop = true;
                    d = ww_stop.distance;
                    ww_due = WW_DUE_STOP;
                    ww_due_bin = ww_stop.bin;
                }
            }
            let collide_first = collide_first && !window_stop;

            // 6. Score the flight.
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
                px,
                py,
                pz,
                dx,
                dy,
                dz,
                d,
                energy,
                log_e,
                weight,
                &mut scores,
                &mut history,
                false,
                mesh_direct,
                per_history_var,
            );

            // 7. Move particle by d.
            px += dx * d;
            py += dy * d;
            pz += dz * d;
            on_surface = 4_294_967_295u32;

            // 8. Collision or surface crossing.
            if collide_first {
                // 8a. Score the collision.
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
                    px,
                    py,
                    pz,
                    dx,
                    dy,
                    dz,
                    d,
                    energy,
                    log_e,
                    weight,
                    &mut scores,
                    &mut history,
                    true,
                    mesh_direct,
                    per_history_var,
                );

                // 8b. The photons it makes. They draw from streams of their own.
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
                        energy,
                        px,
                        py,
                        pz,
                        dx,
                        dy,
                        dz,
                        weight,
                        cell,
                        state,
                        my_source_idx,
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
                        energy,
                        px,
                        py,
                        pz,
                        weight,
                        cell,
                        state,
                        my_source_idx,
                        &mut bank,
                    );
                }

                // 8c. The nuclide struck. A material of one draws nothing.
                let mut struck_xi = 0.0_f64;
                if at.nuc_count > 1u32 {
                    let d_nuc = crate::common::pcg32::draw_uniform(state);
                    state = d_nuc.state;
                    struck_xi = d_nuc.xi;
                }
                let struck = struck_nuclide(
                    &nuclides, &urr, &at, &xs, energy, in_table, urr_base, struck_xi,
                );
                let slab = struck.slab;
                let sigma_e_rx = struck.elastic;
                let sigma_a_rx = struck.absorption;
                let sigma_i_rx = struck.inelastic;
                let sigma_f_rx = struck.fission;
                if at.nuc_count > 1u32 {
                    target_mass = nuclides.awr[slab as usize];
                    // NUC_YIELD_COLS = 2: its own nu-bar and delayed fraction.
                    let row = at.fine_nuc_base + (slab - at.nuc_off) * at.fine_n;
                    let y_lo = (row + at.idx_lo_f) * 2u32;
                    let y_hi = (row + at.idx_hi_f) * 2u32;
                    let nu_lo = nuclides.fission_yield[y_lo as usize];
                    let nu_hi = nuclides.fission_yield[y_hi as usize];
                    nu_bar = nu_lo + (nu_hi - nu_lo) * at.frac_f;
                    let beta_lo = nuclides.fission_yield[(y_lo + 1u32) as usize];
                    let beta_hi = nuclides.fission_yield[(y_hi + 1u32) as usize];
                    beta_delayed = beta_lo + (beta_hi - beta_lo) * at.frac_f;
                }

                // MT sample. Four-way: elastic / inelastic / fission /
                // absorption. Fission is kept out of σ_a
                // so the kernel can sample the surviving
                // neutron's outgoing energy from a Watt χ-spectrum
                // and multiply weight by ν̄ (variance-reduction
                // equivalent of emitting `nu_bar` independent prompt
                // neutrons -- same trick as MT 16/17 with their fixed
                // yields of 2/3, just generalised to a fractional ν̄).
                let rng = RuntimeCell::<u64>::new(state);
                let xi2 = draw(&rng);
                // Survival biasing (implicit capture). With the device fission
                // bank on, the order is: fission sites first, from the PRE-discount weight and scaled
                // by `xs.fission / xs.total`, since under implicit capture fission
                // never happens to the survivor; then the weight is discounted
                // by absorption INCLUDING fission,
                // `weight *= (xs.elastic + xs.inelastic) / xs.total`; then the survivor
                // always scatters, split between elastic and inelastic only.
                // That is what the production CPU does (`transport/mod.rs`,
                // `survival_capture`), so the two backends run the same
                // per-history scheme on fissile materials.
                //
                // With the bank OFF the fission branch below is the
                // `weight *= nu_bar` multiply, which has no "bank the sites"
                // form, so that mode keeps sampling fission analog alongside
                // scatter over `sigma_sf = xs.elastic + xs.inelastic + xs.fission` and
                // discounts by `sigma_sf / xs.total`. Either way the `xi2` draw
                // above is unchanged, so an OFF run keeps the analog branch
                // boundaries and RNG schedule byte-for-byte, and a pure
                // absorber falls through to the analog kill below.
                // Reaction-type split runs against the SELECTED nuclide's
                // partials. For single-nuclide materials the `*_rx` values
                // equal the material-aggregate (URR-perturbed) `sigma_*`
                // exactly, and `sigma_t_rx == xs.total`, so the split is
                // byte-identical to a material-aggregate split.
                let survival_on = vr_params[0] != 0.0;
                let bank_on = fission_bank_enabled[0] == 1u32;
                let sigma_t_rx = sigma_e_rx + sigma_a_rx + sigma_i_rx + sigma_f_rx;
                let sigma_scatter_rx = sigma_e_rx + sigma_i_rx;
                // The mass the survivor's selection runs over; the fission
                // share is dropped from it under the banked survival scheme.
                let mut sigma_sf = sigma_scatter_rx + sigma_f_rx;
                let mut sel_denom = sigma_t_rx;
                if survival_on && bank_on && sigma_scatter_rx > 0.0 {
                    if sigma_f_rx > 0.0 {
                        // The fission neutrons a collision makes on average, all
                        // banked with the weight before it is discounted.
                        let n = stochastic_round(nu_bar * (sigma_f_rx / sigma_t_rx), draw(&rng));
                        let fission = fission_channel(
                            &nuclides,
                            &materials,
                            mat_meta_off,
                            &at,
                            slab,
                            beta_delayed,
                            energy,
                            &rng,
                        );
                        walk_secondaries = bank_progeny(
                            &fission,
                            n,
                            weight,
                            px,
                            py,
                            pz,
                            dx,
                            dy,
                            dz,
                            cell,
                            my_source_idx,
                            walk_seed,
                            walk_secondaries,
                            &fission_eout,
                            &mut bank,
                            &rng,
                        );
                    }
                    sel_denom = sigma_scatter_rx;
                    weight = weight * (sigma_scatter_rx / sigma_t_rx);
                    sigma_sf = sigma_scatter_rx;
                } else if survival_on && sigma_sf > 0.0 {
                    sel_denom = sigma_sf;
                    weight = weight * (sigma_sf / sigma_t_rx);
                }
                let p_elastic = sigma_e_rx / sel_denom;
                let p_scatter = sigma_scatter_rx / sel_denom;
                // With survival biasing on the capture mass is gone (and under
                // the banked scheme so is the fission arm), so
                // `p_fission_or_scatter == 1.0` and the absorption-kill branch
                // is never taken. Off (or pure absorber): the analog
                // `sigma_sf / sigma_t_rx` threshold.
                let p_fission_or_scatter = sigma_sf / sel_denom;

                if xi2 >= p_fission_or_scatter {
                    // Absorbed.
                    alive = 0u32;
                } else {
                    // The draw of an isotropic cosine, whichever way it scatters.
                    let xi3 = draw(&rng);
                    let mut mu_lab = 0.0_f64;
                    // Set when the scatter gives the direction itself.
                    let mut skip_lab_rotation = 0u32;
                    if xi2 < p_elastic {
                        let out = scatter_elastically(
                            &sab,
                            &elastic_angle,
                            slab,
                            sigma_e_rx,
                            target_mass,
                            materials.f64_meta[(mat_meta_off + 1u32) as usize],
                            free_gas_threshold[0],
                            energy,
                            dx,
                            dy,
                            dz,
                            xi3,
                            &rng,
                        );
                        energy = out.energy;
                        mu_lab = out.mu;
                        if out.turned {
                            dx = out.dx;
                            dy = out.dy;
                            dz = out.dz;
                            skip_lab_rotation = 1u32;
                        }
                    }
                    if xi2 >= p_elastic && xi2 < p_scatter {
                        let level = excited_level(
                            &reactions,
                            &materials,
                            &at,
                            slab,
                            sigma_i_rx,
                            draw(&rng),
                        );
                        let slot_yield = level.neutrons;
                        // Analog (n,xn) multiplicity: an integral
                        // yield >= 2 keeps the walk's weight UNCHANGED; the
                        // kinematics loop below samples `yield - 1` extra
                        // independent secondaries from this same slot and
                        // queues them for in-thread transport. The CPU banks
                        // real secondaries the same way, so the per-history
                        // score distribution (and thus standard_deviation) matches;
                        // weight multiplication gives the correct mean but
                        // Var(2t) = 4 Var(t) instead of ~2 Var(t). Fractional
                        // yields use weight multiplication (the
                        // CPU convention), as does a yield of exactly 1
                        // (multiply by 1.0).
                        let mut n_out = 1u32;
                        let yield_round = (slot_yield + 0.5) as u32;
                        let mut ydiff = slot_yield - (yield_round as f64);
                        if ydiff < 0.0 {
                            ydiff = -ydiff;
                        }
                        if yield_round >= 2u32 && ydiff < 1e-10 {
                            n_out = yield_round;
                        } else {
                            weight = weight * slot_yield;
                            // Hard kill if the compounded weight crosses
                            // the cap -- see `FISSION_WEIGHT_CAP` doc for
                            // why this matters (i64 atomic-add overflow
                            // in the fixed-point tally accumulator).
                            if weight > 1000.0_f64 {
                                alive = 0u32;
                            }
                        }

                        // The walk goes on as the first neutron, and the others are
                        // queued. Each leaves about the direction this one came in.
                        let e_in_inel = energy;
                        let mut k_out = 0u32;
                        while k_out < n_out {
                            // The walk's own takes `xi3`, each other's a new draw.
                            let mut xi = xi3;
                            if k_out > 0u32 {
                                xi = draw(&rng);
                            }
                            let out = outgoing_neutron(
                                &reactions,
                                &angle,
                                &eout,
                                &corr,
                                &km,
                                &evap,
                                &maxwell,
                                &watt,
                                slab,
                                level.slot,
                                target_mass,
                                e_in_inel,
                                xi,
                                &rng,
                            );
                            if k_out == 0u32 {
                                if out.exists {
                                    energy = out.energy;
                                    mu_lab = out.mu;
                                } else {
                                    alive = 0u32;
                                }
                            } else if out.exists {
                                let mphi_x =
                                    crate::common::sampling::marsaglia_phi::azimuth_cos_sin_phi(
                                        rng.read(),
                                    );
                                rng.store(mphi_x.state);
                                let dir_x =
                                    deflect(dx, dy, dz, out.mu, mphi_x.cos_phi, mphi_x.sin_phi);
                                // The secondary's own collision stream, fixed by
                                // its place in the emission tree. Derived
                                // identically whether the secondary lands in the
                                // stack or the bank, so spilling cannot change what
                                // it samples.
                                let x_seed = crate::common::pcg32::secondary_seed(
                                    walk_seed,
                                    walk_secondaries,
                                );
                                if pend_n < PEND_SLOTS_U32 {
                                    let qi = pend_n as usize;
                                    pend_e[qi] = out.energy;
                                    pend_px[qi] = px;
                                    pend_py[qi] = py;
                                    pend_pz[qi] = pz;
                                    pend_dx[qi] = dir_x.x;
                                    pend_dy[qi] = dir_x.y;
                                    pend_dz[qi] = dir_x.z;
                                    pend_w[qi] = weight;
                                    pend_seed[qi] = x_seed;
                                    pend_surface[qi] = 4_294_967_295u32;
                                    pend_n += 1u32;
                                } else {
                                    // Stack full: hand the secondary to the
                                    // device bank instead of folding it into
                                    // the walk weight, so the GPU transports
                                    // exactly the neutrons the CPU does. The
                                    // host drains `PTYPE_NEUTRON` records in a
                                    // later pass, carrying `my_source_idx` so
                                    // the contributions still land in the
                                    // ORIGINATING history's variance sample.
                                    // Costs no PCG draw, so the walk's stream
                                    // is the same whether or not it spilled.
                                    bank_particle(
                                        &mut bank,
                                        PTYPE_NEUTRON,
                                        out.energy,
                                        px,
                                        py,
                                        pz,
                                        dir_x.x,
                                        dir_x.y,
                                        dir_x.z,
                                        weight,
                                        cell,
                                        x_seed,
                                        BANK_GEN_NXN_SPILL,
                                        my_source_idx,
                                    );
                                }
                                // Advance the ordinal whether the secondary
                                // went to the stack or the bank, so its key
                                // never depends on how full the stack was; the
                                // CPU bank, which has no depth limit, numbers
                                // the same secondaries the same way.
                                walk_secondaries += 1u32;
                            }
                            k_out += 1u32;
                        }
                    }
                    if xi2 >= p_scatter && xi2 < p_fission_or_scatter {
                        // Fission. One of its neutrons goes on as the particle, and
                        // the rest are banked with its weight for the host to run in a
                        // later pass. Without the bank the one carries the weight of
                        // all, up to `FISSION_WEIGHT_CAP`.
                        // A copy, since the struct would follow `energy` to its
                        // next value.
                        let e_incident = energy;
                        let fission = fission_channel(
                            &nuclides,
                            &materials,
                            mat_meta_off,
                            &at,
                            slab,
                            beta_delayed,
                            e_incident,
                            &rng,
                        );
                        energy = progeny_energy(&fission, &fission_eout, &rng);
                        mu_lab = 1.0 - 2.0 * xi3;
                        if fission_bank_enabled[0] == 0u32 {
                            weight = weight * nu_bar;
                            if weight > FISSION_WEIGHT_CAP {
                                alive = 0u32;
                            }
                        } else {
                            let n = stochastic_round(nu_bar, draw(&rng));
                            if n == 0u32 {
                                alive = 0u32;
                            } else {
                                walk_secondaries = bank_progeny(
                                    &fission,
                                    n - 1u32,
                                    weight,
                                    px,
                                    py,
                                    pz,
                                    dx,
                                    dy,
                                    dz,
                                    cell,
                                    my_source_idx,
                                    walk_seed,
                                    walk_secondaries,
                                    &fission_eout,
                                    &mut bank,
                                    &rng,
                                );
                            }
                        }
                    }
                    // The azimuth, drawn whether or not it is used, so that the
                    // stream does not depend on it.
                    let azimuth =
                        crate::common::sampling::marsaglia_phi::azimuth_cos_sin_phi(rng.read());
                    rng.store(azimuth.state);
                    if skip_lab_rotation == 0u32 {
                        let dir = deflect(dx, dy, dz, mu_lab, azimuth.cos_phi, azimuth.sin_phi);
                        dx = dir.x;
                        dy = dir.y;
                        dz = dir.z;
                    }
                }
                state = rng.read();

                // Weight-cutoff Russian roulette. After the collision is
                // fully processed (reaction selected, weight discounted, any
                // fission/photon banking done), a still-alive particle whose
                // weight dropped below `weight_cutoff` is rouletted: it
                // survives with probability `weight / weight_survive`
                // (continuing at `weight_survive`) or is killed. Exactly ONE
                // uniform is drawn, and only below the cutoff -- so an
                // above-cutoff history draws nothing extra and a survival-OFF
                // run (`vr_params[0] == 0`) never enters this block,
                // staying byte-identical to the analog kernel. Variance-
                // neutral: the expected weight is unchanged.
                if survival_on && alive == 1u32 && weight < vr_params[1] {
                    let d_rr = crate::common::pcg32::draw_uniform(state);
                    state = d_rr.state;
                    weight = weight_cutoff_roulette(weight, vr_params[2], d_rr.xi);
                    if weight == 0.0 {
                        alive = 0u32;
                    }
                }
                // The windows check the particle at the start of its next step
                // (the block after the cell find).
                if alive == 1u32 {
                    ww_due = WW_DUE_COLLISION;
                }
            }
            // else: surface crossing -- kill the particle if the
            // surface it just crossed is a vacuum boundary, otherwise
            // let the next iteration re-find the cell. Vacuum is the
            // only non-transmissive boundary type yamc supports today
            // (matches `yamc_geo::BoundaryType::Vacuum` discriminant).
            if !collide_first && !window_stop {
                // Surface currents score the crossing BEFORE the vacuum kill,
                // as the CPU's `SurfaceScoring::score_crossing` runs ahead of
                // `handle_surface_crossing`: a particle leaving through a
                // vacuum surface is counted on its way out. The particle sits
                // ON the surface here (moved by `d`, not yet nudged), with
                // the flight's energy, weight and direction, which is what
                // the CPU scores with. One crossing per step, so an entry
                // touches at most one bin per step (the spill bound holds).
                if surface_tallies {
                    score_surface_crossing(
                        &geometry,
                        &tallies,
                        winner_surface,
                        px,
                        py,
                        pz,
                        dx,
                        dy,
                        dz,
                        energy,
                        log_e,
                        weight,
                        &mut scores,
                        &mut history,
                        mesh_direct,
                        per_history_var,
                    );
                }
                if geometry.surface_boundaries[winner_surface as usize] == BOUNDARY_VACUUM {
                    alive = 0u32;
                } else {
                    // The step landed the particle exactly ON the surface,
                    // where the point-in-region cell test (strict `<`/`>`
                    // on the surface value) is in NEITHER neighbouring cell.
                    // Nudge a hair past the surface so the next cell-find
                    // lands strictly inside the cell being entered -- the
                    // same `eps` the CPU `Cell::distance_to_surface` /
                    // `Region::is_exit_surface` use for the handoff.
                    px += dx * REGION_CROSS_EPS;
                    py += dy * REGION_CROSS_EPS;
                    pz += dz * REGION_CROSS_EPS;
                    on_surface = winner_surface;
                    if vr_params[3] != 0.0 && vr_params[12] != 0.0 {
                        ww_due = WW_DUE_SURFACE;
                    }
                }
            }
        }

        n_steps = step + 1u32;
        step += 1u32;
    }

    if resumable && ((alive == 1u32 && step < max_steps) || pend_n > 0u32 || ww_n > 0u32) {
        // Out of steps for this dispatch: keep everything the loop carries.
        let pf = ABSOLUTE_POS * PAUSE_F64S;
        let pu = ABSOLUTE_POS * PAUSE_U32S;
        paused.f64s[pf + 0] = energy;
        paused.f64s[pf + 1] = px;
        paused.f64s[pf + 2] = py;
        paused.f64s[pf + 3] = pz;
        paused.f64s[pf + 4] = dx;
        paused.f64s[pf + 5] = dy;
        paused.f64s[pf + 6] = dz;
        paused.f64s[pf + 7] = weight;
        paused.f64s[pf + 8] = urr_base;
        paused.f64s[pf + 9] = urr_energy;
        paused.u32s[pu] = (state & 0xFFFF_FFFF) as u32;
        paused.u32s[pu + 1] = (state >> 32) as u32;
        paused.u32s[pu + 2] = n_steps;
        paused.u32s[pu + 3] = walk_seed;
        paused.u32s[pu + 4] = walk_secondaries;
        paused.u32s[pu + 5] = urr_held;
        paused.u32s[pu + 6] = alive;
        pause_history(&history, &mut paused, pu + 7, pu + 91, pf + 170);
        paused.u32s[pu + 9] = pend_n;
        paused.u32s[pu + 10] = ww_n;
        paused.u32s[pu + 11] = ww_splits;
        paused.u32s[pu + 12] = ww_made;
        paused.u32s[pu + 13] = ww_due;
        paused.u32s[pu + 14] = ww_due_bin;
        paused.u32s[pu + 15] = last_cell;
        paused.u32s[pu + 16] = step;
        paused.u32s[pu + 17] = truncated;
        paused.u32s[pu + 18] = on_surface;
        let mut i = 0u32;
        while i < pend_n {
            let e = i as usize;
            paused.f64s[pf + 10 + e] = pend_e[e];
            paused.f64s[pf + 14 + e] = pend_px[e];
            paused.f64s[pf + 18 + e] = pend_py[e];
            paused.f64s[pf + 22 + e] = pend_pz[e];
            paused.f64s[pf + 26 + e] = pend_dx[e];
            paused.f64s[pf + 30 + e] = pend_dy[e];
            paused.f64s[pf + 34 + e] = pend_dz[e];
            paused.f64s[pf + 38 + e] = pend_w[e];
            paused.u32s[pu + 19 + e] = pend_seed[e];
            paused.u32s[pu + 23 + e] = pend_surface[e];
            i += 1u32;
        }
        launch_range[2 + 2 * ABSOLUTE_POS] = crate::common::dispatch_slices::THREAD_PAUSED;
        terminate!();
    }

    if per_history_var {
        flush_history(&history, &tallies, &mut scores, pos, per_source_var);
    }

    // `1` means "did not finish": still alive at the cap, or truncated at the
    // cap earlier in this history (see `truncated`). The dispatch fails a
    // launch on either.
    if truncated == 1u32 {
        alive = 1u32;
    }
    if !resumable || alive == 1u32 {
        ends.alive[pos] = alive;
    }
    ends.n_steps[pos] = n_steps;
    ends.final_energy[pos] = energy;
}
