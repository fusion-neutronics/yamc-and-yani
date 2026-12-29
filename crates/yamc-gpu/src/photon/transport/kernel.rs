//! The photon transport kernel: one history from its source to its end, a step
//! at a time, with the secondary photons its collisions make (`collision.rs`).
//! The geometry, the scoring and the weight windows are the neutron kernel's.
//!
//! The kinetic energy of charged particles is deposited where they are made,
//! less the bremsstrahlung they give; that of the Auger electrons of a Compton
//! scatter is deposited whole.
//!
//! ## Reproducibility
//!
//! Unlike the CPU and neutron-GPU paths, this kernel is **not**
//! bit-reproducible across runs: the secondary-particle cascade (pair
//! annihilation, fluorescence, positron/Auger TTB) makes tallies drift by
//! ~1-2% at high history counts (n ≳ 10k) under non-deterministic GPU
//! execution ordering. Use the CPU path (`compute="cpu"`) when exact
//! run-to-run reproducibility is required.

use super::collision::{
    compton, no_secondaries, pair_production, pause_secondaries, photoelectric,
    rayleigh_scattering, resume_secondaries, Incoming,
};
use super::scoring::{score_deposit, score_flight, StepXs};
use super::tables::*;
use crate::common::geometry::bvh_cell_finding::find_cell;
use crate::common::geometry::surface_distance::nearest_surface;
use crate::common::launch::{Ends, Geometry, Lost, Paused, Scores, Tallies};
use crate::common::polyfills::ln_f64;
use crate::common::scoring::{
    flush_history, new_history, pause_history, resume_history, score_surface_crossing, PERHIST_K,
};
use crate::neutron::transport::roulette::weight_cutoff_roulette;
use crate::neutron::transport::windows::{
    crossing_acts_kernel, next_window_stop_kernel, window_bin_kernel, window_bounds_kernel,
    window_decision_kernel, WW_DUE_COLLISION, WW_DUE_STOP, WW_DUE_SURFACE,
};
use crate::neutron::transport::{BOUNDARY_VACUUM, REGION_CROSS_EPS};
use crate::neutron::variance_reduction::{WW_SPLIT_COPIES_PER_HISTORY, WW_STACK, WW_STACK_U32};
use crate::photon::sampling::photon_element_select::select_photon_element;
use crate::photon::sampling::photon_select::select_photon_reaction;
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

/// Floats and integers a paused history keeps: its photon and counters, the
/// cascade and window-split stacks, and the tally bins it has touched.
const PAUSE_F64S: usize =
    8 + 8 * PHOTON_CASCADE_STACK_CAP as usize + 8 * WW_STACK + PERHIST_K as usize;
const PAUSE_U32S: usize =
    19 + PHOTON_CASCADE_STACK_CAP as usize + 6 * WW_STACK + PERHIST_K as usize;
/// Where the pause puts what sharing a history's copies reads.
pub(super) const PAUSED_LAYOUT: crate::common::dispatch_slices::PausedLayout =
    crate::common::dispatch_slices::PausedLayout {
        u32s: PAUSE_U32S,
        f64s: PAUSE_F64S,
        alive: 18,
        queued: 6,
        held: 11,
        made: 12,
        stack_len: 8,
        stack_depth: WW_STACK,
        stack_u32s: 19 + PHOTON_CASCADE_STACK_CAP as usize,
        stack_u32_fields: 6,
        first_field: 2,
        stack_f64s: 8 + 8 * PHOTON_CASCADE_STACK_CAP as usize,
        stack_f64_fields: 8,
    };

// `unused_assignments`: cubecl's `#[cube]` macro can't lower
// `let mut x: f64;` without an initializer (it needs the binding to
// have a concrete type in the SPIR-V code-gen pass), so the
// rotate-direction blocks initialise `new_dx / dy / dz` to `0.0`
// and then unconditionally overwrite. The dead store is intentional.
// `unused_variables`: `sigma_pair` exists for documentation parity
// with the other XS partials; the reaction-sampler picks "pair"
// only as the fall-through case so the value itself is never read.
#[allow(
    clippy::manual_clamp,
    clippy::assign_op_pattern,
    clippy::identity_op,
    clippy::too_many_arguments,
    unused_assignments,
    unused_variables
)]
#[cube(launch)]
pub(super) fn multi_cell_photon_transport_kernel(
    source: PhotonSourceTables,
    // This dispatch's slice of the launch, `[start, end)` histories (see
    // `crate::common::dispatch_slices`). When `resumable`: the steps a thread
    // may take, then for each thread its history (`u32::MAX` for none) and
    // whether that history is paused rather than new.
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

    let i3 = pos * 3;
    let mut energy = source.energies[pos];
    let mut px = source.positions[i3];
    let mut py = source.positions[i3 + 1];
    let mut pz = source.positions[i3 + 2];
    let mut dx = source.directions[i3];
    let mut dy = source.directions[i3 + 1];
    let mut dz = source.directions[i3 + 2];
    let mut state = crate::common::pcg32::expand_seed(source.seeds[pos]);

    // Per-particle statistical weight (mirrors the neutron kernel's
    // `weight`). Multiplied into every tally score. Only weight windows
    // change it during transport; each secondary of a cascade is queued with
    // the weight of the photon that made it. Fresh sources pass 1.0, making
    // the factor a no-op.
    let mut weight = source.weights[pos];

    // N1S parent-nuclide id for this primary, read once. `0` for prompt /
    // fresh-source photons -- the parent dimension collapses.
    let parent_id = source.parents[pos];
    // Parent-nuclide id of the particle CURRENTLY in transport, for N1S
    // `parent_nuclides` flux attribution. The primary photon (and its in-place
    // coherent/incoherent scatters) keeps `parent_id`; every transport-born
    // SECONDARY (fluorescence, annihilation, bremsstrahlung, off the
    // stack below) is a fresh photon with NO radionuclide parent -- the
    // CPU reference does not attribute these to the source nuclide, so
    // they must not be binned into the parent's flux (attributing
    // them over-predicted the N1S irradiation-phase photon flux by ~2% in the
    // thick sphere, where the secondary fraction is appreciable). Set to 0 when
    // a stack secondary is promoted to the transport variables.
    let mut current_parent = parent_id;

    let mut alive = 1u32;
    let mut n_steps = 0u32;

    let n_cells: u32 = (geometry.cell_aabbs.len() / 6) as u32;
    let n_tallies: u32 = tallies.score_kinds.len() as u32;
    let n_bvh_nodes: u32 = (geometry.bvh_aabbs.len() / 6) as u32;
    let n_bvh_unbounded: u32 = geometry.bvh_unbounded.len() as u32;

    // The history's own totals, and where they go at its end.
    let mut spill_base = pos * spill_cap as usize;
    if resumable {
        spill_base = ABSOLUTE_POS * spill_cap as usize;
    }
    let mut my_source_idx = 0u32;
    if per_source_var || mesh_direct {
        my_source_idx = scores.source_idx[pos];
    }
    let src_base = my_source_idx as usize * total_bins as usize;
    let mut history = new_history(spill_base, src_base);

    // The secondary photons still to fly, and the generation of this one.
    let mut stack = no_secondaries();
    let mut current_depth = 0u32;

    // Weight-window split copies still to fly. The copies of one split differ
    // only in the random stream each starts, so one entry holds them all with
    // how many are left, and the stack need only be as deep as splits nest. A
    // split with no entry free is not made: the photon goes on whole, which
    // loses no weight.
    let mut ww_n = 0u32;
    let mut ww_left = Array::<u32>::new(WW_STACK);
    let mut ww_seed = Array::<u32>::new(WW_STACK);
    let mut ww_first = Array::<u32>::new(WW_STACK);
    let mut ww_surface = Array::<u32>::new(WW_STACK);
    let mut ww_depth = Array::<u32>::new(WW_STACK);
    let mut ww_parent = Array::<u32>::new(WW_STACK);
    let mut ww_e = Array::<f64>::new(WW_STACK);
    let mut ww_px = Array::<f64>::new(WW_STACK);
    let mut ww_py = Array::<f64>::new(WW_STACK);
    let mut ww_pz = Array::<f64>::new(WW_STACK);
    let mut ww_dx = Array::<f64>::new(WW_STACK);
    let mut ww_dy = Array::<f64>::new(WW_STACK);
    let mut ww_dz = Array::<f64>::new(WW_STACK);
    let mut ww_w = Array::<f64>::new(WW_STACK);
    // The seed this photon's stream started from and how many copies it has
    // split off, which key each copy's stream.
    let mut walk_seed = source.seeds[pos];
    let mut walk_copies = 0u32;
    // Split copies this history holds, against its budget, and the window
    // check due at the start of the next step (see the neutron kernel).
    let mut ww_splits = 0u32;
    let mut ww_made = 0u32;
    let mut ww_due = 0u32;
    if run_params[PHOTON_PARAM_WINDOW_AT_BIRTH] != 0.0 {
        ww_due = WW_DUE_COLLISION;
    }
    let mut ww_due_bin = 0u32;

    // Model photon cutoff. Read once: it is a per-run scalar, and
    // every cutoff site below uses this value rather than a literal, so
    // `photon_cutoff_energy` behaves the same on both backends.
    let photon_cutoff = run_params[PHOTON_PARAM_CUTOFF];
    // Cell of the previous step, for the lost-particle record.
    // u32 sentinel `4_294_967_295` = "none yet" (a photon born outside every
    // cell); widened to f64 at the single record site.
    let mut last_cell = 4_294_967_295u32;

    let mut step = 0u32;
    let mut keep_going = 1u32;
    // Surface the photon has just crossed (and sits `REGION_CROSS_EPS` past),
    // u32::MAX for none: its torus distance treats that crossing as an
    // exact root.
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
        state = ((paused.u32s[pu + 1] as u64) << 32) | (paused.u32s[pu] as u64);
        n_steps = paused.u32s[pu + 2];
        current_parent = paused.u32s[pu + 3];
        resume_history(&mut history, &paused, pu + 4, pu + 131, pf + 264);
        resume_secondaries(&mut stack, &paused, pu + 6, pu + 19, pf + 8);
        current_depth = paused.u32s[pu + 7];
        ww_n = paused.u32s[pu + 8];
        walk_seed = paused.u32s[pu + 9];
        walk_copies = paused.u32s[pu + 10];
        ww_splits = paused.u32s[pu + 11];
        ww_made = paused.u32s[pu + 12];
        ww_due = paused.u32s[pu + 13];
        ww_due_bin = paused.u32s[pu + 14];
        last_cell = paused.u32s[pu + 15];
        step = paused.u32s[pu + 16];
        on_surface = paused.u32s[pu + 17];
        alive = paused.u32s[pu + 18];
        let mut i = 0u32;
        while i < ww_n {
            let e = i as usize;
            ww_e[e] = paused.f64s[pf + 136 + e];
            ww_px[e] = paused.f64s[pf + 152 + e];
            ww_py[e] = paused.f64s[pf + 168 + e];
            ww_pz[e] = paused.f64s[pf + 184 + e];
            ww_dx[e] = paused.f64s[pf + 200 + e];
            ww_dy[e] = paused.f64s[pf + 216 + e];
            ww_dz[e] = paused.f64s[pf + 232 + e];
            ww_w[e] = paused.f64s[pf + 248 + e];
            ww_left[e] = paused.u32s[pu + 35 + e];
            ww_seed[e] = paused.u32s[pu + 51 + e];
            ww_first[e] = paused.u32s[pu + 67 + e];
            ww_surface[e] = paused.u32s[pu + 83 + e];
            ww_depth[e] = paused.u32s[pu + 99 + e];
            ww_parent[e] = paused.u32s[pu + 115 + e];
            i += 1u32;
        }
    }
    // The steps left in this dispatch; without a limit, never spent.
    let mut steps_left = 1u32;
    if resumable {
        steps_left = launch_range[0];
    }
    while step < max_steps && keep_going == 1u32 && steps_left > 0u32 {
        if resumable {
            steps_left -= 1u32;
        }
        // Photon cutoff: CPU kills photons whose energy drops below
        // `photon_cutoff_energy` (default 1 keV) during transport.
        // Without an equivalent on GPU, low-E TTB secondaries
        // accumulate flux that doesn't exist on the CPU side --
        // matches CPU `Model::run_internal`'s top-of-step kill.
        if alive == 1u32 && energy < photon_cutoff {
            alive = 0u32;
        }
        // If primary has died, try to promote a queued TTB photon
        // into the transport variables. When the stack is empty, this
        // thread is done -- set `keep_going = 0` so the while loop
        // exits cleanly (so we still get the output writes below).
        if alive == 0u32 {
            let waiting = stack.len.read();
            if waiting > 0u32 {
                let top = (waiting - 1u32) as usize;
                stack.len.store(waiting - 1u32);
                energy = stack.energy[top];
                dx = stack.dx[top];
                dy = stack.dy[top];
                dz = stack.dz[top];
                px = stack.px[top];
                py = stack.py[top];
                pz = stack.pz[top];
                current_depth = stack.depth[top];
                weight = stack.weight[top];
                ww_due = 0u32;
                alive = 1u32;
                // Transport-born secondary: drop the N1S parent attribution so
                // its flux is not binned into the source radionuclide.
                current_parent = 0u32;
                on_surface = 4_294_967_295u32;
            } else if ww_n > 0u32 {
                // The next copy of the latest split, with its own stream and
                // its own step budget.
                let wi = (ww_n - 1u32) as usize;
                let left = ww_left[wi] - 1u32;
                ww_left[wi] = left;
                walk_seed = crate::common::pcg32::secondary_seed(ww_seed[wi], ww_first[wi] + left);
                walk_copies = 0u32;
                state = crate::common::pcg32::expand_seed(walk_seed);
                energy = ww_e[wi];
                px = ww_px[wi];
                py = ww_py[wi];
                pz = ww_pz[wi];
                dx = ww_dx[wi];
                dy = ww_dy[wi];
                dz = ww_dz[wi];
                weight = ww_w[wi];
                on_surface = ww_surface[wi];
                current_depth = ww_depth[wi];
                current_parent = ww_parent[wi];
                ww_due = 0u32;
                alive = 1u32;
                step = 0u32;
                // Below it, entries whose copies went to other threads.
                let mut empty = true;
                while empty {
                    empty = false;
                    if ww_n > 0u32 {
                        let left = ww_left[(ww_n - 1u32) as usize];
                        if left == 0u32 {
                            ww_n -= 1u32;
                            empty = true;
                        }
                    }
                }
            } else {
                keep_going = 0u32;
            }
        }
        // The transport body below only runs when we have a live
        // particle to push; otherwise we just spin step++ until the
        // outer while exits via `keep_going == 0`. Cubecl-spirv has
        // no `continue` so we gate the body on `keep_going`.
        if keep_going == 1u32 {
            // 1. BVH cell find. Mirrors the neutron kernel: the AABB is a cheap
            // pre-filter, then the exact CSG `region_contains` test disambiguates
            // nested / overlapping cells (an inner cell's bounding cube can still
            // contain a point that geometrically belongs to an outer cell).
            let n_cells: u32 = (geometry.cell_aabbs.len() / 6) as u32;
            // A photon with no cell yet (`last_cell` unset: a source photon)
            // is located a birth step along its flight first, then at the
            // point itself, as the CPU's `GeometryKind::find_cell_index_along`
            // does, so a birth exactly on a surface starts in the cell it is
            // heading into. Every later find has one attempt, at the point.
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

            // Weight windows, checked before the photon flies on from a
            // collision, a stop at a window face or a cell surface: the same
            // rules as the neutron kernel's block (reference
            // `neutron::variance_reduction::window_action`), the copies going
            // on this kernel's own stack.
            if vr_params[3] != 0.0 && ww_due != 0u32 && cell != 4_294_967_295u32 {
                let mut bin = ww_due_bin;
                if ww_due != WW_DUE_STOP {
                    bin = window_bin_kernel(vr_params, px, py, pz, energy);
                }
                // A void's cross sections are all zero.
                let row = geometry.cell_to_material[cell as usize]
                    * (materials.log_energy_grid.len() as u32);
                let may_split = materials.total[row as usize] > 0.0;
                if bin != 4_294_967_295u32 {
                    let w = window_bounds_kernel(vr_params, bin, px, py, pz, dx, dy, dz);
                    if w.lower >= 0.0
                        && (ww_due == WW_DUE_COLLISION
                            || crossing_acts_kernel(vr_params, w.lower, w.upper, weight, may_split))
                    {
                        let d_act =
                            window_decision_kernel(vr_params, w.lower, w.upper, weight, ww_splits);
                        // Past the limit on the copies it makes, a history
                        // splits no more.
                        let may_make = ww_made + d_act.copies <= WW_SPLIT_COPIES_PER_HISTORY;
                        if d_act.survive > 0.0 {
                            let d_ww = crate::common::pcg32::draw_uniform(state);
                            state = d_ww.state;
                            weight = weight_cutoff_roulette(weight, d_act.survive, d_ww.xi);
                            if weight == 0.0 {
                                alive = 0u32;
                                ww_splits = ww_splits.saturating_sub(1u32);
                            }
                        }
                        if d_act.copies >= 2u32 && ww_n < WW_STACK_U32 && may_make {
                            let more = d_act.copies - 1u32;
                            weight = weight / (d_act.copies as f64);
                            ww_splits += more;
                            ww_made += more;
                            let wi = ww_n as usize;
                            ww_left[wi] = more;
                            ww_seed[wi] = walk_seed;
                            ww_first[wi] = walk_copies;
                            ww_surface[wi] = on_surface;
                            ww_depth[wi] = current_depth;
                            ww_parent[wi] = current_parent;
                            ww_e[wi] = energy;
                            ww_px[wi] = px;
                            ww_py[wi] = py;
                            ww_pz[wi] = pz;
                            ww_dx[wi] = dx;
                            ww_dy[wi] = dy;
                            ww_dz[wi] = dz;
                            ww_w[wi] = weight;
                            ww_n += 1u32;
                            walk_copies += more;
                        }
                    }
                }
            }
            ww_due = 0u32;

            if cell == 4_294_967_295u32 {
                // No cell covers this point: a lost photon, treated exactly as
                // the neutron kernel and the CPU treat it. A leak
                // through a `boundary='vacuum'` surface never lands here (the
                // crossing block kills at the surface), so this only fires on a
                // genuine gap in the geometry.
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
                let mat_idx = geometry.cell_to_material[cell as usize];
                let n_grid: u32 = materials.log_energy_grid.len() as u32;
                let mat_offset: u32 = mat_idx * n_grid;

                // 2. XS lookup at current energy.
                let log_e = ln_f64(energy);
                let mut lo = 0u32;
                let mut hi = n_grid;
                let mut iter = 0u32;
                while iter < 32u32 && lo < hi {
                    let mid: u32 = (lo + hi) / 2u32;
                    if materials.log_energy_grid[mid as usize] < log_e {
                        lo = mid + 1u32;
                    } else {
                        hi = mid;
                    }
                    iter += 1u32;
                }
                let mut idx_hi = lo;
                if idx_hi < 1u32 {
                    idx_hi = 1u32;
                }
                if idx_hi >= n_grid {
                    idx_hi = n_grid - 1u32;
                }
                let idx_lo: u32 = idx_hi - 1u32;
                let x_lo = materials.log_energy_grid[idx_lo as usize];
                let x_hi = materials.log_energy_grid[idx_hi as usize];
                let frac = (log_e - x_lo) / (x_hi - x_lo);
                let xt_lo = materials.total[(mat_offset + idx_lo) as usize];
                let xt_hi = materials.total[(mat_offset + idx_hi) as usize];
                let sigma_t = xt_lo + (xt_hi - xt_lo) * frac;
                let xc_lo = materials.coherent[(mat_offset + idx_lo) as usize];
                let xc_hi = materials.coherent[(mat_offset + idx_hi) as usize];
                let sigma_coh = xc_lo + (xc_hi - xc_lo) * frac;
                let xi_lo = materials.incoherent[(mat_offset + idx_lo) as usize];
                let xi_hi = materials.incoherent[(mat_offset + idx_hi) as usize];
                let sigma_inc = xi_lo + (xi_hi - xi_lo) * frac;
                let xph_lo = materials.photoelectric[(mat_offset + idx_lo) as usize];
                let xph_hi = materials.photoelectric[(mat_offset + idx_hi) as usize];
                let sigma_photo = xph_lo + (xph_hi - xph_lo) * frac;
                let xp_lo = materials.pair[(mat_offset + idx_lo) as usize];
                let xp_hi = materials.pair[(mat_offset + idx_hi) as usize];
                let sigma_pair = xp_lo + (xp_hi - xp_lo) * frac;
                // Macroscopic photon heating / KERMA XS, interpolated the
                // SAME linear way as the component XS. The host array is
                // built from the density-weighted per-element
                // `ElementMicroXS.heating`, so this is an arithmetic match to
                // the CPU `calculate_photon_xs().heating`.
                let xh_lo = materials.heating[(mat_offset + idx_lo) as usize];
                let xh_hi = materials.heating[(mat_offset + idx_hi) as usize];
                let sigma_heating = xh_lo + (xh_hi - xh_lo) * frac;

                // 3. Free-flight sample.
                let d_xi1 = crate::common::pcg32::draw_uniform(state);
                state = d_xi1.state;
                let xi1 = d_xi1.xi;
                let mut d_xs = 1e30_f64;
                if sigma_t > 0.0 {
                    d_xs = -ln_f64(xi1) / sigma_t;
                }

                // 4. Distance to the nearest surface of this cell.
                let nearest =
                    nearest_surface(&geometry, n_cells, cell, on_surface, px, py, pz, dx, dy, dz);
                let d_boundary = nearest.distance;
                let winner_surface = nearest.surface;

                // 5. Min(d_xs, d_boundary).
                let collide_first = d_xs < d_boundary;
                let mut d = d_boundary;
                if collide_first {
                    d = d_xs;
                }
                // The first window face before that where the windows act (see
                // the neutron kernel).
                let mut window_stop = false;
                let mut ww_crossing = vr_params[3];
                if ww_crossing != 0.0 {
                    ww_crossing = vr_params[12];
                }
                if ww_crossing != 0.0 {
                    let stop = next_window_stop_kernel(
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
                        sigma_t > 0.0,
                    );
                    if stop.bin != 4_294_967_295u32 && stop.distance < d_boundary - REGION_CROSS_EPS
                    {
                        window_stop = true;
                        d = stop.distance;
                        ww_due = WW_DUE_STOP;
                        ww_due_bin = stop.bin;
                    }
                }
                let collide_first = collide_first && !window_stop;

                // 6. Score the flight.
                let xs = StepXs {
                    total: sigma_t,
                    coherent: sigma_coh,
                    incoherent: sigma_inc,
                    photoelectric: sigma_photo,
                    pair: sigma_pair,
                    heating: sigma_heating,
                };
                score_flight(
                    &tallies,
                    &parents,
                    &xs,
                    n_cells,
                    cell,
                    current_parent,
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

                // 7. Move particle.
                px += dx * d;
                py += dy * d;
                pz += dz * d;
                on_surface = 4_294_967_295u32;

                if collide_first {
                    ww_due = WW_DUE_COLLISION;
                    // 8a. Score the collision.
                    score_flight(
                        &tallies,
                        &parents,
                        &xs,
                        n_cells,
                        cell,
                        current_parent,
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

                    // Analog photon-heating bookkeeping. The CPU
                    // collision estimator scores photon heating as the analog
                    // energy deposited at this real collision:
                    //   deposit = (E_in - E_out - banked_secondary_photon_E) · w
                    // (see `score_photon_collision`). Capture E_in and the
                    // current cascade-stack top NOW, before the physics below
                    // mutates `energy` and pushes secondaries. Every secondary
                    // this collision emits (fluorescence, Auger/recoil/pair TTB,
                    // 511 keV annihilation) is pushed onto the stack from
                    // `heat_stack_start` on, so
                    // summing that slice gives the banked secondary energy. A
                    // secondary dropped on stack overflow is (physically
                    // correctly) left as local deposit. Scored in block 8c.
                    let heat_e_in = energy;
                    let heat_stack_start = stack.len.read();

                    // 7b. Per-collision element selection. Mirror
                    // CPU `Material::sample_element`: pick the interacting
                    // element proportional to its macroscopic-total
                    // contribution at the collision energy, then run THAT
                    // element's coherent / incoherent / photoelectric / pair
                    // physics. The draw happens BEFORE the reaction draw to
                    // match the CPU draw order (`sample_element` then
                    // `handle_photon_collision`'s reaction cumulative).
                    // `elem_slab` indexes the per-element Rayleigh / Doppler /
                    // IFF / AR / pair slabs. When the material has a single
                    // element (`count == 1`) the draw is skipped -- `elem_slab`
                    // is trivially `elem_off`, no random is consumed, and the
                    // RNG stream stays byte-identical to the single-element path.
                    let elem_off = materials.elem_meta[(mat_idx * 2u32) as usize];
                    let elem_count = materials.elem_meta[(mat_idx * 2u32 + 1u32) as usize];
                    let mut elem_slab = elem_off;
                    if elem_count > 1u32 {
                        let sel = select_photon_element(
                            state,
                            elem_off,
                            elem_count,
                            n_grid,
                            idx_lo,
                            idx_hi,
                            frac,
                            &materials.elem_total,
                        );
                        state = sel.state;
                        elem_slab = elem_off + sel.local;
                    }

                    // 8. Reaction-type sampling. Cumulative comparison
                    // against sigma_t.
                    let d_rxn = crate::common::pcg32::draw_uniform(state);
                    state = d_rxn.state;
                    let xi_rxn = d_rxn.xi;
                    let cutoff = xi_rxn * sigma_t;
                    // Cumulative interaction selection via the shared
                    // `select_photon_reaction` helper (single source of truth,
                    // unit-tested vs the CPU `handle_photon_collision`).
                    let rxn_kind =
                        select_photon_reaction(cutoff, sigma_coh, sigma_inc, sigma_photo);

                    let photon = Incoming {
                        energy,
                        px,
                        py,
                        pz,
                        dx,
                        dy,
                        dz,
                        weight,
                        depth: current_depth,
                        mat_idx,
                        element: elem_slab,
                        cutoff: photon_cutoff,
                        rng: RuntimeCell::<u64>::new(state),
                    };
                    if rxn_kind == 2u32 {
                        photoelectric(
                            &photon, &ar, &ttb, run_params, n_grid, idx_lo, idx_hi, frac,
                            &mut stack,
                        );
                        alive = 0u32;
                    } else if rxn_kind == 3u32 {
                        pair_production(&photon, &pair, &ttb, &mut stack);
                        alive = 0u32;
                    } else if rxn_kind == 1u32 {
                        let out = compton(&photon, &iff, &dop, &ar, &ttb, run_params, &mut stack);
                        energy = out.energy;
                        dx = out.dx;
                        dy = out.dy;
                        dz = out.dz;
                        alive = out.alive;
                    } else {
                        let out = rayleigh_scattering(&photon, &rayleigh);
                        dx = out.dx;
                        dy = out.dy;
                        dz = out.dz;
                    }
                    state = photon.rng.read();

                    // 8c. Analog photon-heating deposit for collision-estimator
                    // tallies. Mirrors the CPU's post-collision
                    // analog dispatch (`score_photon_collision`):
                    //   deposit = (E_in - E_out - banked_secondary_photon_E) · w
                    // where E_out is the surviving photon's energy (0 if it was
                    // absorbed, i.e. alive == 0 after the physics) and the
                    // banked secondary energy is the sum of every secondary
                    // photon this collision pushed onto the cascade stack. This
                    // replaces the σ_heating/Σ_t KERMA score for heating MTs,
                    // which ran ~0.96% high vs the CPU collision estimator.
                    // Binned at the collision energy `heat_e_in` (the energy the
                    // free flight used) with the per-thread `weight`, exactly
                    // like the CPU. Same cell/parent/energy binning as 8a.
                    let mut banked_secondary_e = 0.0_f64;
                    let mut bs = heat_stack_start;
                    while bs < stack.len.read() {
                        banked_secondary_e += stack.energy[bs as usize];
                        bs += 1u32;
                    }
                    let mut e_out_heat = 0.0_f64;
                    if alive == 1u32 {
                        e_out_heat = energy;
                    }
                    let heat_deposit = (heat_e_in - e_out_heat - banked_secondary_e) * weight;
                    if heat_deposit != 0.0_f64 {
                        let log_e_heat = ln_f64(heat_e_in);
                        score_deposit(
                            &tallies,
                            &parents,
                            n_cells,
                            cell,
                            parent_id,
                            px,
                            py,
                            pz,
                            heat_e_in,
                            log_e_heat,
                            heat_deposit,
                            &mut scores,
                            &mut history,
                            mesh_direct,
                            per_history_var,
                        );
                    }
                } else if !window_stop {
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
                    // Surface crossing. Apply boundary semantics.
                    let boundary = geometry.surface_boundaries[winner_surface as usize];
                    if boundary == BOUNDARY_VACUUM {
                        alive = 0u32;
                    }
                    // Nudge across so we don't re-find the same surface.
                    px += dx * REGION_CROSS_EPS;
                    py += dy * REGION_CROSS_EPS;
                    pz += dz * REGION_CROSS_EPS;
                    on_surface = winner_surface;
                    if ww_crossing != 0.0 {
                        ww_due = WW_DUE_SURFACE;
                    }
                }
            }
        } // closes `if keep_going == 1u32 {`

        step += 1u32;
        n_steps += 1u32;
    }

    if resumable && step < max_steps && keep_going == 1u32 {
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
        paused.u32s[pu] = (state & 0xFFFF_FFFF) as u32;
        paused.u32s[pu + 1] = (state >> 32) as u32;
        paused.u32s[pu + 2] = n_steps;
        paused.u32s[pu + 3] = current_parent;
        pause_history(&history, &mut paused, pu + 4, pu + 131, pf + 264);
        pause_secondaries(&stack, &mut paused, pu + 6, pu + 19, pf + 8);
        paused.u32s[pu + 7] = current_depth;
        paused.u32s[pu + 8] = ww_n;
        paused.u32s[pu + 9] = walk_seed;
        paused.u32s[pu + 10] = walk_copies;
        paused.u32s[pu + 11] = ww_splits;
        paused.u32s[pu + 12] = ww_made;
        paused.u32s[pu + 13] = ww_due;
        paused.u32s[pu + 14] = ww_due_bin;
        paused.u32s[pu + 15] = last_cell;
        paused.u32s[pu + 16] = step;
        paused.u32s[pu + 17] = on_surface;
        paused.u32s[pu + 18] = alive;
        let mut i = 0u32;
        while i < ww_n {
            let e = i as usize;
            paused.f64s[pf + 136 + e] = ww_e[e];
            paused.f64s[pf + 152 + e] = ww_px[e];
            paused.f64s[pf + 168 + e] = ww_py[e];
            paused.f64s[pf + 184 + e] = ww_pz[e];
            paused.f64s[pf + 200 + e] = ww_dx[e];
            paused.f64s[pf + 216 + e] = ww_dy[e];
            paused.f64s[pf + 232 + e] = ww_dz[e];
            paused.f64s[pf + 248 + e] = ww_w[e];
            paused.u32s[pu + 35 + e] = ww_left[e];
            paused.u32s[pu + 51 + e] = ww_seed[e];
            paused.u32s[pu + 67 + e] = ww_first[e];
            paused.u32s[pu + 83 + e] = ww_surface[e];
            paused.u32s[pu + 99 + e] = ww_depth[e];
            paused.u32s[pu + 115 + e] = ww_parent[e];
            i += 1u32;
        }
        launch_range[2 + 2 * ABSOLUTE_POS] = crate::common::dispatch_slices::THREAD_PAUSED;
        terminate!();
    }

    if per_history_var {
        flush_history(&history, &tallies, &mut scores, pos, per_source_var);
    }

    // Queued secondaries the cap left untransported are a truncation of this
    // history too (the step budget is shared by the primary and its stack),
    // so report them as "did not finish" for the dispatch's cap check.
    if stack.len.read() > 0u32 || ww_n > 0u32 {
        alive = 1u32;
    }
    if !resumable || alive == 1u32 {
        ends.alive[pos] = alive;
    }
    ends.n_steps[pos] = n_steps;
    ends.final_energy[pos] = energy;
}
