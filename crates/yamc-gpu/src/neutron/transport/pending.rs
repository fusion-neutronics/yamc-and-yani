//! The secondaries of (n,xn) reactions a history has still to fly. Each is a
//! neutron of its own with the walk's weight, as in the CPU's bank, so that a
//! history's scores spread as they do there.
//!
//! The last one made flies first, and taking it up frees its slot, so
//! [`PEND_SLOTS`] bounds how deep a history's emissions nest and not how many
//! there are. Every (n,xn) is endothermic and shares what is left of the energy
//! between its products, so the stack does not fill in practice
//! (`nxn_spill_depth_is_sufficient` measures it). One that finds it full goes to
//! the particle bank instead, for the host to run in a later pass.

use cubecl::prelude::*;

use super::emission::bank_particle;
use super::tables::Bank;
use super::{PEND_SLOTS, PEND_SLOTS_U32};
use crate::common::launch::Paused;
use crate::common::particle_bank::{BANK_GEN_NXN_SPILL, PTYPE_NEUTRON};
use crate::common::pcg32::secondary_seed;
use crate::common::sampling::rotate_mu_phi::RotatedDir;
use crate::common::walk::{set_off, turn, Walk};

#[derive(CubeType)]
pub(super) struct Pending {
    pub len: RuntimeCell<u32>,
    energy: Array<f64>,
    px: Array<f64>,
    py: Array<f64>,
    pz: Array<f64>,
    dx: Array<f64>,
    dy: Array<f64>,
    dz: Array<f64>,
    weight: Array<f64>,
    /// The seed of its stream.
    seed: Array<u32>,
}

/// Words the stack takes of a paused history.
pub(super) const PENDING_U32S: usize = PEND_SLOTS;
pub(super) const PENDING_F64S: usize = 8 * PEND_SLOTS;

#[cube]
pub(super) fn none_pending() -> Pending {
    Pending {
        len: RuntimeCell::<u32>::new(0u32),
        energy: Array::<f64>::new(PEND_SLOTS),
        px: Array::<f64>::new(PEND_SLOTS),
        py: Array::<f64>::new(PEND_SLOTS),
        pz: Array::<f64>::new(PEND_SLOTS),
        dx: Array::<f64>::new(PEND_SLOTS),
        dy: Array::<f64>::new(PEND_SLOTS),
        dz: Array::<f64>::new(PEND_SLOTS),
        weight: Array::<f64>::new(PEND_SLOTS),
        seed: Array::<u32>::new(PEND_SLOTS),
    }
}

/// Queue a neutron of `energy` that the walk's reaction gives, along `dir`. Its
/// stream is fixed by its place in the emission tree, so neither where it waits
/// nor when it flies changes what it samples.
#[cube]
pub(super) fn queue_nxn(
    pending: &mut Pending,
    walk: &Walk,
    energy: f64,
    dir: &RotatedDir,
    cell: u32,
    source_idx: u32,
    bank: &mut Bank,
) {
    let made = walk.n_made.read();
    let seed = secondary_seed(walk.seed.read(), made);
    let n = pending.len.read();
    if n < PEND_SLOTS_U32 {
        let e = n as usize;
        pending.energy[e] = energy;
        pending.px[e] = walk.px.read();
        pending.py[e] = walk.py.read();
        pending.pz[e] = walk.pz.read();
        pending.dx[e] = dir.x;
        pending.dy[e] = dir.y;
        pending.dz[e] = dir.z;
        pending.weight[e] = walk.weight.read();
        pending.seed[e] = seed;
        pending.len.store(n + 1u32);
    } else {
        bank_particle(
            bank,
            PTYPE_NEUTRON,
            energy,
            walk,
            dir,
            walk.weight.read(),
            cell,
            seed,
            BANK_GEN_NXN_SPILL,
            source_idx,
        );
    }
    walk.n_made.store(made + 1u32);
}

/// Take up the last of the secondaries, of which there is one.
#[cube]
pub(super) fn next_pending(pending: &Pending, walk: &Walk) {
    let n = pending.len.read() - 1u32;
    pending.len.store(n);
    let e = n as usize;
    walk.energy.store(pending.energy[e]);
    walk.px.store(pending.px[e]);
    walk.py.store(pending.py[e]);
    walk.pz.store(pending.pz[e]);
    turn(walk, pending.dx[e], pending.dy[e], pending.dz[e]);
    walk.weight.store(pending.weight[e]);
    walk.on_surface.store(u32::MAX);
    set_off(walk, pending.seed[e]);
}

/// Keep the stack for the dispatch that resumes the history: its length in
/// `u32s` at `len`, its seeds from there at `seeds` and its columns one after
/// the other from `f64s` at `floats`.
#[cube]
pub(super) fn pause_pending(
    pending: &Pending,
    paused: &mut Paused,
    len: usize,
    seeds: usize,
    floats: usize,
) {
    let n = pending.len.read();
    paused.u32s[len] = n;
    let mut i = 0u32;
    while i < n {
        let e = i as usize;
        let f = floats + e;
        paused.f64s[f] = pending.energy[e];
        paused.f64s[f + PEND_SLOTS] = pending.px[e];
        paused.f64s[f + 2 * PEND_SLOTS] = pending.py[e];
        paused.f64s[f + 3 * PEND_SLOTS] = pending.pz[e];
        paused.f64s[f + 4 * PEND_SLOTS] = pending.dx[e];
        paused.f64s[f + 5 * PEND_SLOTS] = pending.dy[e];
        paused.f64s[f + 6 * PEND_SLOTS] = pending.dz[e];
        paused.f64s[f + 7 * PEND_SLOTS] = pending.weight[e];
        paused.u32s[seeds + e] = pending.seed[e];
        i += 1u32;
    }
}

/// Undo [`pause_pending()`].
#[cube]
pub(super) fn resume_pending(
    pending: &mut Pending,
    paused: &Paused,
    len: usize,
    seeds: usize,
    floats: usize,
) {
    let n = paused.u32s[len];
    pending.len.store(n);
    let mut i = 0u32;
    while i < n {
        let e = i as usize;
        let f = floats + e;
        pending.energy[e] = paused.f64s[f];
        pending.px[e] = paused.f64s[f + PEND_SLOTS];
        pending.py[e] = paused.f64s[f + 2 * PEND_SLOTS];
        pending.pz[e] = paused.f64s[f + 3 * PEND_SLOTS];
        pending.dx[e] = paused.f64s[f + 4 * PEND_SLOTS];
        pending.dy[e] = paused.f64s[f + 5 * PEND_SLOTS];
        pending.dz[e] = paused.f64s[f + 6 * PEND_SLOTS];
        pending.weight[e] = paused.f64s[f + 7 * PEND_SLOTS];
        pending.seed[e] = paused.u32s[seeds + e];
        i += 1u32;
    }
}
