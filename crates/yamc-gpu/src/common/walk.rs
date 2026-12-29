//! The particle a thread is flying, and what both transport kernels do with it.

use cubecl::prelude::*;

use super::geometry::bvh_cell_finding::find_cell;
use super::geometry::surface_distance::{nearest_surface, NearestSurface};
use super::launch::{Ends, Geometry, Paused};
use super::pcg32::expand_seed;
use super::weight_windows::{checks_crossings, Splits, WW_DUE_SURFACE};
use crate::neutron::transport::{BOUNDARY_VACUUM, REGION_CROSS_EPS};

/// The particle being flown. Each field is a cell, so a stage can change the
/// particle it is given, and what one has read does not follow a later change.
#[derive(CubeType)]
pub(crate) struct Walk {
    pub energy: RuntimeCell<f64>,
    pub px: RuntimeCell<f64>,
    pub py: RuntimeCell<f64>,
    pub pz: RuntimeCell<f64>,
    pub dx: RuntimeCell<f64>,
    pub dy: RuntimeCell<f64>,
    pub dz: RuntimeCell<f64>,
    /// What its scores count for.
    pub weight: RuntimeCell<f64>,
    /// Where its stream is.
    pub rng: RuntimeCell<u64>,
    /// The seed its stream started from, and how many particles it has made:
    /// together they key the stream of the next one, which so does not depend
    /// on when or where that is flown.
    pub seed: RuntimeCell<u32>,
    pub n_made: RuntimeCell<u32>,
    /// 1 while it flies, 0 once absorbed or escaped.
    pub alive: RuntimeCell<u32>,
    /// The surface it has just crossed (and sits [`REGION_CROSS_EPS`] past),
    /// `u32::MAX` for none: its torus distance takes that crossing as an exact
    /// root.
    pub on_surface: RuntimeCell<u32>,
    /// The cell of its last step, `u32::MAX` before the first.
    pub last_cell: RuntimeCell<u32>,
    /// Steps taken against the limit.
    pub step: RuntimeCell<u32>,
}

/// Source particle `i`.
#[cube]
pub(crate) fn source_walk(
    energies: &[f64],
    positions: &[f64],
    directions: &[f64],
    weights: &[f64],
    seeds: &[u32],
    i: usize,
) -> Walk {
    let seed = seeds[i];
    Walk {
        energy: RuntimeCell::<f64>::new(energies[i]),
        px: RuntimeCell::<f64>::new(positions[i * 3]),
        py: RuntimeCell::<f64>::new(positions[i * 3 + 1]),
        pz: RuntimeCell::<f64>::new(positions[i * 3 + 2]),
        dx: RuntimeCell::<f64>::new(directions[i * 3]),
        dy: RuntimeCell::<f64>::new(directions[i * 3 + 1]),
        dz: RuntimeCell::<f64>::new(directions[i * 3 + 2]),
        weight: RuntimeCell::<f64>::new(weights[i]),
        rng: RuntimeCell::<u64>::new(expand_seed(seed)),
        seed: RuntimeCell::<u32>::new(seed),
        n_made: RuntimeCell::<u32>::new(0u32),
        alive: RuntimeCell::<u32>::new(1u32),
        on_surface: RuntimeCell::<u32>::new(u32::MAX),
        last_cell: RuntimeCell::<u32>::new(u32::MAX),
        step: RuntimeCell::<u32>::new(0u32),
    }
}

/// Set off a queued particle of the history on the stream of `seed`, with a
/// step budget of its own. The caller has stored what it is and where.
#[cube]
pub(crate) fn set_off(walk: &Walk, seed: u32) {
    walk.seed.store(seed);
    walk.rng.store(expand_seed(seed));
    walk.n_made.store(0u32);
    walk.alive.store(1u32);
    walk.step.store(0u32);
}

/// Move the particle `distance` along its flight.
#[cube]
pub(crate) fn advance(walk: &Walk, distance: f64) {
    walk.px.store(walk.px.read() + walk.dx.read() * distance);
    walk.py.store(walk.py.read() + walk.dy.read() * distance);
    walk.pz.store(walk.pz.read() + walk.dz.read() * distance);
}

/// Send the particle off along `(x, y, z)`.
#[cube]
pub(crate) fn turn(walk: &Walk, x: f64, y: f64, z: f64) {
    walk.dx.store(x);
    walk.dy.store(y);
    walk.dz.store(z);
}

/// The cell the particle is in, `u32::MAX` for none.
///
/// One that has been in none yet, a source particle, is looked for a birth step
/// along its flight first, as the CPU's `GeometryKind::find_cell_index_along`
/// does: a birth exactly on a surface is in neither half-space, so it starts in
/// the cell it is heading into.
#[cube]
pub(crate) fn locate(geometry: &Geometry, walk: &Walk) -> u32 {
    find_cell(
        walk.px.read(),
        walk.py.read(),
        walk.pz.read(),
        walk.dx.read(),
        walk.dy.read(),
        walk.dz.read(),
        walk.last_cell.read(),
        (geometry.bvh_aabbs.len() / 6) as u32,
        &geometry.bvh_aabbs,
        &geometry.bvh_meta,
        &geometry.bvh_prim_indices,
        geometry.bvh_unbounded.len() as u32,
        &geometry.bvh_unbounded,
        &geometry.cell_aabbs,
        (geometry.cell_aabbs.len() / 6) as u32,
        &geometry.region_program,
        &geometry.surface_types,
        &geometry.surface_params,
    )
}

/// The first surface of `cell` ahead of the particle.
#[cube]
pub(crate) fn surface_ahead(geometry: &Geometry, walk: &Walk, cell: u32) -> NearestSurface {
    nearest_surface(
        geometry,
        (geometry.cell_aabbs.len() / 6) as u32,
        cell,
        walk.on_surface.read(),
        walk.px.read(),
        walk.py.read(),
        walk.pz.read(),
        walk.dx.read(),
        walk.dy.read(),
        walk.dz.read(),
    )
}

/// Leave through a vacuum surface, or step a hair past a transmitting one so
/// the next cell found is the one being entered.
#[cube]
pub(crate) fn cross(
    geometry: &Geometry,
    surface: u32,
    vr_params: &[f64],
    walk: &Walk,
    splits: &Splits,
) {
    if geometry.surface_boundaries[surface as usize] == BOUNDARY_VACUUM {
        walk.alive.store(0u32);
    } else {
        advance(walk, REGION_CROSS_EPS);
        walk.on_surface.store(surface);
        if checks_crossings(vr_params) {
            splits.due.store(WW_DUE_SURFACE);
        }
    }
}

/// Say how history `pos` ended: with its last particle, `unfinished` when a step
/// limit cut any of them short. More than one thread may fly parts of a
/// `resumable` history, so each of those only adds that it did not finish.
#[cube]
pub(crate) fn end_history(
    walk: &Walk,
    unfinished: bool,
    ends: &mut Ends,
    pos: usize,
    #[comptime] resumable: bool,
) {
    let mut alive = walk.alive.read();
    if unfinished {
        alive = 1u32;
    }
    if !resumable || alive == 1u32 {
        ends.alive[pos] = alive;
    }
    ends.n_steps[pos] = walk.step.read();
    ends.final_energy[pos] = walk.energy.read();
}

/// Keep the walk at the start of its thread's blocks of [`Paused`], which are at
/// `u32s` and `f64s`.
#[cube]
pub(crate) fn pause_walk(walk: &Walk, paused: &mut Paused, u32s: usize, f64s: usize) {
    let state = walk.rng.read();
    paused.u32s[u32s] = (state & 0xFFFF_FFFF) as u32;
    paused.u32s[u32s + 1] = (state >> 32) as u32;
    paused.u32s[u32s + 2] = walk.seed.read();
    paused.u32s[u32s + 3] = walk.n_made.read();
    paused.u32s[u32s + 4] = walk.alive.read(); // PAUSED_ALIVE
    paused.u32s[u32s + 5] = walk.on_surface.read();
    paused.u32s[u32s + 6] = walk.last_cell.read();
    paused.u32s[u32s + 7] = walk.step.read();
    paused.f64s[f64s] = walk.energy.read();
    paused.f64s[f64s + 1] = walk.px.read();
    paused.f64s[f64s + 2] = walk.py.read();
    paused.f64s[f64s + 3] = walk.pz.read();
    paused.f64s[f64s + 4] = walk.dx.read();
    paused.f64s[f64s + 5] = walk.dy.read();
    paused.f64s[f64s + 6] = walk.dz.read();
    paused.f64s[f64s + 7] = walk.weight.read();
}

/// Undo [`pause_walk()`].
#[cube]
pub(crate) fn resume_walk(walk: &Walk, paused: &Paused, u32s: usize, f64s: usize) {
    walk.rng
        .store(((paused.u32s[u32s + 1] as u64) << 32) | (paused.u32s[u32s] as u64));
    walk.seed.store(paused.u32s[u32s + 2]);
    walk.n_made.store(paused.u32s[u32s + 3]);
    walk.alive.store(paused.u32s[u32s + 4]);
    walk.on_surface.store(paused.u32s[u32s + 5]);
    walk.last_cell.store(paused.u32s[u32s + 6]);
    walk.step.store(paused.u32s[u32s + 7]);
    walk.energy.store(paused.f64s[f64s]);
    walk.px.store(paused.f64s[f64s + 1]);
    walk.py.store(paused.f64s[f64s + 2]);
    walk.pz.store(paused.f64s[f64s + 3]);
    walk.dx.store(paused.f64s[f64s + 4]);
    walk.dy.store(paused.f64s[f64s + 5]);
    walk.dz.store(paused.f64s[f64s + 6]);
    walk.weight.store(paused.f64s[f64s + 7]);
}
