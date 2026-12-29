//! What the photon kernel scores at each step and collision.

use cubecl::prelude::*;

use super::tables::ParentBins;
use crate::common::launch::{Scores, Tallies};
use crate::common::scoring::{energy_slot, score_point, score_track, History};

/// The cross sections the step flew on.
#[derive(CubeType)]
pub(super) struct StepXs {
    pub total: f64,
    pub coherent: f64,
    pub incoherent: f64,
    pub photoelectric: f64,
    pub pair: f64,
    /// Energy deposited per unit track length.
    pub heating: f64,
}

/// Whether tally `t` scores heating (MT 301) or local heating (901), which are
/// one for photons: their electrons do not fly.
#[cube]
fn is_heating(tallies: &Tallies, t: u32) -> bool {
    let mt = tallies.score_data[t as usize];
    tallies.score_kinds[t as usize] == 3u32 && (mt == 301u32 || mt == 901u32)
}

/// What tally `t` scores per unit track length, times the flux weight. Zero for
/// a reaction photons do not have.
#[cube]
fn score_factor(tallies: &Tallies, xs: &StepXs, t: u32) -> f64 {
    let kind = tallies.score_kinds[t as usize];
    let mut score = 1.0; // SCORE_FLUX
    if kind == 1u32 {
        score = xs.total; // SCORE_TOTAL
    } else if kind == 3u32 {
        // SCORE_PER_MT, with the MT itself in `score_data`.
        let mt = tallies.score_data[t as usize];
        score = 0.0;
        if mt == 502u32 {
            score = xs.coherent;
        } else if mt == 504u32 {
            score = xs.incoherent;
        } else if mt == 522u32 {
            score = xs.photoelectric;
        } else if mt == 516u32 {
            score = xs.pair;
        } else if mt == 301u32 || mt == 901u32 {
            score = xs.heating;
        }
    }
    score
}

/// Which bins of a tally an event counts in, but for its energy and mesh.
#[derive(CubeType)]
struct CellSlot {
    /// Its cell and parent nuclide, the parent varying faster.
    bin: u32,
    counts: bool,
}

/// The slot of tally `t` for a photon of `parent` in `cell`. A tally without a
/// parent filter counts every parent in its one bin.
#[cube]
fn cell_slot(
    tallies: &Tallies,
    parents: &ParentBins,
    t: u32,
    n_cells: u32,
    cell: u32,
    parent: u32,
) -> CellSlot {
    let cell_bin = tallies.cell_to_bin[(t * n_cells + cell) as usize];
    let n = parents.n[t as usize];
    let mut parent_bin = 0u32;
    let mut found = true;
    if n > 1u32 {
        found = false;
        let first = parents.offsets[t as usize];
        let mut i = 0u32;
        while i < n {
            if !found && parents.ids[(first + i) as usize] == parent {
                parent_bin = i;
                found = true;
            }
            i += 1u32;
        }
    }
    CellSlot {
        bin: cell_bin * n + parent_bin,
        counts: cell_bin != u32::MAX && found,
    }
}

/// Score a flight in every tally that covers its cell. A track-length tally
/// scores over the `d` flown from the point given, at each step. A tally with
/// the collision estimator (`collision`) scores where the flight collided, now
/// the point given, one over the total cross section in place of a length; its
/// heating is left to [`score_deposit()`].
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn score_flight(
    tallies: &Tallies,
    parents: &ParentBins,
    xs: &StepXs,
    n_cells: u32,
    cell: u32,
    parent: u32,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    d: f64,
    energy: f64,
    log_e: f64,
    weight: f64,
    scores: &mut Scores,
    history: &mut History,
    #[comptime] collision: bool,
    #[comptime] mesh_direct: bool,
    #[comptime] per_history_var: bool,
) {
    let n_tallies = tallies.score_kinds.len() as u32;
    let mut estimator = 0u32;
    if collision {
        estimator = 1u32;
    }
    let mut t = 0u32;
    while t < n_tallies {
        let cell_slot = cell_slot(tallies, parents, t, n_cells, cell, parent);
        let mut counts = cell_slot.counts && tallies.is_collision[t as usize] == estimator;
        if collision {
            counts = counts && !is_heating(tallies, t);
        }
        if counts {
            let slot = energy_slot(tallies, t, log_e, energy);
            if slot.counts {
                let bin = cell_slot.bin * tallies.n_bins[t as usize] + slot.bin;
                let score = score_factor(tallies, xs, t) * slot.weight;
                if collision {
                    let value = score * weight * (1.0 / xs.total);
                    score_point(
                        tallies,
                        t,
                        bin,
                        px,
                        py,
                        pz,
                        value,
                        scores,
                        history,
                        mesh_direct,
                        per_history_var,
                    );
                } else {
                    score_track(
                        tallies,
                        t,
                        bin,
                        px,
                        py,
                        pz,
                        dx,
                        dy,
                        dz,
                        d,
                        score,
                        weight,
                        scores,
                        history,
                        mesh_direct,
                        per_history_var,
                    );
                }
            }
        }
        t += 1u32;
    }
}

/// Score the `deposit` a collision left behind, in eV times the weight, in the
/// heating tallies with the collision estimator. The CPU scores the energy each
/// collision really lost (`score_photon_collision`), which the heating cross
/// section over the total only matches to about 1%. `energy` is the photon's
/// before the collision.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn score_deposit(
    tallies: &Tallies,
    parents: &ParentBins,
    n_cells: u32,
    cell: u32,
    parent: u32,
    px: f64,
    py: f64,
    pz: f64,
    energy: f64,
    log_e: f64,
    deposit: f64,
    scores: &mut Scores,
    history: &mut History,
    #[comptime] mesh_direct: bool,
    #[comptime] per_history_var: bool,
) {
    let n_tallies = tallies.score_kinds.len() as u32;
    let mut t = 0u32;
    while t < n_tallies {
        let cell_slot = cell_slot(tallies, parents, t, n_cells, cell, parent);
        if cell_slot.counts && tallies.is_collision[t as usize] == 1u32 && is_heating(tallies, t) {
            let slot = energy_slot(tallies, t, log_e, energy);
            if slot.counts {
                score_point(
                    tallies,
                    t,
                    cell_slot.bin * tallies.n_bins[t as usize] + slot.bin,
                    px,
                    py,
                    pz,
                    deposit * slot.weight,
                    scores,
                    history,
                    mesh_direct,
                    per_history_var,
                );
            }
        }
        t += 1u32;
    }
}
