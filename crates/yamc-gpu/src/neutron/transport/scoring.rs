//! What the neutron kernel scores at each step and collision.

use cubecl::prelude::*;

use super::cross_sections::{GridPoint, StepXs};
use super::tables::*;
use crate::common::launch::{Scores, Tallies};
use crate::common::scoring::{energy_slot, score_point, score_track, History};
use crate::common::urr::urr_nuclide_score_delta;
use crate::common::walk::Walk;

/// What tally `t` scores per unit track length, times the flux weight.
#[cube]
fn score_factor(
    tallies: &Tallies,
    rates: &ReactionRates,
    materials: &Materials,
    nuclides: &Nuclides,
    urr: &ProbabilityTables,
    at: &GridPoint,
    xs: &StepXs,
    urr_base: f64,
    t: u32,
    energy: f64,
) -> f64 {
    let kind = tallies.score_kinds[t as usize];
    let mut score = 1.0; // SCORE_FLUX
    if kind == 1u32 {
        score = xs.total; // SCORE_TOTAL
    } else if kind == 2u32 {
        // SCORE_ABSORPTION is ENDF MT 27, which counts fission.
        score = xs.absorption + xs.fission;
    } else if kind == 3u32 {
        // SCORE_PER_MT: the tally's reaction, on the material grid.
        let slot = tallies.score_data[t as usize];
        let n_materials: u32 = (materials.f64_meta.len() / 5) as u32;
        let n_score_mts: u32 = rates.xs.len() as u32 / (n_materials * at.n_grid);
        let row = at.mat_idx * n_score_mts * at.n_grid + slot * at.n_grid;
        let xs_lo = rates.xs[(row + at.idx_lo) as usize];
        let xs_hi = rates.xs[(row + at.idx_hi) as usize];
        score = xs_lo + (xs_hi - xs_lo) * at.frac;
        // Where a probability table moved the cross sections the step flew on,
        // the smooth reaction rate is uncorrelated with the flight and biases
        // the score. So score what the step used.
        let key = rates.urr_key[t as usize];
        if xs.urr_fired && key != 0u32 {
            score += urr_nuclide_score_delta(
                &urr.meta,
                &urr.ae_offset,
                &urr.cdf_offset,
                &urr.energy_grid,
                &urr.cdf,
                &urr.xs,
                &urr.atom_density,
                &nuclides.partial_xs,
                at.nuc_off,
                at.nuc_count,
                key,
                rates.mt[t as usize],
                energy,
                urr_base,
                at.fine_nuc_base,
                at.fine_n,
                at.idx_lo_f,
                at.idx_hi_f,
                at.frac_f,
            );
            if score < 0.0 {
                score = 0.0;
            }
        } else if xs.urr_fired {
            let mt = rates.mt[t as usize];
            if mt == 102u32 {
                score += xs.urr_capture_delta;
                if score < 0.0 {
                    score = 0.0;
                }
            } else if mt == 27u32 {
                score = xs.absorption + xs.fission;
            } else if mt == 2u32 {
                score = xs.elastic;
            } else if mt == 18u32 {
                score = xs.fission;
            }
        }
    }
    score
}

/// Score a flight in every tally that covers its cell. A track-length tally
/// scores over the `d` it is about to fly, at each step. A tally with
/// the collision estimator (`collision`) scores where the flight collided, now
/// where it is, one over the total cross section in place of a length.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn score_flight(
    tallies: &Tallies,
    rates: &ReactionRates,
    materials: &Materials,
    nuclides: &Nuclides,
    urr: &ProbabilityTables,
    at: &GridPoint,
    xs: &StepXs,
    urr_base: f64,
    n_cells: u32,
    cell: u32,
    walk: &Walk,
    d: f64,
    log_e: f64,
    scores: &mut Scores,
    history: &mut History,
    #[comptime] collision: bool,
    #[comptime] mesh_direct: bool,
    #[comptime] per_history_var: bool,
) {
    let energy = walk.energy.read();
    let weight = walk.weight.read();
    let n_tallies = tallies.score_kinds.len() as u32;
    let mut estimator = 0u32;
    if collision {
        estimator = 1u32;
    }
    let mut t = 0u32;
    while t < n_tallies {
        let cell_bin = tallies.cell_to_bin[(t * n_cells + cell) as usize];
        if cell_bin != u32::MAX && tallies.is_collision[t as usize] == estimator {
            let slot = energy_slot(tallies, t, log_e, energy);
            if slot.counts {
                let bin = cell_bin * tallies.n_bins[t as usize] + slot.bin;
                let factor = score_factor(
                    tallies, rates, materials, nuclides, urr, at, xs, urr_base, t, energy,
                );
                let score = factor * slot.weight;
                if collision {
                    let value = score * weight * (1.0 / xs.total);
                    score_point(
                        tallies,
                        t,
                        bin,
                        walk.px.read(),
                        walk.py.read(),
                        walk.pz.read(),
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
                        walk.px.read(),
                        walk.py.read(),
                        walk.pz.read(),
                        walk.dx.read(),
                        walk.dy.read(),
                        walk.dz.read(),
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
