//! The cross sections a photon's step flies on.

use cubecl::prelude::*;

use super::tables::PhotonMaterials;

/// Where an energy is on the materials' common grid: its bracket, and how far
/// along that in log energy.
#[derive(CubeType)]
pub(super) struct GridPoint {
    pub n_grid: u32,
    pub idx_lo: u32,
    pub idx_hi: u32,
    pub frac: f64,
}

#[cube]
pub(super) fn grid_point(materials: &PhotonMaterials, log_e: f64) -> GridPoint {
    let n_grid = materials.log_energy_grid.len() as u32;
    let mut lo = 0u32;
    let mut end = n_grid;
    let mut iter = 0u32;
    while iter < 32u32 && lo < end {
        let mid: u32 = (lo + end) / 2u32;
        if materials.log_energy_grid[mid as usize] < log_e {
            lo = mid + 1u32;
        } else {
            end = mid;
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
    GridPoint {
        n_grid,
        idx_lo,
        idx_hi,
        frac: (log_e - x_lo) / (x_hi - x_lo),
    }
}

/// A material's macroscopic cross sections.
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

#[cube]
fn interpolate(values: &[f64], at: &GridPoint, mat_idx: u32) -> f64 {
    let row = mat_idx * at.n_grid;
    let lo = values[(row + at.idx_lo) as usize];
    let hi = values[(row + at.idx_hi) as usize];
    lo + (hi - lo) * at.frac
}

#[cube]
pub(super) fn step_xs(materials: &PhotonMaterials, at: &GridPoint, mat_idx: u32) -> StepXs {
    StepXs {
        total: interpolate(&materials.total, at, mat_idx),
        coherent: interpolate(&materials.coherent, at, mat_idx),
        incoherent: interpolate(&materials.incoherent, at, mat_idx),
        photoelectric: interpolate(&materials.photoelectric, at, mat_idx),
        pair: interpolate(&materials.pair, at, mat_idx),
        heating: interpolate(&materials.heating, at, mat_idx),
    }
}

/// Whether a material is a void, whose cross sections are all zero.
#[cube]
pub(super) fn is_void(materials: &PhotonMaterials, mat_idx: u32) -> bool {
    materials.total[mat_idx as usize * materials.log_energy_grid.len()] <= 0.0
}
