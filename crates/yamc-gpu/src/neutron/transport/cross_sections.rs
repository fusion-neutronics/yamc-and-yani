//! The cross sections a neutron flies on: the smooth ones of its cell's
//! material, moved by the probability tables where the energy is in one.

use cubecl::prelude::*;

use super::tables::*;
use crate::common::pcg32::draw;
use crate::common::polyfills::exp_f64;
use crate::common::urr::{urr_slab_partials, UrrSlabPartials};
use crate::common::walk::Walk;

/// The two points of a grid around an energy, and how far between them it is.
#[derive(CubeType)]
struct Bracket {
    lo: u32,
    hi: u32,
    frac: f64,
}

/// The bracket in the `n` points of `log_grid` from `first`, relative to it. An
/// energy off the grid gets the end interval.
///
/// The fraction is linear in energy, as in the CPU's lookups: one linear in the
/// logarithm overestimates concave-up curves such as 1/v capture by a few
/// percent.
#[cube]
fn bracket(log_grid: &[f64], first: u32, n: u32, energy: f64, log_e: f64) -> Bracket {
    let mut lo = 0u32;
    let mut end = n;
    let mut iter = 0u32;
    while iter < 32u32 && lo < end {
        let mid: u32 = (lo + end) / 2u32;
        if log_grid[(first + mid) as usize] < log_e {
            lo = mid + 1u32;
        } else {
            end = mid;
        }
        iter += 1u32;
    }
    let mut hi = lo;
    if hi < 1u32 {
        hi = 1u32;
    }
    if hi >= n {
        hi = n - 1u32;
    }
    let lo: u32 = hi - 1u32;
    let e_lo = exp_f64(log_grid[(first + lo) as usize]);
    let e_hi = exp_f64(log_grid[(first + hi) as usize]);
    let width = e_hi - e_lo;
    let mut frac = 0.0_f64;
    if width > 0.0 {
        frac = (energy - e_lo) / width;
    }
    Bracket { lo, hi, frac }
}

/// Where a material's tables are read at one energy.
#[derive(CubeType)]
pub(super) struct GridPoint {
    pub mat_idx: u32,
    /// On the grid every material shares, of the score and photon tables.
    pub n_grid: u32,
    pub idx_lo: u32,
    pub idx_hi: u32,
    pub frac: f64,
    /// On the material's own fine grid, of its cross sections (a row from
    /// `fine_off`) and its nuclides' (rows of `fine_n` from `fine_nuc_base`).
    pub fine_off: u32,
    pub fine_n: u32,
    pub fine_nuc_base: u32,
    pub idx_lo_f: u32,
    pub idx_hi_f: u32,
    pub frac_f: f64,
    /// On its coarse grid, of the inelastic and yield tables.
    pub idx_lo_c: u32,
    pub idx_hi_c: u32,
    pub frac_c: f64,
    /// Its nuclides' slabs in the per-nuclide tables.
    pub nuc_off: u32,
    pub nuc_count: u32,
}

#[cube]
pub(super) fn grid_point(
    materials: &Materials,
    nuclides: &Nuclides,
    mat_idx: u32,
    energy: f64,
    log_e: f64,
) -> GridPoint {
    let n_grid = materials.log_energy_grid.len() as u32;
    let global = bracket(&materials.log_energy_grid, 0u32, n_grid, energy, log_e);
    // Rows of FINE_META_COLS and COARSE_META_COLS, both 3.
    let meta = mat_idx * 3u32;
    let fine_off = materials.fine_meta[meta as usize];
    let fine_n = materials.fine_meta[(meta + 1u32) as usize];
    let fine_nuc_base = materials.fine_meta[(meta + 2u32) as usize];
    let fine = bracket(
        &materials.fine_log_energy_grid,
        fine_off,
        fine_n,
        energy,
        log_e,
    );
    let coarse_n = materials.coarse_meta[(meta + 1u32) as usize];
    let coarse = bracket(
        &materials.coarse_log_energy_grid,
        materials.coarse_meta[meta as usize],
        coarse_n,
        energy,
        log_e,
    );
    GridPoint {
        mat_idx,
        n_grid,
        idx_lo: global.lo,
        idx_hi: global.hi,
        frac: global.frac,
        fine_off,
        fine_n,
        fine_nuc_base,
        idx_lo_f: fine.lo,
        idx_hi_f: fine.hi,
        frac_f: fine.frac,
        idx_lo_c: coarse.lo,
        idx_hi_c: coarse.hi,
        frac_c: coarse.frac,
        nuc_off: nuclides.meta[(mat_idx * 2u32) as usize],
        nuc_count: nuclides.meta[(mat_idx * 2u32 + 1u32) as usize],
    }
}

/// Whether `energy` is in the probability table of any of the material's
/// nuclides (CPU: `has_urr_in_range`).
#[cube]
pub(super) fn in_probability_table(urr: &ProbabilityTables, at: &GridPoint, energy: f64) -> bool {
    let mut in_range = false;
    let mut k = 0u32;
    while k < at.nuc_count {
        let slab = at.nuc_off + k;
        let meta = slab * 8u32; // URR_META_COLS
        if urr.meta[meta as usize] == 1u32 {
            let n = urr.meta[(meta + 1u32) as usize]; // URR_META_N_ENERGIES
            if n >= 2u32 {
                let first = urr.ae_offset[slab as usize];
                if energy > urr.energy_grid[first as usize]
                    && energy < urr.energy_grid[(first + n - 1u32) as usize]
                {
                    in_range = true;
                }
            }
        }
        k += 1u32;
    }
    in_range
}

/// The material's macroscopic cross sections for one step.
#[derive(CubeType)]
pub(super) struct StepXs {
    pub total: f64,
    pub elastic: f64,
    /// Without fission.
    pub absorption: f64,
    pub inelastic: f64,
    pub fission: f64,
    /// Whether a probability table moved these off the smooth values, and by
    /// how much for capture. Of a material's disappearance only its tables'
    /// nuclides' moves, and in a table that is their capture, so this is the
    /// change in MT 102, where the disappearance itself holds every nuclide's
    /// (n,p) and (n,alpha) too.
    pub urr_fired: bool,
    pub urr_capture_delta: f64,
}

/// `values` from `row` on the material's fine grid.
#[cube]
pub(super) fn on_fine_grid(values: &[f64], row: u32, at: &GridPoint) -> f64 {
    let lo = values[(row + at.idx_lo_f) as usize];
    let hi = values[(row + at.idx_hi_f) as usize];
    lo + (hi - lo) * at.frac_f
}

/// One nuclide's macroscopic cross sections.
#[derive(CubeType)]
struct Partials {
    elastic: f64,
    absorption: f64,
    inelastic: f64,
    fission: f64,
}

/// Those of the material's nuclide `k`, off its smooth tables.
#[cube]
fn smooth_partials(nuclides: &Nuclides, at: &GridPoint, k: u32) -> Partials {
    let row = at.fine_nuc_base + k * at.fine_n;
    let lo = (row + at.idx_lo_f) * 4u32;
    let hi = (row + at.idx_hi_f) * 4u32;
    let e_lo = nuclides.partial_xs[lo as usize];
    let e_hi = nuclides.partial_xs[hi as usize];
    let a_lo = nuclides.partial_xs[(lo + 1u32) as usize];
    let a_hi = nuclides.partial_xs[(hi + 1u32) as usize];
    let i_lo = nuclides.partial_xs[(lo + 2u32) as usize];
    let i_hi = nuclides.partial_xs[(hi + 2u32) as usize];
    let f_lo = nuclides.partial_xs[(lo + 3u32) as usize];
    let f_hi = nuclides.partial_xs[(hi + 3u32) as usize];
    Partials {
        elastic: e_lo + (e_hi - e_lo) * at.frac_f,
        absorption: a_lo + (a_hi - a_lo) * at.frac_f,
        inelastic: i_lo + (i_hi - i_lo) * at.frac_f,
        fission: f_lo + (f_hi - f_lo) * at.frac_f,
    }
}

/// Those of nuclide `k` in its band of its probability table, if it has one at
/// this energy (`fired`), from the `smooth` ones.
#[cube]
fn band_partials(
    urr: &ProbabilityTables,
    at: &GridPoint,
    k: u32,
    energy: f64,
    urr_base: f64,
    smooth: &Partials,
) -> UrrSlabPartials {
    urr_slab_partials(
        &urr.meta,
        &urr.ae_offset,
        &urr.cdf_offset,
        &urr.energy_grid,
        &urr.cdf,
        &urr.xs,
        &urr.atom_density,
        at.nuc_off + k,
        energy,
        urr_base,
        smooth.elastic,
        smooth.absorption,
        smooth.inelastic,
        smooth.fission,
    )
}

/// The share of the collisions nuclide `k` takes: its total cross section, in
/// the band the flight used where it has one.
#[cube]
fn collision_share(
    nuclides: &Nuclides,
    urr: &ProbabilityTables,
    at: &GridPoint,
    k: u32,
    energy: f64,
    in_table: bool,
    urr_base: f64,
) -> f64 {
    let row = at.fine_nuc_base + k * at.fine_n;
    let mut share = on_fine_grid(&nuclides.macro_total, row, at);
    if in_table {
        let smooth = smooth_partials(nuclides, at, k);
        let band = band_partials(urr, at, k, energy, urr_base, &smooth);
        if band.fired == 1u32 {
            share = band.elastic + band.absorption + band.inelastic + band.fission;
        }
    }
    share
}

/// The nuclide a collision struck and its macroscopic cross sections, which
/// split the reaction (CPU: `Nuclide::sample_reaction_type`).
#[derive(CubeType)]
pub(super) struct Struck {
    /// Its row in the per-nuclide tables.
    pub slab: u32,
    pub elastic: f64,
    pub absorption: f64,
    pub inelastic: f64,
    pub fission: f64,
}

/// Which of the material's nuclides a collision struck, by the random number
/// `xi`. One alone has the material's cross sections. One of several is split on
/// the band its selection and the flight used: the share of capture moves
/// strongly with the band (W184 at 50 keV: 7.3% in a low one, 1.95% in the
/// middle).
#[cube]
pub(super) fn struck_nuclide(
    nuclides: &Nuclides,
    urr: &ProbabilityTables,
    at: &GridPoint,
    xs: &StepXs,
    energy: f64,
    in_table: bool,
    urr_base: f64,
    xi: f64,
) -> Struck {
    let mut chosen = 0u32;
    let mut elastic = xs.elastic;
    let mut absorption = xs.absorption;
    let mut inelastic = xs.inelastic;
    let mut fission = xs.fission;
    if at.nuc_count > 1u32 {
        let mut total = 0.0_f64;
        let mut j = 0u32;
        while j < at.nuc_count {
            total += collision_share(nuclides, urr, at, j, energy, in_table, urr_base);
            j += 1u32;
        }
        let target = xi * total;
        let mut sum = 0.0_f64;
        let mut k = 0u32;
        while k < at.nuc_count {
            sum += collision_share(nuclides, urr, at, k, energy, in_table, urr_base);
            if target >= sum {
                chosen += 1u32;
            }
            k += 1u32;
        }
        if chosen >= at.nuc_count {
            chosen = at.nuc_count - 1u32;
        }
        let smooth = smooth_partials(nuclides, at, chosen);
        elastic = smooth.elastic;
        absorption = smooth.absorption;
        inelastic = smooth.inelastic;
        fission = smooth.fission;
        if in_table {
            let band = band_partials(urr, at, chosen, energy, urr_base, &smooth);
            if band.fired == 1u32 {
                elastic = band.elastic;
                absorption = band.absorption;
                inelastic = band.inelastic;
                fission = band.fission;
            }
        }
    }
    Struck {
        slab: at.nuc_off + chosen,
        elastic,
        absorption,
        inelastic,
        fission,
    }
}

/// Whether a material is a void, whose cross sections are all zero, down to its
/// grid's first point.
#[cube]
pub(super) fn is_void(materials: &Materials, mat_idx: u32) -> bool {
    let row = materials.fine_meta[(mat_idx * 3u32) as usize] as usize;
    materials.elastic[row] + materials.absorption[row] <= 0.0
}

/// The random number that picks the bands of the unresolved resonances, held
/// until the energy changes, as the CPU's `Particle` holds it: a nuclide keeps
/// one resonance realisation across surfaces and voids. One a step would
/// overpredict transmitted flux by about 30%.
#[derive(CubeType)]
pub(super) struct Band {
    pub xi: RuntimeCell<f64>,
    /// The energy it was drawn at.
    pub energy: RuntimeCell<f64>,
    /// 0 before the walk's first.
    pub held: RuntimeCell<u32>,
}

#[cube]
pub(super) fn no_band() -> Band {
    Band {
        xi: RuntimeCell::<f64>::new(0.0),
        energy: RuntimeCell::<f64>::new(0.0),
        held: RuntimeCell::<u32>::new(0u32),
    }
}

/// Draw the band of a walk in a probability table, unless it holds one.
#[cube]
pub(super) fn hold_band(band: &Band, walk: &Walk) {
    let energy = walk.energy.read();
    if band.held.read() == 0u32 || band.energy.read() != energy {
        band.xi.store(draw(&walk.rng));
        band.energy.store(energy);
        band.held.store(1u32);
    }
}

/// The cross sections at `at`. In a probability table (`in_table`) each of the
/// material's nuclides with one takes its own band of it, off the one random
/// number `urr_base`, as in the CPU's `Material::compute_urr_macro_xs`.
#[cube]
pub(super) fn step_xs(
    materials: &Materials,
    nuclides: &Nuclides,
    urr: &ProbabilityTables,
    at: &GridPoint,
    energy: f64,
    in_table: bool,
    urr_base: f64,
) -> StepXs {
    let smooth_a = on_fine_grid(&materials.absorption, at.fine_off, at);
    let mut elastic = on_fine_grid(&materials.elastic, at.fine_off, at);
    let mut absorption = smooth_a;
    let mut inelastic = on_fine_grid(&materials.inelastic, at.fine_off, at);
    let mut fission = on_fine_grid(&materials.fission, at.fine_off, at);
    let mut fired = false;
    let mut urr_capture_delta = 0.0_f64;
    if in_table {
        // Accumulate macroscopic deltas across the material's URR
        // slabs; the SUMMED result is applied once after the loop.
        let mut sum_delta_e = 0.0_f64;
        let mut sum_delta_a = 0.0_f64;
        let mut sum_delta_f = 0.0_f64;
        let mut sum_delta_i = 0.0_f64;

        let mut ku = 0u32;
        while ku < at.nuc_count {
            let base = smooth_partials(nuclides, at, ku);
            let up = band_partials(urr, at, ku, energy, urr_base, &base);
            if up.fired == 1u32 {
                sum_delta_e += up.elastic - base.elastic;
                sum_delta_a += up.absorption - base.absorption;
                sum_delta_f += up.fission - base.fission;
                sum_delta_i += up.inelastic - base.inelastic;
                fired = true;
            }
            ku += 1u32;
        }

        // Clamped after the sum: self-shielding can take one nuclide below its
        // smooth value.
        elastic = above_zero(elastic + sum_delta_e);
        absorption = above_zero(absorption + sum_delta_a);
        fission = above_zero(fission + sum_delta_f);
        inelastic = above_zero(inelastic + sum_delta_i);
        urr_capture_delta = absorption - smooth_a;
    }
    StepXs {
        total: elastic + absorption + inelastic + fission,
        elastic,
        absorption,
        inelastic,
        fission,
        urr_fired: fired,
        urr_capture_delta,
    }
}

#[cube]
fn above_zero(x: f64) -> f64 {
    if x < 0.0 {
        0.0
    } else {
        x
    }
}
