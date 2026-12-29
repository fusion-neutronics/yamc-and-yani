//! What a particle meets: the material's cross sections at its energy, and the
//! nuclide a collision strikes.

use super::super::urr_perturb::{
    perturb, perturb_slab, slab_baseline, Partials, UrrPerturbation, UrrTables,
};
use super::super::{
    TransportInputs, COARSE_META_COLS, COL_COARSE_GRID_OFFSET, COL_COARSE_MT_BASE, COL_COARSE_N,
    COL_FINE_GRID_OFFSET, COL_FINE_N, COL_FINE_NUC_BASE, FINE_META_COLS, NUC_PARTIAL_COLS,
    NUC_YIELD_BETA, NUC_YIELD_COLS, NUC_YIELD_NU_BAR,
};
use super::scoring::{Scored, UrrScore};
use super::Walk;

/// Where an energy falls on a grid: between points `lo` and `hi`, `frac` of the
/// way in linear energy, as the production CPU interpolates.
#[derive(Clone, Copy, Default)]
pub(in super::super) struct Bracket {
    pub lo: usize,
    pub hi: usize,
    pub frac: f64,
}

impl Bracket {
    fn of(log_grid: &[f64], log_e: f64, energy: f64) -> Self {
        let hi = log_grid
            .partition_point(|&x| x < log_e)
            .clamp(1, log_grid.len() - 1);
        let lo = hi - 1;
        let (e_lo, e_hi) = (log_grid[lo].exp(), log_grid[hi].exp());
        let width = e_hi - e_lo;
        let frac = if width > 0.0 {
            (energy - e_lo) / width
        } else {
            0.0
        };
        Bracket { lo, hi, frac }
    }

    pub fn between(&self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.frac
    }

    /// The value at the energy of the row of `values` that starts at `row`.
    pub fn read(&self, values: &[f64], row: usize) -> f64 {
        self.between(values[row + self.lo], values[row + self.hi])
    }
}

/// A material's cross sections (macroscopic) at one energy, with the
/// unresolved-resonance bands the particle holds.
pub(super) struct CrossSections<'a> {
    pub material: usize,
    energy: f64,
    pub log_e: f64,
    /// Where the energy falls on the grid the score tables share.
    global: Bracket,
    /// ... on the material's fine grid, of `fine_n` points.
    pub fine: Bracket,
    pub fine_n: usize,
    /// ... on its coarse grid, for the inelastic levels.
    pub coarse: Bracket,
    /// The first `permt_meta` row of the material's first nuclide.
    pub coarse_mt_base: usize,
    /// The material's first nuclide and how many it has.
    pub nuclide_0: usize,
    n_nuclides: usize,
    /// Its first row in the per-nuclide tables on the fine grid.
    nuclide_row_0: usize,
    sigma: Partials,
    pub total: f64,
    nu_bar: f64,
    beta: f64,
    tables: UrrTables<'a>,
    /// The base of the bands, and what they changed; `None` where no nuclide has
    /// a table.
    urr: Option<(f64, UrrPerturbation)>,
}

/// The nuclide a collision strikes.
pub(super) struct Struck {
    /// Its row in the per-(material, nuclide) tables.
    pub slab: usize,
    /// Its mass in neutron masses.
    pub mass: f64,
    /// Its share of the material's cross sections.
    pub sigma: Partials,
    /// Its neutrons per fission and the fraction of them delayed.
    pub nu_bar: f64,
    pub beta: f64,
}

/// The (offset, length) of a material's own energy grid.
fn grid_of(inputs: &TransportInputs, material: usize) -> (usize, usize) {
    let meta = &inputs.fine_meta[material * FINE_META_COLS as usize..];
    (
        meta[COL_FINE_GRID_OFFSET as usize] as usize,
        meta[COL_FINE_N as usize] as usize,
    )
}

/// Whether `material` is a void, whose cross sections are all zero.
pub(super) fn is_void(inputs: &TransportInputs, material: usize) -> bool {
    let (row, _) = grid_of(inputs, material);
    inputs.xs_elastic_per_material[row] + inputs.xs_absorption_per_material[row] <= 0.0
}

impl<'a> CrossSections<'a> {
    /// `material`'s cross sections at the particle's energy. The bands are drawn
    /// here if a nuclide needs them and the particle holds none at this energy.
    pub fn at(inputs: &'a TransportInputs, material: usize, walk: &mut Walk) -> Self {
        let energy = walk.energy;
        let log_e = energy.ln();
        let (fine_row, fine_n) = grid_of(inputs, material);
        let fine = Bracket::of(
            &inputs.fine_log_energy_grid[fine_row..fine_row + fine_n],
            log_e,
            energy,
        );
        let nuclide_row_0 = inputs.fine_meta
            [material * FINE_META_COLS as usize + COL_FINE_NUC_BASE as usize]
            as usize;
        let coarse_meta = &inputs.coarse_meta[material * COARSE_META_COLS as usize..];
        let coarse_row = coarse_meta[COL_COARSE_GRID_OFFSET as usize] as usize;
        let coarse_n = coarse_meta[COL_COARSE_N as usize] as usize;

        let smooth = Partials {
            elastic: fine.read(&inputs.xs_elastic_per_material, fine_row),
            absorption: fine.read(&inputs.xs_absorption_per_material, fine_row),
            inelastic: fine.read(&inputs.xs_inelastic_per_material, fine_row),
            fission: fine.read(&inputs.xs_fission_per_material, fine_row),
        };
        let nuclides = &inputs.nuclide_select;
        let nuclide_0 = nuclides.mat_nuclide_meta[material * 2] as usize;
        let n_nuclides = nuclides.mat_nuclide_meta[material * 2 + 1] as usize;
        let tables = UrrTables {
            meta: &inputs.urr.meta,
            ae_offset: &inputs.urr.ae_offset,
            cdf_offset: &inputs.urr.cdf_offset,
            energy_grid: &inputs.urr.energy_grid,
            cdf: &inputs.urr.cdf,
            xs: &inputs.urr.xs,
            atom_density: &inputs.urr.atom_density,
        };
        let urr = tables.any_in_range(nuclide_0, n_nuclides, energy).then(|| {
            let base = match walk.urr_band {
                Some((held_at, base)) if held_at == energy => base,
                _ => walk.draw(),
            };
            walk.urr_band = Some((energy, base));
            let perturbed = perturb(
                &tables,
                smooth,
                &nuclides.nuc_partial_xs,
                |j| {
                    let row = nuclide_row_0 + j * fine_n;
                    (
                        (row + fine.lo) * NUC_PARTIAL_COLS,
                        (row + fine.hi) * NUC_PARTIAL_COLS,
                    )
                },
                nuclide_0,
                n_nuclides,
                energy,
                base,
                fine.frac,
            );
            (base, perturbed)
        });
        let sigma = urr.as_ref().map_or(smooth, |(_, p)| p.partials);
        CrossSections {
            material,
            energy,
            log_e,
            global: Bracket::of(&inputs.log_energy_grid, log_e, energy),
            fine,
            fine_n,
            coarse: Bracket::of(
                &inputs.coarse_log_energy_grid[coarse_row..coarse_row + coarse_n],
                log_e,
                energy,
            ),
            coarse_mt_base: coarse_meta[COL_COARSE_MT_BASE as usize] as usize,
            nuclide_0,
            n_nuclides,
            nuclide_row_0,
            sigma,
            total: sigma.total(),
            nu_bar: fine.read(&inputs.nu_bar_per_material, fine_row),
            beta: fine.read(&inputs.beta_delayed_per_material, fine_row),
            tables,
            urr,
        }
    }

    /// What the tallies score with.
    pub fn scored(&self) -> Scored<'_> {
        Scored {
            energy: self.energy,
            log_e: self.log_e,
            total: self.total,
            absorption: self.sigma.absorption,
            fission: self.sigma.fission,
            material: self.material,
            bracket: self.global,
            urr: self
                .urr
                .as_ref()
                .map_or(UrrScore::default(), |(_, p)| UrrScore {
                    fired: p.fired,
                    capture_delta: p.capture_delta,
                    sigma_elastic: self.sigma.elastic,
                    slab_deltas: &p.slab_deltas,
                }),
        }
    }

    /// The first row of the material's nuclide `j` in the tables on the fine
    /// grid.
    fn nuclide_row(&self, j: usize) -> usize {
        self.nuclide_row_0 + j * self.fine_n
    }

    /// Nuclide `j`'s smooth cross sections and, where it has a table, those of
    /// its band.
    fn nuclide(&self, inputs: &TransportInputs, j: usize) -> (Partials, Option<Partials>) {
        let row = self.nuclide_row(j);
        let smooth = slab_baseline(
            &inputs.nuclide_select.nuc_partial_xs,
            (row + self.fine.lo) * NUC_PARTIAL_COLS,
            (row + self.fine.hi) * NUC_PARTIAL_COLS,
            self.fine.frac,
        );
        let banded = self.urr.as_ref().and_then(|(base, _)| {
            perturb_slab(&self.tables, self.nuclide_0 + j, self.energy, *base, smooth)
        });
        (smooth, banded)
    }
}

/// Which nuclide a collision strikes, by its share of the cross section that
/// governed the flight, bands included. A single nuclide takes no draw.
pub(super) fn struck_nuclide(
    inputs: &TransportInputs,
    xs: &CrossSections,
    walk: &mut Walk,
) -> Struck {
    if xs.n_nuclides <= 1 {
        return Struck {
            slab: xs.nuclide_0,
            mass: inputs.target_mass_per_material[xs.material],
            sigma: xs.sigma,
            nu_bar: xs.nu_bar,
            beta: xs.beta,
        };
    }
    let nuclides = &inputs.nuclide_select;
    let share = |j: usize| match xs.nuclide(inputs, j).1 {
        Some(banded) => banded.total(),
        None => xs.fine.read(&nuclides.nuc_macro_total, xs.nuclide_row(j)),
    };
    let total: f64 = (0..xs.n_nuclides).map(share).sum();
    let target = walk.draw() * total;
    let mut cumulative = 0.0;
    let passed = (0..xs.n_nuclides)
        .filter(|&j| {
            cumulative += share(j);
            target >= cumulative
        })
        .count();
    let j = passed.min(xs.n_nuclides - 1);

    let (smooth, banded) = xs.nuclide(inputs, j);
    let row = xs.nuclide_row(j);
    let yields = &nuclides.nuc_fission_yield;
    let per_fission = |col: usize| {
        xs.fine.between(
            yields[(row + xs.fine.lo) * NUC_YIELD_COLS + col],
            yields[(row + xs.fine.hi) * NUC_YIELD_COLS + col],
        )
    };
    let slab = xs.nuclide_0 + j;
    Struck {
        slab,
        mass: nuclides.nuc_awr[slab],
        sigma: banded.unwrap_or(smooth),
        nu_bar: per_fission(NUC_YIELD_NU_BAR),
        beta: per_fission(NUC_YIELD_BETA),
    }
}
