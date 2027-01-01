//! The neutrons a fission makes.

use super::cross_sections::GridPoint;
use super::emission::bank_particle;
use super::tables::{Bank, FissionSpectra, Materials, Nuclides};
use crate::common::particle_bank::PTYPE_NEUTRON;
use crate::common::pcg32::{draw, secondary_seed};
use crate::common::sampling::fission_chi::{
    sample_fission_progeny_energy, select_fission_chi_rows,
};
use crate::common::sampling::marsaglia_phi::azimuth_cos_sin_phi;
use crate::common::sampling::rotate_mu_phi::rotate_mu_phi;
use crate::common::walk::Walk;
use cubecl::prelude::*;

/// The most progeny one collision banks, which bounds the loop.
const PROGENY_CAP: u32 = 8;

/// One fission: which spectra its neutrons come from.
#[derive(CubeType, Clone, Copy)]
pub(super) struct Fission {
    prompt_row: u32,
    delayed_row: u32,
    /// The chance that a neutron is delayed.
    beta: f64,
    e_incident: f64,
    /// The Watt spectrum used where a row has no table.
    watt_a: f64,
    watt_b: f64,
}

/// `mean` rounded up or down so that its average is kept.
#[cube]
pub(super) fn stochastic_round(mean: f64, xi: f64) -> u32 {
    let floor = mean as u32;
    let up = xi < mean - (floor as f64);
    if up {
        floor + 1u32
    } else {
        floor
    }
}

/// The channel (first-chance fission, second-chance, ...) by which nuclide
/// `slab` fissioned. A single channel takes no draw.
#[cube]
pub(super) fn fission_channel(
    nuclides: &Nuclides,
    materials: &Materials,
    mat_meta_off: u32,
    at: &GridPoint,
    slab: u32,
    beta: f64,
    e_incident: f64,
    rng: &RuntimeCell<u64>,
) -> Fission {
    let rows = select_fission_chi_rows(
        slab,
        at.fine_n,
        at.idx_lo_f,
        at.idx_hi_f,
        at.frac_f,
        &nuclides.chi_slab_meta,
        &nuclides.fission_channel_xs,
        rng.read(),
    );
    rng.store(rows.state);
    Fission {
        prompt_row: rows.prompt_row,
        delayed_row: rows.delayed_row,
        beta,
        e_incident,
        watt_a: materials.f64_meta[(mat_meta_off + 2u32) as usize],
        watt_b: materials.f64_meta[(mat_meta_off + 3u32) as usize],
    }
}

/// The energy of one of its neutrons, prompt or delayed.
#[cube]
pub(super) fn progeny_energy(
    fission: &Fission,
    spectra: &FissionSpectra,
    rng: &RuntimeCell<u64>,
) -> f64 {
    let sampled = sample_fission_progeny_energy(
        fission.e_incident,
        fission.prompt_row,
        fission.delayed_row,
        fission.beta,
        fission.watt_a,
        fission.watt_b,
        &spectra.kind,
        &spectra.n_energies,
        &spectra.ae_offset,
        &spectra.energy_grid,
        &spectra.n_x,
        &spectra.x_offset,
        &spectra.x,
        &spectra.cdf,
        &spectra.p,
        &spectra.interp,
        rng.read(),
    );
    rng.store(sampled.state);
    sampled.e_out
}

/// Bank `n` of a fission's neutrons, with the walk's weight and isotropic
/// directions. They count as made whether or not the bank had room, so that a
/// secondary's stream does not depend on how full it was.
#[cube]
pub(super) fn bank_progeny(
    fission: &Fission,
    n: u32,
    walk: &Walk,
    cell: u32,
    source_idx: u32,
    spectra: &FissionSpectra,
    bank: &mut Bank,
) {
    let rng = &walk.rng;
    let mut k = 0u32;
    while k < PROGENY_CAP {
        if k < n {
            let energy = progeny_energy(fission, spectra, rng);
            let mu = 1.0 - 2.0 * draw(rng);
            let azimuth = azimuth_cos_sin_phi(rng.read());
            rng.store(azimuth.state);
            let dir = rotate_mu_phi(
                walk.dx.read(),
                walk.dy.read(),
                walk.dz.read(),
                mu,
                azimuth.cos_phi,
                azimuth.sin_phi,
            );
            let made = walk.n_made.read();
            bank_particle(
                bank,
                PTYPE_NEUTRON,
                energy,
                walk,
                &dir,
                walk.weight.read(),
                cell,
                secondary_seed(walk.seed.read(), made),
                1u32,
                source_idx,
            );
            walk.n_made.store(made + 1u32);
        }
        k += 1u32;
    }
}
