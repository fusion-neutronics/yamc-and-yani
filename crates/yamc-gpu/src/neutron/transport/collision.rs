//! What a neutron does at a collision (CPU twin: `twin::History::collide`):
//! which nuclide it strikes, which reaction that has, and how it goes on.

use cubecl::prelude::*;

use super::cross_sections::{on_fine_grid, struck_nuclide, GridPoint, StepXs};
use super::elastic::scatter_elastically;
use super::fission::{bank_progeny, fission_channel, progeny_energy, stochastic_round};
use super::inelastic::{excited_level, outgoing_neutron};
use super::pending::{queue_nxn, Pending};
use super::tables::*;
use super::FISSION_WEIGHT_CAP;
use crate::common::pcg32::draw;
use crate::common::sampling::marsaglia_phi::azimuth_cos_sin_phi;
use crate::common::sampling::rotate_mu_phi::rotate_mu_phi;
use crate::common::walk::{turn, Walk};
use crate::common::weight_windows::roulette;

/// Collide in `cell`, of the material and at the grid point `at`, with the cross
/// sections `xs` the flight used. `source_idx` is the source neutron the walk
/// descends from.
///
/// The reaction is elastic, inelastic, fission or absorption, by the random
/// number `xi`. With survival biasing (`vr_params[0]`) absorption never ends
/// the walk: its share is taken off the weight, and a weight that falls below
/// `vr_params[1]` plays roulette (one draw). A nuclide that only absorbs still
/// does.
///
/// Fission makes separate neutrons where the bank is on
/// (`fission_bank_enabled`), as the CPU's does; otherwise one neutron goes on
/// with the weight of all.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn collide(
    walk: &Walk,
    pending: &mut Pending,
    cell: u32,
    source_idx: u32,
    at: &GridPoint,
    xs: &StepXs,
    in_table: bool,
    urr_base: f64,
    materials: &Materials,
    nuclides: &Nuclides,
    urr: &ProbabilityTables,
    sab: &ThermalTables,
    elastic_angle: &AngleTables,
    reactions: &Reactions,
    angle: &AngleTables,
    eout: &OutgoingEnergies,
    corr: &CorrelatedTables,
    km: &KalbachMann,
    evap: &Evaporation,
    maxwell: &Maxwell,
    watt: &Watt,
    spectra: &FissionSpectra,
    vr_params: &[f64],
    free_gas_threshold: &[f64],
    fission_bank_enabled: &[u32],
    bank: &mut Bank,
) {
    let rng = &walk.rng;
    let energy = walk.energy.read();
    // A material of one nuclide draws nothing for it.
    let mut nuclide_xi = 0.0_f64;
    if at.nuc_count > 1u32 {
        nuclide_xi = draw(rng);
    }
    let struck = struck_nuclide(
        nuclides, urr, at, xs, energy, in_table, urr_base, nuclide_xi,
    );
    // MAT_F64_COLS = 5: the mass, then the temperature.
    let mat_meta_off = at.mat_idx * 5u32;
    let mut target_mass = materials.f64_meta[mat_meta_off as usize];
    let mut nu_bar = on_fine_grid(&materials.nu_bar, at.fine_off, at);
    let mut beta_delayed = on_fine_grid(&materials.beta_delayed, at.fine_off, at);
    if at.nuc_count > 1u32 {
        // The nuclide's own.
        target_mass = nuclides.awr[struck.slab as usize];
        // NUC_YIELD_COLS = 2: nu-bar and the delayed fraction.
        let row = at.fine_nuc_base + (struck.slab - at.nuc_off) * at.fine_n;
        let lo = (row + at.idx_lo_f) * 2u32;
        let hi = (row + at.idx_hi_f) * 2u32;
        let nu_lo = nuclides.fission_yield[lo as usize];
        let nu_hi = nuclides.fission_yield[hi as usize];
        nu_bar = nu_lo + (nu_hi - nu_lo) * at.frac_f;
        let beta_lo = nuclides.fission_yield[(lo + 1u32) as usize];
        let beta_hi = nuclides.fission_yield[(hi + 1u32) as usize];
        beta_delayed = beta_lo + (beta_hi - beta_lo) * at.frac_f;
    }

    let xi = draw(rng);
    let survival = vr_params[0] != 0.0;
    let separate = fission_bank_enabled[0] == 1u32;
    let total = struck.elastic + struck.absorption + struck.inelastic + struck.fission;
    let scatter = struck.elastic + struck.inelastic;
    // What the walk goes on after, and what that is chosen from.
    let mut goes_on = scatter + struck.fission;
    let mut chosen_from = total;
    if survival && separate && scatter > 0.0 {
        // The fission neutrons a collision makes on average are banked with the
        // weight before it is discounted, and the walk always scatters, as on
        // the CPU (`survival_capture`).
        if struck.fission > 0.0 {
            let n = stochastic_round(nu_bar * (struck.fission / total), draw(rng));
            let fission = fission_channel(
                nuclides,
                materials,
                mat_meta_off,
                at,
                struck.slab,
                beta_delayed,
                energy,
                rng,
            );
            bank_progeny(&fission, n, walk, cell, source_idx, spectra, bank);
        }
        chosen_from = scatter;
        walk.weight.store(walk.weight.read() * (scatter / total));
        goes_on = scatter;
    } else if survival && goes_on > 0.0 {
        chosen_from = goes_on;
        walk.weight.store(walk.weight.read() * (goes_on / total));
    }

    if xi >= goes_on / chosen_from {
        walk.alive.store(0u32);
    } else {
        // The draw of an isotropic cosine, whichever way it goes on.
        let xi_angle = draw(rng);
        let mut mu = 0.0_f64;
        // Set when the scatter gives the direction itself.
        let mut turned = false;
        if xi < struck.elastic / chosen_from {
            let out = scatter_elastically(
                sab,
                elastic_angle,
                struck.slab,
                struck.elastic,
                target_mass,
                materials.f64_meta[(mat_meta_off + 1u32) as usize],
                free_gas_threshold[0],
                energy,
                walk.dx.read(),
                walk.dy.read(),
                walk.dz.read(),
                xi_angle,
                rng,
            );
            walk.energy.store(out.energy);
            mu = out.mu;
            if out.turned {
                turn(walk, out.dx, out.dy, out.dz);
                turned = true;
            }
        } else if xi < scatter / chosen_from {
            let level = excited_level(
                reactions,
                materials,
                at,
                struck.slab,
                struck.inelastic,
                draw(rng),
            );
            // A whole number of neutrons are separate ones, of which the walk
            // goes on as the first. A fractional yield goes on the weight.
            let mut n = 1u32;
            let whole = (level.neutrons + 0.5) as u32;
            let mut off = level.neutrons - (whole as f64);
            if off < 0.0 {
                off = -off;
            }
            if whole >= 2u32 && off < 1e-10 {
                n = whole;
            } else {
                carry(walk, level.neutrons);
            }
            // Each leaves about the direction the walk came in.
            let mut k = 0u32;
            while k < n {
                let mut xi_mu = xi_angle;
                if k > 0u32 {
                    xi_mu = draw(rng);
                }
                let out = outgoing_neutron(
                    reactions,
                    angle,
                    eout,
                    corr,
                    km,
                    evap,
                    maxwell,
                    watt,
                    struck.slab,
                    level.slot,
                    target_mass,
                    energy,
                    xi_mu,
                    rng,
                );
                if k == 0u32 {
                    if out.exists {
                        walk.energy.store(out.energy);
                        mu = out.mu;
                    } else {
                        walk.alive.store(0u32);
                    }
                } else if out.exists {
                    let azimuth = azimuth_cos_sin_phi(rng.read());
                    rng.store(azimuth.state);
                    let dir = rotate_mu_phi(
                        walk.dx.read(),
                        walk.dy.read(),
                        walk.dz.read(),
                        out.mu,
                        azimuth.cos_phi,
                        azimuth.sin_phi,
                    );
                    queue_nxn(pending, walk, out.energy, &dir, cell, source_idx, bank);
                }
                k += 1u32;
            }
        } else {
            // Fission. One of its neutrons goes on as the walk.
            let fission = fission_channel(
                nuclides,
                materials,
                mat_meta_off,
                at,
                struck.slab,
                beta_delayed,
                energy,
                rng,
            );
            walk.energy.store(progeny_energy(&fission, spectra, rng));
            mu = 1.0 - 2.0 * xi_angle;
            if separate {
                let n = stochastic_round(nu_bar, draw(rng));
                if n == 0u32 {
                    walk.alive.store(0u32);
                } else {
                    bank_progeny(&fission, n - 1u32, walk, cell, source_idx, spectra, bank);
                }
            } else {
                carry(walk, nu_bar);
            }
        }
        // The azimuth, drawn whether or not it is used, so that the stream does
        // not depend on it.
        let azimuth = azimuth_cos_sin_phi(rng.read());
        rng.store(azimuth.state);
        if !turned {
            let dir = rotate_mu_phi(
                walk.dx.read(),
                walk.dy.read(),
                walk.dz.read(),
                mu,
                azimuth.cos_phi,
                azimuth.sin_phi,
            );
            turn(walk, dir.x, dir.y, dir.z);
        }
    }

    if survival && walk.alive.read() == 1u32 && walk.weight.read() < vr_params[1] {
        roulette(walk, vr_params[2]);
    }
}

/// Go on with the weight of `n` neutrons, up to [`FISSION_WEIGHT_CAP`].
#[cube]
fn carry(walk: &Walk, n: f64) {
    let weight = walk.weight.read() * n;
    walk.weight.store(weight);
    if weight > FISSION_WEIGHT_CAP {
        walk.alive.store(0u32);
    }
}
