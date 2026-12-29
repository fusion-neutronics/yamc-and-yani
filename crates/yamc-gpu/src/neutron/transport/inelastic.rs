//! Inelastic scattering and the other reactions that give neutrons: which one,
//! and the energy and cosine of a neutron it gives.

use cubecl::prelude::*;

use super::cross_sections::GridPoint;
use super::elastic::tabulated_mu;
use super::tables::*;
use super::*;
use crate::common::pcg32::draw;
use crate::common::sampling::angle_cdf_invert::invert_angle_cdf;
use crate::common::sampling::eout_continuous_tabular::sample_continuous_tabular_eout;
use crate::common::sampling::eout_correlated::sample_correlated_eout;
use crate::common::sampling::eout_rejection::{
    sample_evaporation_law, sample_maxwell_law, sample_watt_law,
};
use crate::common::sampling::kalbach_mann::sample_kalbach_mann;
use crate::common::sampling::nbody_phase_space::sample_nbody_phase_space;
use crate::neutron::xs::MT_INELASTIC_COUNT;

/// The reaction that happened, a slot of `MT_SLOTS`, and the neutrons it gives
/// on average.
#[derive(CubeType)]
pub(super) struct Level {
    pub slot: u32,
    pub neutrons: f64,
}

/// The reaction of nuclide `slab` that the random number `xi` picks, of all
/// those that make up its inelastic cross section `sigma`.
///
/// `Reactions::sparse_meta` has a row for each of the nuclide's slots: where its
/// values start, the first point of the coarse grid it has one for, and how
/// many. Elsewhere the cross section is 0 and the yield 1.
#[cube]
pub(super) fn excited_level(
    reactions: &Reactions,
    materials: &Materials,
    at: &GridPoint,
    slab: u32,
    sigma: f64,
    xi: f64,
) -> Level {
    let n_slots = MT_INELASTIC_COUNT as u32;
    // COARSE_META_COLS = 3, COL_COARSE_MT_BASE = 2.
    let rows =
        materials.coarse_meta[(at.mat_idx * 3u32 + 2u32) as usize] + (slab - at.nuc_off) * n_slots;
    let target = xi * sigma;
    let mut sum = 0.0_f64;
    // Rounding can leave the sum short of the target. It is then the continuum,
    // MT 91, which gives one neutron, as the slots after it do not.
    let mut chosen = 40u32;
    let mut found = false;
    let mut slot = 0u32;
    while slot < n_slots {
        sum += on_coarse_grid(&reactions.xs, reactions, at, rows + slot, 0.0);
        if !found && sum >= target {
            chosen = slot;
            found = true;
        }
        slot += 1u32;
    }
    Level {
        slot: chosen,
        neutrons: on_coarse_grid(&reactions.yields, reactions, at, rows + chosen, 1.0),
    }
}

/// `values` at the energy of `at` in one `row` of `Reactions::sparse_meta`,
/// `outside` standing for the points it has none for.
#[cube]
fn on_coarse_grid(
    values: &[f64],
    reactions: &Reactions,
    at: &GridPoint,
    row: u32,
    outside: f64,
) -> f64 {
    let meta = row * 3u32; // PERMT_META_COLS
    let base = reactions.sparse_meta[meta as usize];
    let first = reactions.sparse_meta[(meta + 1u32) as usize];
    let end = first + reactions.sparse_meta[(meta + 2u32) as usize];
    let mut lo = outside;
    if at.idx_lo_c >= first && at.idx_lo_c < end {
        lo = values[(base + (at.idx_lo_c - first)) as usize];
    }
    let mut hi = outside;
    if at.idx_hi_c >= first && at.idx_hi_c < end {
        hi = values[(base + (at.idx_hi_c - first)) as usize];
    }
    lo + (hi - lo) * at.frac_c
}

/// One of `n` equally likely choices.
#[cube]
fn equal_pick(n: u32, rng: &RuntimeCell<u64>) -> u32 {
    let mut pick = (draw(rng) * n as f64) as u32;
    if pick >= n {
        pick = n - 1u32;
    }
    pick
}

/// A neutron a reaction gives, in the lab.
#[derive(CubeType)]
pub(super) struct Outgoing {
    pub energy: f64,
    /// Its cosine to the direction the neutron came in.
    pub mu: f64,
    /// False where the kinematics leave it no energy, which only rounding
    /// brings about.
    pub exists: bool,
}

/// A neutron that the reaction in `slot` of nuclide `slab` gives for one of
/// `e_in`, by the reaction's energy law, or that of an excited level if it has
/// none, and by its table of angles, unless the law has its own. `xi` is the
/// draw an isotropic cosine takes.
#[cube]
#[allow(clippy::too_many_arguments, clippy::manual_clamp)]
pub(super) fn outgoing_neutron(
    reactions: &Reactions,
    angle: &AngleTables,
    eout: &OutgoingEnergies,
    corr: &CorrelatedTables,
    km: &KalbachMann,
    evap: &Evaporation,
    maxwell: &Maxwell,
    watt: &Watt,
    slab: u32,
    slot: u32,
    target_mass: f64,
    e_in: f64,
    xi: f64,
    rng: &RuntimeCell<u64>,
) -> Outgoing {
    let row = slab * MT_INELASTIC_COUNT as u32 + slot;
    let q = reactions.q[row as usize];
    let abs_q = if q < 0.0 { -q } else { q };
    let threshold = (target_mass + 1.0) / target_mass * abs_q;
    let mass_ratio = (target_mass / (target_mass + 1.0)) * (target_mass / (target_mass + 1.0));
    let mut e_cm = mass_ratio * (e_in - threshold);
    let mut mu = tabulated_mu(angle, row, e_in, 1.0 - 2.0 * xi, rng);

    let meta_off = row * MT_SLOT_U32_COLS;
    let kind = reactions.u32_meta[(meta_off + COL_EOUT_KIND) as usize];
    let n_eout = reactions.u32_meta[(meta_off + COL_EOUT_N_ENERGIES) as usize];
    if kind == 1u32 && n_eout > 0u32 {
        // Tabulated in energy (ContinuousTabular).
        let eg_off_e = eout.ae_offset[row as usize];
        let hist_outer = eout.histogram_interp[row as usize];
        let eout_res = sample_continuous_tabular_eout(
            e_cm,
            e_in,
            eg_off_e,
            n_eout,
            hist_outer,
            &eout.x_offset,
            &eout.energy_grid,
            &eout.n_x,
            &eout.x,
            &eout.cdf,
            &eout.p,
            &eout.interp,
            &eout.n_discrete,
            rng.read(),
        );
        e_cm = eout_res.e_cm;
        rng.store(eout_res.state);
    } else if kind == 2u32 && n_eout == 0u32 {
        // Tabulated in energy with angles for each (CorrelatedAngleEnergy). A neutron
        // may have several such laws, equally likely, one after the other in the
        // tables.
        let n_corr_total = reactions.u32_meta[(meta_off + COL_CORR_N_ENERGIES) as usize];
        if n_corr_total > 0u32 {
            let n_comp = reactions.u32_meta[(meta_off + COL_CORR_N_COMPONENTS) as usize];
            let mut comp = 0u32;
            let mut n_corr = n_corr_total;
            if n_comp >= 2u32 {
                n_corr = n_corr_total / n_comp;
                comp = equal_pick(n_comp, rng);
            }
            let eg_off_c = corr.ae_offset[row as usize] + comp * n_corr;
            let corr_res = sample_correlated_eout(
                e_in,
                eg_off_c,
                n_corr,
                &corr.x_offset,
                &corr.energy_grid,
                &corr.n_x,
                &corr.x,
                &corr.cdf,
                &corr.p,
                &corr.interp,
                &corr.n_discrete,
                rng.read(),
            );
            rng.store(corr_res.state);
            if corr_res.valid == 1u32 {
                e_cm = corr_res.e_out;

                let mu_idx_off = corr_res.mu_idx_off;
                let n_mu = corr.n_mu[mu_idx_off as usize];
                let interp_kind = corr.mu_interp[mu_idx_off as usize];
                let mu_off = corr.mu_offset[mu_idx_off as usize];
                let ang_c = invert_angle_cdf(
                    mu,
                    mu_off,
                    n_mu,
                    interp_kind,
                    &corr.mu,
                    &corr.mu_cdf,
                    &corr.mu_pdf,
                    rng.read(),
                );
                rng.store(ang_c.state);
                mu = ang_c.mu;
            }
        }
    } else if kind == 3u32 {
        // Kalbach-Mann.
        let n_kae = reactions.u32_meta[(meta_off + COL_KM_N_ENERGIES) as usize];
        if n_kae > 0u32 {
            let eg_off_k = km.ae_offset[row as usize];
            let sampled = sample_kalbach_mann(
                e_in,
                eg_off_k,
                n_kae,
                &km.x_offset,
                &km.energy_grid,
                &km.n_x,
                &km.interp,
                &km.n_discrete,
                &km.x,
                &km.p,
                &km.c,
                &km.r,
                &km.a,
                rng.read(),
            );
            rng.store(sampled.state);
            if sampled.e_valid == 1u32 {
                e_cm = sampled.e_out;
            }
            if sampled.mu_valid == 1u32 {
                mu = sampled.mu;
            }
        }
    } else if kind == 4u32 {
        // Evaporation, with one or more temperature curves, equally likely. The
        // restriction energy is that of the grid point below: it steps, so it is
        // not interpolated.
        let n_tae = reactions.u32_meta[(meta_off + COL_EVAP_N_ENERGIES) as usize];
        if n_tae > 0u32 {
            let n_comp = reactions.u32_meta[(meta_off + COL_EVAP_N_COMPONENTS) as usize];
            let mut comp = 0u32;
            if n_comp >= 2u32 {
                comp = equal_pick(n_comp, rng);
            }
            let eg_off_e = evap.ae_offset[row as usize];
            let theta_off = evap.theta_offset[row as usize] + comp * n_tae;
            let mut u_idx = n_tae - 1u32;
            if e_in <= evap.energy_grid[eg_off_e as usize] {
                u_idx = 0u32;
            } else if e_in < evap.energy_grid[(eg_off_e + n_tae - 1u32) as usize] {
                let mut k = 0u32;
                while k + 1u32 < n_tae {
                    let e_k = evap.energy_grid[(eg_off_e + k) as usize];
                    let e_k1 = evap.energy_grid[(eg_off_e + k + 1u32) as usize];
                    if e_in >= e_k && e_in < e_k1 {
                        u_idx = k;
                    }
                    k += 1u32;
                }
            }
            let ev = sample_evaporation_law(
                e_in,
                &evap.energy_grid,
                eg_off_e,
                n_tae,
                &evap.theta,
                theta_off,
                evap.u[(eg_off_e + u_idx) as usize],
                rng.read(),
            );
            rng.store(ev.state);
            if ev.valid == 1u32 {
                e_cm = ev.e_out;
            }
        }
    } else if kind == 5u32 {
        // N-body phase space.
        let n_bodies = reactions.u32_meta[(meta_off + COL_NBPS_N_BODIES) as usize];
        let ap = reactions.f64_meta[(row * MT_SLOT_F64_COLS + COL_NBPS_TOTAL_MASS) as usize];
        let nb = sample_nbody_phase_space(e_in, target_mass, q, n_bodies, ap, rng.read());
        rng.store(nb.state);
        if nb.e_valid == 1u32 {
            e_cm = nb.e_out;
        }
        if nb.mu_valid == 1u32 {
            mu = nb.mu;
        }
    } else if kind == 6u32 {
        // Maxwell.
        let n_mae = reactions.u32_meta[(meta_off + COL_MAXWELL_N_ENERGIES) as usize];
        if n_mae > 0u32 {
            let mx = sample_maxwell_law(
                e_in,
                &maxwell.energy_grid,
                maxwell.ae_offset[row as usize],
                n_mae,
                &maxwell.theta,
                reactions.f64_meta[(row * MT_SLOT_F64_COLS + COL_MAXWELL_U) as usize],
                rng.read(),
            );
            rng.store(mx.state);
            if mx.valid == 1u32 {
                e_cm = mx.e_out;
            }
        }
    } else if kind == 7u32 {
        // Watt.
        let n_wae = reactions.u32_meta[(meta_off + COL_WATT_N_ENERGIES) as usize];
        if n_wae > 0u32 {
            let wt = sample_watt_law(
                e_in,
                &watt.energy_grid,
                watt.ae_offset[row as usize],
                n_wae,
                &watt.ab,
                reactions.f64_meta[(row * MT_SLOT_F64_COLS + COL_WATT_U) as usize],
                rng.read(),
            );
            rng.store(wt.state);
            if wt.valid == 1u32 {
                e_cm = wt.e_out;
            }
        }
    } else if kind == 8u32 && n_eout > 0u32 {
        // Equally likely energies. The scan has no early exit, which one driver
        // (RADV) miscompiled.
        let eg_off_t = eout.ae_offset[row as usize];
        let mut i_t = 0u32;
        let mut k = 0u32;
        while k + 1u32 < n_eout {
            let e_k = eout.energy_grid[(eg_off_t + k) as usize];
            let e_k1 = eout.energy_grid[(eg_off_t + k + 1u32) as usize];
            if e_in >= e_k && e_in < e_k1 {
                i_t = k;
            }
            k += 1u32;
        }
        let e_last_t = eout.energy_grid[(eg_off_t + n_eout - 1u32) as usize];
        if e_in >= e_last_t {
            i_t = n_eout - 1u32;
        }
        let xi_tx = draw(rng);
        let n_x_t = eout.n_x[(eg_off_t + i_t) as usize];
        if n_x_t > 0u32 {
            let mut bin = (xi_tx * (n_x_t as f64)) as u32;
            if bin >= n_x_t {
                bin = n_x_t - 1u32;
            }
            let off_t = eout.x_offset[(eg_off_t + i_t) as usize] + bin;
            let e_sampled = eout.x[off_t as usize];
            if e_sampled > 0.0 {
                e_cm = e_sampled;
            }
        }
    }

    // To the lab, if the table is in the centre of mass.
    let mut energy = e_cm;
    let mut mu_lab = mu;
    let mut exists = e_cm > 0.0;
    if e_cm > 0.0 && reactions.u32_meta[(meta_off + COL_SCATTER_IN_CM) as usize] == 1u32 {
        let one_plus_a = target_mass + 1.0;
        let e_lab = e_cm
            + (e_in + 2.0 * mu * one_plus_a * (e_in * e_cm).sqrt()) / (one_plus_a * one_plus_a);
        exists = e_lab > 0.0;
        if e_lab > 0.0 {
            let inv_e_lab = 1.0 / e_lab;
            let cosine =
                mu * (e_cm * inv_e_lab).sqrt() + (1.0 / one_plus_a) * (e_in * inv_e_lab).sqrt();
            energy = e_lab;
            mu_lab = cosine.max(-1.0).min(1.0);
        }
    }
    Outgoing {
        energy,
        mu: mu_lab,
        exists,
    }
}
