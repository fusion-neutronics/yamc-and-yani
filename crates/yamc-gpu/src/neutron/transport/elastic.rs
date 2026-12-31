//! Elastic scattering: by a thermal table, off a moving free atom, or off one at
//! rest.

use cubecl::prelude::*;

use crate::common::sampling::rotate_mu_phi::rotate_mu_phi;
use super::tables::*;
use crate::common::pcg32::draw;
use crate::common::polyfills::{cos_f64, ln_f64, sin_f64};
use crate::common::sampling::angle_cdf_invert::invert_angle_cdf;
use crate::common::sampling::energy_bracket::pick_energy_bracket;
use crate::neutron::thermal_sab::sample_bound;

/// Boltzmann's constant, eV/K.
const K_B: f64 = 8.617333e-5;

/// A cosine at `energy` off the tabulated distribution in `row` of `angle`, and
/// `isotropic` if that has none (CPU: `TabulatedAngleDistribution::sample`).
#[cube]
pub(super) fn tabulated_mu(
    angle: &AngleTables,
    row: u32,
    energy: f64,
    isotropic: f64,
    rng: &RuntimeCell<u64>,
) -> f64 {
    let n_energies = angle.n_energies[row as usize];
    let mut mu = isotropic;
    if n_energies > 0u32 {
        let base = angle.ae_offset[row as usize];
        let mut below = 0u32;
        let mut frac = 0.0_f64;
        if energy >= angle.energy_grid[(base + n_energies - 1u32) as usize] {
            if n_energies > 1u32 {
                below = n_energies - 2u32;
            }
            frac = 1.0;
        } else if energy > angle.energy_grid[base as usize] {
            let mut k = 0u32;
            while k + 1u32 < n_energies {
                let lo = angle.energy_grid[(base + k) as usize];
                let hi = angle.energy_grid[(base + k + 1u32) as usize];
                if energy >= lo && energy < hi {
                    below = k;
                    if hi > lo {
                        frac = (energy - lo) / (hi - lo);
                    }
                }
                k += 1u32;
            }
        }
        let pick = pick_energy_bracket(frac, below, n_energies, rng.read());
        rng.store(pick.state);
        let table = (base + pick.bin) as usize;
        let sampled = invert_angle_cdf(
            mu,
            angle.mu_offset[table],
            angle.n_mu[table],
            angle.interp[table],
            &angle.mu,
            &angle.cdf,
            &angle.pdf,
            rng.read(),
        );
        rng.store(sampled.state);
        mu = sampled.mu;
    }
    mu
}

/// The neutron after an elastic scatter.
#[derive(CubeType)]
pub(super) struct Elastic {
    pub energy: f64,
    /// Its cosine to the direction it came in, unless `turned`.
    pub mu: f64,
    /// Its direction is this one, the scatter not being about the one it came
    /// in.
    pub turned: bool,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
}

/// Scatter a neutron of `energy` elastically off nuclide `slab`, of
/// `target_mass` neutron masses at `temperature` kelvin, whose cross section for
/// it is `sigma`. A nuclide bound by a thermal table takes that below its limit
/// (CPU: `sample_bound`). The atom moves below `free_gas_threshold` kT, and at
/// any energy if it is no heavier than the neutron; at 0 K it never does. `xi`
/// is the draw an isotropic cosine takes.
#[cube]
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_elastically(
    sab: &ThermalTables,
    angle: &AngleTables,
    slab: u32,
    sigma: f64,
    target_mass: f64,
    temperature: f64,
    free_gas_threshold: f64,
    energy: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    xi: f64,
    rng: &RuntimeCell<u64>,
) -> Elastic {
    let bound = sample_bound(
        &sab.u32s,
        &sab.f64s,
        &sab.mu,
        slab,
        energy,
        sigma,
        rng.read(),
    );
    rng.store(bound.state);
    // The CPU's floor on a vanishing outgoing energy.
    let mut e_out = 1e-11_f64;
    let mut mu = bound.mu;
    let mut turned = false;
    let mut x = dx;
    let mut y = dy;
    let mut z = dz;
    if bound.bound == 1u32 {
        if bound.e_out > 1e-20 {
            e_out = bound.e_out;
        }
    } else {
        let mu_cm = tabulated_mu(angle, slab, energy, 1.0 - 2.0 * xi, rng);
        let kt = K_B * temperature;
        let moving = temperature > 0.0 && (target_mass <= 1.0 || energy < free_gas_threshold * kt);
        if moving {
            let out = scatter_off_moving(target_mass, kt, energy, dx, dy, dz, mu_cm, rng);
            e_out = out.energy;
            turned = true;
            x = out.dx;
            y = out.dy;
            z = out.dz;
        } else {
            let one_plus_a = target_mass + 1.0;
            let numer = target_mass * target_mass + 2.0 * target_mass * mu_cm + 1.0;
            e_out = energy * numer / (one_plus_a * one_plus_a);
            mu = (1.0 + target_mass * mu_cm) / numer.sqrt();
        }
    }
    Elastic {
        energy: e_out,
        mu,
        turned,
        dx: x,
        dy: y,
        dz: z,
    }
}

/// Scatter off an atom of a gas at `kt`, by the cosine `mu_cm` in the centre of
/// mass (CPU: `sample_free_gas_elastic`, a constant cross section).
/// Velocities are in units where the square of the neutron's is its energy.
#[cube]
#[allow(clippy::too_many_arguments)]
fn scatter_off_moving(
    target_mass: f64,
    kt: f64,
    energy: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    mu_cm: f64,
    rng: &RuntimeCell<u64>,
) -> Elastic {
    // The atom's speed and its cosine to the neutron's direction, by rejection,
    // which takes more than 32 tries about once in 1e14.
    let beta_vn_sq = target_mass * energy / kt;
    let beta_vn = beta_vn_sq.sqrt();
    // The square root of pi.
    let alpha = 1.0 / (1.0 + 1.7724538509055159_f64 * beta_vn * 0.5);
    let mut beta_vt_sq = 0.0_f64;
    let mut mu_t = 0.0_f64;
    let mut accepted = false;
    let mut tries = 0u32;
    while tries < 32u32 && !accepted {
        tries += 1u32;
        let r1 = draw(rng);
        let r2 = draw(rng);
        let trial = if draw(rng) < alpha {
            // p(y) = y exp(-y)
            -ln_f64(r1 * r2)
        } else {
            // p(y) = y^2 exp(-y^2)
            let c = cos_f64(std::f64::consts::FRAC_PI_2 * draw(rng));
            -ln_f64(r1) - ln_f64(r2) * c * c
        };
        let mu = 2.0 * draw(rng) - 1.0;
        let beta_vt = trial.sqrt();
        let v_rel_sq = beta_vn_sq + trial - 2.0 * beta_vn * beta_vt * mu;
        let mut v_rel = 0.0_f64;
        if v_rel_sq > 0.0 {
            v_rel = v_rel_sq.sqrt();
        }
        if draw(rng) < v_rel / (beta_vn + beta_vt) {
            beta_vt_sq = trial;
            mu_t = mu;
            accepted = true;
        }
    }
    let speed = (beta_vt_sq * kt / target_mass).sqrt();
    let phi = std::f64::consts::TAU * draw(rng);
    let target = rotate_mu_phi(dx, dy, dz, mu_t, cos_f64(phi), sin_f64(phi));

    // The velocity of the centre of mass, and the neutron's in it.
    let vn = energy.sqrt();
    let per_mass = 1.0 / (target_mass + 1.0);
    let cm_x = (dx * vn + target_mass * (speed * target.x)) * per_mass;
    let cm_y = (dy * vn + target_mass * (speed * target.y)) * per_mass;
    let cm_z = (dz * vn + target_mass * (speed * target.z)) * per_mass;
    let x = dx * vn - cm_x;
    let y = dy * vn - cm_y;
    let z = dz * vn - cm_z;
    let v_sq = x * x + y * y + z * z;

    let phi = std::f64::consts::TAU * draw(rng);
    let cos_phi = cos_f64(phi);
    let sin_phi = sin_f64(phi);
    let mut e_out = energy;
    let mut out_x = dx;
    let mut out_y = dy;
    let mut out_z = dz;
    if v_sq < 1e-20 {
        // At rest there: it leaves with the centre of mass, isotropically.
        let sin_theta = (1.0 - mu_cm * mu_cm).max(0.0).sqrt();
        out_x = sin_theta * cos_phi;
        out_y = sin_theta * sin_phi;
        out_z = mu_cm;
        let e = cm_x * cm_x + cm_y * cm_y + cm_z * cm_z;
        if e > 0.0 {
            e_out = e;
        }
    } else {
        let v = v_sq.sqrt();
        let per_v = 1.0 / v;
        let turned = rotate_mu_phi(x * per_v, y * per_v, z * per_v, mu_cm, cos_phi, sin_phi);
        let lab_x = v * turned.x + cm_x;
        let lab_y = v * turned.y + cm_y;
        let lab_z = v * turned.z + cm_z;
        let e = lab_x * lab_x + lab_y * lab_y + lab_z * lab_z;
        if e > 0.0 {
            let per_lab = 1.0 / e.sqrt();
            out_x = lab_x * per_lab;
            out_y = lab_y * per_lab;
            out_z = lab_z * per_lab;
            e_out = e;
        }
    }
    Elastic {
        energy: e_out,
        mu: 0.0,
        turned: true,
        dx: out_x,
        dy: out_y,
        dz: out_z,
    }
}
