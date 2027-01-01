//! Elastic scattering: by a thermal table, off a moving free atom, or off one at
//! rest.

use cubecl::prelude::*;

use super::tables::*;
use crate::common::pcg32::draw;
use crate::common::polyfills::{cos_f64, ln_f64, sin_f64};
use crate::common::sampling::angle_cdf_invert::invert_angle_cdf;
use crate::common::sampling::rotate_mu_phi::rotate_mu_phi;
use crate::common::sampling::tabulated::{bracket, pick};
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
        let picked = pick(
            &bracket(&angle.energy_grid, base, n_energies, energy),
            rng.read(),
        );
        rng.store(picked.state);
        let table = picked.row as usize;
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

/// An atom that a neutron meets: its speed, the speed between the two, both in
/// units of the atoms' most probable speed, and the cosine between their
/// directions.
#[derive(CubeType)]
struct Meeting {
    speed: f64,
    relative: f64,
    mu: f64,
}

/// Draw the atom of a gas that a neutron of speed `a` meets (CPU: `meet_atom` in
/// `free_gas_elastic`, which derives it).
#[cube]
fn meet_atom(a: f64, rng: &RuntimeCell<u64>) -> Meeting {
    let fast = a > 1.0;
    let mut share = a * a / (a * a + 3.0);
    if fast {
        share = 2.0 * a * a / (2.0 * a * a + 1.0);
    }
    let mut y = 0.0_f64;
    let mut kept = false;
    // At least 97% are kept, so this never runs out.
    let mut tries = 0u32;
    while tries < 32u32 && !kept {
        tries += 1u32;
        let first = draw(rng) < share;
        let mut y_sq = -ln_f64(draw(rng));
        if fast {
            let c = cos_f64(std::f64::consts::FRAC_PI_2 * draw(rng));
            y_sq -= ln_f64(draw(rng)) * c * c;
        }
        if !first {
            y_sq -= ln_f64(draw(rng));
        }
        y = y_sq.sqrt();
        let r = y / a;
        let mut chance = (3.0 * r * r + 1.0) / (r * (r * r + 3.0));
        if fast {
            kept = y <= a;
        } else {
            kept = y > a;
            chance = 1.0 / chance;
        }
        if !kept {
            kept = draw(rng) < chance;
        }
    }
    let mut smaller = a;
    let mut larger = y;
    if y < a {
        smaller = y;
        larger = a;
    }
    let least = larger - smaller;
    let range = 2.0 * smaller;
    let two = least * least;
    let three = two + least * range;
    let pick = draw(rng) * (three + range * range / 3.0);
    let mut t = draw(rng);
    if pick > two {
        let other = draw(rng);
        if other > t {
            t = other;
        }
    }
    if pick > three {
        let other = draw(rng);
        if other > t {
            t = other;
        }
    }
    Meeting {
        speed: y,
        relative: least + range * t,
        mu: 1.0 - t * (2.0 * least + range * t) / larger,
    }
}

/// Scatter off an atom of a gas at `kt`, by the cosine `mu_cm` in the centre of
/// mass (CPU: `sample_free_gas_elastic`, a constant cross section). Velocities are
/// in units of the atoms' most probable speed.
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
    let a = (target_mass * energy / kt).sqrt();
    let met = meet_atom(a, rng);
    let y = met.speed;
    let phi = std::f64::consts::TAU * draw(rng);
    let atom = rotate_mu_phi(dx, dy, dz, met.mu, cos_f64(phi), sin_f64(phi));

    // The neutron moves at this speed in the centre of mass, before and after.
    let per_mass = 1.0 / (target_mass + 1.0);
    let speed_cm = target_mass * per_mass * met.relative;
    let per_relative = 1.0 / met.relative;
    let x_rel = a * dx - y * atom.x;
    let y_rel = a * dy - y * atom.y;
    let z_rel = a * dz - y * atom.z;
    let phi = std::f64::consts::TAU * draw(rng);
    let after = rotate_mu_phi(
        x_rel * per_relative,
        y_rel * per_relative,
        z_rel * per_relative,
        mu_cm,
        cos_f64(phi),
        sin_f64(phi),
    );
    let x = y * atom.x + x_rel * per_mass + speed_cm * after.x;
    let y_out = y * atom.y + y_rel * per_mass + speed_cm * after.y;
    let z = y * atom.z + z_rel * per_mass + speed_cm * after.z;
    let speed_sq = x * x + y_out * y_out + z * z;
    let per_speed = 1.0 / speed_sq.sqrt();
    Elastic {
        energy: speed_sq * kt / target_mass,
        mu: 0.0,
        turned: true,
        dx: x * per_speed,
        dy: y_out * per_speed,
        dz: z * per_speed,
    }
}
