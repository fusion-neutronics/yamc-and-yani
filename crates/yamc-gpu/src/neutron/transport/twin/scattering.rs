//! The scatters: a collision that leaves the particle with a new energy and
//! direction.

use super::super::{
    TransportInputs, COL_PERMT_I_START, COL_PERMT_N_STORED, COL_PERMT_VALUE_OFFSET,
    FISSION_WEIGHT_CAP, PERMT_META_COLS,
};
use super::cross_sections::{CrossSections, Struck};
use super::{History, Walk};
use crate::neutron::thermal_inputs::sample_bound_cpu;
use crate::neutron::xs::MT_INELASTIC_COUNT;
use yamc_physics::gpu::flat::elastic_mu_cm::sample_elastic_mu_cm;
use yamc_physics::gpu::flat::free_gas_elastic::sample_free_gas_elastic;
use yamc_physics::gpu::flat::inelastic_dispatch::sample_inelastic_kinematics;

/// The slot of MT 91, taken when rounding leaves the level sampling short.
const CONTINUUM_SLOT: usize = 40;

/// `direction` turned by the angle whose cosine is `mu`, about the azimuth
/// `xi_azimuth` picks.
pub(super) fn deflect([u, v, w]: [f64; 3], mu: f64, xi_azimuth: f64) -> [f64; 3] {
    let (sin_phi, cos_phi) = (std::f64::consts::TAU * xi_azimuth).sin_cos();
    let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
    let off_pole = 1.0 - w * w;
    if off_pole > 1e-14 {
        let r = off_pole.sqrt();
        [
            mu * u + sin_theta * (u * w * cos_phi - v * sin_phi) / r,
            mu * v + sin_theta * (v * w * cos_phi + u * sin_phi) / r,
            mu * w - sin_theta * r * cos_phi,
        ]
    } else if w < 0.0 {
        [sin_theta * cos_phi, -(sin_theta * sin_phi), -mu]
    } else {
        [sin_theta * cos_phi, sin_theta * sin_phi, mu]
    }
}

/// Scatter elastically and give the cosine to turn by, or `None` when the
/// target's motion was followed and the direction is set already.
pub(super) fn scatter_elastically(
    inputs: &TransportInputs,
    material: usize,
    struck: &Struck,
    walk: &mut Walk,
    xi_angle: f64,
) -> Option<f64> {
    let thermal = &inputs.nuclide_select.thermal;
    let bound = sample_bound_cpu(
        &thermal.sab_u32,
        &thermal.sab_f64,
        &thermal.sab_mu,
        struck.slab,
        walk.energy,
        struck.sigma.elastic,
        &mut walk.state,
    );
    if let Some((energy, mu)) = bound {
        walk.energy = if energy > 1e-20 { energy } else { 1e-11 };
        return Some(mu);
    }

    let angle = &inputs.elastic_angle;
    let first = angle.ae_offset[struck.slab] as usize;
    let rows = first..first + angle.n_energies[struck.slab] as usize;
    let mu_cm = sample_elastic_mu_cm(
        walk.energy,
        xi_angle,
        &angle.energy_grid[rows.clone()],
        &angle.n_mu[rows.clone()],
        &angle.interp[rows.clone()],
        &angle.mu,
        &angle.cdf,
        &angle.pdf,
        &angle.mu_offset[rows],
        &mut walk.state,
    );
    let [u, v, w] = walk.direction;
    let a = struck.mass;
    let (new_u, new_v, new_w, energy, moving) = sample_free_gas_elastic(
        walk.energy,
        u,
        v,
        w,
        a,
        inputs.temperature_k_per_material[material],
        inputs.free_gas_threshold,
        mu_cm,
        &mut walk.state,
    );
    if moving {
        walk.direction = [new_u, new_v, new_w];
        walk.energy = energy;
        return None;
    }
    let share = a * a + 2.0 * a * mu_cm + 1.0;
    walk.energy = walk.energy * share / ((a + 1.0) * (a + 1.0));
    Some((1.0 + a * mu_cm) / share.sqrt())
}

/// The inelastic level (as a slot of the per-MT tables) that a collision
/// excites, and how many neutrons it gives.
fn excited_level(
    inputs: &TransportInputs,
    xs: &CrossSections,
    struck: &Struck,
    xi: f64,
) -> (usize, f64) {
    let first_row = xs.coarse_mt_base + (struck.slab - xs.nuclide_0) * MT_INELASTIC_COUNT;
    // A slot stores only the points it is open at, and takes `outside` at the
    // others.
    let read = |slot: usize, values: &[f64], outside: f64| {
        let meta = &inputs.permt_meta[(first_row + slot) * PERMT_META_COLS as usize..];
        let base = meta[COL_PERMT_VALUE_OFFSET as usize] as usize;
        let start = meta[COL_PERMT_I_START as usize] as usize;
        let stored = start..start + meta[COL_PERMT_N_STORED as usize] as usize;
        let at = |i: usize| {
            if stored.contains(&i) {
                values[base + (i - start)]
            } else {
                outside
            }
        };
        xs.coarse.between(at(xs.coarse.lo), at(xs.coarse.hi))
    };
    let target = xi * struck.sigma.inelastic;
    let mut cumulative = 0.0;
    let slot = (0..MT_INELASTIC_COUNT)
        .find(|&slot| {
            cumulative += read(slot, &inputs.xs_inelastic_per_mt_sparse, 0.0);
            cumulative >= target
        })
        .unwrap_or(CONTINUUM_SLOT);
    (slot, read(slot, &inputs.yield_per_mt_sparse, 1.0))
}

impl History<'_> {
    /// Scatter inelastically, and give the level's slot and the cosine to turn
    /// by.
    ///
    /// A whole yield of two or more makes that many neutrons of unchanged
    /// weight: the first goes on as the particle and the rest are queued. Any
    /// other yield multiplies the weight, up to [`FISSION_WEIGHT_CAP`].
    pub(super) fn scatter_inelastically(
        &mut self,
        xs: &CrossSections,
        struck: &Struck,
        xi_angle: f64,
    ) -> (usize, f64) {
        let inputs = self.run.inputs;
        let xi_level = self.walk.draw();
        let (slot, neutrons) = excited_level(inputs, xs, struck, xi_level);
        let whole = (neutrons + 0.5) as u32;
        let n_out = if whole >= 2 && (neutrons - whole as f64).abs() < 1e-10 {
            whole
        } else {
            self.walk.weight *= neutrons;
            self.walk.alive = self.walk.weight <= FISSION_WEIGHT_CAP;
            1
        };

        let e_in = self.walk.energy;
        let outgoing =
            |walk: &mut Walk, xi| outgoing_neutron(inputs, struck, slot, e_in, xi, &mut walk.state);
        let (mu, energy, possible) = outgoing(&mut self.walk, xi_angle);
        if possible {
            self.walk.energy = energy;
        } else {
            self.walk.alive = false;
        }
        for _ in 1..n_out {
            let xi = self.walk.draw();
            let (mu, energy, possible) = outgoing(&mut self.walk, xi);
            if possible {
                let xi_azimuth = self.walk.draw();
                let direction = deflect(self.walk.direction, mu, xi_azimuth);
                self.queue_nxn(direction, energy);
            }
        }
        (slot, mu)
    }
}

/// One neutron of an inelastic collision: the cosine of its angle, its energy,
/// and whether the collision was possible at all.
fn outgoing_neutron(
    inputs: &TransportInputs,
    struck: &Struck,
    slot: usize,
    e_in: f64,
    xi_angle: f64,
    state: &mut u64,
) -> (f64, f64, bool) {
    let a = struck.mass;
    let q = inputs.q_inelastic_per_mt[struck.slab * MT_INELASTIC_COUNT + slot];
    let threshold = (a + 1.0) / a * q.abs();
    let e_cm = (a / (a + 1.0)).powi(2) * (e_in - threshold);
    sample_inelastic_kinematics(
        e_in,
        a,
        e_cm,
        xi_angle,
        struck.slab,
        slot,
        state,
        &inputs.angle.n_energies,
        &inputs.angle.ae_offset,
        &inputs.angle.energy_grid,
        &inputs.angle.n_mu,
        &inputs.angle.mu_offset,
        &inputs.angle.mu,
        &inputs.angle.cdf,
        &inputs.angle.pdf,
        &inputs.angle.interp,
        &inputs.eout.kind,
        &inputs.eout.n_energies,
        &inputs.eout.ae_offset,
        &inputs.eout.energy_grid,
        &inputs.eout.n_x,
        &inputs.eout.x_offset,
        &inputs.eout.x,
        &inputs.eout.cdf,
        &inputs.eout.histogram_interp,
        &inputs.eout.p,
        &inputs.eout.interp,
        &inputs.eout.n_discrete,
        &inputs.corr.n_energies,
        &inputs.corr.n_components,
        &inputs.corr.ae_offset,
        &inputs.corr.energy_grid,
        &inputs.corr.n_x,
        &inputs.corr.x_offset,
        &inputs.corr.x,
        &inputs.corr.cdf,
        &inputs.corr.p,
        &inputs.corr.interp,
        &inputs.corr.n_discrete,
        &inputs.corr.n_mu,
        &inputs.corr.mu_offset,
        &inputs.corr.mu,
        &inputs.corr.mu_cdf,
        &inputs.corr.mu_pdf,
        &inputs.corr.mu_interp,
        &inputs.scatter_in_cm_per_mt,
        &inputs.km.n_energies,
        &inputs.km.ae_offset,
        &inputs.km.energy_grid,
        &inputs.km.interp,
        &inputs.km.n_discrete,
        &inputs.km.n_x,
        &inputs.km.x_offset,
        &inputs.km.x,
        &inputs.km.p,
        &inputs.km.c,
        &inputs.km.r,
        &inputs.km.a,
        &inputs.evap.n_energies,
        &inputs.evap.n_components,
        &inputs.evap.ae_offset,
        &inputs.evap.theta_offset,
        &inputs.evap.energy_grid,
        &inputs.evap.theta,
        &inputs.evap.u,
        &inputs.nbps.n_bodies,
        &inputs.nbps.total_mass,
        &inputs.maxwell.n_energies,
        &inputs.maxwell.ae_offset,
        &inputs.maxwell.energy_grid,
        &inputs.maxwell.theta,
        &inputs.maxwell.u,
        &inputs.watt.n_energies,
        &inputs.watt.ae_offset,
        &inputs.watt.energy_grid,
        &inputs.watt.a,
        &inputs.watt.b,
        &inputs.watt.u,
        q,
    )
}
