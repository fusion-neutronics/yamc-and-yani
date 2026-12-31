//! Photoelectron emission direction on the GPU, tested against the CPU's
//! `yamc_physics::photon::photoelectron::sample_photoelectron_direction`, which
//! says how the distribution is drawn.
//!
//! `mu` is taken about the incident photon's direction, as on the CPU. Taken
//! about a fixed lab axis, it would send the photoelectron's bremsstrahlung
//! along that axis whatever way the photon was going.
//!
//! Giving the photoelectron's brem the parent photon's direction instead would
//! be a Z-biased flux error: the photoelectron carries nearly the whole photon
//! energy, so in a high-Z medium its brem is a large share of the secondary
//! photon flux.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
use crate::common::polyfills::{cos_f64, sin_f64};
use crate::common::sampling::rotate_mu_phi::rotate_mu_phi;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// Electron rest mass in eV. Mirrors `yamc_element::photon::MASS_ELECTRON_EV`.
pub const MASS_ELECTRON_EV: f64 = 0.510_998_950_00e6;

/// A sampled photoelectron direction plus the advanced PCG-32 state.
#[derive(CubeType)]
pub struct SauterDirection {
    /// Advanced PCG-32 state.
    pub state: u64,
    pub dx: f64,
    pub dy: f64,
    pub dz: f64,
}

/// Sample a photoelectron direction for kinetic energy `electron_ke` (eV),
/// about the incident photon's unit direction `(ux, uy, uz)`.
/// Called by the photon kernel's photoelectric branch and by the test launcher
/// below.
#[cube]
pub fn sample_sauter_direction(
    state: u64,
    electron_ke: f64,
    ux: f64,
    uy: f64,
    uz: f64,
) -> SauterDirection {
    let first = draw_uniform(state);
    let second = draw_uniform(first.state);
    let third = draw_uniform(second.state);
    let mut st = third.state;
    // The middle one of the three.
    let mut low = first.xi;
    let mut high = second.xi;
    if low > high {
        low = second.xi;
        high = first.xi;
    }
    let mut middle = third.xi;
    if middle < low {
        middle = low;
    }
    if middle > high {
        middle = high;
    }
    let dipole = 2.0 * middle - 1.0;
    let beta = (electron_ke * (electron_ke + 2.0 * MASS_ELECTRON_EV)).sqrt()
        / (electron_ke + MASS_ELECTRON_EV);
    let mu = (dipole + beta) / (1.0 + beta * dipole);

    let d_phi = draw_uniform(st);
    st = d_phi.state;
    let phi = d_phi.xi * std::f64::consts::TAU;
    let d = rotate_mu_phi(ux, uy, uz, mu, cos_f64(phi), sin_f64(phi));

    SauterDirection {
        state: st,
        dx: d.x,
        dy: d.y,
        dz: d.z,
    }
}

/// Per-thread test launcher: one direction per seed, at the kinetic energy in
/// `ke_buf[0]` about the incident direction `ke_buf[1..4]`. Writes
/// `(dx, dy, dz)` interleaved into `out`.
#[cfg(test)]
#[cube(launch)]
fn sauter_direction_kernel(seeds: &[u32], ke_buf: &[f64], out: &mut [f64]) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    // `electron_ke` as a single-element buffer (this cubecl has no scalar
    // launch args; the codebase passes scalars this way).
    let ke = ke_buf[0usize];
    let s = sample_sauter_direction(
        expand_seed(seeds[ABSOLUTE_POS]),
        ke,
        ke_buf[1usize],
        ke_buf[2usize],
        ke_buf[3usize],
    );
    out[ABSOLUTE_POS * 3] = s.dx;
    out[ABSOLUTE_POS * 3 + 1] = s.dy;
    out[ABSOLUTE_POS * 3 + 2] = s.dz;
}

/// Run the Sauter direction sampler once per seed at kinetic energy
/// `electron_ke` (eV), about the incident unit direction `incident`. Returns
/// one `[dx, dy, dz]` per seed.
#[cfg(test)]
pub fn run_sauter_direction(
    ctx: &GpuContext,
    seeds: &[u32],
    electron_ke: f64,
    incident: [f64; 3],
) -> Vec<[f64; 3]> {
    let client = ctx.client();
    let n = seeds.len();
    let seeds_handle = Buffer::of(&client, seeds);
    let ke_handle = Buffer::of(
        &client,
        &[electron_ke, incident[0], incident[1], incident[2]],
    );
    let out_handle = Buffer::uninit::<f64>(&client, n * 3);

    const WORKGROUP_SIZE: u32 = 64;
    let groups = (n as u32).div_ceil(WORKGROUP_SIZE);

    sauter_direction_kernel::launch(
        &client,
        CubeCount::Static(groups, 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        ke_handle.arg(),
        out_handle.arg(),
    );

    let flat: Vec<f64> = out_handle.read(&client);
    flat.as_chunks::<3>().0.to_vec()
}

#[cfg(test)]
mod tests;
