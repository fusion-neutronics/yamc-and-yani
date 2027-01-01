//! The angle of a Rayleigh (coherent) scatter on the GPU, tested on its own
//! against the CPU's `PhotonInteraction::rayleigh_scatter`. The photon keeps its
//! energy.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
use crate::photon::sampling::element_table::{bin_of, value_at, PointTables};
use crate::photon::transport::PLANCK_C_EVA;
#[cfg(test)]
use crate::photon::xs::form_factors::ElementTables;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// What the tries for one photon share: the first and last point of its element, and
/// the most momentum it can transfer, squared, with the integrated form factor there.
#[derive(CubeType)]
pub struct RayleighReach {
    start: u32,
    end: u32,
    t_max: f64,
    f_max: f64,
}

/// The reach of a photon of `energy` eV scattering off `element`, whose table must
/// have points.
#[cube]
pub fn rayleigh_reach(tables: &PointTables, element: u32, energy: f64) -> RayleighReach {
    let x_max = energy / PLANCK_C_EVA;
    let t_max = x_max * x_max;
    RayleighReach {
        start: tables.first[element as usize],
        end: tables.first[(element + 1u32) as usize] - 1u32,
        t_max,
        f_max: value_at(tables, element, t_max),
    }
}

/// One try at a Rayleigh cosine, with the state after its two draws. The caller
/// tries again when it is not `accepted`.
#[derive(CubeType)]
pub struct RayleighTry {
    /// Advanced PCG-32 state.
    pub state: u64,
    /// Scattering cosine.
    pub mu: f64,
    /// 1 if this try counts, 0 if it was rejected.
    pub accepted: u32,
}

/// One try (CPU: the body of `rayleigh_scatter`'s loop).
#[cube]
pub fn rayleigh_try(state: u64, tables: &PointTables, reach: &RayleighReach) -> RayleighTry {
    let d_transfer = draw_uniform(state);
    let d_keep = draw_uniform(d_transfer.state);
    let f = d_transfer.xi * reach.f_max;
    let low = bin_of(&tables.y, reach.start, reach.end, f) as usize;
    let f_low = tables.y[low];
    let t_low = tables.x[low];
    let part = (f - f_low) / (tables.y[low + 1] - f_low);
    let t = t_low + part * (tables.x[low + 1] - t_low);
    let mu = (1.0 - 2.0 * t / reach.t_max).max(-1.0);
    let mut accepted = 0u32;
    if 2.0 * d_keep.xi < 1.0 + mu * mu {
        accepted = 1u32;
    }
    RayleighTry {
        state: d_keep.state,
        mu,
        accepted,
    }
}

/// Per-thread test launcher: tries until a cosine is accepted.
#[cfg(test)]
#[cube(launch)]
fn rayleigh_kernel(
    seeds: &[u32],
    energy: f64,
    element: u32,
    tables: &PointTables,
    out_mu: &mut [f64],
) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let reach = rayleigh_reach(tables, element, energy);
    let mut state = expand_seed(seeds[ABSOLUTE_POS]);
    let mut mu = 1.0_f64;
    let mut accepted = 0u32;
    let mut tries = 0u32;
    while tries < 64u32 && accepted == 0u32 {
        let proposal = rayleigh_try(state, tables, &reach);
        state = proposal.state;
        mu = proposal.mu;
        accepted = proposal.accepted;
        tries += 1u32;
    }
    out_mu[ABSOLUTE_POS] = mu;
}

/// A cosine for each seed, of photons of `energy` eV scattering off `element`.
#[cfg(test)]
pub fn run_rayleigh(
    ctx: &GpuContext,
    seeds: &[u32],
    energy: f64,
    element: u32,
    tables: &ElementTables,
) -> Vec<f64> {
    let client = ctx.client();
    let seeds_handle = Buffer::of(&client, seeds);
    let tables = PointTables::upload(&client, tables);
    let out_mu = Buffer::uninit::<f64>(&client, seeds.len());

    const WORKGROUP_SIZE: u32 = 64;
    rayleigh_kernel::launch(
        &client,
        CubeCount::Static((seeds.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        energy,
        element,
        tables.args(),
        out_mu.arg(),
    );
    out_mu.read(&client)
}

#[cfg(test)]
mod tests;
