//! The free-electron part of a Compton scatter on the GPU: the Klein-Nishina
//! energy and angle, tested on their own against the CPU's
//! `yamc_element::photon::KleinNishina`, which says how they are drawn.
//!
//! The transport adds the incoherent scattering function S(x, Z) and Doppler
//! broadening, each a sampler of its own. A test of the bare distribution catches
//! a wrong energy loss per scatter directly, where a tally downstream can hide it.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// What the tries for one photon share (CPU: `KleinNishina::new`).
#[derive(CubeType)]
pub struct KleinNishina {
    alpha: f64,
    root_most: f64,
    bound: f64,
    first: f64,
    both: f64,
}

/// The Klein-Nishina distribution for `alpha` = E / m_e c^2.
#[cube]
pub fn klein_nishina(alpha: f64) -> KleinNishina {
    let most = 1.0 + 2.0 * alpha;
    let root_most = most.sqrt();
    // (x - 1)^2 / x^2.5, at `most` below its largest value, at x = 5.
    let mut bound = 0.286_216_701_119_973_07_f64;
    if most < 5.0 {
        let lost = 2.0 * alpha / most;
        bound = lost * lost / root_most;
    }
    let first = 4.0 * alpha / most;
    let both = first + 4.0 * alpha * bound / (root_most + 1.0);
    KleinNishina {
        alpha,
        root_most,
        bound,
        first,
        both,
    }
}

/// One try at a Klein-Nishina energy and angle, with the state after its two
/// draws. The caller tries again when it is not `accepted`; its loop also holds
/// the rejection by the form factor.
#[derive(CubeType)]
pub struct KleinNishinaTry {
    /// Advanced PCG-32 state.
    pub state: u64,
    /// Scattered photon energy over the electron rest mass.
    pub alpha_out: f64,
    /// Scattering cosine.
    pub mu: f64,
    /// 1 if this try counts, 0 if it was rejected.
    pub accepted: u32,
}

/// One try (CPU: the body of `KleinNishina::sample`'s loop).
#[cube]
pub fn klein_nishina_try(state: u64, free: &KleinNishina) -> KleinNishinaTry {
    let alpha = free.alpha;
    let d_pick = draw_uniform(state);
    let d_keep = draw_uniform(d_pick.state);
    let pick = d_pick.xi * free.both;
    // 1 - mu and the chance to keep it, from the first part.
    let u = pick / free.first;
    let mut lost = 2.0 * u / (1.0 + 2.0 * alpha * (1.0 - u));
    let mut chance = 0.5 * (1.0 + (1.0 - lost) * (1.0 - lost));
    if pick >= free.first {
        let u = (pick - free.first) / (free.both - free.first);
        let root = 2.0 * alpha * u / (free.root_most + 1.0);
        let grown = root * (2.0 + root);
        let ratio = grown / (1.0 + grown);
        chance = ratio * ratio / (free.bound * (1.0 + root));
        lost = grown / alpha;
        if lost > 2.0 {
            lost = 2.0f64;
        }
    }
    let mut accepted = 0u32;
    if d_keep.xi < chance {
        accepted = 1u32;
    }
    KleinNishinaTry {
        state: d_keep.state,
        alpha_out: alpha / (1.0 + alpha * lost),
        mu: 1.0 - lost,
        accepted,
    }
}

/// Per-thread test launcher: tries until a sample is accepted, then writes
/// `out_eratio[tid] = α'/α` and `out_mu[tid] = µ`.
#[cfg(test)]
#[cube(launch)]
fn klein_nishina_kernel(seeds: &[u32], alphas: &[f64], out_eratio: &mut [f64], out_mu: &mut [f64]) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let alpha = alphas[ABSOLUTE_POS];
    let free = klein_nishina(alpha);
    let mut state = expand_seed(seeds[ABSOLUTE_POS]);
    let mut alpha_out = alpha;
    let mut mu = 1.0_f64;
    let mut accepted = 0u32;
    let mut k_iter = 0u32;
    while k_iter < 64u32 && accepted == 0u32 {
        let p = klein_nishina_try(state, &free);
        state = p.state;
        if p.accepted == 1u32 {
            alpha_out = p.alpha_out;
            mu = p.mu;
            accepted = 1u32;
        }
        k_iter += 1u32;
    }
    out_eratio[ABSOLUTE_POS] = alpha_out / alpha;
    out_mu[ABSOLUTE_POS] = mu;
}

/// Run the free-electron Klein-Nishina sampler. Each
/// `(seeds[i], alphas[i])` is one independent sample. Returns
/// `(e_ratio, mu)` = (E'/E, cosine) in input order.
#[cfg(test)]
pub fn run_klein_nishina(ctx: &GpuContext, seeds: &[u32], alphas: &[f64]) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(seeds.len(), alphas.len());
    let client = ctx.client();
    let n = seeds.len();
    let seeds_handle = Buffer::of(&client, seeds);
    let alphas_handle = Buffer::of(&client, alphas);
    let out_eratio_handle = Buffer::uninit::<f64>(&client, alphas.len());
    let out_mu_handle = Buffer::uninit::<f64>(&client, alphas.len());

    const WORKGROUP_SIZE: u32 = 64;
    let groups = (n as u32).div_ceil(WORKGROUP_SIZE);

    klein_nishina_kernel::launch(
        &client,
        CubeCount::Static(groups, 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        alphas_handle.arg(),
        out_eratio_handle.arg(),
        out_mu_handle.arg(),
    );

    let e_ratio: Vec<f64> = out_eratio_handle.read(&client);
    let mu: Vec<f64> = out_mu_handle.read(&client);
    (e_ratio, mu)
}

#[cfg(test)]
mod tests;
