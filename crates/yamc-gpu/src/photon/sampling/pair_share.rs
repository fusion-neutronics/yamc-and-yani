//! How the electron and positron of a pair share the photon's energy on the GPU,
//! tested on its own against the CPU's `yamc_element::pair_production`.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
use crate::common::polyfills::{atan_full, ln_f64};
use crate::photon::xs::pair_production_xs::PAIR_FACTORS;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// The spectrum of the electron's share (CPU: `PairSpectrum`).
#[derive(CubeType)]
pub struct PairSpectrum {
    half_width: f64,
    screening: f64,
    level: f64,
    bound: f64,
}

/// The spectrum for a photon of `alpha` electron masses, more than two, at `element`,
/// whose constants are in `factors` (`GpuPairProduction`).
#[cube]
pub fn pair_spectrum(factors: &[f64], element: u32, alpha: f64) -> PairSpectrum {
    let at = element as usize * PAIR_FACTORS;
    let x = (2.0 / alpha).sqrt();
    let cubed = factors[at + 4] + x * factors[at + 5];
    let level = factors[at + 1] + x * (factors[at + 2] + x * (factors[at + 3] + x * cubed));
    let screening = factors[at] / (2.0 * alpha);
    PairSpectrum {
        half_width: 0.5 - 1.0 / alpha,
        screening,
        level,
        bound: density(screening, level, 0.5) * (1.0 + 0.53 * alpha / (alpha + 550.0)),
    }
}

/// The density at a share (CPU: `PairSpectrum::density`).
#[cube]
fn density(screening: f64, level: f64, share: f64) -> f64 {
    let b = screening / (share * (1.0 - share));
    let b2 = b * b;
    let log = 2.0 * ln_f64(1.0 + b2);
    let arc = b * atan_full(1.0 / b);
    let rest = b2 * (4.0 - 4.0 * arc - 3.0 * ln_f64(1.0 + 1.0 / b2));
    let phi1 = level + 7.0f64 / 3.0 - log - 6.0 * arc - rest;
    let phi2 = level + 11.0f64 / 6.0 - log - 3.0 * arc + 0.5 * rest;
    let away = share - 0.5;
    2.0 * away * away * phi1 + phi2
}

/// One try at a share, with the state after its two draws. The caller tries again
/// when it is not `accepted`.
#[derive(CubeType)]
pub struct PairTry {
    /// Advanced PCG-32 state.
    pub state: u64,
    /// The electron's share of the photon's energy.
    pub share: f64,
    /// 1 if this try counts, 0 if it was rejected.
    pub accepted: u32,
}

/// One try (CPU: the body of `PairSpectrum::sample`'s loop). At least four in five
/// are accepted.
#[cube]
pub fn pair_try(state: u64, spectrum: &PairSpectrum) -> PairTry {
    let d_share = draw_uniform(state);
    let d_keep = draw_uniform(d_share.state);
    let share = 0.5 + spectrum.half_width * (2.0 * d_share.xi - 1.0);
    let mut accepted = 0u32;
    if d_keep.xi * spectrum.bound < density(spectrum.screening, spectrum.level, share) {
        accepted = 1u32;
    }
    PairTry {
        state: d_keep.state,
        share,
        accepted,
    }
}

/// Per-thread test launcher: tries until a share is accepted.
#[cfg(test)]
#[cube(launch)]
fn pair_share_kernel(seeds: &[u32], factors: &[f64], alpha: f64, out: &mut [f64]) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let spectrum = pair_spectrum(factors, 0u32, alpha);
    let mut state = expand_seed(seeds[ABSOLUTE_POS]);
    let mut share = 0.0f64;
    let mut accepted = 0u32;
    let mut tries = 0u32;
    while tries < 32u32 && accepted == 0u32 {
        let proposal = pair_try(state, &spectrum);
        state = proposal.state;
        share = proposal.share;
        accepted = proposal.accepted;
        tries += 1u32;
    }
    out[ABSOLUTE_POS] = share;
}

/// A share for each seed, of photons of `alpha` electron masses at the element with
/// these `factors`.
#[cfg(test)]
fn run_pair_share(ctx: &GpuContext, seeds: &[u32], factors: &[f64], alpha: f64) -> Vec<f64> {
    let client = ctx.client();
    let seeds_handle = Buffer::of(&client, seeds);
    let factors = Buffer::of(&client, factors);
    let out = Buffer::uninit::<f64>(&client, seeds.len());

    const WORKGROUP_SIZE: u32 = 64;
    pair_share_kernel::launch(
        &client,
        CubeCount::Static((seeds.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        factors.arg(),
        alpha,
        out.arg(),
    );
    out.read(&client)
}

#[cfg(test)]
#[cfg(not(target_os = "macos"))]
mod tests {
    use super::*;
    use crate::GpuInitError;
    use rand::SeedableRng;
    use yamc_element::pair_production::{PairConstants, PairSpectrum};
    use yamc_element::photon::MASS_ELECTRON_EV;

    #[test]
    fn gpu_shares_follow_the_cpu_spectrum() {
        let ctx = match GpuContext::new() {
            Ok(c) => c,
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };
        const N: usize = 200_000;
        let seeds: Vec<u32> = (0..N as u32)
            .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(5))
            .collect();
        for (z, ev) in [
            (1, 1.1e6),
            (6, 2.5e6),
            (26, 6.0e6),
            (74, 14.1e6),
            (92, 1.0e8),
        ] {
            let constants = PairConstants::new(z);
            let mut factors = vec![constants.radius, constants.level];
            factors.extend(constants.low_energy);
            let alpha = ev / MASS_ELECTRON_EV;
            let mut gpu = run_pair_share(&ctx, &seeds, &factors, alpha);
            let spectrum = PairSpectrum::new(&constants, alpha);
            let mut rng = rand::rngs::StdRng::seed_from_u64(3);
            let mut cpu: Vec<f64> = (0..N).map(|_| spectrum.sample(&mut rng)).collect();
            gpu.sort_by(f64::total_cmp);
            cpu.sort_by(f64::total_cmp);
            // The most the two distributions differ, against what chance gives once in
            // a million times.
            let off = gpu.iter().enumerate().map(|(i, x)| {
                let below = cpu.partition_point(|y| y <= x);
                (below as f64 - i as f64).abs() / N as f64
            });
            let off = off.fold(0.0, f64::max);
            let allowed = 2.7 * (2.0 / N as f64).sqrt();
            println!("Z {z} at {ev:.1e} eV: off by {off:.5}, allowed {allowed:.5}");
            assert!(off < allowed, "Z {z} at {ev} eV: off by {off}");
        }
    }
}
