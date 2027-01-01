//! The photons an electron or positron makes as it stops, on the GPU: how many, and
//! the energy of each. Tested on its own against the CPU's
//! `yamc_element::bremsstrahlung`, which explains the method. The arrays are those of
//! `GpuBremsstrahlung`.

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw_uniform;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
use crate::common::polyfills::{exp_f64, ln_f64};
use crate::common::sampling::tabulated::bracket;
#[cfg(test)]
use crate::photon::xs::bremsstrahlung_xs::GpuBremsstrahlung;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// The number of photons made on average by a particle of energy `e`, whose rates
/// and photons made start at `first` (CPU: `Bremsstrahlung::emitted_from`).
#[cube]
pub fn emitted_from(energy: &[f64], rate: &[f64], emitted: &[f64], first: u32, e: f64) -> f64 {
    let at = bracket(energy, 0u32, energy.len() as u32, e);
    let low = (first + at.below) as usize;
    let high = (first + at.above) as usize;
    let r0 = rate[low];
    let r1 = rate[high];
    let mut part = at.fraction + 0.0f64;
    if r0 + r1 > 0.0 {
        part = part * (2.0 * r0 + part * (r1 - r0)) / (r0 + r1);
    }
    emitted[low] + part * (emitted[high] - emitted[low])
}

/// The energy by which a slowing particle has yet to make `number` photons (CPU:
/// `Bremsstrahlung::energy_at`).
#[cube]
pub fn energy_at(energy: &[f64], rate: &[f64], emitted: &[f64], first: u32, number: f64) -> f64 {
    let at = bracket(emitted, first, energy.len() as u32, number);
    let r0 = rate[at.below as usize];
    let r1 = rate[at.above as usize];
    let root = (r0 * r0 + at.fraction * (r1 * r1 - r0 * r0)).sqrt();
    let mut x = at.fraction * 0.0f64;
    if root > 0.0 {
        x = at.fraction * (r0 + r1) / (r0 + root);
    }
    let low = energy[(at.below - first) as usize];
    let high = energy[(at.above - first) as usize];
    low + x * (high - low)
}

/// One try at a photon's energy, with the state after its two draws. The caller
/// tries again when it is not `accepted`.
#[derive(CubeType)]
pub struct PhotonTry {
    /// Advanced PCG-32 state.
    pub state: u64,
    pub energy: f64,
    /// 1 if this try counts, 0 if it was rejected.
    pub accepted: u32,
}

/// One try at the photon of a particle of energy `e` in `material` (CPU: the body of
/// `Bremsstrahlung::photon_energy`'s loop).
#[cube]
pub fn photon_try(
    energy: &[f64],
    share: &[f64],
    spectrum: &[f64],
    peak: &[f64],
    material: u32,
    e: f64,
    state: u64,
) -> PhotonTry {
    let n_e = energy.len() as u32;
    let n_k = share.len() as u32;
    let d_share = draw_uniform(state);
    let d_keep = draw_uniform(d_share.state);

    let mut ln_least = ln_f64(energy[0] / e);
    if ln_least > 0.0 {
        ln_least = 0.0;
    }
    let k = exp_f64(d_share.xi * ln_least);
    let at_e = bracket(energy, 0u32, n_e, e);
    let at_k = bracket(share, 0u32, n_k, k);
    let low = (material * n_e + at_e.below) * n_k;
    let high = (material * n_e + at_e.above) * n_k;
    let low_left = spectrum[(low + at_k.below) as usize];
    let low_right = spectrum[(low + at_k.above) as usize];
    let high_left = spectrum[(high + at_k.below) as usize];
    let high_right = spectrum[(high + at_k.above) as usize];
    let at_low = low_left + at_k.fraction * (low_right - low_left);
    let at_high = high_left + at_k.fraction * (high_right - high_left);
    let value = at_low + at_e.fraction * (at_high - at_low);

    let mut accepted = 0u32;
    if d_keep.xi * peak[(material * n_e + at_e.below) as usize] <= value {
        accepted = 1u32;
    }
    PhotonTry {
        state: d_keep.state,
        energy: k * e,
        accepted,
    }
}

/// How often a photon's energy is tried. Two in three tries are accepted at worst, so
/// the last is never reached.
pub const MOST_TRIES: u32 = 64;

/// Per-thread test launcher: the number of photons made by a particle of energy `e`,
/// and the energy of one of them.
#[cfg(test)]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn thick_target_kernel(
    seeds: &[u32],
    energy: &[f64],
    share: &[f64],
    spectrum: &[f64],
    peak: &[f64],
    rate: &[f64],
    emitted: &[f64],
    material: u32,
    positron: u32,
    e: f64,
    out_number: &mut [f64],
    out_energy: &mut [f64],
) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let first = (2u32 * material + positron) * energy.len() as u32;
    let number = emitted_from(energy, rate, emitted, first, e);
    let place = draw_uniform(expand_seed(seeds[ABSOLUTE_POS]));
    let at = energy_at(energy, rate, emitted, first, number * place.xi);
    let mut state = place.state;
    let mut photon = 0.0f64;
    let mut accepted = 0u32;
    let mut tries = 0u32;
    while tries < MOST_TRIES && accepted == 0u32 {
        let proposal = photon_try(energy, share, spectrum, peak, material, at, state);
        state = proposal.state;
        photon = proposal.energy;
        accepted = proposal.accepted;
        tries += 1u32;
    }
    out_number[ABSOLUTE_POS] = number;
    out_energy[ABSOLUTE_POS] = photon;
}

/// The mean number of photons, and one photon's energy for each seed.
#[cfg(test)]
fn run_thick_target(
    ctx: &GpuContext,
    seeds: &[u32],
    tables: &GpuBremsstrahlung,
    material: u32,
    positron: u32,
    e: f64,
) -> (f64, Vec<f64>) {
    let client = ctx.client();
    let seeds_handle = Buffer::of(&client, seeds);
    let arrays = [
        &tables.energy,
        &tables.share,
        &tables.spectrum,
        &tables.peak,
        &tables.rate,
        &tables.emitted,
    ]
    .map(|values| Buffer::of(&client, values));
    let [energy, share, spectrum, peak, rate, emitted] = &arrays;
    let number = Buffer::uninit::<f64>(&client, seeds.len());
    let photons = Buffer::uninit::<f64>(&client, seeds.len());

    const WORKGROUP_SIZE: u32 = 64;
    thick_target_kernel::launch(
        &client,
        CubeCount::Static((seeds.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        energy.arg(),
        share.arg(),
        spectrum.arg(),
        peak.arg(),
        rate.arg(),
        emitted.arg(),
        material,
        positron,
        e,
        number.arg(),
        photons.arg(),
    );
    (number.read(&client)[0], photons.read(&client))
}

#[cfg(test)]
#[cfg(not(target_os = "macos"))]
mod tests {
    use super::*;
    use crate::GpuInitError;
    use rand::{RngExt, SeedableRng};
    use std::path::Path;
    use yamc_element::bremsstrahlung::{Bremsstrahlung, RadiatingElement};
    use yamc_element::photon_arrow::read_photon_interaction_from_arrow;
    use yamc_element::stopping_power::ElementElectrons;

    fn iron_of_density(atom_density: f64) -> Bremsstrahlung {
        let iron = read_photon_interaction_from_arrow(Path::new("../yamc/tests/Fe.arrow"))
            .expect("load Fe.arrow photon data");
        let element = RadiatingElement {
            electrons: ElementElectrons {
                atom_density,
                atomic_number: iron.atomic_number,
                n_electrons: &iron.n_electrons,
                ionization_energy: &iron.ionization_energy,
                mean_excitation_energy: iron.mean_excitation_energy,
            },
            spectrum: &iron.dcs,
        };
        let (energy, share) = (&iron.ttb_electron_energy, &iron.ttb_photon_energy);
        Bremsstrahlung::new(energy, share, &[element])
    }

    #[test]
    fn gpu_photons_follow_the_cpu() {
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
        let materials = [iron_of_density(0.001), iron_of_density(0.085)];
        let tables = GpuBremsstrahlung::new(&[Some(&materials[0]), None, Some(&materials[1])]);
        for (m, material) in [(0, &materials[0]), (2, &materials[1])] {
            for (positron, e) in [(false, 1.3e3), (true, 4.0e4), (false, 9.9e5), (true, 2.0e7)] {
                let (number, mut gpu) =
                    run_thick_target(&ctx, &seeds, &tables, m, u32::from(positron), e);
                let slowing = material.slowing(positron);
                let expected = material.emitted_from(slowing, e);
                assert!(
                    (number / expected - 1.0).abs() < 1e-12,
                    "{number} {expected}"
                );

                let mut rng = rand::rngs::StdRng::seed_from_u64(3);
                let mut cpu: Vec<f64> = (0..N)
                    .map(|_| {
                        let number = expected * rng.random::<f64>();
                        let (i, at) = material.energy_at(slowing, number);
                        material.photon_energy(i, at, &mut rng)
                    })
                    .collect();
                gpu.sort_by(f64::total_cmp);
                cpu.sort_by(f64::total_cmp);
                // The most the two distributions differ, against what chance gives once
                // in a million times.
                let off = gpu
                    .iter()
                    .enumerate()
                    .map(|(i, x)| {
                        let below = cpu.partition_point(|c| c < x);
                        (below as f64 - i as f64).abs() / N as f64
                    })
                    .fold(0.0, f64::max);
                assert!(
                    off < 2.7 * (2.0 / N as f64).sqrt(),
                    "{m} {positron} {e}: {off}"
                );
            }
        }
    }
}
