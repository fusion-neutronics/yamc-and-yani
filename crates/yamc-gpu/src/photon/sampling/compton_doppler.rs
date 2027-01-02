//! The energy a photon keeps when it scatters off a bound electron, on the GPU. The
//! method, its terms and its tables are those of the CPU (`yamc_element::compton`).

use crate::common::launch::kernel_tables;
#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::pcg32::draw;
#[cfg(test)]
use crate::common::pcg32::expand_seed;
use crate::photon::sampling::weighted_pick::pick_by_weight;
use crate::photon::transport::MASS_ELECTRON_EV;
use crate::photon::xs::compton_electrons::GpuComptonElectrons;
#[cfg(test)]
use crate::GpuContext;
use cubecl::prelude::*;

/// Electrons drawn before none is taken to be within reach
/// (CPU: `yamc_element::compton::MAX_DRAWS`).
const MAX_DRAWS: u32 = 1000;

kernel_tables! {
    /// The electrons of every element ([`GpuComptonElectrons`]).
    pub struct BoundElectrons(electrons: &GpuComptonElectrons) {
        range: [u32] = electrons.range,
        momentum: [f64] = electrons.momentum,
        density: [f64] = electrons.density,
        shell: [u32] = electrons.shell,
        keep: [f64] = electrons.keep,
        other: [u32] = electrons.other,
        binding_energy: [f64] = electrons.binding_energy,
        vacancy: [u32] = electrons.vacancy,
    }
}

/// What a scatter off a bound electron leaves.
#[derive(CubeType)]
pub struct BoundScatter {
    /// The energy of the photon (eV).
    pub energy: f64,
    /// The energy that freed the electron (eV): 0 for one at rest.
    pub binding: f64,
    /// The shell of the relaxation tables it left open, or
    /// [`NO_VACANCY`](crate::photon::xs::compton_electrons::NO_VACANCY).
    pub vacancy: u32,
}

/// Scatter a photon of `energy` eV through the cosine `mu` off an electron of `element`
/// (CPU: `ComptonElectrons::scatter`). Without profiles, or with no electron within
/// reach, it is one at rest.
#[cube]
pub fn scatter_off_bound(
    rng: &RuntimeCell<u64>,
    energy: f64,
    mu: f64,
    element: u32,
    electrons: &BoundElectrons,
) -> BoundScatter {
    let a = energy / MASS_ELECTRON_EV;
    let d = 1.0 - mu;
    let at_rest = 1.0 + a * d;
    let spread = a * a * d * d + 2.0 * d * at_rest;
    let momentum_without_loss = a * (0.5 * d).sqrt();
    let first = electrons.range[(2u32 * element) as usize];
    let n = electrons.range[(2u32 * element + 1u32) as usize];

    let mut kept = 1.0 / at_rest;
    let mut binding = 0.0_f64;
    let mut vacancy = 4_294_967_295u32; // NO_VACANCY
    let mut draws = 0u32;
    if n == 0u32 {
        draws = MAX_DRAWS;
    }
    while draws < MAX_DRAWS {
        draws += 1u32;
        // A momentum `p` from the table.
        let bin = pick_by_weight(rng.read(), first, n, &electrons.keep, &electrons.other);
        rng.store(bin.state);
        let low = bin.at as usize;
        let (k_low, k_high) = (electrons.density[low], electrons.density[low + 1]);
        let t = draw(rng);
        let k = ((1.0 - t) * k_low * k_low + t * k_high * k_high).sqrt();
        let p_low = electrons.momentum[low];
        let across = t * (k_low + k_high) / (k_low + k);
        let p = p_low + across * (electrons.momentum[low + 1] - p_low);

        if p < momentum_without_loss {
            // The part `y` of its energy an electron of that momentum leaves the photon.
            let square = p * p;
            let half = at_rest - square * mu;
            let root = (square * (spread - square * d * (1.0 + mu)))
                .max(0.0)
                .sqrt();
            let y = if p <= 0.0 {
                (1.0 - square) / (half + root)
            } else if half >= 0.0 {
                (half + root) / (at_rest * at_rest - square)
            } else {
                (1.0 - square) / (half - root)
            };
            let bound_by = electrons.binding_energy[electrons.shell[low] as usize];
            if (1.0 - y) * energy >= bound_by && draw(rng) * (1.0 + 2.0 * p.max(0.0)) < at_rest * y
            {
                kept = y;
                binding = bound_by;
                vacancy = electrons.vacancy[electrons.shell[low] as usize];
                draws = MAX_DRAWS;
            }
        }
    }
    BoundScatter {
        energy: kept * energy,
        binding,
        vacancy,
    }
}

/// The electron a Compton scatter sets free.
#[derive(CubeType)]
pub struct RecoilElectron {
    /// Its kinetic energy (eV).
    pub energy: f64,
    /// The cosine between its direction and the incident photon's. It leaves in
    /// the plane of the scatter, on the other side from the photon.
    pub mu: f64,
}

/// The electron set free by a photon of `e_in` that leaves with `e_out` at the
/// cosine `mu`, from a shell that bound it by `binding`. It gets what is left of
/// the energy, and the direction of the momentum the photon lost.
#[cube]
#[allow(clippy::manual_clamp)]
pub fn recoil_electron(e_in: f64, e_out: f64, mu: f64, binding: f64) -> RecoilElectron {
    let mut energy = e_in - e_out - binding;
    if energy < 0.0 {
        energy = 0.0;
    }
    let along = e_in - e_out * mu;
    // The square of the momentum lost, as a sum that cannot cancel.
    let lost = (e_in - e_out) * (e_in - e_out) + 2.0 * e_in * e_out * (1.0 - mu);
    let mut cosine = 1.0_f64;
    if lost > 0.0 {
        cosine = along / lost.sqrt();
        if cosine > 1.0 {
            cosine = 1.0;
        }
        if cosine < -1.0 {
            cosine = -1.0f64;
        }
    }
    RecoilElectron { energy, mu: cosine }
}

/// Per-thread test launcher: scatters a photon off `element` for each seed. Writes the
/// energy of the photon, and the energy and the cosine of the electron, to
/// `out[3 * tid..]`, and the vacancy to `out_vacancy[tid]`.
#[cfg(test)]
#[cube(launch)]
fn scatter_kernel(
    seeds: &[u32],
    energy: &[f64],
    mu: &[f64],
    element: u32,
    electrons: &BoundElectrons,
    out: &mut [f64],
    out_vacancy: &mut [u32],
) {
    if ABSOLUTE_POS >= seeds.len() {
        terminate!();
    }
    let (energy, mu) = (energy[0], mu[0]);
    let rng = RuntimeCell::new(expand_seed(seeds[ABSOLUTE_POS]));
    let scatter = scatter_off_bound(&rng, energy, mu, element, electrons);
    let electron = recoil_electron(energy, scatter.energy, mu, scatter.binding);
    out[3 * ABSOLUTE_POS] = scatter.energy;
    out[3 * ABSOLUTE_POS + 1] = electron.energy;
    out[3 * ABSOLUTE_POS + 2] = electron.mu;
    out_vacancy[ABSOLUTE_POS] = scatter.vacancy;
}

/// For each seed, `[photon energy, electron energy, electron cosine]` and the vacancy of
/// a photon of `energy` eV scattered through `mu` off `element`.
#[cfg(test)]
pub fn run_scatter_off_bound(
    ctx: &GpuContext,
    seeds: &[u32],
    energy: f64,
    mu: f64,
    element: u32,
    electrons: &GpuComptonElectrons,
) -> (Vec<[f64; 3]>, Vec<u32>) {
    let client = ctx.client();
    let seeds_handle = Buffer::of(&client, seeds);
    let energy_handle = Buffer::of(&client, &[energy]);
    let mu_handle = Buffer::of(&client, &[mu]);
    let electrons = BoundElectrons::upload(&client, electrons);
    let out = Buffer::uninit::<f64>(&client, 3 * seeds.len());
    let out_vacancy = Buffer::uninit::<u32>(&client, seeds.len());

    const WORKGROUP_SIZE: u32 = 64;
    scatter_kernel::launch(
        &client,
        CubeCount::Static((seeds.len() as u32).div_ceil(WORKGROUP_SIZE), 1, 1),
        CubeDim::new_1d(WORKGROUP_SIZE),
        seeds_handle.arg(),
        energy_handle.arg(),
        mu_handle.arg(),
        element,
        electrons.args(),
        out.arg(),
        out_vacancy.arg(),
    );
    let samples = out.read(&client).as_chunks::<3>().0.to_vec();
    (samples, out_vacancy.read(&client))
}

#[cfg(test)]
mod tests;
