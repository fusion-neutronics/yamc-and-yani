//! The photons an electron or positron makes as it stops in a material, banked.
//! The tables they are drawn from, and the method, are in
//! [`yamc_element::bremsstrahlung`].

use crate::util::bank::ParticleBank;
use rand::RngExt;
use yamc_element::bremsstrahlung::Bremsstrahlung;
use yamc_particle::particle::{Particle, ParticleType};

/// Bank the bremsstrahlung of an electron or positron of `energy` eV that starts at
/// `position` and stops nearby. The photons have its direction and `weight`.
/// Returns their energy in eV.
///
/// Their number is the mean number, rounded up or down at random. A photon below
/// `photon_cutoff` is left out, and together they never have more energy than the
/// particle had.
#[allow(clippy::too_many_arguments)]
pub fn thick_target_bremsstrahlung<R: rand::Rng + ?Sized>(
    energy: f64,
    is_positron: bool,
    material: &Bremsstrahlung,
    position: [f64; 3],
    direction: [f64; 3],
    weight: f64,
    photon_cutoff: f64,
    bank: &mut ParticleBank,
    rng: &mut R,
) -> f64 {
    let slowing = material.slowing(is_positron);
    let mean = material.emitted_from(slowing, energy);
    let number = (mean + rng.random::<f64>()) as usize;

    let mut left = energy;
    for _ in 0..number {
        let (i, at) = material.energy_at(slowing, mean * rng.random::<f64>());
        let photon_energy = material.photon_energy(i, at, rng).min(left);
        if photon_energy <= photon_cutoff {
            continue;
        }
        left -= photon_energy;
        let mut photon = Particle::new(position, direction, photon_energy);
        photon.particle_type = ParticleType::Photon;
        photon.weight = weight;
        photon.alive = true;
        bank.bank_secondary(photon);

        #[cfg(feature = "debug_diagnostics")]
        {
            use std::sync::atomic::Ordering::Relaxed;
            crate::photon_diag::TTB_TOTAL.fetch_add(1, Relaxed);
            if (5000.0..10000.0).contains(&photon_energy) {
                crate::photon_diag::TTB_5_10.fetch_add(1, Relaxed);
            }
            if photon_energy >= 7112.0 {
                crate::photon_diag::TTB_ABOVE_KEDGE.fetch_add(1, Relaxed);
            }
        }
    }
    energy - left
}
