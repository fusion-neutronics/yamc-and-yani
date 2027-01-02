//! How close thick-target bremsstrahlung comes to following the electrons, as the
//! method page of the docs states it.

use std::path::Path;

use rand::SeedableRng;
use yamc_element::bremsstrahlung::{Bremsstrahlung, RadiatingElement};
use yamc_element::photon_arrow::read_photon_interaction_from_arrow;
use yamc_element::stopping_power::ElementElectrons;
use yamc_physics::photon::bremsstrahlung::thick_target_bremsstrahlung;
use yamc_physics::util::bank::ParticleBank;

/// What an electron makes before it stops, in photons above 10 keV.
struct Radiated {
    photons: f64,
    /// Their energy in MeV.
    energy: f64,
    /// The photons above `hard_from`.
    hard: f64,
}

/// An electron of `energy` MeV, and where about half of that is: a bin edge of the
/// spectra that the followed electrons were counted in.
struct Electron {
    energy: f64,
    hard_from: f64,
}

const ELECTRONS: [Electron; 3] = [
    Electron {
        energy: 1.0,
        hard_from: 0.541,
    },
    Electron {
        energy: 5.0,
        hard_from: 2.473,
    },
    Electron {
        energy: 14.0,
        hard_from: 6.396,
    },
];

const fn radiated(photons: f64, energy: f64, hard: f64) -> Radiated {
    Radiated {
        photons,
        energy,
        hard,
    }
}

/// 50,000 electrons of each energy followed until they stop in an endless piece of the
/// element, with Geant4 11.4.1 (`G4EmStandardPhysics_option4`), which draws photons from the
/// same cross sections. Photons of the electrons they knock free are not in these. The
/// scripts are in #32.
///
/// With the density in g/cm3 and the atomic mass.
const FOLLOWED: [(&str, f64, f64, [Radiated; 3]); 2] = [
    (
        "Fe",
        7.874,
        55.845,
        [
            radiated(0.1956, 0.0163, 0.00206),
            radiated(1.3786, 0.3734, 0.01520),
            radiated(4.0516, 2.6916, 0.05932),
        ],
    ),
    (
        "W",
        19.3,
        183.84,
        [
            radiated(0.6329, 0.0601, 0.01100),
            radiated(3.4230, 0.9770, 0.04576),
            radiated(8.0424, 5.4084, 0.12946),
        ],
    ),
];

/// The mean over electrons that start in `material`.
fn thick_target(material: &Bremsstrahlung, electron: &Electron) -> Radiated {
    const N: usize = 200_000;
    let mut rng = rand::rngs::StdRng::seed_from_u64(1);
    let mut bank = ParticleBank::new();
    for _ in 0..N {
        thick_target_bremsstrahlung(
            electron.energy * 1e6,
            false,
            material,
            [0.0; 3],
            [0.0, 0.0, 1.0],
            1.0,
            1e4,
            &mut bank,
            &mut rng,
        );
    }
    let mut sum = radiated(0.0, 0.0, 0.0);
    while let Some(photon) = bank.pop_particle() {
        let energy = photon.energy / 1e6;
        sum.photons += 1.0;
        sum.energy += energy;
        sum.hard += f64::from(u8::from(energy > electron.hard_from));
    }
    let n = N as f64;
    radiated(sum.photons / n, sum.energy / n, sum.hard / n)
}

#[test]
fn the_error_is_what_the_method_page_says() {
    for (name, density, mass, followed) in &FOLLOWED {
        let path = format!("{}/../yamc/tests/{name}.arrow", env!("CARGO_MANIFEST_DIR"));
        let element = read_photon_interaction_from_arrow(Path::new(&path)).unwrap();
        let electrons = ElementElectrons {
            atom_density: density * 0.602_214_076 / mass,
            atomic_number: element.atomic_number,
            n_electrons: &element.n_electrons,
            ionization_energy: &element.ionization_energy,
            mean_excitation_energy: element.mean_excitation_energy,
        };
        let material = Bremsstrahlung::new(
            &element.ttb_electron_energy,
            &element.ttb_photon_energy,
            &[RadiatingElement {
                electrons,
                spectrum: &element.dcs,
            }],
        );
        for (electron, followed) in ELECTRONS.iter().zip(followed) {
            let ours = thick_target(&material, electron);
            let photons = ours.photons / followed.photons;
            let energy = ours.energy / followed.energy;
            let hard = ours.hard / followed.hard;
            let case = format!(
                "{name}, {} MeV: {photons:.3} of the photons, {energy:.3} of the energy, \
                 {hard:.3} of the hard photons",
                electron.energy
            );
            println!("{case}");
            assert!((0.97..1.03).contains(&photons), "{case}");
            assert!((0.92..1.02).contains(&energy), "{case}");
            assert!((0.70..1.05).contains(&hard), "{case}");
        }
    }
}
