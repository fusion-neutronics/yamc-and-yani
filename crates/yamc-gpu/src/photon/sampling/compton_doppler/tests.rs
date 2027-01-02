//! Scatters off bound electrons on the GPU against the CPU's.

#![cfg(not(target_os = "macos"))]

use std::path::Path;
use std::sync::Arc;

use rand::SeedableRng;
use yamc_element::photon::{PhotonInteraction, MASS_ELECTRON_EV};
use yamc_element::photon_arrow::read_photon_interaction_from_arrow;

use super::run_scatter_off_bound;
use crate::photon::xs::compton_electrons::NO_VACANCY;
use crate::{GpuComptonElectrons, GpuContext, GpuInitError};

const N: usize = 200_000;

fn context() -> Option<GpuContext> {
    match GpuContext::new() {
        Ok(context) => Some(context),
        Err(GpuInitError::NoF64Adapter) => {
            println!("no Vulkan f64 adapter -- skipping");
            None
        }
    }
}

fn element(name: &str) -> Arc<PhotonInteraction> {
    let dir = format!("../yamc/tests/{name}.arrow");
    Arc::new(read_photon_interaction_from_arrow(Path::new(&dir)).expect("photon fixture"))
}

fn seeds() -> Vec<u32> {
    (0..N as u32)
        .map(|i| i.wrapping_mul(2_654_435_761).wrapping_add(13))
        .collect()
}

/// The photons' energies and the shells that lost the electron are spread as the CPU's,
/// from photons that can hardly free the inner electrons to ones that hit them hard.
#[test]
fn gpu_scatters_are_spread_as_the_cpus() {
    let Some(ctx) = context() else { return };
    let (fe, w) = (element("Fe"), element("W"));
    let material = |elements: &[&Arc<PhotonInteraction>]| {
        elements
            .iter()
            .map(|e| (e.name.clone(), Arc::clone(e), 1.0))
            .collect::<Vec<_>>()
    };
    // Tungsten is there twice, with one copy of its points.
    let electrons = GpuComptonElectrons::new(&[material(&[&fe, &w]), material(&[&w])]);
    assert_eq!(electrons.range[2..4], electrons.range[4..6]);
    assert_eq!(
        electrons.momentum.len(),
        fe.compton.points().len() + w.compton.points().len()
    );

    let cases = [(8.0e3, 0.3), (5.0e4, -0.8), (1.5e5, 0.7), (3.0e6, -0.2)];
    for (place, on_cpu) in [(0, &fe), (2, &w)] {
        for (energy, mu) in cases {
            let (samples, vacancies) =
                run_scatter_off_bound(&ctx, &seeds(), energy, mu, place, &electrons);
            let mut rng = rand::rngs::StdRng::seed_from_u64(0xD0FF);
            let cpu: Vec<_> = (0..N)
                .map(|_| on_cpu.compton.scatter(energy, mu, &mut rng))
                .collect();

            // The electron gets the energy left after its shell's binding, and the
            // photon's lost momentum along and across the incident direction.
            for (&[left, electron, electron_mu], &vacancy) in samples.iter().zip(&vacancies) {
                let bound_by = energy - left - electron;
                let from = Some(vacancy)
                    .filter(|&v| v != NO_VACANCY)
                    .map(|v| v as usize);
                assert!(
                    on_cpu.compton.shells().iter().any(|s| {
                        s.vacancy == from && (s.binding_energy - bound_by).abs() < 1e-9 * energy
                    }),
                    "{} {energy} eV, mu {mu}: no shell {from:?} binds by {bound_by} eV",
                    on_cpu.name
                );
                let (along, across) = (energy - left * mu, left * (1.0 - mu * mu).sqrt());
                assert!((electron_mu - along / along.hypot(across)).abs() < 1e-12);
            }

            // Of two samples of N, each share differs by less than this.
            let agree = |gpu: usize, cpu: usize, what: &str| {
                let p = (gpu + cpu) as f64 / (2 * N) as f64;
                let sigma = (2.0 * p * (1.0 - p) / N as f64).sqrt().max(2.0 / N as f64);
                let apart = (gpu as f64 - cpu as f64) / N as f64;
                assert!(
                    apart.abs() < 4.8 * sigma,
                    "{} {energy} eV, mu {mu}, {what}: {gpu} on the GPU, {cpu} on the CPU",
                    on_cpu.name
                );
            };
            let mut energies: Vec<f64> = cpu.iter().map(|(left, _)| *left).collect();
            energies.sort_by(f64::total_cmp);
            for part in [1, 10, 50, 200, 400, 600, 800, 950, 990, 999] {
                let edge = energies[N * part / 1000];
                let gpu = samples.iter().filter(|s| s[0] < edge).count();
                let cpu = energies.iter().filter(|&&e| e < edge).count();
                agree(gpu, cpu, &format!("below {edge} eV"));
            }
            for shell in 0..on_cpu.shells.len() {
                let gpu = vacancies.iter().filter(|&&v| v as usize == shell).count();
                let from_shell = |s: &yamc_element::compton::ComptonShell| s.vacancy == Some(shell);
                let cpu = cpu
                    .iter()
                    .filter(|(_, s)| s.as_ref().is_some_and(from_shell));
                agree(gpu, cpu.count(), &format!("shell {shell}"));
            }
        }
    }
}

/// An electron out of reach, and one of an element without profiles, is at rest.
#[test]
fn gpu_electrons_without_profiles_are_at_rest() {
    let Some(ctx) = context() else { return };
    let mut bare = (*element("Fe")).clone();
    bare.compton = Default::default();
    let materials = [vec![
        ("bare".to_string(), Arc::new(bare), 1.0),
        ("Fe".to_string(), element("Fe"), 1.0),
    ]];
    let electrons = GpuComptonElectrons::new(&materials);
    assert_eq!(electrons.range[1], 0);
    for (place, energy) in [(0, 1.0e6), (1, 0.5)] {
        let mu = -0.4;
        let (samples, vacancies) =
            run_scatter_off_bound(&ctx, &seeds()[..1000], energy, mu, place, &electrons);
        let left = energy / (1.0 + energy / MASS_ELECTRON_EV * (1.0 - mu));
        for ([photon, electron, _], vacancy) in samples.into_iter().zip(vacancies) {
            assert!((photon / left - 1.0).abs() < 1e-14, "{photon}, not {left}");
            assert!((electron - (energy - left)).abs() < 1e-12 * energy);
            assert_eq!(vacancy, NO_VACANCY);
        }
    }
}
