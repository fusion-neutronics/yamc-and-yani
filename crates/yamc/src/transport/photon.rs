//! Photon collision physics: coherent/Compton/photoelectric/pair-production
//! channels, TTB photon banking, and fluorescence/Auger collection.

use super::*;
use crate::transport::scatter_aim::{ScatterAim, Toward};

/// What one photon collision did, for the tallies.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PhotonCollision {
    /// The sampled reaction's MT number.
    pub mt: i32,
    /// The energy \[eV\] of every secondary photon banked: fluorescence,
    /// annihilation and thick-target bremsstrahlung (for the analog heating).
    pub banked: f64,
    /// The part of `banked` that is thick-target bremsstrahlung from the
    /// collision's electrons and positrons.
    pub bremsstrahlung: f64,
    /// The atomic number of the element hit (0 when none was), for the
    /// collision's track event.
    pub atomic_number: u32,
    /// What an aimed scatter (see [`ScatterAim`]) multiplied the weight
    /// by, 1 otherwise. The collision's scores of its outcome (heating)
    /// take it too.
    pub weight_factor: f64,
    /// Whether an aimed scatter kept its outcome for its streaming
    /// importance: the photon is not rouletted until its next collision.
    pub streams: bool,
}

impl PhotonCollision {
    fn new(mt: i32, banked: f64, bremsstrahlung: BankedBremsstrahlung) -> Self {
        Self {
            mt,
            banked,
            bremsstrahlung: bremsstrahlung.0,
            atomic_number: 0,
            weight_factor: 1.0,
            streams: false,
        }
    }
}

/// The thick-target bremsstrahlung energy a collision has banked so far.
#[derive(Clone, Copy, Debug, Default)]
struct BankedBremsstrahlung(f64);

impl BankedBremsstrahlung {
    /// Count `energy` banked as bremsstrahlung, and pass it on.
    fn add(&mut self, energy: f64) -> f64 {
        self.0 += energy;
        energy
    }
}

/// Handle a photon collision: sample reaction type and process the interaction.
///
/// Samples from coherent, incoherent (Compton), photoelectric, and pair production channels.
/// Updates particle state (energy, direction, alive) and banks secondary
/// photons from atomic relaxation and pair production annihilation.
///
/// Returns the sampled MT and the energy of the photons banked (see
/// [`PhotonCollision`]). With `aim`, a coherent or incoherent scatter is
/// aimed (see [`ScatterAim`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_photon_collision<R: rand::Rng + ?Sized>(
    particle: &mut yamc_particle::particle::Particle,
    material: &Material,
    macro_xs: &MacroPhotonXS,
    photon_xs: &PhotonXsCache,
    particle_bank: &mut ParticleBank,
    photon_cutoff: f64,
    aim: Option<&ScatterAim>,
    rng: &mut R,
) -> PhotonCollision {
    // Sample which element the photon interacts with, then collide with it.
    let (element, micro_xs) = material.sample_element(macro_xs.total, photon_xs, rng);
    let collision = collide_with_element(
        particle,
        material,
        element,
        micro_xs,
        photon_cutoff,
        particle_bank,
        aim,
        rng,
    );
    PhotonCollision {
        atomic_number: element.atomic_number,
        ..collision
    }
}

/// The collision of `particle` with `element` of `material`: sample the
/// reaction from the element's micro XS at the particle's energy
/// (`micro_xs`) and run it.
#[allow(clippy::too_many_arguments)]
fn collide_with_element<R: rand::Rng + ?Sized>(
    particle: &mut yamc_particle::particle::Particle,
    material: &Material,
    element: &PhotonInteraction,
    micro_xs: &ElementMicroXS,
    photon_cutoff: f64,
    particle_bank: &mut ParticleBank,
    aim: Option<&ScatterAim>,
    rng: &mut R,
) -> PhotonCollision {
    let alpha = particle.energy / MASS_ELECTRON_EV;

    // Sample the reaction channel via cumulative comparison against the
    // total micro XS, then dispatch to the per-channel handler. Each
    // handler returns its `PhotonCollision`. The RNG draw order
    // here AND inside the handlers is load-bearing for reproducibility,
    // so the handlers are invoked exactly where their branch used to run.
    let cutoff = rng.random::<f64>() * micro_xs.total;
    let mut prob = 0.0;

    prob += micro_xs.coherent;
    if prob > cutoff {
        return photon_coherent_scatter(particle, element, alpha, aim, rng);
    }

    prob += micro_xs.incoherent;
    if prob > cutoff {
        return photon_compton_scatter(
            particle,
            material,
            element,
            alpha,
            photon_cutoff,
            particle_bank,
            aim,
            rng,
        );
    }

    prob += micro_xs.photoelectric;
    if prob > cutoff {
        return photon_photoelectric(
            particle,
            material,
            element,
            micro_xs,
            photon_cutoff,
            particle_bank,
            rng,
        );
    }

    prob += micro_xs.pair_production;
    if prob > cutoff {
        return photon_pair_production(
            particle,
            material,
            element,
            alpha,
            photon_cutoff,
            particle_bank,
            rng,
        );
    }

    // Should not reach here.
    PhotonCollision::new(0, 0.0, BankedBremsstrahlung::default())
}

/// Bank one charged particle's thick-target bremsstrahlung (TTB) photons
/// into `particle_bank`, returning the total banked photon energy \[eV\].
///
/// No-op (returns `0.0`, draws no random numbers) when the material has no
/// TTB data or the electron/positron energy is at or below `photon_cutoff`
/// -- the same guard the inline call sites used, so callers can invoke it
/// unconditionally without changing behaviour or the RNG stream.
#[allow(clippy::too_many_arguments)]
fn bank_ttb_photons<R: rand::Rng + ?Sized>(
    material: &Material,
    energy: f64,
    is_positron: bool,
    position: [f64; 3],
    direction: [f64; 3],
    weight: f64,
    photon_cutoff: f64,
    particle_bank: &mut ParticleBank,
    rng: &mut R,
) -> f64 {
    if let Some(ref ttb_data) = material.ttb
        && energy > photon_cutoff
    {
        return yamc_physics::photon::bremsstrahlung::thick_target_bremsstrahlung(
            energy,
            is_positron,
            ttb_data,
            position,
            direction,
            weight,
            photon_cutoff,
            particle_bank,
            rng,
        );
    }
    0.0
}

/// Process an atomic-relaxation cascade's secondaries: bank fluorescent
/// photons at or above `photon_cutoff` (accumulating their energy) and
/// collect Auger electrons (energy + direction) for downstream TTB into
/// `auger_electrons`, which is cleared first and owned by the caller so the
/// list (inline, about 520 bytes) is not copied out on return. Returns the
/// banked photon energy. Draws no random numbers. `count_fluorescence_diag`
/// gates the photoelectric fluorescence diagnostics counters (Compton passes
/// `false`).
pub(super) fn bank_fluorescence_collect_auger(
    secondaries: &[(f64, [f64; 3], bool)],
    particle: &yamc_particle::particle::Particle,
    photon_cutoff: f64,
    particle_bank: &mut ParticleBank,
    count_fluorescence_diag: bool,
    auger_electrons: &mut yamc_element::photon::AugerElectrons,
) -> f64 {
    let _ = count_fluorescence_diag; // read only under `debug_diagnostics`
    let mut banked = 0.0;
    auger_electrons.clear();
    for &(energy, direction, is_photon) in secondaries {
        if is_photon && energy >= photon_cutoff {
            // Only bank fluorescent photons above the energy cutoff
            let mut secondary =
                yamc_particle::particle::Particle::new(particle.position, direction, energy);
            secondary.particle_type = ParticleType::Photon;
            secondary.weight = particle.weight;
            secondary.alive = true;
            banked += energy;
            particle_bank.bank_secondary(secondary);
            #[cfg(feature = "debug_diagnostics")]
            if count_fluorescence_diag {
                photon_diag::FLUORESCENCE_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if (5000.0..10000.0).contains(&energy) {
                    photon_diag::FLUORESCENCE_5_10
                        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                }
            }
        } else if !is_photon && energy > 0.0 {
            // Auger electron: deposits locally (minus TTB below)
            auger_electrons.push((energy, direction));
        }
    }
    banked
}

/// Coherent (Rayleigh) scattering: rotate the photon direction; no energy
/// change and no secondary photons. Returns `(502, 0.0)`.
fn photon_coherent_scatter<R: rand::Rng + ?Sized>(
    particle: &mut yamc_particle::particle::Particle,
    element: &PhotonInteraction,
    alpha: f64,
    aim: Option<&ScatterAim>,
    rng: &mut R,
) -> PhotonCollision {
    let mut collision = PhotonCollision::new(502, 0.0, BankedBremsstrahlung::default()); // COHERENT
    let (mu, phi) = match aim {
        Some(aim) => {
            let energy = particle.energy;
            // The coherent density is sharply forward at high energy: a draw
            // toward a target's box seldom lands in the peak, so the
            // outcomes are weighed by the balance heuristic, which keeps one
            // that does from carrying a large share.
            let trial_density = |mu: f64| (element.rayleigh_density(alpha, mu), energy);
            let aimed = aim.resample(
                particle,
                0.0,
                rng,
                |rng| (element.rayleigh_scatter(alpha, rng), energy, 1),
                Some(&Toward {
                    trial_density: &trial_density,
                    balanced: true,
                }),
            );
            particle.weight *= aimed.factor;
            collision.weight_factor = aimed.factor;
            collision.streams = aimed.streams;
            (aimed.mu, aimed.phi)
        }
        None => {
            let mu = element.rayleigh_scatter(alpha, rng);
            (mu, rng.random_range(0.0..std::f64::consts::TAU))
        }
    };
    particle.direction = rotate_direction_fast(
        particle.direction[0],
        particle.direction[1],
        particle.direction[2],
        mu,
        phi,
    );
    collision
}

/// Incoherent (Compton) scattering: scatter the photon, bank the
/// relaxation cascade, and convert the Compton + Auger electron energy to
/// TTB photons. Returns `(504, banked_photon_energy)`.
#[allow(clippy::too_many_arguments)]
fn photon_compton_scatter<R: rand::Rng + ?Sized>(
    particle: &mut yamc_particle::particle::Particle,
    material: &Material,
    element: &PhotonInteraction,
    alpha: f64,
    photon_cutoff: f64,
    particle_bank: &mut ParticleBank,
    aim: Option<&ScatterAim>,
    rng: &mut R,
) -> PhotonCollision {
    let mut bank_second_photon_energy = 0.0;
    let mut bremsstrahlung = BankedBremsstrahlung::default();
    // An aimed scatter keeps one of several (cosine, azimuth) draws, from
    // the physical sampler and toward the targets, then draws the Doppler
    // shift for the cosine kept, as the physical sampler does; the photon
    // heads at azimuth + pi. The weight takes the factor before any
    // secondary is banked, so they carry it too.
    let mut weight_factor = 1.0;
    let mut streams = false;
    let (alpha_out, mu, i_shell, aimed_phi) = match aim {
        Some(aim) => {
            let trial_density = |mu: f64| {
                (
                    element.compton_trial_density(alpha, mu),
                    alpha / (1.0 + alpha * (1.0 - mu)) * MASS_ELECTRON_EV,
                )
            };
            let aimed = aim.resample(
                particle,
                std::f64::consts::PI,
                rng,
                |rng| {
                    let (alpha_out, mu, trials) = element.compton_angle_counted(alpha, rng);
                    (mu, alpha_out * MASS_ELECTRON_EV, trials)
                },
                Some(&Toward {
                    trial_density: &trial_density,
                    balanced: false,
                }),
            );
            particle.weight *= aimed.factor;
            weight_factor = aimed.factor;
            streams = aimed.streams;
            let (alpha_out, i_shell) = if element.electron_pdf.is_empty() {
                (aimed.energy / MASS_ELECTRON_EV, -1)
            } else {
                let (e_out, i_shell) = element.compton_doppler(alpha, aimed.mu, rng);
                (e_out / MASS_ELECTRON_EV, i_shell)
            };
            (alpha_out, aimed.mu, i_shell, Some(aimed.phi))
        }
        None => {
            let (alpha_out, mu, i_shell) = element.compton_scatter(alpha, true, rng);
            (alpha_out, mu, i_shell, None)
        }
    };

    let e_out = alpha_out * MASS_ELECTRON_EV;

    // Compton electron kinetic energy = E_in - E_out - E_binding
    let binding_energy = if i_shell >= 0 {
        element.binding_energy[i_shell as usize]
    } else {
        0.0
    };
    let electron_energy = (particle.energy - e_out - binding_energy).max(0.0);

    // Sample azimuthal angle
    let phi: f64 = match aimed_phi {
        Some(phi) => phi,
        None => rng.random_range(0.0..std::f64::consts::TAU),
    };

    // Compute Compton electron direction from kinematics BEFORE rotating the
    // photon. Relativistic energy-momentum conservation gives:
    //   mu_electron = (alpha - alpha_out * mu) / sqrt(alpha^2 + alpha_out^2
    //                 - 2*alpha*alpha_out*mu)
    let electron_direction = {
        let denom = (alpha * alpha + alpha_out * alpha_out - 2.0 * alpha * alpha_out * mu)
            .max(0.0)
            .sqrt();
        let mu_electron = if denom > 0.0 {
            ((alpha - alpha_out * mu) / denom).clamp(-1.0, 1.0)
        } else {
            1.0
        };
        rotate_direction_fast(
            particle.direction[0],
            particle.direction[1],
            particle.direction[2],
            mu_electron,
            phi,
        )
    };

    // Rotate photon direction (phi+PI offset ensures photon/electron momentum conservation)
    particle.direction = rotate_direction_fast(
        particle.direction[0],
        particle.direction[1],
        particle.direction[2],
        mu,
        phi + std::f64::consts::PI,
    );
    particle.energy = e_out;

    // The Compton electron deposits its kinetic energy locally (minus the
    // TTB-radiated photons banked below), so it is NOT counted here.

    // Atomic relaxation for the Compton-ionized shell. The ionized Compton (n, l)
    // shell maps to one or two relaxation (n, l, j) subshells; sample which one
    // took the vacancy, weighted by occupancy (the j-split branching).
    if i_shell >= 0 {
        let targets = element
            .compton_relax_map
            .get(i_shell as usize)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if !targets.is_empty() {
            let i_relax = if targets.len() == 1 {
                targets[0].shell_index
            } else {
                let r: f64 = rng.random();
                let mut acc = 0.0;
                let mut chosen = targets[targets.len() - 1].shell_index;
                for t in targets {
                    acc += t.weight;
                    if r < acc {
                        chosen = t.shell_index;
                        break;
                    }
                }
                chosen
            };
            let mut secondaries = yamc_element::photon::RelaxationProducts::new();
            element.atomic_relaxation(
                i_relax,
                particle.energy + binding_energy,
                photon_cutoff,
                &mut secondaries,
                rng,
            );
            let mut auger_electrons = yamc_element::photon::AugerElectrons::new();
            let banked = bank_fluorescence_collect_auger(
                &secondaries,
                particle,
                photon_cutoff,
                particle_bank,
                false,
                &mut auger_electrons,
            );
            bank_second_photon_energy += banked;
            // TTB for Auger electrons: each uses its own isotropic direction.
            for (auger_e, auger_dir) in &auger_electrons {
                bank_second_photon_energy += bremsstrahlung.add(bank_ttb_photons(
                    material,
                    *auger_e,
                    false, // electron
                    particle.position,
                    *auger_dir,
                    particle.weight,
                    photon_cutoff,
                    particle_bank,
                    rng,
                ));
            }
        }
    }

    // TTB for the Compton electron: photons inherit the electron's
    // kinematically-computed momentum direction, not the scattered photon's.
    bank_second_photon_energy += bremsstrahlung.add(bank_ttb_photons(
        material,
        electron_energy,
        false, // electron, not positron
        particle.position,
        electron_direction,
        particle.weight,
        photon_cutoff,
        particle_bank,
        rng,
    ));

    PhotonCollision {
        weight_factor,
        streams,
        ..PhotonCollision::new(504, bank_second_photon_energy, bremsstrahlung) // INCOHERENT
    }
}

/// Photoelectric absorption: sample the subshell + photoelectron, run the
/// relaxation cascade, convert photoelectron + Auger energy to TTB photons,
/// then kill the photon. Returns `(533 + subshell index, banked_photon_energy)`.
#[allow(clippy::too_many_arguments)]
fn photon_photoelectric<R: rand::Rng + ?Sized>(
    particle: &mut yamc_particle::particle::Particle,
    material: &Material,
    element: &PhotonInteraction,
    micro_xs: &ElementMicroXS,
    photon_cutoff: f64,
    particle_bank: &mut ParticleBank,
    rng: &mut R,
) -> PhotonCollision {
    let mut bank_second_photon_energy = 0.0;
    let mut bremsstrahlung = BankedBremsstrahlung::default();

    // Sample which subshell absorbs the photon
    let i_shell = element.sample_photoelectric_subshell(micro_xs, rng);
    #[cfg(feature = "debug_diagnostics")]
    {
        photon_diag::PE_TOTAL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if i_shell == 0 {
            photon_diag::PE_KSHELL.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    // Photoelectron kinetic energy = photon_energy - binding_energy
    let binding_energy = element.shells[i_shell].binding_energy;
    let electron_energy = particle.energy - binding_energy;

    // Sample photoelectron direction from the non-relativistic Sauter
    // distribution about the photon's direction. Shared with the GPU kernel's
    // `#[cube]` copy, which is tested against this one.
    let electron_direction = yamc_physics::photon::photoelectron::sample_photoelectron_direction(
        electron_energy,
        particle.direction,
        rng,
    );

    // The photoelectron deposits its kinetic energy locally (minus the
    // TTB-radiated photons banked below), so it is NOT counted here.

    // Atomic relaxation cascade -- fluorescent photons and Auger electrons.
    let mut secondaries = yamc_element::photon::RelaxationProducts::new();
    element.atomic_relaxation(
        i_shell,
        particle.energy,
        photon_cutoff,
        &mut secondaries,
        rng,
    );
    let mut auger_electrons = yamc_element::photon::AugerElectrons::new();
    let banked = bank_fluorescence_collect_auger(
        &secondaries,
        particle,
        photon_cutoff,
        particle_bank,
        true,
        &mut auger_electrons,
    );
    bank_second_photon_energy += banked;

    // TTB: photoelectron first, then each Auger electron (original order).
    bank_second_photon_energy += bremsstrahlung.add(bank_ttb_photons(
        material,
        electron_energy,
        false, // electron
        particle.position,
        electron_direction,
        particle.weight,
        photon_cutoff,
        particle_bank,
        rng,
    ));
    for (auger_e, auger_dir) in &auger_electrons {
        bank_second_photon_energy += bremsstrahlung.add(bank_ttb_photons(
            material,
            *auger_e,
            false, // electron
            particle.position,
            *auger_dir,
            particle.weight,
            photon_cutoff,
            particle_bank,
            rng,
        ));
    }

    // Photon is absorbed
    particle.alive = false;
    particle.energy = 0.0;
    particle.weight = 0.0;

    // MT for photoelectric = 533 + shell designator index
    PhotonCollision::new(
        533 + element.shells[i_shell].index_subshell,
        bank_second_photon_energy,
        bremsstrahlung,
    )
}

/// The MT a pair production returns.
pub(crate) const PAIR_PRODUCTION_MT: i32 = 515;

/// Pair production: sample the e-/e+ pair, convert their kinetic energy to
/// TTB photons, bank the two 511 keV annihilation photons last, then kill
/// the photon. Returns `(515, banked_photon_energy)`.
fn photon_pair_production<R: rand::Rng + ?Sized>(
    particle: &mut yamc_particle::particle::Particle,
    material: &Material,
    element: &PhotonInteraction,
    alpha: f64,
    photon_cutoff: f64,
    particle_bank: &mut ParticleBank,
    rng: &mut R,
) -> PhotonCollision {
    let mut bank_second_photon_energy = 0.0;
    let mut bremsstrahlung = BankedBremsstrahlung::default();

    // Sample electron and positron energies and angles
    let (e_electron, e_positron, mu_e, mu_p) = element.pair_production(alpha, rng);

    // Compute electron and positron directions by rotating the incident photon
    // direction using the sampled polar angle and a random azimuthal angle
    let electron_direction = rotate_direction_fast(
        particle.direction[0],
        particle.direction[1],
        particle.direction[2],
        mu_e,
        rng.random_range(0.0..std::f64::consts::TAU),
    );
    let positron_direction = rotate_direction_fast(
        particle.direction[0],
        particle.direction[1],
        particle.direction[2],
        mu_p,
        rng.random_range(0.0..std::f64::consts::TAU),
    );

    // The pair's kinetic energy deposits locally (minus the TTB-radiated
    // photons banked below); only the annihilation photons carry energy away.
    bank_second_photon_energy += bremsstrahlung.add(bank_ttb_photons(
        material,
        e_electron,
        false, // electron
        particle.position,
        electron_direction,
        particle.weight,
        photon_cutoff,
        particle_bank,
        rng,
    ));
    bank_second_photon_energy += bremsstrahlung.add(bank_ttb_photons(
        material,
        e_positron,
        true, // positron
        particle.position,
        positron_direction,
        particle.weight,
        photon_cutoff,
        particle_bank,
        rng,
    ));

    // Positron annihilation produces two 511 keV photons back-to-back
    let dir = isotropic_direction(rng);
    let neg_dir = [-dir[0], -dir[1], -dir[2]];

    let mut photon1 =
        yamc_particle::particle::Particle::new(particle.position, dir, MASS_ELECTRON_EV);
    photon1.particle_type = ParticleType::Photon;
    photon1.weight = particle.weight;
    photon1.alive = true;
    bank_second_photon_energy += MASS_ELECTRON_EV;
    particle_bank.bank_secondary(photon1);

    let mut photon2 =
        yamc_particle::particle::Particle::new(particle.position, neg_dir, MASS_ELECTRON_EV);
    photon2.particle_type = ParticleType::Photon;
    photon2.weight = particle.weight;
    photon2.alive = true;
    bank_second_photon_energy += MASS_ELECTRON_EV;
    particle_bank.bank_secondary(photon2);

    // Photon is absorbed
    particle.alive = false;
    particle.energy = 0.0;
    particle.weight = 0.0;

    PhotonCollision::new(
        PAIR_PRODUCTION_MT,
        bank_second_photon_energy,
        bremsstrahlung,
    )
}

#[cfg(test)]
mod tests {
    /// The coherent cosine density an aimed scatter weighs its draws by
    /// matches the cosines `rayleigh_scatter` draws, on even bins in the
    /// cosine and on bins in log(1 - mu) for the forward peak.
    #[test]
    fn rayleigh_density_matches_the_sampler() {
        use rand::SeedableRng;
        let mut checked = 0;
        for name in ["W", "Fe"] {
            let path = format!("tests/{name}.arrow");
            if !std::path::Path::new(&path).exists() {
                eprintln!("Skipping: {path} not found");
                continue;
            }
            let element = yamc_element::photon_arrow::read_photon_interaction_from_arrow(
                std::path::Path::new(&path),
            )
            .unwrap();
            for alpha in [0.01, 0.1, 0.5, 2.5] {
                const BINS: usize = 20;
                let even = |mu: f64| (((mu + 1.0) / 2.0 * BINS as f64) as usize).min(BINS - 1);
                let (lo, hi) = (-9.0f64, 2.0f64.log10());
                let logged = |mu: f64| {
                    let v = (1.0 - mu).max(1e-300).log10().clamp(lo, hi);
                    (((v - lo) / (hi - lo) * BINS as f64) as usize).min(BINS - 1)
                };
                // Expected bin probabilities, integrated finely in log(1 - mu).
                let (mut want_even, mut want_log) = ([0.0f64; BINS], [0.0f64; BINS]);
                let fine = 400_000;
                let h = (hi - lo) / fine as f64;
                let mut total = 0.0;
                for i in 0..fine {
                    let v = lo + (i as f64 + 0.5) * h;
                    let w = 10f64.powf(v);
                    let mu = 1.0 - w;
                    let p = element.rayleigh_density(alpha, mu) * w * std::f64::consts::LN_10 * h;
                    total += p;
                    want_even[even(mu)] += p;
                    want_log[logged(mu)] += p;
                }
                assert!(
                    (total - 1.0).abs() < 2e-3,
                    "{name} at alpha {alpha}: density integrates to {total}"
                );
                let n = 400_000;
                let mut rng = rand::rngs::StdRng::seed_from_u64(17);
                let (mut got_even, mut got_log) = ([0usize; BINS], [0usize; BINS]);
                for _ in 0..n {
                    let mu = element.rayleigh_scatter(alpha, &mut rng);
                    got_even[even(mu)] += 1;
                    got_log[logged(mu)] += 1;
                }
                for (kind, want, got) in [("even", want_even, got_even), ("log", want_log, got_log)]
                {
                    for b in 0..BINS {
                        let p = want[b];
                        let sd = (n as f64 * p * (1.0 - p)).sqrt().max(1.0);
                        let z = (got[b] as f64 - n as f64 * p) / sd;
                        assert!(
                            z.abs() < 5.0,
                            "{name} at alpha {alpha}, {kind} bin {b}: {} drawn against {:.1} (z {z:.1})",
                            got[b],
                            n as f64 * p
                        );
                    }
                }
            }
            checked += 1;
        }
        assert!(checked > 0, "no photon test data found");
    }
}
