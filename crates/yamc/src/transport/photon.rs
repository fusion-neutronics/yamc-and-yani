//! What happens when a photon collides: the reaction it has, what that leaves
//! behind, and the photons that come of it.
//!
//! A reaction says only what it leaves behind, as an [`Aftermath`]: the photon that
//! flies on, the electrons and positrons it set moving, and the shell it took an
//! electron from. [`Secondaries`] follows those to their end, in the same way for
//! every reaction.

use super::*;
use crate::transport::scatter_aim::{Aimed, ScatterAim, Toward};
use std::f64::consts::TAU;
use yamc_element::photon::RelaxationProducts;
use yamc_particle::particle::Particle;
use yamc_physics::photon::bremsstrahlung::thick_target_bremsstrahlung;
use yamc_physics::photon::photoelectron::sample_photoelectron_direction;

/// The MT numbers of the reactions. Photoelectric absorption has one for each shell:
/// this plus the number of the shell.
const COHERENT_MT: i32 = 502;
const INCOHERENT_MT: i32 = 504;
const PHOTOELECTRIC_MT: i32 = 533;
pub(crate) const PAIR_PRODUCTION_MT: i32 = 515;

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
    /// The atomic number of the element hit, for the collision's track event.
    pub atomic_number: u32,
    /// What an aimed scatter (see [`ScatterAim`]) multiplied the weight
    /// by, 1 otherwise. The collision's scores of its outcome (heating)
    /// take it too.
    pub weight_factor: f64,
    /// Whether an aimed scatter kept its outcome for its streaming
    /// importance: the photon is not rouletted until its next collision.
    pub streams: bool,
}

/// What a photon can do to an atom.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Reaction {
    Coherent,
    Incoherent,
    Photoelectric,
    PairProduction,
}

impl Reaction {
    /// One of them, by its part in the cross section of the atom.
    fn sample<R: rand::Rng + ?Sized>(xs: &ElementMicroXS, rng: &mut R) -> Self {
        let parts = [
            (Self::Coherent, xs.coherent),
            (Self::Incoherent, xs.incoherent),
            (Self::Photoelectric, xs.photoelectric),
            (Self::PairProduction, xs.pair_production),
        ];
        let mut left = rng.random::<f64>() * xs.total;
        let drawn = parts.into_iter().find(|&(_, part)| {
            left -= part;
            left < 0.0
        });
        // Rounding can leave a draw past the end of them all. It goes to the one that
        // is open at every energy.
        drawn.map_or(Self::Photoelectric, |(reaction, _)| reaction)
    }
}

/// An electron or positron that a collision set moving.
#[derive(Clone, Copy, Debug)]
struct Charged {
    /// Its kinetic energy \[eV\].
    energy: f64,
    direction: [f64; 3],
    is_positron: bool,
}

/// What a reaction leaves behind.
struct Aftermath {
    mt: i32,
    /// The energy \[eV\] and direction of the photon that flies on, if one does.
    photon: Option<(f64, [f64; 3])>,
    /// The electrons and positrons it set moving.
    charged: [Option<Charged>; 2],
    /// The shell it took an electron from.
    vacancy: Option<usize>,
    /// See [`PhotonCollision::weight_factor`] and [`PhotonCollision::streams`].
    weight_factor: f64,
    streams: bool,
}

/// Collide `particle` with an atom of `material`: change it to the photon that
/// flies on, or end it, and bank the photons the collision makes. With `aim`, a
/// scatter is aimed (see [`ScatterAim`]).
#[allow(clippy::too_many_arguments)]
pub(crate) fn handle_photon_collision<R: rand::Rng + ?Sized>(
    particle: &mut Particle,
    material: &Material,
    macro_xs: &MacroPhotonXS,
    photon_xs: &PhotonXsCache,
    particle_bank: &mut ParticleBank,
    photon_cutoff: f64,
    aim: Option<&ScatterAim>,
    rng: &mut R,
) -> PhotonCollision {
    let (element, xs) = material.sample_element(macro_xs.total, photon_xs, rng);
    let left = match Reaction::sample(xs, rng) {
        Reaction::Coherent => coherent(particle, element, aim, rng),
        Reaction::Incoherent => incoherent(particle, element, aim, rng),
        Reaction::Photoelectric => photoelectric(particle, element, xs, rng),
        Reaction::PairProduction => pair_production(particle, element, rng),
    };

    // The factor of an aimed scatter goes to all that comes of it.
    particle.weight *= left.weight_factor;
    let mut secondaries = Secondaries {
        material,
        photon_cutoff,
        position: particle.position,
        weight: particle.weight,
        bank: particle_bank,
        banked: 0.0,
        bremsstrahlung: 0.0,
    };
    for charged in left.charged.into_iter().flatten() {
        secondaries.stop(charged, rng);
    }
    if let Some(shell) = left.vacancy {
        secondaries.relax(element, shell, particle.energy, rng);
    }
    let (banked, bremsstrahlung) = (secondaries.banked, secondaries.bremsstrahlung);

    if let Some((energy, direction)) = left.photon {
        particle.energy = energy;
        particle.direction = direction;
    } else {
        particle.alive = false;
        particle.energy = 0.0;
        particle.weight = 0.0;
    }
    PhotonCollision {
        mt: left.mt,
        banked,
        bremsstrahlung,
        atomic_number: element.atomic_number,
        weight_factor: left.weight_factor,
        streams: left.streams,
    }
}

/// The angle a photon scatters through and the energy it then has. `draw` gives the
/// cosine, the energy and how many trials that took. An aimed scatter keeps one of
/// several of those, and of directions drawn `toward` the targets.
fn scatter<R: rand::Rng + ?Sized>(
    photon: &Particle,
    aim: Option<&ScatterAim>,
    toward: &Toward,
    rng: &mut R,
    mut draw: impl FnMut(&mut R) -> (f64, f64, u32),
) -> Aimed {
    if let Some(aim) = aim {
        return aim.resample(photon, rng, draw, Some(toward));
    }
    let (mu, energy, _) = draw(rng);
    Aimed {
        mu,
        phi: rng.random_range(0.0..TAU),
        energy,
        factor: 1.0,
        streams: false,
        streams_back: false,
    }
}

/// `direction` turned by the angle of cosine `mu`, at the azimuth `phi` about it.
fn turned(direction: [f64; 3], mu: f64, phi: f64) -> [f64; 3] {
    let [x, y, z] = direction;
    rotate_direction_fast(x, y, z, mu, phi)
}

/// Coherent (Rayleigh) scattering off the atom as a whole: the photon keeps its energy.
fn coherent<R: rand::Rng + ?Sized>(
    photon: &Particle,
    element: &PhotonInteraction,
    aim: Option<&ScatterAim>,
    rng: &mut R,
) -> Aftermath {
    let energy = photon.energy;
    let alpha = energy / MASS_ELECTRON_EV;
    // The coherent density is sharply forward at high energy: a draw toward a
    // target's box seldom lands in the peak, so the outcomes are weighed by the
    // balance heuristic, which keeps one that does from carrying a large share.
    let toward = Toward {
        trial_density: &|mu| (element.rayleigh_density(alpha, mu), energy),
        balanced: true,
    };
    let kept = scatter(photon, aim, &toward, rng, |rng| {
        (element.rayleigh_scatter(alpha, rng), energy, 1)
    });
    Aftermath {
        mt: COHERENT_MT,
        photon: Some((energy, turned(photon.direction, kept.mu, kept.phi))),
        charged: [None; 2],
        vacancy: None,
        weight_factor: kept.factor,
        streams: kept.streams,
    }
}

/// Incoherent (Compton) scattering off one electron. It leaves its shell with the
/// momentum the photon lost, and with the energy, less what bound it.
fn incoherent<R: rand::Rng + ?Sized>(
    photon: &Particle,
    element: &PhotonInteraction,
    aim: Option<&ScatterAim>,
    rng: &mut R,
) -> Aftermath {
    let alpha = photon.energy / MASS_ELECTRON_EV;
    let toward = Toward {
        trial_density: &|mu| {
            (
                element.compton_trial_density(alpha, mu),
                photon.energy / (1.0 + alpha * (1.0 - mu)),
            )
        },
        balanced: false,
    };
    let kept = scatter(photon, aim, &toward, rng, |rng| {
        let (alpha_out, mu, trials) = element.compton_angle(alpha, rng);
        (mu, alpha_out * MASS_ELECTRON_EV, trials)
    });
    // That is off an electron at rest. The motion of a bound one shifts the energy, for
    // the angle kept.
    let (mut energy, mut binding, mut vacancy) = (kept.energy, 0.0, None);
    if !element.electron_pdf.is_empty() {
        let (shifted, shell) = element.compton_doppler(alpha, kept.mu, rng);
        energy = shifted;
        if let Ok(shell) = usize::try_from(shell) {
            binding = element.binding_energy[shell];
            vacancy = element.compton_vacancy(shell, rng);
        }
    }
    let direction = turned(photon.direction, kept.mu, kept.phi);
    let electron = Charged {
        energy: (photon.energy - energy - binding).max(0.0),
        direction: along_the_loss(photon, energy, direction),
        is_positron: false,
    };
    Aftermath {
        mt: INCOHERENT_MT,
        photon: Some((energy, direction)),
        charged: [Some(electron), None],
        vacancy,
        weight_factor: kept.factor,
        streams: kept.streams,
    }
}

/// The direction of the momentum `photon` loses when it goes on with `energy` along
/// `direction`. A photon that loses none gives its own.
fn along_the_loss(photon: &Particle, energy: f64, direction: [f64; 3]) -> [f64; 3] {
    let lost = [0, 1, 2].map(|i| photon.energy * photon.direction[i] - energy * direction[i]);
    let length = lost.iter().map(|x| x * x).sum::<f64>().sqrt();
    if length > 0.0 {
        lost.map(|x| x / length)
    } else {
        photon.direction
    }
}

/// Photoelectric absorption by one shell, whose electron leaves with the energy, less
/// what bound it.
fn photoelectric<R: rand::Rng + ?Sized>(
    photon: &Particle,
    element: &PhotonInteraction,
    xs: &ElementMicroXS,
    rng: &mut R,
) -> Aftermath {
    let absorbs = element.sample_photoelectric_subshell(xs, rng);
    #[cfg(feature = "debug_diagnostics")]
    {
        use std::sync::atomic::Ordering::Relaxed;
        photon_diag::PE_TOTAL.fetch_add(1, Relaxed);
        photon_diag::PE_KSHELL.fetch_add(u64::from(absorbs == 0), Relaxed);
    }
    let shell = &element.shells[absorbs];
    let energy = photon.energy - shell.binding_energy;
    let electron = Charged {
        energy,
        direction: sample_photoelectron_direction(energy, photon.direction, rng),
        is_positron: false,
    };
    Aftermath {
        mt: PHOTOELECTRIC_MT + shell.index_subshell,
        photon: None,
        charged: [Some(electron), None],
        vacancy: Some(absorbs),
        weight_factor: 1.0,
        streams: false,
    }
}

/// Pair production: the photon becomes an electron and a positron.
fn pair_production<R: rand::Rng + ?Sized>(
    photon: &Particle,
    element: &PhotonInteraction,
    rng: &mut R,
) -> Aftermath {
    let alpha = photon.energy / MASS_ELECTRON_EV;
    let (electron, positron, electron_mu, positron_mu) = element.pair_production(alpha, rng);
    let mut leaves = |energy, mu, is_positron| {
        Some(Charged {
            energy,
            direction: turned(photon.direction, mu, rng.random_range(0.0..TAU)),
            is_positron,
        })
    };
    Aftermath {
        mt: PAIR_PRODUCTION_MT,
        photon: None,
        // The positron last, so that its annihilation photons are the last banked.
        charged: [
            leaves(electron, electron_mu, false),
            leaves(positron, positron_mu, true),
        ],
        vacancy: None,
        weight_factor: 1.0,
        streams: false,
    }
}

/// The photons a collision makes besides the one that flies on, as they are banked.
///
/// Electrons and positrons are not transported. Each gives its energy to the material
/// where it was set moving, but for the photons it makes as it stops.
struct Secondaries<'a> {
    material: &'a Material,
    photon_cutoff: f64,
    /// Where they start, and with what weight.
    position: [f64; 3],
    weight: f64,
    bank: &'a mut ParticleBank,
    /// The energy \[eV\] of all of them, and of the bremsstrahlung among them.
    banked: f64,
    bremsstrahlung: f64,
}

impl Secondaries<'_> {
    fn emit(&mut self, energy: f64, direction: [f64; 3]) {
        let mut photon = Particle::new(self.position, direction, energy);
        photon.particle_type = ParticleType::Photon;
        photon.weight = self.weight;
        self.bank.bank_secondary(photon);
        self.banked += energy;
    }

    /// Stop an electron or positron. It makes its bremsstrahlung on the way, and a
    /// positron then annihilates into two photons, back to back.
    fn stop<R: rand::Rng + ?Sized>(&mut self, charged: Charged, rng: &mut R) {
        if let Some(tables) = &self.material.ttb
            && charged.energy > self.photon_cutoff
        {
            let radiated = thick_target_bremsstrahlung(
                charged.energy,
                charged.is_positron,
                tables,
                self.position,
                charged.direction,
                self.weight,
                self.photon_cutoff,
                self.bank,
                rng,
            );
            self.banked += radiated;
            self.bremsstrahlung += radiated;
        }
        if charged.is_positron {
            let direction = isotropic_direction(rng);
            self.emit(MASS_ELECTRON_EV, direction);
            self.emit(MASS_ELECTRON_EV, direction.map(|x| -x));
        }
    }

    /// Fill the vacancy a photon of `energy` eV left in `shell`, and those that opens:
    /// bank the fluorescence and stop the Auger electrons.
    fn relax<R: rand::Rng + ?Sized>(
        &mut self,
        element: &PhotonInteraction,
        shell: usize,
        energy: f64,
        rng: &mut R,
    ) {
        let mut products = RelaxationProducts::new();
        element.atomic_relaxation(shell, energy, self.photon_cutoff, &mut products, rng);
        for &(energy, direction, is_photon) in &products {
            if is_photon {
                self.emit(energy, direction);
                #[cfg(feature = "debug_diagnostics")]
                {
                    use std::sync::atomic::Ordering::Relaxed;
                    let in_band = (5000.0..10000.0).contains(&energy);
                    photon_diag::FLUORESCENCE_TOTAL.fetch_add(1, Relaxed);
                    photon_diag::FLUORESCENCE_5_10.fetch_add(u64::from(in_band), Relaxed);
                }
            } else {
                let electron = Charged {
                    energy,
                    direction,
                    is_positron: false,
                };
                self.stop(electron, rng);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use std::collections::HashMap;

    const CUTOFF: f64 = 1000.0;

    /// A material of one element, ready for photons and their electrons.
    fn material(element: &str, nuclide: &str) -> Material {
        let atoms = HashMap::from([(nuclide.to_string(), 1.0)]);
        let mut material = Material::new(atoms.clone(), "atom", "g/cm3", Some(1.0)).unwrap();
        material.cached_atoms_per_barn_cm = Some(atoms);
        let data = HashMap::from([(element.to_string(), format!("tests/{element}.arrow"))]);
        material.init_photon_data(&data).unwrap();
        material.init_bremsstrahlung();
        material
    }

    fn photon(energy: f64) -> Particle {
        let mut photon = Particle::new([1.0, 2.0, 3.0], [0.48, 0.6, 0.64], energy);
        photon.particle_type = ParticleType::Photon;
        photon.weight = 0.5;
        photon
    }

    fn secondaries<'a>(
        material: &'a Material,
        from: &Particle,
        bank: &'a mut ParticleBank,
    ) -> Secondaries<'a> {
        Secondaries {
            material,
            photon_cutoff: CUTOFF,
            position: from.position,
            weight: from.weight,
            bank,
            banked: 0.0,
            bremsstrahlung: 0.0,
        }
    }

    fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
        a.iter().zip(b).map(|(a, b)| a * b).sum()
    }

    #[test]
    fn a_reaction_is_picked_by_its_part_of_the_cross_section() {
        let xs = ElementMicroXS {
            coherent: 1.0,
            incoherent: 2.0,
            photoelectric: 3.0,
            pair_production: 4.0,
            total: 10.0,
            ..Default::default()
        };
        let parts = [
            (Reaction::Coherent, 0.1),
            (Reaction::Incoherent, 0.2),
            (Reaction::Photoelectric, 0.3),
            (Reaction::PairProduction, 0.4),
        ];
        const N: usize = 200_000;
        let mut rng = rand::rngs::StdRng::seed_from_u64(1);
        let drawn: Vec<Reaction> = (0..N).map(|_| Reaction::sample(&xs, &mut rng)).collect();
        for (reaction, part) in parts {
            let got = drawn.iter().filter(|&&r| r == reaction).count() as f64 / N as f64;
            let sigma = (part * (1.0 - part) / N as f64).sqrt();
            assert!((got - part).abs() < 5.0 * sigma, "{reaction:?}: {got}");
        }
    }

    /// What a photon brings is what the electrons take, what binds them, and the mass
    /// of a pair.
    #[test]
    fn absorbing_a_photon_shares_out_its_energy() {
        let material = material("W", "W184");
        let element = &material.cached_elements[0].1;
        let mut rng = rand::rngs::StdRng::seed_from_u64(2);
        for energy in [2.0e4, 1.0e5, 6.0e6] {
            let photon = photon(energy);
            let xs = element.calculate_xs(energy);
            for _ in 0..1000 {
                let left = photoelectric(&photon, element, &xs, &mut rng);
                let shell = &element.shells[left.vacancy.unwrap()];
                assert_eq!(left.mt, 533 + shell.index_subshell);
                let electron = left.charged[0].unwrap();
                let sum = electron.energy + shell.binding_energy;
                assert!(electron.energy >= 0.0 && (sum - energy).abs() < 1e-9 * energy);
                assert!(left.photon.is_none() && left.charged[1].is_none());
            }
        }
        for _ in 0..1000 {
            let left = pair_production(&photon(6.0e6), element, &mut rng);
            let [electron, positron] = left.charged.map(Option::unwrap);
            assert!(!electron.is_positron && positron.is_positron);
            let sum = electron.energy + positron.energy + 2.0 * MASS_ELECTRON_EV;
            assert!((sum - 6.0e6).abs() < 1e-6, "{sum}");
        }
    }

    /// Off an electron at rest the recoil is at the angle `f` to the photon that
    /// `cot f = (1 + alpha) tan(t / 2)` gives for a photon turned by `t`, in the same
    /// plane and on the other side.
    #[test]
    fn a_recoil_takes_the_momentum_the_photon_lost() {
        let material = material("Fe", "Fe56");
        let element = &material.cached_elements[0].1;
        let mut rng = rand::rngs::StdRng::seed_from_u64(3);
        let mut turns = 0;
        for energy in [3.0e4, 5.0e5, 1.0e7] {
            let incoming = photon(energy);
            let alpha = energy / MASS_ELECTRON_EV;
            for _ in 0..2000 {
                let kept = element.compton_angle(alpha, &mut rng);
                let mu = kept.1;
                let after = turned(incoming.direction, mu, rng.random_range(0.0..TAU));
                let recoil = along_the_loss(&incoming, kept.0 * MASS_ELECTRON_EV, after);
                assert!((dot(recoil, recoil) - 1.0).abs() < 1e-12);
                if mu.abs() > 0.999 {
                    continue;
                }
                turns += 1;
                let cos = dot(recoil, incoming.direction);
                let cot = cos / (1.0 - cos * cos).sqrt();
                let want = (1.0 + alpha) * ((1.0 - mu) / (1.0 + mu)).sqrt();
                assert!(
                    (cot / want - 1.0).abs() < 1e-8,
                    "{energy} {mu}: {cot} {want}"
                );
                // Away from the scattered photon, across the direction it came in.
                let across = dot(recoil, after) - cos * mu;
                let sines = ((1.0 - cos * cos) * (1.0 - mu * mu)).sqrt();
                assert!((across / sines + 1.0).abs() < 1e-8);
            }
        }
        assert!(turns > 3000);
        let unchanged = photon(1.0e6);
        let along = along_the_loss(&unchanged, 1.0e6, unchanged.direction);
        assert_eq!(along, unchanged.direction);
    }

    #[test]
    fn a_scattered_photon_and_its_electron_have_no_more_energy_than_came_in() {
        let material = material("W", "W184");
        let element = &material.cached_elements[0].1;
        let mut rng = rand::rngs::StdRng::seed_from_u64(4);
        for energy in [5.0e3, 1.0e5, 2.0e6] {
            let incoming = photon(energy);
            for _ in 0..2000 {
                let left = incoherent(&incoming, element, None, &mut rng);
                let (after, direction) = left.photon.unwrap();
                let electron = left.charged[0].unwrap();
                assert!(after > 0.0 && electron.energy >= 0.0);
                assert!(after + electron.energy <= energy * (1.0 + 1e-12));
                assert!((dot(direction, direction) - 1.0).abs() < 1e-9);
                let left = coherent(&incoming, element, None, &mut rng);
                assert_eq!(left.photon.unwrap().0, energy);
                assert!(left.charged[0].is_none() && left.vacancy.is_none());
            }
        }
    }

    /// The photons a K vacancy makes are banked where the collision was, with its
    /// weight, and their energy is counted. One the photon could not have opened makes
    /// none.
    #[test]
    fn a_vacancy_banks_its_photons() {
        let material = material("W", "W184");
        let element = &material.cached_elements[0].1;
        let from = photon(1.0e5);
        let mut rng = rand::rngs::StdRng::seed_from_u64(5);
        let (mut photons, mut radiated) = (0, 0.0);
        for _ in 0..2000 {
            let mut bank = ParticleBank::new();
            let mut of_it = secondaries(&material, &from, &mut bank);
            of_it.relax(element, 0, from.energy, &mut rng);
            let (banked, bremsstrahlung) = (of_it.banked, of_it.bremsstrahlung);
            assert!(bremsstrahlung <= banked && banked < from.energy);
            radiated += bremsstrahlung;
            let mut sum = 0.0;
            for made in bank.banked_since_mut(0) {
                assert_eq!(made.particle_type, ParticleType::Photon);
                assert_eq!((made.position, made.weight), (from.position, from.weight));
                assert!(made.alive && made.energy >= CUTOFF);
                sum += made.energy;
                photons += 1;
            }
            assert!((sum - banked).abs() < 1e-9 * from.energy);
        }
        assert!(photons > 2000 && radiated > 0.0);
        let mut bank = ParticleBank::new();
        secondaries(&material, &from, &mut bank).relax(element, 0, 6.0e4, &mut rng);
        assert_eq!(bank.len(), 0);
    }

    /// The pair a positron ends in is the last thing it banks: aiming a pair
    /// production relies on that.
    #[test]
    fn a_positron_ends_in_two_photons_back_to_back() {
        let material = material("W", "W184");
        let from = photon(2.0e7);
        let mut rng = rand::rngs::StdRng::seed_from_u64(6);
        let mut bank = ParticleBank::new();
        let mut of_it = secondaries(&material, &from, &mut bank);
        let positron = Charged {
            energy: 1.5e7,
            direction: from.direction,
            is_positron: true,
        };
        of_it.stop(positron, &mut rng);
        let (banked, bremsstrahlung) = (of_it.banked, of_it.bremsstrahlung);
        assert!(bremsstrahlung > 0.0);
        assert!((banked - bremsstrahlung - 2.0 * MASS_ELECTRON_EV).abs() < 1e-6);
        let made = bank.banked_since_mut(0);
        let [.., one, other] = made else {
            panic!("two photons");
        };
        assert_eq!(
            (one.energy, other.energy),
            (MASS_ELECTRON_EV, MASS_ELECTRON_EV)
        );
        assert_eq!(one.direction, other.direction.map(|x| -x));
        let sum: f64 = made.iter().map(|p| p.energy).sum();
        assert!((sum - banked).abs() < 1e-6);
    }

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
