//! The neutrons that come out of inelastic scattering and (n,xn) reactions.

use crate::gpu::flat::cm_to_lab::cm_to_lab;
use crate::neutron::interaction::SecondaryNeutrons;
use rand::RngExt;
use yamc_nuclide::reaction::Reaction;
use yamc_nuclide::reaction_product::{ParticleType, ReactionProduct};
use yamc_particle::particle::Particle;

/// The first neutron product of `reaction`, which has the yield and the laws of
/// its neutrons.
pub fn neutron_product(reaction: &Reaction) -> Option<&ReactionProduct> {
    let mut products = reaction.products.iter();
    products.find(|p| p.is_particle_type(&ParticleType::Neutron))
}

/// How many neutrons `product` gives at an incident `energy`, and the factor on
/// the weight of each: a whole yield is that many neutrons, any other is one that
/// carries the yield in its weight.
pub fn multiplicity(product: &ReactionProduct, energy: f64) -> (usize, f64) {
    let mean = product
        .product_yield
        .as_ref()
        .map_or(1.0, |y| y.evaluate(energy));
    let whole = mean.round();
    if (mean - whole).abs() < 1e-10 {
        (whole as usize, 1.0)
    } else {
        (1, mean)
    }
}

/// The neutrons `reaction` gives for `particle`, by the energy and angle laws of
/// its neutron product, on a target of `awr` neutron masses. None if it has no
/// such product or its yield is zero there.
///
/// Each neutron is drawn on its own. The evaluation gives the distribution of one
/// neutron and nothing on how two of them go together, so independent ones are
/// all it supports. Copies of one draw have the same mean but add variance.
///
/// Panics if the reaction has no products, as it cannot then be sampled.
pub fn emitted_neutrons<R: rand::Rng>(
    particle: &Particle,
    reaction: &Reaction,
    awr: f64,
    rng: &mut R,
) -> SecondaryNeutrons {
    let energy = particle.energy;
    assert!(
        !reaction.products.is_empty(),
        "Missing product distributions for sampled reaction MT {} at E={energy:.4e} eV",
        reaction.mt_number
    );
    let Some(product) = neutron_product(reaction) else {
        return SecondaryNeutrons::new();
    };
    let (count, weight) = multiplicity(product, energy);
    let emit = |_| {
        let (e_out, mu) = product.sample(energy, rng);
        let lab = if reaction.scatter_in_cm {
            cm_to_lab(energy, e_out, mu, awr)
        } else {
            Some((mu, e_out))
        };
        let mut neutron = particle.clone();
        neutron.weight *= weight;
        // Only rounding leaves no energy in the lab. The neutron then stays as
        // it came.
        if let Some((mu, e_out)) = lab {
            neutron.energy = e_out.max(1e-11);
            rotate_direction(&mut neutron.direction, mu, rng);
        }
        neutron
    };
    (0..count).map(emit).collect()
}

/// Rotate particle direction by scattering angle with cosine mu
/// This implements isotropic azimuthal angle sampling
/// Applies the standard Rodrigues rotation formula for particle direction change
pub fn rotate_direction<R: rand::Rng>(
    direction: &mut [f64; 3],
    mu: f64, // cosine of scattering angle
    rng: &mut R,
) {
    // Sample azimuthal angle uniformly
    let phi = rng.random_range(0.0..2.0 * std::f64::consts::PI);

    // Use the shared implementation
    let result = crate::neutron::interaction::rotate_direction_fast(
        direction[0],
        direction[1],
        direction[2],
        mu,
        phi,
    );

    *direction = result;

    // Normalize to ensure unit vector (numerical precision)
    let norm = (result[0] * result[0] + result[1] * result[1] + result[2] * result[2]).sqrt();
    if norm > 1e-10 && (norm - 1.0).abs() > 1e-14 {
        direction[0] /= norm;
        direction[1] /= norm;
        direction[2] /= norm;
    }
}

/// Sample a DISCRETE inelastic level (MT 51-90) with closed-form-Q kinematics on
/// the shared per-particle PCG `state`.
///
/// Bit-identical to the GPU twin: the CM outgoing energy uses the same
/// closed-form Q formula (yamc-gpu `transport::twin` `e_cm = mass_ratio*(E_in - threshold)`,
/// `threshold = (A+1)/A*|Q|`, `mass_ratio = (A/(A+1))^2`); the CM scattering
/// cosine is drawn from the SAME `elastic_mu_cm` flat sampler the GPU reuses for
/// the inelastic angle (with `xi3` as the isotropic fallback); the lab transform
/// is the shared `cm_to_lab`. The level energy itself consumes no random number,
/// matching the GPU draw schedule (only `elastic_mu_cm`'s internal draws fire
/// here, after the caller's `xi3`).
///
/// Returns `(e_lab, mu_lab)`, or `None` when the lab energy is non-positive (the
/// caller then ends the particle, as the GPU does).
#[allow(clippy::too_many_arguments)]
pub fn sample_level_inelastic(
    e_in: f64,
    awr: f64,
    q_value: f64,
    scatter_in_cm: bool,
    xi3: f64,
    energy_grid: &[f64],
    n_mu_per_e: &[u32],
    interp_per_e: &[u32],
    mu_table: &[f64],
    cdf_table: &[f64],
    pdf_table: &[f64],
    mu_offset: &[u32],
    state: &mut u64,
) -> Option<(f64, f64)> {
    // Closed-form-Q CM outgoing energy (verbatim from yamc-gpu `transport::twin`).
    let abs_q = q_value.abs();
    let threshold = (awr + 1.0) / awr * abs_q;
    let mass_ratio = (awr / (awr + 1.0)).powi(2);
    let e_cm = mass_ratio * (e_in - threshold);

    // CM scattering cosine via the shared sampler (the GPU's inelastic angle
    // path uses this exact sampler); `xi3` seeds the isotropic fallback.
    let mu_cm = crate::gpu::flat::elastic_mu_cm::sample_elastic_mu_cm(
        e_in,
        xi3,
        energy_grid,
        n_mu_per_e,
        interp_per_e,
        mu_table,
        cdf_table,
        pdf_table,
        mu_offset,
        state,
    );

    if scatter_in_cm {
        // cm_to_lab returns (mu_lab, e_lab); expose (e_lab, mu_lab), or None
        // when e_lab <= 0.
        crate::gpu::flat::cm_to_lab::cm_to_lab(e_in, e_cm, mu_cm, awr)
            .map(|(mu_lab, e_lab)| (e_lab, mu_lab))
    } else {
        // Rare ENDF lab-frame discrete level: e_cm/mu_cm are already lab.
        Some((e_cm, mu_cm))
    }
}

#[cfg(test)]
mod level_inelastic_tests {
    use super::sample_level_inelastic;

    /// Pin the closed-form-Q + cm_to_lab math against a hand computation for one
    /// (E_in, Q, AWR) tuple with an empty angular table (isotropic via xi3).
    #[test]
    fn level_inelastic_closed_form_pins() {
        let e_in: f64 = 5.0e6;
        let awr: f64 = 11.8969; // ~C12
        let q: f64 = -4.4389e6; // MT 51-like level Q (eV)
        let xi3: f64 = 0.25; // isotropic fallback -> mu_cm = 1 - 2*xi3 = 0.5
        let mut state: u64 = 12345;
        // Hand-computed closed form:
        let abs_q = q.abs();
        let threshold = (awr + 1.0) / awr * abs_q;
        let mass_ratio = (awr / (awr + 1.0)).powi(2);
        let e_cm = mass_ratio * (e_in - threshold);
        let mu_cm = 1.0 - 2.0 * xi3;
        let one_plus_a = awr + 1.0;
        let e_lab_exp = e_cm
            + (e_in + 2.0 * mu_cm * one_plus_a * (e_in * e_cm).sqrt()) / (one_plus_a * one_plus_a);
        let mu_lab_exp = (mu_cm * (e_cm / e_lab_exp).sqrt()
            + (1.0 / one_plus_a) * (e_in / e_lab_exp).sqrt())
        .clamp(-1.0, 1.0);
        // Empty angular table forces the xi3 isotropic fallback (no state draws).
        let (e_lab, mu_lab) = sample_level_inelastic(
            e_in,
            awr,
            q,
            true,
            xi3,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            &mut state,
        )
        .expect("e_lab > 0");
        assert!(
            (e_lab - e_lab_exp).abs() <= 1e-9 * e_lab_exp,
            "e_lab {e_lab:e} vs {e_lab_exp:e}"
        );
        assert!(
            (mu_lab - mu_lab_exp).abs() <= 1e-12,
            "mu_lab {mu_lab} vs {mu_lab_exp}"
        );
    }
}

#[cfg(test)]
mod emission_tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};
    use yamc_nuclide::reaction_product::{
        AngleDistribution, AngleEnergyDistribution, EnergyDistribution, Yield,
    };

    /// Neutrons of 1 or 3 MeV, equally likely, in every direction.
    fn reaction(neutrons: f64, scatter_in_cm: bool) -> Reaction {
        let product = ReactionProduct {
            particle: ParticleType::Neutron,
            emission_mode: "prompt".into(),
            decay_rate: 0.0,
            applicability: vec![],
            distribution: vec![AngleEnergyDistribution::UncorrelatedAngleEnergy {
                angle: AngleDistribution {
                    energy: vec![],
                    mu: vec![],
                },
                energy: Some(EnergyDistribution::Tabulated {
                    energy: vec![1.0e6],
                    energy_out: vec![vec![1.0e6, 3.0e6]],
                }),
            }],
            product_yield: Some(Yield::Tabulated {
                x: vec![1.0, 2.0e7],
                y: vec![neutrons; 2],
            }),
        };
        Reaction {
            cross_section: vec![1.0].into(),
            threshold_idx: 0,
            energy: vec![1.0e5].into(),
            mt_number: 16,
            q_value: -6.0e6,
            products: vec![product].into(),
            scatter_in_cm,
            redundant: false,
        }
    }

    fn incident() -> Particle {
        let mut particle = Particle::new([1.0, 2.0, 3.0], [0.0, 0.6, 0.8], 1.4e7);
        particle.weight = 0.5;
        particle
    }

    /// Whole yields give that many neutrons, any other one of that weight.
    #[test]
    fn the_yield_sets_the_number_or_the_weight() {
        let mut rng = StdRng::seed_from_u64(1);
        for (neutrons, count, weight) in
            [(0.0, 0, 0.5), (1.0, 1, 0.5), (3.0, 3, 0.5), (1.7, 1, 0.85)]
        {
            let out = emitted_neutrons(&incident(), &reaction(neutrons, false), 9.0, &mut rng);
            assert_eq!(out.len(), count, "yield {neutrons}");
            for neutron in out {
                assert_eq!(neutron.weight, weight, "yield {neutrons}");
                assert_eq!(neutron.position, incident().position);
            }
        }
    }

    /// The energies and directions of two neutrons from one collision do not
    /// depend on each other, and each has the tabulated distribution.
    #[test]
    fn neutrons_from_one_collision_are_independent() {
        let mut rng = StdRng::seed_from_u64(2);
        let n = 40_000;
        let (mut high, mut both, mut dot) = (0, 0, 0.0);
        for _ in 0..n {
            let out = emitted_neutrons(&incident(), &reaction(2.0, false), 9.0, &mut rng);
            let is_high = |i: usize| out[i].energy == 3.0e6;
            assert!(out.iter().all(|p| p.energy == 1.0e6 || p.energy == 3.0e6));
            high += usize::from(is_high(0)) + usize::from(is_high(1));
            both += usize::from(is_high(0) && is_high(1));
            let (a, b) = (out[0].direction, out[1].direction);
            dot += a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        }
        let n = n as f64;
        assert!((high as f64 / (2.0 * n) - 0.5).abs() < 0.01);
        assert!((both as f64 / n - 0.25).abs() < 0.01);
        assert!(
            (dot / n).abs() < 0.015,
            "mean cosine between them {}",
            dot / n
        );
    }

    /// Emission even in the centre of mass carries on average that frame's own
    /// momentum and energy into the lab.
    #[test]
    fn neutrons_are_moved_from_the_centre_of_mass() {
        let mut rng = StdRng::seed_from_u64(3);
        let (awr, n) = (9.0, 100_000);
        let (mut energy, mut along) = (0.0, 0.0);
        for _ in 0..n {
            for p in emitted_neutrons(&incident(), &reaction(1.0, true), awr, &mut rng) {
                energy += p.energy;
                let mu = 0.6 * p.direction[1] + 0.8 * p.direction[2];
                along += p.energy.sqrt() * mu;
            }
        }
        // The frame moves at 1 / (A + 1) of the incident speed.
        let frame = 1.4e7f64 / (awr + 1.0f64).powi(2);
        let n = n as f64;
        assert!((energy / n / (2.0e6 + frame) - 1.0).abs() < 0.01);
        assert!((along / n / frame.sqrt() - 1.0).abs() < 0.03);
    }

    #[test]
    fn no_neutron_product_gives_no_neutron() {
        let mut rng = StdRng::seed_from_u64(4);
        let mut capture = reaction(1.0, false);
        let mut photon = capture.products[0].clone();
        photon.particle = ParticleType::Photon;
        capture.products = vec![photon].into();
        assert!(emitted_neutrons(&incident(), &capture, 9.0, &mut rng).is_empty());
    }

    #[test]
    #[should_panic(expected = "Missing product distributions for sampled reaction MT 16")]
    fn a_reaction_without_products_cannot_be_sampled() {
        let mut bare = reaction(2.0, false);
        bare.products = vec![].into();
        emitted_neutrons(&incident(), &bare, 9.0, &mut StdRng::seed_from_u64(5));
    }
}
