//! Fission neutrons, and turning a direction by a scattering angle.

use rand::Rng;
use smallvec::SmallVec;
use yamc_particle::particle::Particle;

/// Inline capacity for outgoing-neutron vectors in fission / (n,xn) sites.
/// Covers all reachable (n,xn) multiplicities (2,3,4) and ~all fission ν samples
/// for fusion fixed-source blankets; rare tails spill to the heap.
pub const SECONDARY_NEUTRON_INLINE: usize = 4;

/// Heap-lift-avoiding vector of secondary neutrons for fission / (n,xn).
pub type SecondaryNeutrons = SmallVec<[Particle; SECONDARY_NEUTRON_INLINE]>;

/// Fast direction rotation using direct scalar math
/// Rotates direction u by angle with cos(theta)=mu and azimuthal angle phi
/// Returns the rotated direction as [f64; 3]
#[inline(always)]
pub fn rotate_direction_fast(ux: f64, uy: f64, uz: f64, mu: f64, phi: f64) -> [f64; 3] {
    let sin_theta = (1.0 - mu * mu).max(0.0).sqrt();
    let cos_phi = phi.cos();
    let sin_phi = phi.sin();

    // Use b = sqrt(1 - uz^2) > 1e-10 as threshold for numerical stability
    // This is equivalent to |uz| < sqrt(1 - 1e-20) ≈ 0.99999999999
    let b = (1.0 - uz * uz).max(0.0).sqrt();

    if b > 1e-10 {
        // General case - standard rotation formula
        [
            mu * ux + sin_theta * (ux * uz * cos_phi - uy * sin_phi) / b,
            mu * uy + sin_theta * (uy * uz * cos_phi + ux * sin_phi) / b,
            mu * uz - sin_theta * b * cos_phi,
        ]
    } else {
        // Special case: uz ≈ ±1 - expand about y component instead
        // Degenerate case: uz ~ +/-1, expand about y component instead
        let b_y = (1.0 - uy * uy).max(0.0).sqrt();
        if b_y > 1e-10 {
            [
                mu * ux + sin_theta * (-ux * uy * sin_phi + uz * cos_phi) / b_y,
                mu * uy + sin_theta * b_y * sin_phi,
                mu * uz - sin_theta * (uy * uz * sin_phi + ux * cos_phi) / b_y,
            ]
        } else {
            // Extremely degenerate case - use simple rotation
            let sign = if uz > 0.0 { 1.0 } else { -1.0 };
            [sin_theta * cos_phi, sin_theta * sin_phi, sign * mu]
        }
    }
}

// =====================
//   FISSION PHYSICS
// =====================

/// Maxwell (ENDF Law 7) and Watt (Law 11) fission-spectrum samplers.
///
/// Re-exported from [`yamc_nuclide::sampling`] -- the single source of truth
/// -- so `yamc_physics::neutron::interaction::sample_maxwell_spectrum` /
/// `sample_watt_spectrum_params` keep working for existing callers without a
/// byte-identical second copy.
pub use yamc_nuclide::sampling::{sample_maxwell_spectrum, sample_watt_spectrum_params};

/// Sample fission neutrons and return them as a vector of particles
///
/// # Arguments
/// * `particle` - The incident neutron particle
/// * `nu_bar` - Average number of neutrons per fission at this energy
/// * `fission_products` - Optional fission neutron products with energy distributions
/// * `rng` - Random number generator
///
/// # Returns
/// Vector of fission neutron particles (may be empty in rare cases)
/// `chi_flat` is the prompt fission spectrum pre-flattened for the shared
/// GPU/CPU flat samplers. When it carries data,
/// the outgoing energy is drawn through `sample_fission_chi_flat` and the
/// isotropic emission angle through the per-particle PCG `pcg` stream, so the
/// CPU fission chi and the GPU kernel share one sampling implementation.
/// `FissionChiFlat::None` (a chi kind with no flat form, or a degenerate one)
/// falls back to `prompt_product.sample` on `rng`.
///
/// On the shared path the PCG draws come in the GPU kernel's fission order,
/// which is what lets a fission collision stay bit-identical
/// between the two backends:
///   1. the CONTINUING progeny's chi -- before the multiplicity draw,
///   2. the stochastic-rounding uniform that turns `nu_bar` into `N`,
///   3. per banked progeny (batch entries 1..N): chi, isotropic mu, azimuth,
///   4. the continuing progeny's azimuth, LAST -- the kernel draws the lab
///      azimuth once per collision, after the per-reaction branch, and the
///      fission branch's banked progeny are sampled before it.
///
/// `mu_xi` is the isotropic cosine's uniform for the continuing progeny: the
/// angle seed the caller already drew at the reaction split (the kernel's
/// `xi3`, reused there rather than drawn again).
#[allow(clippy::too_many_arguments)]
pub fn sample_fission_neutrons<R: Rng>(
    particle: &yamc_particle::particle::Particle,
    nu_bar: f64,
    fission_products: Option<&[&yamc_nuclide::reaction_product::ReactionProduct]>,
    chi_flat: &yamc_nuclide::reaction_product::FissionChiFlat,
    delayed: Option<(f64, &yamc_nuclide::reaction_product::FissionChiFlat)>,
    mu_xi: f64,
    pcg: &mut u64,
    rng: &mut R,
) -> SecondaryNeutrons {
    use yamc_rng::next_xi;

    let e_in = particle.energy;
    let chi_usable = !matches!(
        chi_flat,
        yamc_nuclide::reaction_product::FissionChiFlat::None
    );

    // Continuing progeny's outgoing energy, drawn BEFORE the multiplicity so
    // the kernel's `sample_fission_chi` lands on the same stream position.
    let e_continuing = if chi_usable {
        fission_progeny_energy(chi_flat, delayed, e_in, pcg)
    } else {
        e_in
    };

    // Stochastic rounding to determine actual number of neutrons (on the PCG
    // stream so the fission multiplicity is shared with the GPU schedule).
    let n_neutrons = {
        let base = nu_bar.floor() as usize;
        let frac = nu_bar - nu_bar.floor();
        if next_xi(pcg) < frac {
            base + 1
        } else {
            base
        }
    };

    if n_neutrons == 0 {
        return SecondaryNeutrons::new();
    }

    // Check if we have product distributions to sample from
    // Product distributions should always exist for fission
    let products = match fission_products {
        Some(prods) if !prods.is_empty() => prods,
        _ => {
            // No product data available - this should not happen with proper nuclear data
            // Log a warning and skip fission neutron production
            // Valid product distributions are required for fission
            eprintln!(
                "Warning: No fission product distribution available at E={:.4e} eV. \
                 Check that nuclear data includes fission product spectra (maxwell/watt/continuous). \
                 Fission neutrons will not be produced for this event.",
                particle.energy
            );
            return SecondaryNeutrons::new();
        }
    };

    let mut neutrons = SecondaryNeutrons::with_capacity(n_neutrons);

    if chi_usable {
        // Banked progeny (batch entries 1..N) come first on the stream: each
        // gets an independent chi energy and an independent isotropic direction
        // about the INCIDENT direction, exactly as the kernel's bank loop does.
        for _ in 1..n_neutrons {
            let mut new_particle = particle.clone();
            new_particle.energy = fission_progeny_energy(chi_flat, delayed, e_in, pcg).max(1e-11);
            let mu = 1.0 - 2.0 * next_xi(pcg);
            let phi = std::f64::consts::TAU * next_xi(pcg);
            new_particle.direction = rotate_direction_fast(
                new_particle.direction[0],
                new_particle.direction[1],
                new_particle.direction[2],
                mu,
                phi,
            );
            neutrons.push(new_particle);
        }

        // Continuing progeny: energy from the chi drawn before the multiplicity,
        // isotropic cosine from the caller's reaction-split seed, and the
        // azimuth LAST (the kernel's shared post-collision lab azimuth). It goes
        // in at index 0 because the analog caller keeps entry 0 as the walk that
        // continues.
        let mut first = particle.clone();
        first.energy = e_continuing.max(1e-11);
        let mu = 1.0 - 2.0 * mu_xi;
        let phi = std::f64::consts::TAU * next_xi(pcg);
        first.direction = rotate_direction_fast(
            first.direction[0],
            first.direction[1],
            first.direction[2],
            mu,
            phi,
        );
        neutrons.insert(0, first);
    } else {
        // Path for chi kinds with no flat form (e.g. equiprobable
        // Tabulated): all draws on `rng`, not the shared PCG stream. No GPU
        // counterpart to align with, so every progeny -- the continuing one
        // included -- takes its energy and angle from the product's own
        // distribution in emission order.
        for _ in 0..n_neutrons {
            let mut new_particle = particle.clone();
            let prompt_product = products[0];
            let (e_fission, mu) = prompt_product.sample(e_in, rng);
            new_particle.energy = e_fission.max(1e-11);
            crate::neutron::inelastic::rotate_direction(&mut new_particle.direction, mu, rng);
            neutrons.push(new_particle);
        }
    }

    neutrons
}

/// One fission progeny's outgoing energy: pick the emitting spectrum, then sample
/// it.
///
/// `fission_nu` is nu_TOTAL, so the batch already has the right COUNT; what makes
/// the source spectrum right is that a `beta(E)` fraction of those neutrons are
/// born from the DELAYED spectrum, which is far softer (~0.5 MeV mean against
/// ~2.0 MeV prompt). Sampling every progeny from the prompt spectrum made yamc's
/// fission source too hard and its slowing-down flux low, by an
/// amount that tracked `beta` across the actinides (U238 -1.5%, U235 -0.65%,
/// Pu239 -0.21%).
///
/// The choice costs ONE uniform, drawn only when the evaluation actually carries
/// delayed data (`beta > 0`). That condition is a property of the nuclide's data,
/// not of any sampled state, so both backends evaluate it identically and an
/// evaluation with no delayed groups keeps its previous draw schedule exactly.
fn fission_progeny_energy(
    prompt: &yamc_nuclide::reaction_product::FissionChiFlat,
    delayed: Option<(f64, &yamc_nuclide::reaction_product::FissionChiFlat)>,
    e_in: f64,
    pcg: &mut u64,
) -> f64 {
    use yamc_rng::next_xi;
    if let Some((beta, delayed_chi)) = delayed
        && beta > 0.0
        && next_xi(pcg) < beta
    {
        return fission_chi_or_incident(delayed_chi, e_in, pcg);
    }
    fission_chi_or_incident(prompt, e_in, pcg)
}

/// One prompt-fission outgoing energy from the flat chi on the shared PCG
/// stream. Retries the (near-impossible) rejection-cap exhaustion and falls
/// back to the incident energy if every attempt fails.
fn fission_chi_or_incident(
    chi_flat: &yamc_nuclide::reaction_product::FissionChiFlat,
    e_in: f64,
    pcg: &mut u64,
) -> f64 {
    for _ in 0..64 {
        if let Some(e) = crate::gpu::flat::sample_fission_chi_flat(chi_flat, e_in, pcg) {
            return e;
        }
    }
    e_in
}

// =====================
//        TESTS
// =====================
