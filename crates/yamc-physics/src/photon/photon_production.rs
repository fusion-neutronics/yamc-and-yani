use crate::neutron::interaction::rotate_direction_fast;
/// Secondary photon production from neutron collisions.
///
/// After a neutron collision, photons may be emitted as secondary particles.
/// This module provides functions to sample the number and kinematics of
/// those photons.
use crate::util::bank::ParticleBank;
use rand::RngExt;
use smallvec::SmallVec;
use yamc_nuclide::nuclide::{FastXSGrid, Nuclide};
use yamc_nuclide::reaction::Reaction;
use yamc_nuclide::reaction_product::{AngleEnergyDistribution, ReactionProduct};
use yamc_particle::particle::{Particle, ParticleType};

/// How a collision's channels stand against the smooth cross sections the
/// photon-production tables are built on, for a collision sampled from
/// cross sections other than the smooth ones (a probability-table band, or a
/// thermal scattering table's bound elastic).
///
/// Photons are born per unit flux at `Σ_mt f_mt σ_mt y_mt`, each reaction's
/// smooth production scaled by its channel's factor (a band's capture factor
/// for capture, and so on), and a collision sampled from `total` carries
/// `1 / total` of that. Scaling the whole production by the total's factor
/// instead, as dividing the smooth production by the smooth total does,
/// gives capture the band's total factor rather than its capture factor.
#[derive(Debug, Clone, Copy)]
pub struct CollisionChannels {
    /// The microscopic total the collision was sampled against.
    pub total: f64,
    /// `[elastic, absorption, inelastic, fission]` as sampled.
    sampled: [f64; 4],
    /// The same four, smooth.
    smooth: [f64; 4],
}

impl CollisionChannels {
    /// The channels of a collision whose partials `[elastic, absorption,
    /// inelastic, fission]` were `sampled` from the `smooth` ones.
    pub fn new(sampled: [f64; 4], smooth: [f64; 4]) -> Self {
        CollisionChannels {
            total: sampled.iter().sum(),
            sampled,
            smooth,
        }
    }

    /// Sampled over smooth, for the channels `which` sums, or 1 where they
    /// are smoothly zero.
    fn ratio(&self, which: &[usize]) -> f64 {
        let smooth: f64 = which.iter().map(|&c| self.smooth[c]).sum();
        if smooth > 0.0 {
            which.iter().map(|&c| self.sampled[c]).sum::<f64>() / smooth
        } else {
            1.0
        }
    }

    /// The factor reaction `mt`'s smooth cross section takes in this
    /// collision: its channel's. A summed reaction carrying products of its
    /// own (MT 3, MT 1) takes the factor of what it sums.
    pub fn factor(&self, mt: i32) -> f64 {
        const ELASTIC: usize = 0;
        const ABSORPTION: usize = 1;
        const INELASTIC: usize = 2;
        const FISSION: usize = 3;
        match channel_class(mt) {
            CHANNEL_ELASTIC => self.ratio(&[ELASTIC]),
            CHANNEL_ABSORPTION => self.ratio(&[ABSORPTION]),
            CHANNEL_INELASTIC => self.ratio(&[INELASTIC]),
            CHANNEL_FISSION => self.ratio(&[FISSION]),
            CHANNEL_TOTAL => self.ratio(&[ELASTIC, ABSORPTION, INELASTIC, FISSION]),
            CHANNEL_NONELASTIC => self.ratio(&[ABSORPTION, INELASTIC, FISSION]),
            _ => 1.0,
        }
    }
}

/// [`channel_class`] of an elastic reaction (MT 2).
pub const CHANNEL_ELASTIC: u32 = 0;
/// [`channel_class`] of a capture-type reaction.
pub const CHANNEL_ABSORPTION: u32 = 1;
/// [`channel_class`] of an inelastic scattering reaction.
pub const CHANNEL_INELASTIC: u32 = 2;
/// [`channel_class`] of a fission reaction.
pub const CHANNEL_FISSION: u32 = 3;
/// [`channel_class`] of MT 1, the sum of all four channels.
pub const CHANNEL_TOTAL: u32 = 4;
/// [`channel_class`] of MT 3, the sum of absorption, inelastic and fission.
pub const CHANNEL_NONELASTIC: u32 = 5;
/// [`channel_class`] of a reaction no channel factor applies to.
pub const CHANNEL_NONE: u32 = 6;

/// Which of a collision's channels reaction `mt` belongs to, for
/// [`CollisionChannels::factor`]: one of the `CHANNEL_*` constants. The GPU
/// packs the same class per photon-producing reaction, so both backends give
/// a reaction the same factor.
pub fn channel_class(mt: i32) -> u32 {
    use yamc_nuclide::nuclide::{is_absorption_mt, is_fission_mt, is_scattering_mt};
    match mt {
        2 => CHANNEL_ELASTIC,
        1 => CHANNEL_TOTAL,
        3 => CHANNEL_NONELASTIC,
        4 => CHANNEL_INELASTIC,
        _ if is_fission_mt(mt) => CHANNEL_FISSION,
        _ if is_scattering_mt(mt) => CHANNEL_INELASTIC,
        _ if is_absorption_mt(mt) => CHANNEL_ABSORPTION,
        _ => CHANNEL_NONE,
    }
}

/// Gives a photon emitted evenly over directions another direction, and its
/// weight divided by the density of that direction over the even one.
pub type PhotonRedirect<'a, R> = &'a mut dyn FnMut(&mut Particle, &mut R);

/// Sample secondary photons from a neutron collision and bank them.
///
/// # Arguments
/// * `particle` - The neutron that just collided (used for position, weight, cell index)
/// * `incoming_energy` - Neutron energy BEFORE the collision (must be pre-scatter value)
/// * `incoming_direction` - Neutron direction BEFORE the collision (must be pre-scatter value)
/// * `nuclide` - The nuclide that was hit
/// * `fast_grid` - Pre-computed fast XS grid for grid-consistent XS lookup
/// * `i_grid` - Energy grid index from lookup_grid_index
/// * `interp_factor` - Interpolation factor from lookup_grid_index
/// * `micro_xs_total` - Microscopic total XS at the collision energy
/// * `photon_prod_xs` - Microscopic photon production XS at the collision energy
/// * `channels` - The collision's channels where it was sampled from other
///   than the smooth cross sections; `micro_xs_total` is then not read
/// * `bank` - Particle bank to push photon secondaries into
/// * `rng` - Random number generator
/// * `on_photon` - Called on each photon before it is banked, with the
///   reaction it came from
/// * `redirect` - Called after `on_photon` on each photon whose product is
///   emitted evenly over directions: it may give the photon another
///   direction, from a density it chose, and its weight divided by that
///   density over the even one
#[allow(clippy::too_many_arguments)]
pub fn sample_secondary_photons<R: rand::Rng>(
    particle: &Particle,
    incoming_energy: f64,
    incoming_direction: [f64; 3],
    _nuclide: &Nuclide,
    fast_grid: &FastXSGrid,
    i_grid: usize,
    interp_factor: f64,
    micro_xs_total: f64,
    photon_prod_xs: f64,
    channels: Option<&CollisionChannels>,
    bank: &mut ParticleBank,
    rng: &mut R,
    mut on_photon: impl FnMut(&mut Particle, i32),
    mut redirect: Option<PhotonRedirect<'_, R>>,
) {
    if photon_prod_xs <= 0.0 || micro_xs_total <= 0.0 {
        return;
    }
    let find_products = || {
        let factor = |mt: i32| channels.map_or(1.0, |c| c.factor(mt));
        PhotonProducts::new(fast_grid, i_grid, interp_factor, incoming_energy, factor)
    };
    // How many photons to expect. In a collision with channels, the production
    // moves as the shares of its products do, and is over the total the collision
    // was sampled from.
    let mut products = None;
    let expected = match channels {
        None => photon_prod_xs / micro_xs_total,
        Some(c) if c.total > 0.0 => {
            let found = products.insert(find_products());
            photon_prod_xs * found.moved() / c.total
        }
        Some(_) => return,
    };

    // A whole number of photons, right on average.
    let n_photons = (expected - rng.random::<f64>()).ceil() as usize;
    if n_photons == 0 {
        return;
    }
    let products = products.unwrap_or_else(find_products);

    for _ in 0..n_photons {
        let Some((reaction, product)) = products.pick(rng) else {
            return;
        };
        if !has_energies(product) {
            continue;
        }
        let (e_out, mu) = product.sample(incoming_energy, rng);
        if e_out <= 0.0 {
            continue;
        }

        // Sample azimuthal angle uniformly
        let phi = rng.random::<f64>() * std::f64::consts::TAU;

        // Rotate direction relative to incident neutron direction
        // (must use pre-scatter direction, not post-scatter)
        let direction = rotate_direction_fast(
            incoming_direction[0],
            incoming_direction[1],
            incoming_direction[2],
            mu,
            phi,
        );

        // Create the photon particle
        let mut photon = Particle::new(particle.position, direction, e_out);
        photon.particle_type = ParticleType::Photon;
        photon.weight = particle.weight;
        photon.current_cell_index = particle.current_cell_index;
        photon.birth_mt = reaction.mt_number;
        // The caller's say on the photon, given the reaction it came from.
        on_photon(&mut photon, reaction.mt_number);
        // A photon emitted evenly over directions may be sent another way,
        // its weight adjusted to match.
        if let Some(redirect) = redirect.as_deref_mut()
            && product.emits_isotropically()
        {
            redirect(&mut photon, rng);
        }

        bank.bank_secondary(photon);
    }
}

/// The delayed-photon scaling of a fission reaction's photon production at
/// the collision's grid point, 1 for any other reaction.
fn delayed_scaling(fast_grid: &FastXSGrid, i_grid: usize, interp_factor: f64, mt: i32) -> f64 {
    if yamc_nuclide::nuclide::is_fission_mt(mt) && !fast_grid.delayed_photon_scaling.is_empty() {
        if i_grid + 1 < fast_grid.delayed_photon_scaling.len() {
            fast_grid.delayed_photon_scaling[i_grid]
                + interp_factor
                    * (fast_grid.delayed_photon_scaling[i_grid + 1]
                        - fast_grid.delayed_photon_scaling[i_grid])
        } else {
            fast_grid.delayed_photon_scaling[i_grid.min(fast_grid.delayed_photon_scaling.len() - 1)]
        }
    } else {
        1.0
    }
}

/// The photon products a collision can emit from, each with its share of the photon
/// production.
struct PhotonProducts<'a> {
    /// Each product and the reaction it belongs to, with the sum of the shares as far
    /// as its own. Inline for as many as most nuclides have, so that a collision does
    /// not allocate.
    running: SmallVec<[(f64, &'a Reaction, &'a ReactionProduct); 64]>,
    /// The sum of the shares without the channel factors.
    smooth: f64,
}

impl<'a> PhotonProducts<'a> {
    /// Those of the reactions open at a point of `grid`. A share is the cross section
    /// of the reaction times the yield of the product at `energy`, times the `factor`
    /// of the reaction's MT number.
    fn new(
        grid: &'a FastXSGrid,
        i_grid: usize,
        interp_factor: f64,
        energy: f64,
        factor: impl Fn(i32) -> f64,
    ) -> Self {
        let mut running = SmallVec::new();
        let (mut sum, mut smooth) = (0.0, 0.0);
        let reactions = grid.photon_rxn_mt_numbers.iter();
        for (j, (&mt, reaction)) in reactions.zip(&grid.photon_rxn_reactions).enumerate() {
            let xs = grid.photon_rxn_xs_interp(i_grid, interp_factor, j);
            if xs <= 0.0 {
                continue;
            }
            let delayed = delayed_scaling(grid, i_grid, interp_factor, mt);
            let scaled = delayed * factor(mt);
            for product in reaction.products.iter() {
                if product.is_particle_type(&ParticleType::Photon) {
                    let photons = product.product_yield.as_ref();
                    let photons = photons.map_or(1.0, |y| y.evaluate(energy));
                    sum += scaled * xs * photons;
                    smooth += delayed * xs * photons;
                    running.push((sum, reaction.as_ref(), product));
                }
            }
        }
        PhotonProducts { running, smooth }
    }

    /// What the channel factors multiply the photon production by.
    fn moved(&self) -> f64 {
        match self.running.last() {
            Some((sum, ..)) if self.smooth > 0.0 => sum / self.smooth,
            _ => 1.0,
        }
    }

    /// A product, by its share, and its reaction. `None` if none has a share.
    fn pick<R: rand::Rng>(&self, rng: &mut R) -> Option<(&'a Reaction, &'a ReactionProduct)> {
        let &(sum, ..) = self.running.last().filter(|(sum, ..)| *sum > 0.0)?;
        let at = rng.random::<f64>() * sum;
        let i = self.running.partition_point(|&(sum, ..)| sum <= at);
        let (_, reaction, product) = self.running[i.min(self.running.len() - 1)];
        Some((reaction, product))
    }
}

/// Whether the photons of `product` can be given an energy: not when the data has a
/// distribution for it that the loader does not know.
fn has_energies(product: &ReactionProduct) -> bool {
    let unknown = |distribution: &AngleEnergyDistribution| {
        matches!(
            distribution,
            AngleEnergyDistribution::UncorrelatedAngleEnergy { energy: None, .. }
        )
    };
    !product.distribution.is_empty() && !product.distribution.iter().any(unknown)
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_reaction_takes_its_own_channel_factor() {
        // A band that doubles capture, halves elastic, leaves inelastic and
        // has no fission.
        let c = CollisionChannels::new([5.0, 2.0, 1.0, 0.0], [10.0, 1.0, 1.0, 0.0]);
        assert_eq!(c.total, 8.0);
        assert_eq!(c.factor(102), 2.0);
        assert_eq!(c.factor(107), 2.0);
        assert_eq!(c.factor(2), 0.5);
        assert_eq!(c.factor(51), 1.0);
        assert_eq!(c.factor(4), 1.0);
        assert_eq!(c.factor(16), 1.0);
        // No smooth fission: nothing to scale.
        assert_eq!(c.factor(18), 1.0);
        // The nonelastic sum moves as what it sums.
        assert_eq!(c.factor(3), 1.5);
        assert_eq!(c.factor(1), 8.0 / 12.0);
    }
    use rand::rngs::StdRng;
    use rand::SeedableRng;

    /// Test arrow datasets live in `crates/yamc/tests/`. Resolve relative
    /// to this crate's manifest dir so `cargo test` works regardless of
    /// which crate's runner is invoked.
    fn td(name: &str) -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("yamc")
            .join("tests")
            .join(name)
    }

    /// A collision on a bound nuclide was sampled from the bound total, so
    /// the photons it carries are the free-atom production over that total:
    /// production per unit flux is then `N sigma_prod phi`, whatever the bound
    /// elastic is. With the free-atom total instead it was off by
    /// `sigma_t,bound / sigma_t,free`.
    #[test]
    fn photons_per_collision_follow_the_total_the_collision_was_sampled_from() {
        if !td("Fe56.arrow").exists() {
            eprintln!("Skipping: Fe56.arrow not found");
            return;
        }
        let nuclide = load_fe56();
        let neutron = Particle::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0253);
        let fast_grid = &nuclide.fast_xs[0];
        let (i_grid, f) = fast_grid.lookup_grid_index(0.0253);
        let photon_prod_xs = fast_grid.lookup_photon_prod(i_grid, f);
        let (total, absorption, scatter, fission) = fast_grid.lookup(0.0253);
        // A bound elastic three times the free one.
        let bound = CollisionChannels::new(
            [3.0 * scatter, absorption, 0.0, fission],
            [scatter, absorption, 0.0, fission],
        );
        assert_eq!(bound.factor(102), 1.0);
        let mut rng = StdRng::seed_from_u64(3);
        let mut bank = ParticleBank::new();
        let trials = 20_000;
        let mut photons = 0usize;
        for _ in 0..trials {
            bank.clear();
            sample_secondary_photons(
                &neutron,
                neutron.energy,
                neutron.direction,
                &nuclide,
                fast_grid,
                i_grid,
                f,
                total,
                photon_prod_xs,
                Some(&bound),
                &mut bank,
                &mut rng,
                |_, _| {},
                None,
            );
            photons += bank.len();
        }
        let mean = photons as f64 / trials as f64;
        let expected = photon_prod_xs / bound.total;
        assert!(
            (mean / expected - 1.0).abs() < 0.03,
            "{mean} photons per collision, expected {expected} (free total gives {})",
            photon_prod_xs / total
        );
    }

    /// Each product is picked by its share, and the shares move with the channel
    /// factors.
    #[test]
    fn products_are_picked_by_their_share() {
        if !td("Fe56.arrow").exists() {
            eprintln!("Skipping: Fe56.arrow not found");
            return;
        }
        let nuclide = load_fe56();
        let grid = &nuclide.fast_xs[0];
        let energy = 3.0e6;
        let (i, f) = grid.lookup_grid_index(energy);
        let plain = PhotonProducts::new(grid, i, f, energy, |_| 1.0);
        assert_eq!(plain.moved(), 1.0);
        let production = grid.lookup_photon_prod(i, f);
        assert!((plain.smooth / production - 1.0).abs() < 1e-3);

        let halved = PhotonProducts::new(grid, i, f, energy, |mt| if mt == 51 { 0.5 } else { 1.0 });
        assert_eq!(halved.smooth, plain.smooth);
        let shares = |products: &PhotonProducts| -> Vec<f64> {
            let ends = products.running.iter().map(|&(sum, ..)| sum);
            let starts = std::iter::once(0.0).chain(ends.clone());
            ends.zip(starts).map(|(end, start)| end - start).collect()
        };
        let (shares, before) = (shares(&halved), shares(&plain));
        let total: f64 = shares.iter().sum();
        for (k, (_, reaction, _)) in halved.running.iter().enumerate() {
            let factor = if reaction.mt_number == 51 { 0.5 } else { 1.0 };
            assert!((shares[k] - factor * before[k]).abs() < 1e-12 * total);
        }

        let mut counts = vec![0u32; shares.len()];
        let mut rng = StdRng::seed_from_u64(11);
        let n = 400_000;
        for _ in 0..n {
            let (_, picked) = halved.pick(&mut rng).unwrap();
            let mut products = halved.running.iter().map(|&(.., product)| product);
            counts[products.position(|p| std::ptr::eq(p, picked)).unwrap()] += 1;
        }
        for (k, &count) in counts.iter().enumerate() {
            let expected = f64::from(n) * shares[k] / total;
            // Five standard deviations, and five more counts for the rare products.
            let allowed = 5.0 * expected.sqrt() + 5.0;
            let off = (f64::from(count) - expected).abs();
            assert!(off <= allowed, "product {k}: {count}, expected {expected}");
        }
    }

    #[test]
    fn no_product_is_picked_when_none_has_a_share() {
        let none = PhotonProducts {
            running: SmallVec::new(),
            smooth: 0.0,
        };
        assert_eq!(none.moved(), 1.0);
        assert!(none.pick(&mut StdRng::seed_from_u64(1)).is_none());
    }

    /// Helper: load Fe56 nuclide from test data
    fn load_fe56() -> Nuclide {
        yamc_nuclide::nuclide_loader::load_nuclide(
            td("Fe56.arrow"),
            &yamc_nuclide::LoadScope::full(),
        )
        .expect("Failed to load Fe56.arrow")
    }

    #[test]
    fn test_photon_prod_in_fast_xs_grid_fe56() {
        if !td("Fe56.arrow").exists() {
            eprintln!("Skipping: Fe56.arrow not found");
            return;
        }
        let nuclide = load_fe56();

        // Fe56 should have photon-producing reactions (n,gamma at minimum)
        assert!(
            !nuclide.fast_xs.is_empty(),
            "Fe56 should have fast_xs grids"
        );

        let fast_grid = &nuclide.fast_xs[0];
        assert!(
            !fast_grid.photon_prod.is_empty(),
            "Fe56 photon_prod should be populated"
        );

        // At thermal energies, n,gamma dominates so photon_prod should be large
        let (i_grid, f) = fast_grid.lookup_grid_index(0.0253); // 25.3 meV thermal
        let pp = fast_grid.lookup_photon_prod(i_grid, f);
        assert!(
            pp > 0.0,
            "Fe56 photon_prod should be > 0 at thermal energy, got {pp}"
        );

        // At 14 MeV, photon production should also exist
        let (i_grid, f) = fast_grid.lookup_grid_index(14.0e6);
        let pp_14mev = fast_grid.lookup_photon_prod(i_grid, f);
        assert!(
            pp_14mev > 0.0,
            "Fe56 photon_prod should be > 0 at 14 MeV, got {pp_14mev}"
        );
    }

    #[test]
    fn test_sample_secondary_photons_fe56_14mev() {
        if !td("Fe56.arrow").exists() {
            eprintln!("Skipping: Fe56.arrow not found");
            return;
        }
        let nuclide = load_fe56();

        // Create a 14 MeV neutron
        let mut neutron = Particle::new([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 14.0e6);
        neutron.particle_type = ParticleType::Neutron;
        neutron.weight = 1.0;

        let mut rng = StdRng::seed_from_u64(42);
        let mut bank = ParticleBank::new();

        // Get the photon_prod and total XS
        let fast_grid = &nuclide.fast_xs[0];
        let (i_grid, f) = fast_grid.lookup_grid_index(14.0e6);
        let photon_prod_xs = fast_grid.lookup_photon_prod(i_grid, f);
        let (total_xs, _, _, _) = fast_grid.lookup(14.0e6);

        assert!(photon_prod_xs > 0.0, "Need photon_prod > 0 for this test");
        assert!(total_xs > 0.0, "Need total_xs > 0 for this test");

        // Run many trials
        let n_trials = 1000;
        let mut total_photons = 0;
        for _ in 0..n_trials {
            bank.clear();
            sample_secondary_photons(
                &neutron,
                neutron.energy,
                neutron.direction,
                &nuclide,
                fast_grid,
                i_grid,
                f,
                total_xs,
                photon_prod_xs,
                None,
                &mut bank,
                &mut rng,
                |_, _| {},
                None,
            );
            total_photons += bank.len();
        }

        // Should produce some photons
        assert!(
            total_photons > 0,
            "Should have produced some secondary photons from Fe56 + 14 MeV neutron"
        );

        // Average should be approximately photon_prod / total
        let avg = total_photons as f64 / n_trials as f64;
        let expected = photon_prod_xs / total_xs;
        assert!(
            (avg - expected).abs() < 0.5,
            "Average photons per collision ({avg:.3}) should be ~{expected:.3}"
        );
    }

    #[test]
    fn test_secondary_photons_have_correct_properties() {
        if !td("Fe56.arrow").exists() {
            eprintln!("Skipping: Fe56.arrow not found");
            return;
        }
        let nuclide = load_fe56();

        let neutron = Particle::new([1.0, 2.0, 3.0], [0.0, 0.0, 1.0], 14.0e6);
        let mut rng = StdRng::seed_from_u64(123);
        let mut bank = ParticleBank::new();

        let fast_grid = &nuclide.fast_xs[0];
        let (i_grid, f) = fast_grid.lookup_grid_index(14.0e6);
        let photon_prod_xs = fast_grid.lookup_photon_prod(i_grid, f);
        let (total_xs, _, _, _) = fast_grid.lookup(14.0e6);

        // Force high yield to ensure we get photons
        let boosted_prod = photon_prod_xs.max(total_xs * 5.0);

        for _ in 0..100 {
            bank.clear();
            sample_secondary_photons(
                &neutron,
                neutron.energy,
                neutron.direction,
                &nuclide,
                fast_grid,
                i_grid,
                f,
                total_xs,
                boosted_prod,
                None,
                &mut bank,
                &mut rng,
                |_, _| {},
                None,
            );
            if !bank.is_empty() {
                break;
            }
        }

        assert!(!bank.is_empty(), "Should have produced at least one photon");

        let photon = bank.pop_particle().unwrap();
        assert_eq!(
            photon.particle_type,
            ParticleType::Photon,
            "Secondary should be a photon"
        );
        assert!(photon.energy > 0.0, "Photon energy should be positive");
        assert_eq!(
            photon.position, neutron.position,
            "Photon should be at neutron's position"
        );
        assert_eq!(
            photon.weight, neutron.weight,
            "Photon should inherit neutron weight"
        );

        // Direction should be unit vector
        let d = photon.direction;
        let mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        assert!(
            (mag - 1.0).abs() < 1e-10,
            "Photon direction should be unit vector, got magnitude {mag}"
        );
    }

    #[test]
    fn test_photon_rxn_xs_populated() {
        if !td("Fe56.arrow").exists() {
            eprintln!("Skipping: Fe56.arrow not found");
            return;
        }
        let nuclide = load_fe56();
        let fast_grid = &nuclide.fast_xs[0];

        assert!(
            !fast_grid.photon_rxn_xs().is_empty(),
            "Fe56 should have photon-producing reactions in photon_rxn_xs"
        );

        // Check that photon_rxn_xs entries have the right structure
        let n_mts = fast_grid.photon_rxn_mt_numbers.len();
        assert_eq!(
            fast_grid.photon_rxn_xs().len(),
            fast_grid.energy.len() * n_mts,
            "flat photon_rxn_xs should be [n_energies * n_mts]"
        );
        for (j, &mt) in fast_grid.photon_rxn_mt_numbers.iter().enumerate() {
            let reaction = &fast_grid.photon_rxn_reactions[j];
            assert!(mt > 0, "MT should be positive");
            // Reaction should have photon products
            let has_photon = reaction
                .products
                .iter()
                .any(|p| p.is_particle_type(&ParticleType::Photon));
            assert!(
                has_photon,
                "Reaction MT {mt} in photon_rxn_xs should have photon products"
            );
            // Photon products should have distributions
            for product in reaction.products.iter() {
                if product.is_particle_type(&ParticleType::Photon) {
                    assert!(
                        !product.distribution.is_empty(),
                        "Photon product in MT {mt} should have distributions"
                    );
                }
            }
        }
    }
}
