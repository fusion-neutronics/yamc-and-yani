//! Neutron scattering kinematics: elastic, inelastic, and "other" scatter
//! channels, the CM elastic-mu sampler, and weight-cutoff roulette.

use super::*;
use yamc_physics::neutron::inelastic::{emitted_neutrons, multiplicity, neutron_product};

/// MT 2 elastic scattering, routed through the shared GPU/CPU samplers
/// `yamc_physics::gpu::flat::{elastic_mu_cm, free_gas_elastic}` driven by a
/// threaded 64-bit PCG state. The CPU and the GPU kernel +
/// CPU-twin sample the *same* tabulated CM angular distribution and the
/// *same* free-gas thermal kinematics, so the two transport paths cannot drift
/// (separate samplers are what produce epithermal GPU/CPU divergence).
///
/// Draw schedule (PCG `next_xi`, in the kernel/twin order): `xi3` (the angle
/// seed, drawn once at the reaction-type split and passed in)
/// seeds the isotropic fallback, then `elastic_mu_cm` (bracket + CDF inversion),
/// then `free_gas_elastic`, then ONE lab-azimuth draw
/// `phi = TAU * next_xi(pcg)`. For the cold-target high-energy regime
/// (`E >= 400*kT`, `AWR > 1`) `free_gas_elastic` reports `did_run = false` and
/// the closed-form two-body kinematics are applied, rotated by that azimuth
/// (equivalent to the previous full CM transform with a target at rest).
///
/// The azimuth draw is UNCONDITIONAL: the GPU kernel and
/// its CPU twin draw it in the common tail after the reaction branch, for warp
/// coherence, and skip only the ROTATION when the free-gas vector CM transform
/// already wrote the direction (that transform is not reducible to a
/// `(mu_lab, phi)` rotation about the incident direction). Skipping the draw as
/// well would consume one fewer value on the free-gas path and desynchronise
/// the rest of the history from the GPU stream -- worth ~100% of thermal
/// moderating histories in a matched-stream GPU/CPU comparison.
///
/// Returns the centre-of-mass cosine drawn from the elastic angular table,
/// or `None` where a thermal scattering table scattered the neutron instead.
/// The history always continues: the free-gas sampler handles the near-zero
/// CM-speed case internally.
///
/// `free_gas_threshold` (the model option, default `400.0`) sets the free-gas
/// regime boundary at `free_gas_threshold * kT`. It is forwarded to the shared
/// `free_gas_elastic` sampler, which the GPU kernel + CPU twin pass the same
/// value, so the boundary cannot drift between backends.
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_elastic(
    particle: &mut yamc_particle::particle::Particle,
    nuclide: &Nuclide,
    material: &Material,
    constituent_reaction: &Reaction,
    free_gas_threshold: f64,
    particle_idx: usize,
    // Angle seed drawn once at the reaction-type split, mirroring the
    // kernel/twin `xi3`. This function draws none of its own.
    xi3: f64,
    pcg: &mut u64,
) -> Option<f64> {
    use yamc_rng::next_xi;

    // Debug: count MT 2 (elastic)
    #[cfg(feature = "debug_runtime")]
    TOTAL_SCATTER_MT2.fetch_add(1, Ordering::Relaxed);

    let awr = nuclide
        .atomic_weight_ratio
        .expect("No atomic weight ratio for nuclide");
    let temperature_k = material.temperature_k();
    let e_in = particle.energy;
    let [dx, dy, dz] = particle.direction;

    // A nuclide bound by a thermal scattering table, below its energy_max,
    // scatters by the table (see `sample_bound`), unless the draw picks the
    // free share of a partly bound nuclide.
    if let Some(bound) = nuclide
        .name
        .as_deref()
        .and_then(|n| material.thermal_for(n))
        .filter(|b| e_in < b.table.energy_max)
        && let Some((e_out, mu)) =
            sample_bound(bound, nuclide, material, constituent_reaction, e_in, pcg)
    {
        // The lab azimuth, the last draw of every elastic collision.
        let phi = std::f64::consts::TAU * next_xi(pcg);
        particle.energy = if e_out > 1e-20 { e_out } else { 1e-11 };
        particle.direction = rotate_direction_fast(dx, dy, dz, mu, phi);
        let _ = (xi3, particle_idx);
        return None;
    }

    // Locate the elastic neutron product's CM angular distribution (if any),
    // then fetch the per-nuclide flat table (built + cached on first use).
    let flat = elastic_flat(nuclide, constituent_reaction);

    // (1) CM scattering cosine via the shared tabulated sampler. `xi3` (the
    // angle seed, passed in from the reaction-type split) seeds the isotropic
    // fallback, mirroring the kernel/twin `xi3` role.
    let mu_cm = yamc_physics::gpu::flat::elastic_mu_cm::sample_elastic_mu_cm(
        e_in,
        xi3,
        &flat.energy_grid,
        &flat.n_mu,
        &flat.interp,
        &flat.mu,
        &flat.cdf,
        &flat.pdf,
        &flat.mu_offset,
        pcg,
    );

    // (2) Free-gas elastic kinematics (epithermal / thermal regime). Returns
    // `did_run = false` for the cold-target high-energy regime, handled below.
    let (new_dx, new_dy, new_dz, new_e, did_run) =
        yamc_physics::gpu::flat::free_gas_elastic::sample_free_gas_elastic(
            e_in,
            dx,
            dy,
            dz,
            awr,
            temperature_k,
            free_gas_threshold,
            mu_cm,
            pcg,
        );

    // (3) Lab azimuth, drawn UNCONDITIONALLY here. The GPU
    // kernel and its CPU twin make this draw in the common tail after the
    // reaction branch, i.e. immediately after the free-gas sampler on the
    // elastic arm, whether or not free-gas already wrote the direction, and
    // then skip only the ROTATION. Drawing it conditionally here consumed one
    // fewer value on the free-gas path and desynchronised the rest of the
    // history from the GPU stream.
    let phi = std::f64::consts::TAU * next_xi(pcg);

    let (e_out, out_dir) = if did_run {
        // Free-gas wrote the direction with its vector CM transform, which is
        // not reducible to a (mu_lab, phi) rotation about the incident
        // direction: the draw above is consumed, the rotation is skipped.
        (new_e, [new_dx, new_dy, new_dz])
    } else {
        // Cold-target asymptotic two-body kinematics (= the full CM transform
        // with the target at rest); the lab azimuth is uniform.
        let one_plus_a = awr + 1.0;
        let denom = one_plus_a * one_plus_a;
        let numer = awr * awr + 2.0 * awr * mu_cm + 1.0;
        let e_out = e_in * numer / denom;
        let mu_lab = (1.0 + awr * mu_cm) / numer.sqrt();
        (e_out, rotate_direction_fast(dx, dy, dz, mu_lab, phi))
    };

    if is_debug_elastic() {
        log_elastic_scatter(e_in, mu_cm, e_out, did_run);
    }

    if e_out > 1e-20 {
        particle.energy = e_out;
        particle.direction = out_dir;
        // Debug collision logging: elastic scatter result
        #[cfg(feature = "debug_collision")]
        log_scatter_result(particle_idx, e_in, e_out, 2);
    } else {
        // Extremely low energy - particle effectively stopped.
        particle.energy = 1e-11;
        #[cfg(feature = "debug_collision")]
        log_scatter_result(particle_idx, e_in, 1e-11, 2);
    }
    let _ = particle_idx; // used only under `debug_collision`
    Some(mu_cm)
}

/// For an elastic scatter at `e_in` that `scatter_elastic` gives two-body
/// kinematics off a target at rest (a nuclide heavier than a neutron, above
/// the free-gas threshold, not bound by a thermal table), the density in the
/// lab cosine and the energy of a neutron leaving at that cosine; `None`
/// otherwise. An aimed elastic scatter draws toward the tally regions with it
/// (see `scatter_aim`).
///
/// The density is the sampler's centre-of-mass density (its mixture of the
/// two rows of the angular table that bracket `e_in`) at the CM cosine `c`
/// that leaves at lab cosine `m`, times `dc/dm`. For a target `A` times the
/// neutron's mass, `c = (m^2 - 1 + m sqrt(A^2 - 1 + m^2)) / A` and
/// `E' = e_in (A^2 + 2 A c + 1) / (A + 1)^2`.
pub(super) fn elastic_at_rest_density<'a>(
    nuclide: &'a Nuclide,
    material: &Material,
    constituent_reaction: &'a Reaction,
    free_gas_threshold: f64,
    e_in: f64,
) -> Option<impl Fn(f64) -> (f64, f64) + 'a> {
    let awr = nuclide.atomic_weight_ratio?;
    if awr <= 1.0 {
        return None;
    }
    let temperature_k = material.temperature_k();
    if temperature_k > 0.0 && e_in < free_gas_threshold * 8.617333e-5 * temperature_k {
        return None;
    }
    if nuclide
        .name
        .as_deref()
        .and_then(|n| material.thermal_for(n))
        .is_some_and(|b| e_in < b.table.energy_max)
    {
        return None;
    }
    let flat = elastic_flat(nuclide, constituent_reaction);
    let rows = elastic_rows(flat, e_in);
    let a = awr;
    Some(move |m: f64| {
        let m = m.clamp(-1.0, 1.0);
        let c = ((m * m - 1.0 + m * (a * a - 1.0 + m * m).sqrt()) / a).clamp(-1.0, 1.0);
        let s = a * a + 2.0 * a * c + 1.0;
        let dc_dm = s.powf(1.5) / (a * a * (a + c));
        let pdf_cm: f64 = rows
            .iter()
            .filter(|r| r.1 > 0.0)
            .map(|&(k, w)| w * elastic_row_pdf(flat, k, c))
            .sum();
        (pdf_cm * dc_dm, e_in * s / ((a + 1.0) * (a + 1.0)))
    })
}

/// The elastic neutron's CM angular table of `nuclide`, from `elastic`'s
/// distribution (built and cached on first use; isotropic where it has none).
pub(super) fn elastic_flat<'a>(
    nuclide: &'a Nuclide,
    elastic: &Reaction,
) -> &'a yamc_nuclide::reaction_product::angle::ElasticAngleFlat {
    let angle = elastic
        .products
        .iter()
        .find(|p| p.is_particle_type(&yamc_nuclide::reaction_product::ParticleType::Neutron))
        .and_then(|p| p.distribution.first())
        .and_then(|d| match d {
            AngleEnergyDistribution::UncorrelatedAngleEnergy { angle, .. } => Some(angle),
            _ => None,
        });
    nuclide.elastic_flat_cache.get_or_build(angle)
}

/// The rows of `flat` the elastic sampler mixes at `e`, each with the
/// probability it draws it (the upper with probability `r`), `usize::MAX`
/// standing for the isotropic fallback of an empty table.
pub(super) fn elastic_rows(
    flat: &yamc_nuclide::reaction_product::angle::ElasticAngleFlat,
    e: f64,
) -> [(usize, f64); 2] {
    let n_ae = flat.energy_grid.len();
    if n_ae == 0 {
        return [(usize::MAX, 1.0), (usize::MAX, 0.0)];
    }
    let (i, r) = bracket(e, &flat.energy_grid);
    if i + 1 < n_ae {
        [(i, 1.0 - r), (i + 1, r)]
    } else {
        [(i, 1.0), (i, 0.0)]
    }
}

/// The density row `k` of `flat` samples the CM cosine `c` by, as the
/// elastic sampler reads it (histogram or lin-lin, isotropic where the row
/// has no table).
pub(super) fn elastic_row_pdf(
    flat: &yamc_nuclide::reaction_product::angle::ElasticAngleFlat,
    k: usize,
    c: f64,
) -> f64 {
    if k == usize::MAX || flat.n_mu[k] < 2 {
        return 0.5;
    }
    let n = flat.n_mu[k] as usize;
    let off = flat.mu_offset[k] as usize;
    let x = &flat.mu[off..off + n];
    let p = &flat.pdf[off..off + n];
    if c < x[0] || c > x[n - 1] {
        return 0.0;
    }
    let j = (x.partition_point(|&v| v <= c).max(1) - 1).min(n - 2);
    let dx = x[j + 1] - x[j];
    if flat.interp[k] == yamc_physics::gpu::flat::elastic_mu_cm::ANGLE_INTERP_LINLIN && dx > 0.0 {
        p[j] + (p[j + 1] - p[j]) * (c - x[j]) / dx
    } else {
        p[j]
    }
}

/// The row below `e` on `grid` and the fraction of the way to the next, as
/// the elastic sampler brackets it.
fn bracket(e: f64, grid: &[f64]) -> (usize, f64) {
    let n = grid.len();
    if e >= grid[n - 1] {
        return (if n > 1 { n - 2 } else { 0 }, 1.0);
    }
    if e <= grid[0] {
        return (0, 0.0);
    }
    let i = grid.partition_point(|&g| g <= e) - 1;
    let de = grid[i + 1] - grid[i];
    (i, if de > 0.0 { (e - grid[i]) / de } else { 0.0 })
}

/// Scatter off a bound nuclide by its thermal scattering table, returning
/// `(E', mu_lab)`, or `None` when the free share of a partly bound nuclide was
/// drawn (the caller then scatters it as a free atom).
///
/// Draw schedule, before the sampler's own draws (see
/// `yamc_physics::gpu::flat::thermal_sab`) and the caller's azimuth:
/// 1. bound or free, with probability f (sigma_el,b + sigma_inel,b) over the
///    elastic cross section, only when the bound fraction f is below 1;
/// 2. the upper of the two table temperatures with probability equal to its
///    blend weight, only when the material sits between two (the
///    cross sections blend, the distribution is one table's);
/// 3. elastic or inelastic in proportion to that table's cross sections, only
///    when the table has an elastic part;
/// 4. coherent or incoherent in proportion, only for mixed elastic.
fn sample_bound(
    bound: &yamc_materials::material::BoundThermal,
    nuclide: &Nuclide,
    material: &Material,
    elastic: &Reaction,
    e_in: f64,
    pcg: &mut u64,
) -> Option<(f64, f64)> {
    use yamc_nuclide::thermal_scattering::Elastic;
    use yamc_physics::gpu::flat::thermal_sab;
    use yamc_rng::next_xi;

    if bound.fraction < 1.0 {
        let thermal = bound.fraction * (bound.elastic_xs(e_in) + bound.inelastic_xs(e_in));
        let free = free_elastic_xs(nuclide, material, elastic, e_in);
        let total = thermal + (1.0 - bound.fraction) * free;
        if total <= 0.0 || next_xi(pcg) * total >= thermal {
            return None;
        }
    }
    let table = match bound.bracket() {
        (lo, None) => lo,
        (lo, Some((hi, w))) => {
            if next_xi(pcg) < w {
                hi
            } else {
                lo
            }
        }
    };
    let inelastic_xs =
        yamc_nuclide::interpolate_linear(&table.inelastic.energy, &table.inelastic.xs, e_in);
    let elastic_xs = table.elastic.as_ref().map_or(0.0, |e| e.xs(e_in));
    let choose_elastic =
        elastic_xs > 0.0 && next_xi(pcg) * (elastic_xs + inelastic_xs) < elastic_xs;
    if choose_elastic {
        let el = table.elastic.as_ref().expect("elastic_xs > 0");
        return Some(match el {
            Elastic::Coherent {
                bragg_edges,
                factors,
            } => thermal_sab::coherent_elastic(e_in, bragg_edges, factors, pcg),
            Elastic::Incoherent { debye_waller, .. } => {
                thermal_sab::incoherent_elastic(e_in, *debye_waller, pcg)
            }
            Elastic::Mixed {
                bragg_edges,
                factors,
                bound_xs,
                debye_waller,
            } => {
                let n = bragg_edges.partition_point(|&e| e <= e_in);
                let coh = if n == 0 { 0.0 } else { factors[n - 1] / e_in };
                let x = 2.0 * e_in * debye_waller;
                let inc = if x == 0.0 {
                    *bound_xs
                } else {
                    bound_xs / 2.0 * -(-2.0 * x).exp_m1() / x
                };
                if coh > 0.0 && next_xi(pcg) * (coh + inc) < coh {
                    thermal_sab::coherent_elastic(e_in, bragg_edges, factors, pcg)
                } else {
                    thermal_sab::incoherent_elastic(e_in, *debye_waller, pcg)
                }
            }
        });
    }
    let inelastic = &table.inelastic;
    Some(thermal_sab::incoherent_inelastic(
        e_in,
        &inelastic.energy,
        |l| {
            let d = &inelastic.distributions[l];
            thermal_sab::Outgoing {
                energy_out: &d.energy_out,
                pdf: &d.pdf,
                cdf: &d.cdf,
                mu: &d.mu,
                n_mu: inelastic.n_mu,
            }
        },
        pcg,
    ))
}

/// The free-atom elastic cross section of `nuclide` at `e_in`, at the
/// material's temperature, from its MT 2 reaction.
fn free_elastic_xs(nuclide: &Nuclide, material: &Material, elastic: &Reaction, e_in: f64) -> f64 {
    let Some(grid) = nuclide
        .energy
        .as_ref()
        .and_then(|m| m.get(material.temperature()))
    else {
        return 0.0;
    };
    let start = elastic.threshold_idx.min(grid.len());
    let energies = &grid[start..];
    if energies.len() != elastic.cross_section.len() || energies.is_empty() {
        return 0.0;
    }
    yamc_nuclide::interpolate_linear(energies, &elastic.cross_section, e_in)
}

/// The neutrons `reaction` gives on the shared PCG stream, each drawn on its own
/// by `outgoing` from an angle seed: its cosine and energy in the lab, and
/// whether the collision was possible at all. The particle becomes the first of
/// them and the rest are banked. False, with nothing drawn, if there are none.
///
/// The draws are in the GPU twin's order: the first neutron's kinematics, off
/// `xi3` (the angle seed drawn at the reaction-type split); for each other one an
/// angle seed, its kinematics and its azimuth; and last the first one's azimuth,
/// whatever came of it. All turn from the incident direction. An impossible
/// collision ends the particle, and gives no secondary.
fn emit_on_shared_stream(
    particle: &mut yamc_particle::particle::Particle,
    reaction: &Reaction,
    particle_bank: &mut ParticleBank,
    xi3: f64,
    pcg: &mut u64,
    mut outgoing: impl FnMut(f64, &mut u64) -> (f64, f64, bool),
) -> bool {
    use yamc_rng::next_xi;
    let Some(product) = neutron_product(reaction) else {
        return false;
    };
    let (neutrons, weight) = multiplicity(product, particle.energy);
    if neutrons == 0 {
        return false;
    }
    particle.weight *= weight;
    let [dx, dy, dz] = particle.direction;
    let head = |of: &mut yamc_particle::particle::Particle, mu: f64, energy: f64, pcg: &mut u64| {
        of.direction = rotate_direction_fast(dx, dy, dz, mu, std::f64::consts::TAU * next_xi(pcg));
        of.energy = if energy > 1e-20 { energy } else { 1e-11 };
    };
    let (mu, energy, possible) = outgoing(xi3, pcg);
    for _ in 1..neutrons {
        let xi = next_xi(pcg);
        let (mu, energy, possible) = outgoing(xi, pcg);
        if possible {
            let mut secondary = particle.clone();
            head(&mut secondary, mu, energy, pcg);
            particle_bank.bank_secondary(secondary);
        }
    }
    if possible {
        head(particle, mu, energy, pcg);
    } else {
        next_xi(pcg);
        particle.alive = false;
    }
    true
}

/// DISCRETE inelastic levels (MT 51-90, and LevelInelastic MT 875-890) with
/// closed-form-Q kinematics on the shared PCG stream.
///
/// Routed here (from the analog single-nuclide path) only when the constituent's
/// first neutron product carries a `LevelInelastic` energy distribution. The CM
/// outgoing energy is the closed-form Q value and the CM cosine is drawn from
/// the same `elastic_mu_cm` sampler the GPU reuses for inelastic, so the level
/// kinematics are bit-identical to the GPU twin. The lab azimuth uses
/// `TAU * next_xi(pcg)` (matching `scatter_elastic`).
///
/// Returns `false` only when the yield is zero (no neutron produced).
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_inelastic_level(
    particle: &mut yamc_particle::particle::Particle,
    nuclide: &Nuclide,
    constituent_reaction: &Reaction,
    particle_idx: usize,
    particle_bank: &mut ParticleBank,
    xi3: f64,
    pcg: &mut u64,
) -> bool {
    let awr = nuclide
        .atomic_weight_ratio
        .expect("No atomic weight ratio for nuclide");
    let e_in = particle.energy;

    // The first neutron product carries the level's angular distribution.
    let Some(product) = neutron_product(constituent_reaction) else {
        return false;
    };
    let angle = product.distribution.first().and_then(|d| match d {
        AngleEnergyDistribution::UncorrelatedAngleEnergy { angle, .. } => Some(angle),
        _ => None,
    });
    let flat = nuclide
        .inelastic_angle_flat_cache
        .get_or_build(constituent_reaction.mt_number, angle);

    // Closed-form-Q energy + shared CM-cosine sampler (bit-identical to the GPU).
    let outgoing = |xi: f64, pcg: &mut u64| {
        yamc_physics::neutron::inelastic::sample_level_inelastic(
            e_in,
            awr,
            constituent_reaction.q_value,
            constituent_reaction.scatter_in_cm,
            xi,
            &flat.energy_grid,
            &flat.n_mu,
            &flat.interp,
            &flat.mu,
            &flat.cdf,
            &flat.pdf,
            &flat.mu_offset,
            pcg,
        )
        .map_or((0.0, e_in, false), |(energy, mu)| (mu, energy, true))
    };
    let proceed = emit_on_shared_stream(
        particle,
        constituent_reaction,
        particle_bank,
        xi3,
        pcg,
        outgoing,
    );
    #[cfg(feature = "debug_collision")]
    log_scatter_result(
        particle_idx,
        e_in,
        particle.energy,
        constituent_reaction.mt_number,
    );
    let _ = particle_idx; // used only under `debug_collision`
    proceed
}

/// Reactions with a law for the energy of their neutrons, on the shared PCG
/// stream: continuum inelastic scattering (MT 91), tabulated levels, and (n,xn) /
/// (n,n'x) (MT 5 / 16 / 17 / 22 / 28 / ...).
///
/// The law's tables come from the run-scoped [`InelasticFlatCache`], which
/// flattens the reaction through the SAME extractors yamc-gpu packs into its
/// per-material buffers, so the CPU and the GPU read byte-identical data (pinned
/// by yamc-gpu's `inelastic_flat_cache_parity` test) and a collision is
/// bit-identical to the GPU twin's.
///
/// `None`, with nothing drawn and the particle untouched, when the flat layer
/// does not recognise the law (`InelasticFlat::has_outgoing_energy_law`, which
/// also covers a reaction with no neutron product). The caller then keeps the
/// `FastRng` path, which knows more laws. Otherwise whether a neutron came out.
#[allow(clippy::too_many_arguments)]
pub(super) fn scatter_by_law(
    particle: &mut yamc_particle::particle::Particle,
    nuclide: &Nuclide,
    constituent_reaction: &Reaction,
    particle_idx: usize,
    particle_bank: &mut ParticleBank,
    // Angle seed drawn once at the reaction-type split, the twin's `xi3`.
    xi3: f64,
    pcg: &mut u64,
    flat_cache: &InelasticFlatCache,
) -> Option<bool> {
    let flat = flat_cache.get_or_build(nuclide, constituent_reaction);
    if !flat.has_outgoing_energy_law() {
        return None;
    }
    let awr = nuclide
        .atomic_weight_ratio
        .expect("No atomic weight ratio for nuclide");
    let e_in = particle.energy;

    // Closed-form CM energy, computed exactly as the GPU twin does before its
    // `sample_inelastic_kinematics` call. Only the `LevelInelastic` fallback
    // branch consumes it (every law reaching here overrides it), but it is
    // passed with the same value and in the same expression order regardless.
    let abs_q = flat.q_value.abs();
    let threshold = (awr + 1.0) / awr * abs_q;
    let mass_ratio = (awr / (awr + 1.0)).powi(2);
    let e_cm_closed = mass_ratio * (e_in - threshold);

    let proceed = emit_on_shared_stream(
        particle,
        constituent_reaction,
        particle_bank,
        xi3,
        pcg,
        |xi, pcg| flat.sample_kinematics(e_in, awr, e_cm_closed, xi, pcg),
    );
    #[cfg(feature = "debug_collision")]
    log_scatter_result(
        particle_idx,
        e_in,
        particle.energy,
        constituent_reaction.mt_number,
    );
    let _ = particle_idx; // used only under `debug_collision`
    Some(proceed)
}

/// Any reaction that gives neutrons, by the laws of its products: the particle
/// becomes the first of them and the rest are banked. False, with nothing changed,
/// if there are none.
///
/// Draws on `FastRng`, so not stream-matched to the GPU. Reached only when
/// [`scatter_by_law`] does not recognise the reaction's outgoing-energy law, and
/// for a nuclide without a `fast_xs` grid.
pub(super) fn scatter_by_products(
    particle: &mut yamc_particle::particle::Particle,
    nuclide: &Nuclide,
    constituent_reaction: &Reaction,
    particle_idx: usize,
    particle_bank: &mut ParticleBank,
    rng: &mut FastRng,
) -> bool {
    let awr = nuclide
        .atomic_weight_ratio
        .expect("No atomic weight ratio for nuclide");
    let mut neutrons = emitted_neutrons(particle, constituent_reaction, awr, rng).into_iter();
    let Some(first) = neutrons.next() else {
        return false;
    };
    #[cfg(feature = "debug_collision")]
    log_scatter_result(
        particle_idx,
        particle.energy,
        first.energy,
        constituent_reaction.mt_number,
    );
    let _ = particle_idx; // used only under `debug_collision`
    *particle = first;
    for neutron in neutrons {
        particle_bank.bank_secondary(neutron);
    }
    true
}

/// Weight-cutoff Russian-roulette decision. Given the pre-roulette weight,
/// the survival weight, and the random draw `xi ∈ [0, 1)`, returns
/// `Some(weight_survive)` if the particle survives (continuing at that
/// weight) or `None` if it is killed. Pure -- the caller owns the RNG draw
/// and the tracker bookkeeping. Survival probability `weight / weight_survive`
/// leaves the expected weight unchanged.
pub(super) fn weight_cutoff_roulette(weight: f64, weight_survive: f64, xi: f64) -> Option<f64> {
    if xi < weight / weight_survive {
        Some(weight_survive)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    /// The lab-cosine density an aimed elastic scatter draws toward the
    /// targets with matches the cosines `scatter_elastic` samples, and gives
    /// the energy it gives.
    #[test]
    fn elastic_at_rest_density_matches_the_sampler() {
        for name in ["O16", "Fe56"] {
            let path = format!("tests/{name}.arrow");
            if !std::path::Path::new(&path).exists() {
                eprintln!("Skipping: {path} not found");
                continue;
            }
            let mut mat = Material::new(
                HashMap::from([(name.into(), 1.0)]),
                "atom",
                "g/cm3",
                Some(1.0),
            )
            .unwrap();
            mat.set_temperature("294");
            mat.read_nuclear_data(&HashMap::from([(name.to_string(), path)]), None)
                .unwrap();
            let nuclide = mat.nuclide_data[name].clone();
            let elastic = nuclide.elastic_reaction(mat.temperature()).unwrap();
            for e in [2.0e5, 1.0e6, 3.7e6, 1.41e7] {
                let density = elastic_at_rest_density(&nuclide, &mat, elastic, 400.0, e)
                    .expect("at-rest kinematics");
                let fine = 200_000;
                let h = 2.0 / fine as f64;
                let integral: f64 = (0..fine)
                    .map(|i| density(-1.0 + (i as f64 + 0.5) * h).0 * h)
                    .sum();
                assert!(
                    (integral - 1.0).abs() < 2e-3,
                    "{name} at {e:e} eV: density integrates to {integral}"
                );
                const BINS: usize = 20;
                let mut expected = [0.0f64; BINS];
                for i in 0..fine {
                    let m = -1.0 + (i as f64 + 0.5) * h;
                    expected[((m + 1.0) / 2.0 * BINS as f64) as usize] += density(m).0 * h;
                }
                let n = 400_000;
                let mut counts = [0usize; BINS];
                let mut pcg = 0x853c_49e6_748f_ea9bu64;
                for _ in 0..n {
                    let mut p =
                        yamc_particle::particle::Particle::new([0.0; 3], [0.0, 0.0, 1.0], e);
                    let xi3 = yamc_rng::next_xi(&mut pcg);
                    scatter_elastic(&mut p, &nuclide, &mat, elastic, 400.0, 0, xi3, &mut pcg);
                    let m = p.direction[2].clamp(-1.0, 1.0);
                    let want = density(m).1;
                    assert!(
                        (p.energy - want).abs() <= 1e-9 * want,
                        "{name} at {e:e} eV, mu {m}: energy {} against {want}",
                        p.energy
                    );
                    counts[(((m + 1.0) / 2.0 * BINS as f64) as usize).min(BINS - 1)] += 1;
                }
                for b in 0..BINS {
                    let p = expected[b];
                    let sd = (n as f64 * p * (1.0 - p)).sqrt().max(1.0);
                    let z = (counts[b] as f64 - n as f64 * p) / sd;
                    assert!(
                        z.abs() < 5.0,
                        "{name} at {e:e} eV, bin {b}: {} sampled against {:.1} (z {z:.1})",
                        counts[b],
                        n as f64 * p
                    );
                }
            }
        }
    }
}
