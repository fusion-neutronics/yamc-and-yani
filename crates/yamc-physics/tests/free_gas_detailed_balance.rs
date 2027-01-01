//! The free-gas elastic kernel's equilibrium.
//!
//! Scattering one neutron off a free gas over and over settles it into a
//! distribution that detailed balance gives exactly, so this checks the kernel
//! as a whole: the atom it draws and the collision it works out.

use yamc_physics::gpu::flat::free_gas_elastic::sample_free_gas_elastic;

const K_B: f64 = 8.617333e-5;
const T: f64 = 294.0;
const KT: f64 = K_B * T;
/// H1: the case the V&V flags, and the one where target motion matters most.
const AWR_H1: f64 = 0.9991673;
/// Matches the transport default, in units of kT.
const FREE_GAS_THRESHOLD: f64 = 400.0;

/// Walk one neutron through many free-gas collisions and return the sampled
/// energies after discarding a burn-in.
fn equilibrium_energies(n_collisions: usize, burn_in: usize, seed: u32) -> Vec<f64> {
    equilibrium_energies_at(AWR_H1, T, n_collisions, burn_in, seed)
}

/// The same chain off atoms of `awr` neutron masses at any temperature.
fn equilibrium_energies_at(
    awr: f64,
    temperature_k: f64,
    n_collisions: usize,
    burn_in: usize,
    seed: u32,
) -> Vec<f64> {
    let kt = K_B * temperature_k;
    let mut state = yamc_rng::expand_seed(seed);
    let mut e = kt; // start near equilibrium so burn-in is short
    let mut direction = [0.0_f64, 0.0, 1.0];
    let mut out = Vec::with_capacity(n_collisions.saturating_sub(burn_in));
    for i in 0..n_collisions {
        // Isotropic in the centre of mass.
        let mu_cm = 2.0 * yamc_rng::next_xi(&mut state) - 1.0;
        let (e_out, turned) = sample_free_gas_elastic(
            e,
            direction,
            awr,
            temperature_k,
            FREE_GAS_THRESHOLD,
            mu_cm,
            &mut state,
        )
        .expect("the atoms move at these energies");
        assert!(
            e_out > 0.0 && e_out.is_finite(),
            "collision {i} produced a non-physical outgoing energy {e_out}"
        );
        e = e_out;
        direction = turned;
        if i >= burn_in {
            out.push(e);
        }
    }
    out
}

/// The mean energy the chain settles at, in units of kT.
///
/// Every collision counts once here, however long the neutron took to meet it, so
/// by detailed balance the chain's distribution is the neutron's Maxwellian times
/// the rate at which it meets atoms, which goes as the speed `g` between the two.
/// `g` and the velocity of the centre of mass are independent, so the energy is
/// that of the centre of mass, `3/2 kT / (A + 1)`, plus the neutron's in it,
/// `(A / (A + 1))^2 <g^3> / <g> / 2 = 2 kT A / (A + 1)`.
///
/// This is neither the mean of a Maxwellian (3/2) nor of its flux (2).
fn equilibrium_kt(awr: f64) -> f64 {
    (2.0 * awr + 1.5) / (awr + 1.0)
}

#[test]
fn equilibrium_has_the_exact_mean_energy() {
    for awr in [0.5, AWR_H1, 4.0, 11.9] {
        let e = equilibrium_energies_at(awr, T, 2_000_000, 20_000, 0x01CE_5EED_u32);
        let mean_kt = (e.iter().sum::<f64>() / e.len() as f64) / KT;
        // Successive collisions are correlated, so this is well above what the
        // count alone would give.
        let expected = equilibrium_kt(awr);
        assert!(
            (mean_kt - expected).abs() < 0.005 * expected,
            "{awr}: {mean_kt:.4} kT, not {expected:.4} kT"
        );
    }
}

/// Shape, not just the mean: the equilibrium spectrum must be smooth and unimodal,
/// with no spike or hole of the kind a broken rejection branch would leave. A
/// mean-only check can hide probability moved from the peak into the tail.
#[test]
fn equilibrium_spectrum_is_smooth_and_unimodal() {
    let energies = equilibrium_energies(1_000_000, 50_000, 0xBA5E_BA11_u32);
    let edges: Vec<f64> = (0..=24).map(|i| 0.05 * KT * 1.35_f64.powi(i)).collect();
    let mut counts = vec![0usize; edges.len() - 1];
    for &e in &energies {
        if e >= edges[0] && e < edges[edges.len() - 1] {
            counts[edges.partition_point(|&x| x <= e) - 1] += 1;
        }
    }
    // Per-unit-energy density, so the geometric binning cannot fake a shape.
    let dens: Vec<f64> = counts
        .iter()
        .enumerate()
        .map(|(k, &c)| c as f64 / (edges[k + 1] - edges[k]))
        .collect();
    let peak = dens
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).expect("finite densities"))
        .map(|(k, _)| k)
        .expect("non-empty");
    assert!(
        peak > 0 && peak + 1 < dens.len(),
        "the equilibrium peak landed on bin {peak} of {}, so the binning does not \
         bracket the distribution",
        dens.len()
    );
    for k in 1..dens.len() {
        if counts[k] < 500 || counts[k - 1] < 500 {
            continue;
        }
        let (prev, cur) = (dens[k - 1], dens[k]);
        let tol = 1.0 + 6.0 / (counts[k] as f64).sqrt();
        if k <= peak {
            assert!(
                cur * tol >= prev,
                "equilibrium spectrum dips at bin {k} ([{:.3e}, {:.3e}] eV) below the \
                 peak: density {cur:.4e} against {prev:.4e}. A hole here means a \
                 rejection branch is dropping part of the target distribution",
                edges[k],
                edges[k + 1]
            );
        } else {
            assert!(
                prev * tol >= cur,
                "equilibrium spectrum rises at bin {k} ([{:.3e}, {:.3e}] eV) above the \
                 peak: density {cur:.4e} against {prev:.4e}",
                edges[k],
                edges[k + 1]
            );
        }
    }
}

/// Above the threshold a target with `awr > 1` is treated as stationary, but H1
/// (`awr < 1`) must keep sampling target motion at every energy -- the condition
/// is `E >= free_gas_threshold * kT && awr > 1.0`. If this regressed,
/// H's up-scattering would vanish above 400 kT.
#[test]
fn hydrogen_never_falls_back_to_a_stationary_target() {
    let mut state = yamc_rng::expand_seed(7);
    for &e in &[1.0e-3_f64, 1.0, 10.0, 1.0e3, 1.0e5, 1.0e6] {
        let did_run = sample_free_gas_elastic(
            e,
            [0.0, 0.0, 1.0],
            AWR_H1,
            T,
            FREE_GAS_THRESHOLD,
            0.3,
            &mut state,
        )
        .is_some();
        assert!(
            did_run,
            "H1 at {e:.3e} eV took the stationary-target path; awr = {AWR_H1} is below 1 \
             so the threshold must not apply"
        );
    }
    // A heavy target above the threshold must take the stationary path.
    let heavy = sample_free_gas_elastic(
        1.0e4,
        [0.0, 0.0, 1.0],
        183.9,
        T,
        FREE_GAS_THRESHOLD,
        0.3,
        &mut state,
    )
    .is_some();
    assert!(
        !heavy,
        "a heavy target well above {FREE_GAS_THRESHOLD} kT must be treated as stationary"
    );
}

/// The kernel depends on `E/kT` and nothing else, so its equilibrium expressed in
/// units of kT cannot depend on the temperature. For H1 the threshold never
/// applies (`awr < 1` always samples target motion), so the invariance is exact:
/// scale `E` and `kT` by the same factor and every sampled outgoing energy scales
/// with them.
///
/// This is the right shape of test for a temperature mix-up: a
/// material at 900 K whose kernel is handed 294 K settles at 1.75 kT(294) rather than
/// 1.75 kT(900), a factor of 3.1 too cold, and no amount of internal consistency
/// would reveal it.
///
/// What this does NOT bound: which temperature `Material` hands to the kernel.
/// That plumbing is pinned by
/// `temperature_k_tracks_the_label` over in yamc-materials.
#[test]
fn equilibrium_in_kt_does_not_depend_on_temperature() {
    let reference = equilibrium_kt(AWR_H1);
    for &temperature_k in &[77.0_f64, 600.0, 900.0, 2500.0] {
        let e = equilibrium_energies_at(AWR_H1, temperature_k, 400_000, 20_000, 0x0478_0478_u32);
        let mean_kt = (e.iter().sum::<f64>() / e.len() as f64) / (K_B * temperature_k);
        assert!(
            (mean_kt - reference).abs() < 0.01 * reference,
            "equilibrium is {mean_kt:.4} kT at {temperature_k} K against \
             {reference:.4} kT. The kernel is a function of E/kT alone, \
             so these must agree"
        );
    }
}
