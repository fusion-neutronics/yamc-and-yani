//! Shared N-body phase-space (ENDF File-6 Law-6) outgoing-energy + angle sampler.
//!
//! For inelastic reactions that emit 3, 4, or 5 outgoing bodies (e.g. `(n, 2n)`
//! with the residual nucleus as a third body), the outgoing CM-frame energy is
//! a random share, distributed as `Beta(3/2, 3n/2 - 3)`, of the
//! kinematically-available `(A_p - 1)/A_p * (m_t/(m_t+1) * E_in + Q)`. `mu` is
//! isotropic in the CM frame (NBPS provides no angular table), so it overrides
//! any per-MT angular-table sample. This is the kernel's `eout_kind ==
//! EOUT_KIND_NBODY_PHASE_SPACE (5)` branch, faithful to
//! `yamc_physics::gpu::flat::nbody_phase_space`, whose shares are
//! `yamc_nuclide::sampling::nbody_energy_share`.
//!
//! RNG draw order: the energy, 2, 3 or 5 uniforms for n = 3, 4 or 5, then `mu`,
//! 1 uniform. The draws happen ONLY when `n_bodies in [3, 5]`, `total_mass > 1`,
//! and the kinematic cap `e_max > 0`; otherwise no uniforms are consumed and the
//! caller leaves its current `e_cm` / `mu_sampled` untouched (`e_valid == 0`,
//! `mu_valid == 0`). The energy is applied only when it is `> 0`
//! (`e_valid == 1`).
//!
//! The share flows through the `ln`/`exp`/`cos` polyfills, so the kernel is not
//! bit-exact against the `flat` sampler for `e_out`; the parity test uses
//! ~1e-9 relative for `e_out` and ~1e-9 absolute for `mu`, while the PCG `state`
//! and the `e_valid` / `mu_valid` flags stay bit-for-bit
//! (`gpu_nbody_phase_space_matches_flat`).

#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::polyfills::{cos_f64, exp_f64, ln_f64};
use cubecl::prelude::*;

/// Result of [`sample_nbody_phase_space()`]: the sampled outgoing energy (apply
/// only when `e_valid == 1`), the isotropic scattering cosine `mu` (apply only
/// when `mu_valid == 1`), and the advanced PCG-32 state.
///
/// `mu_valid == 1` iff the three input guards passed and `e_max > 0` (the flat
/// twin draws / overwrites `mu_sampled` only then). `e_valid == 1` iff
/// additionally the energy came out `> 0`.
#[derive(CubeType)]
pub struct NbodyPhaseSpaceSample {
    pub e_out: f64,
    pub mu: f64,
    pub e_valid: u32,
    pub mu_valid: u32,
    pub state: u64,
}

/// Sample an N-body phase-space (File-6 Law-6) outgoing energy and isotropic
/// `mu`. `n_bodies` is the slot's body count (valid 3, 4, or 5), `total_mass`
/// the total atomic-mass ratio of all outgoing bodies (`A_p`, must be `> 1`),
/// `target_mass` the target atomic-mass ratio, `energy` the incident energy,
/// and `q` the reaction Q-value. Returns the sampled energy + mu, their `valid`
/// flags, and the advanced `state`. Preserves the inline kernel's exact RNG
/// draw order (Maxwell `x`: 3 uniforms; `y`: 3/3/6 for n=3/4/5; `mu`: 1).
#[cube]
pub fn sample_nbody_phase_space(
    energy: f64,
    target_mass: f64,
    q: f64,
    n_bodies: u32,
    total_mass: f64,
    state_in: u64,
) -> NbodyPhaseSpaceSample {
    let mut state = state_in;
    let mut e_out = 0.0_f64;
    let mut mu = 0.0_f64;
    let mut e_valid = 0u32;
    let mut mu_valid = 0u32;

    #[allow(clippy::manual_range_contains)]
    if n_bodies >= 3u32 && n_bodies <= 5u32 && total_mass > 1.0 {
        let e_max =
            (total_mass - 1.0) / total_mass * (target_mass / (target_mass + 1.0) * energy + q);
        if e_max > 0.0 {
            // The share of `e_max` taken, by the number of bodies.
            #[allow(unused_assignments)]
            let mut share = 1.0_f64;
            if n_bodies == 4u32 {
                // Beta(3/2, 3)
                let d_1 = crate::common::pcg32::draw_uniform(state);
                let d_2 = crate::common::pcg32::draw_uniform(d_1.state);
                let d_3 = crate::common::pcg32::draw_uniform(d_2.state);
                state = d_3.state;
                share = exp_f64(ln_f64(d_1.xi) / 1.5 + ln_f64(d_2.xi) / 2.5 + ln_f64(d_3.xi) / 3.5);
            } else {
                // Beta(3/2, 3/2)
                let d_1 = crate::common::pcg32::draw_uniform(state);
                let d_2 = crate::common::pcg32::draw_uniform(d_1.state);
                state = d_2.state;
                share = 0.5 * (1.0 + d_1.xi.sqrt() * cos_f64(std::f64::consts::TAU * d_2.xi));
                if n_bodies == 5u32 {
                    // times Beta(3, 3) is Beta(3/2, 9/2)
                    let d_3 = crate::common::pcg32::draw_uniform(state);
                    let d_4 = crate::common::pcg32::draw_uniform(d_3.state);
                    let d_5 = crate::common::pcg32::draw_uniform(d_4.state);
                    state = d_5.state;
                    share *=
                        exp_f64(ln_f64(d_3.xi) / 3.0 + ln_f64(d_4.xi) / 4.0 + ln_f64(d_5.xi) / 5.0);
                }
            }

            let e_sampled = e_max * share;
            if e_sampled > 0.0 {
                e_out = e_sampled;
                e_valid = 1u32;
            }

            // The angle is isotropic, in place of any from the reaction's table.
            let d_mu = crate::common::pcg32::draw_uniform(state);
            state = d_mu.state;
            mu = 1.0 - 2.0 * d_mu.xi;
            mu_valid = 1u32;
        }
    }

    NbodyPhaseSpaceSample {
        e_out,
        mu,
        e_valid,
        mu_valid,
        state,
    }
}

// ----------------------------- Test kernel -----------------------------

#[cfg(test)]
#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn nbody_test_kernel(
    energy: &[f64],
    target_mass: &[f64],
    q: &[f64],
    n_bodies: &[u32],
    total_mass: &[f64],
    seeds: &[u32],
    out_e: &mut [f64],
    out_mu: &mut [f64],
    out_e_valid: &mut [u32],
    out_mu_valid: &mut [u32],
    out_state: &mut [u64],
) {
    if ABSOLUTE_POS >= out_e.len() {
        terminate!();
    }
    let r = sample_nbody_phase_space(
        energy[ABSOLUTE_POS],
        target_mass[ABSOLUTE_POS],
        q[ABSOLUTE_POS],
        n_bodies[ABSOLUTE_POS],
        total_mass[ABSOLUTE_POS],
        crate::common::pcg32::expand_seed(seeds[ABSOLUTE_POS]),
    );
    out_e[ABSOLUTE_POS] = r.e_out;
    out_mu[ABSOLUTE_POS] = r.mu;
    out_e_valid[ABSOLUTE_POS] = r.e_valid;
    out_mu_valid[ABSOLUTE_POS] = r.mu_valid;
    out_state[ABSOLUTE_POS] = r.state;
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GpuContext, GpuInitError};

    // Rel tolerance for the energy: the share flows through the ln/exp/cos
    // polyfills (~16 ULP for ln, ~1e-13 abs for cos per `polyfills.rs`), so
    // 1e-9 relative is comfortably above the worst-case compounded drift while
    // still being thousands of times tighter than MC noise. `mu` is a pure
    // u32 -> f64 draw (no transcendentals) so it is bit-exact, but we compare
    // it within the same absolute tolerance for uniformity. The PCG `state`
    // and the `e_valid` / `mu_valid` flags are bit-exact.
    const REL_TOL: f64 = 1e-9;

    fn seeds_vec(n: u32, salt: u32) -> Vec<u32> {
        (0..n)
            .map(|s| (s.wrapping_mul(7919).wrapping_add(salt)).wrapping_mul(2_654_435_761))
            .collect()
    }

    fn ctx_or_skip() -> Option<GpuContext> {
        match GpuContext::new() {
            Ok(c) => Some(c),
            Err(GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                None
            }
        }
    }

    /// GPU N-body phase-space draw must match `flat::nbody_phase_space`, the
    /// sampler the CPU transport uses: PCG `state` and the
    /// `e_valid` / `mu_valid` flags bit-exact; the energy within `REL_TOL`
    /// (two/four `ln` polyfill calls + one/two `cos`), `mu` within the same
    /// absolute tolerance. Sweeps n=3/4/5, several `(E_in, target_mass, Q,
    /// A_p)` shapes (incl. the invalid-body-count, degenerate-mass, and
    /// below-threshold no-draw cases), and many seeds.
    #[test]
    fn gpu_nbody_phase_space_matches_flat() {
        let Some(ctx) = ctx_or_skip() else { return };
        // (E_in, target_mass, Q, total_mass, n_bodies)
        let shapes: &[(f64, f64, f64, f64, u32)] = &[
            (14.06e6, 56.0, -5.0e6, 57.0, 3),
            (14.06e6, 56.0, -5.0e6, 57.0, 4),
            (14.06e6, 56.0, -5.0e6, 57.0, 5),
            (20.0e6, 9.0, -1.6e6, 10.0, 3),
            (18.0e6, 12.0, -7.0e6, 13.0, 4),
            (14.1e6, 1.0, -2.2e6, 2.0, 5),
            // No-draw cases: invalid body count, degenerate mass, sub-threshold.
            (14.06e6, 56.0, -5.0e6, 57.0, 2),
            (14.06e6, 56.0, -5.0e6, 57.0, 6),
            (14.06e6, 56.0, -5.0e6, 1.0, 3),
            (1.0e6, 56.0, -100.0e6, 57.0, 3),
        ];
        let mut energy = Vec::new();
        let mut target_mass = Vec::new();
        let mut q = Vec::new();
        let mut total_mass = Vec::new();
        let mut n_bodies = Vec::new();
        let mut seeds = Vec::new();
        for (si, &(e, tm, qv, ap, nb)) in shapes.iter().enumerate() {
            for s in seeds_vec(400, si as u32) {
                energy.push(e);
                target_mass.push(tm);
                q.push(qv);
                total_mass.push(ap);
                n_bodies.push(nb);
                seeds.push(s);
            }
        }
        let n = seeds.len();

        let mut cpu_e = vec![0.0_f64; n];
        let mut cpu_mu = vec![0.0_f64; n];
        let mut cpu_ev = vec![0u32; n];
        let mut cpu_mv = vec![0u32; n];
        let mut cpu_state = vec![0u64; n];
        // Reference: the `flat` sampler the CPU transport and the kernel's CPU
        // twin call. It returns `Some` exactly when the kernel sets `mu_valid`;
        // the kernel's `e_valid` is the energy being positive.
        for i in 0..n {
            let mut state = crate::common::rng::expand_seed(seeds[i]);
            let sampled = yamc_physics::gpu::flat::nbody_phase_space::sample_nbody_phase_space(
                energy[i],
                target_mass[i],
                q[i],
                n_bodies[i],
                total_mass[i],
                &mut state,
            );
            if let Some((e, mu)) = sampled {
                cpu_mu[i] = mu;
                cpu_mv[i] = 1;
                if e > 0.0 {
                    cpu_e[i] = e;
                    cpu_ev[i] = 1;
                }
            }
            cpu_state[i] = state;
        }

        let client = ctx.client();
        let e_h = Buffer::of(&client, &energy);
        let tm_h = Buffer::of(&client, &target_mass);
        let q_h = Buffer::of(&client, &q);
        let nb_h = Buffer::of(&client, &n_bodies);
        let ap_h = Buffer::of(&client, &total_mass);
        let s_h = Buffer::of(&client, &seeds);
        let oe_h = Buffer::uninit::<f64>(&client, n);
        let omu_h = Buffer::uninit::<f64>(&client, n);
        let oev_h = Buffer::uninit::<u32>(&client, n);
        let omv_h = Buffer::uninit::<u32>(&client, n);
        let os_h = Buffer::uninit::<u64>(&client, n);
        const WG: u32 = 64;
        let groups = (n as u32).div_ceil(WG);
        nbody_test_kernel::launch(
            &client,
            CubeCount::Static(groups, 1, 1),
            CubeDim::new_1d(WG),
            e_h.arg(),
            tm_h.arg(),
            q_h.arg(),
            nb_h.arg(),
            ap_h.arg(),
            s_h.arg(),
            oe_h.arg(),
            omu_h.arg(),
            oev_h.arg(),
            omv_h.arg(),
            os_h.arg(),
        );
        let gpu_e = oe_h.read::<f64>(&client);
        let gpu_mu = omu_h.read::<f64>(&client);
        let gpu_ev = oev_h.read::<u32>(&client);
        let gpu_mv = omv_h.read::<u32>(&client);
        let gpu_state = os_h.read::<u64>(&client);

        for i in 0..n {
            assert_eq!(
                gpu_state[i], cpu_state[i],
                "sample {i}: PCG state diverged (gpu {} cpu {}, n_bodies {}, seed {})",
                gpu_state[i], cpu_state[i], n_bodies[i], seeds[i]
            );
            assert_eq!(
                gpu_ev[i], cpu_ev[i],
                "sample {i}: e_valid diverged (gpu {} cpu {}, n_bodies {}, seed {})",
                gpu_ev[i], cpu_ev[i], n_bodies[i], seeds[i]
            );
            assert_eq!(
                gpu_mv[i], cpu_mv[i],
                "sample {i}: mu_valid diverged (gpu {} cpu {}, n_bodies {}, seed {})",
                gpu_mv[i], cpu_mv[i], n_bodies[i], seeds[i]
            );
            if cpu_ev[i] == 1 {
                let tol = REL_TOL * cpu_e[i].abs().max(1.0);
                assert!(
                    (gpu_e[i] - cpu_e[i]).abs() <= tol,
                    "sample {i}: energy diverged (gpu {} cpu {}, tol {tol}, n_bodies {}, seed {})",
                    gpu_e[i],
                    cpu_e[i],
                    n_bodies[i],
                    seeds[i]
                );
            }
            if cpu_mv[i] == 1 {
                assert!(
                    (gpu_mu[i] - cpu_mu[i]).abs() <= REL_TOL,
                    "sample {i}: mu diverged (gpu {} cpu {}, n_bodies {}, seed {})",
                    gpu_mu[i],
                    cpu_mu[i],
                    n_bodies[i],
                    seeds[i]
                );
                assert!(
                    (-1.0..=1.0).contains(&gpu_mu[i]),
                    "sample {i}: mu out of [-1, 1]: {}",
                    gpu_mu[i]
                );
            }
        }
        println!(
            "nbody phase-space: {} draws, state+e_valid+mu_valid bit-exact, energy within {:e} rel",
            n, REL_TOL
        );
    }
}
