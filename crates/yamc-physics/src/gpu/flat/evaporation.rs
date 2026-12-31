//! Outgoing energies of the evaporation spectrum, `p(E) ~ E exp(-E/theta(E_in))`
//! up to `E_in - U`, on the shared random stream.

use super::interp::linear_interp_on_grid;
use yamc_nuclide::sampling::evaporation_energy;
use yamc_rng::next_xi;

/// Sample an outgoing center-of-mass energy from an Evaporation
/// distribution.
///
/// # Arguments
/// * `e_in` -- incident energy in the laboratory frame.
/// * `energy_grid` -- sorted per-slot incident-energy grid of length `n`.
/// * `theta_grid` -- temperature parameter theta at each incident-energy
///   point, length `n`.
/// * `u` -- restriction energy (subtracted from `e_in` to cap E_out).
/// * `state` -- inline PCG RNG state, advanced once.
///
/// Returns `None`, drawing nothing, when the slot is empty or the spectrum has
/// no extent (`theta <= 0` or `e_in <= u`).
pub fn sample_evaporation(
    e_in: f64,
    energy_grid: &[f64],
    theta_grid: &[f64],
    u: f64,
    state: &mut u64,
) -> Option<f64> {
    if energy_grid.is_empty() {
        return None;
    }
    let theta = linear_interp_on_grid(e_in, energy_grid, theta_grid);
    if theta <= 0.0 || e_in <= u {
        return None;
    }
    Some(evaporation_energy(theta, e_in - u, next_xi(state)))
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// The mean of the samples.
    /// θ = 1 MeV, u = 0 over a 2-point flat grid; with E_in = 14.06 MeV
    /// the analytic Evaporation mean is `<E> = 2·θ` (ignoring the cap
    /// since cap = E_in − u = 14 θ ≫ 2 θ).
    #[test]
    fn evaporation_mean_matches_theory() {
        let energy_grid = [1.0e3, 2.0e7];
        let theta_val = 1.0e6;
        let theta_grid = [theta_val, theta_val];
        let u = 0.0;
        let e_in = 14.06e6;
        let mut state: u64 = 0xEEEEE;
        let n = 4_000usize;
        let mut sum = 0.0;
        for _ in 0..n {
            sum += sample_evaporation(e_in, &energy_grid, &theta_grid, u, &mut state).unwrap();
        }
        let mean = sum / n as f64;
        let theory = 2.0 * theta_val;
        let rel_err = ((mean - theory) / theory).abs();
        assert!(
            rel_err < 0.05,
            "Evaporation mean {mean:.4e} differs from theory {theory:.4e} by {rel_err:.3} (>5%)"
        );
    }

    /// Must return `None` when the slot has no Evaporation data or
    /// when E_in ≤ U.
    #[test]
    fn evaporation_returns_none_for_invalid_inputs() {
        let mut state: u64 = 1;
        let empty: [f64; 0] = [];
        assert!(sample_evaporation(14.06e6, &empty, &empty, 0.0, &mut state).is_none());

        let grid = [1.0, 1.0e7];
        let theta = [1.0e6, 1.0e6];
        assert!(sample_evaporation(1.0e6, &grid, &theta, 1.0e7, &mut state).is_none());
    }
}
