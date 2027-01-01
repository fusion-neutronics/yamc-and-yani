//! Elastic scattering off an atom of a gas in thermal motion, for a cross section
//! that does not change over the atoms' speeds.
//!
//! A neutron meets atoms in proportion to their Maxwellian times their speed
//! relative to it. In units of the atoms' most probable speed `sqrt(2 kT / M)`,
//! let the neutron's speed be `a = sqrt(A E / kT)`, the atom's `y` and the one
//! between them `v`. For a cosine `mu` between the two directions
//! `v^2 = a^2 + y^2 - 2 a y mu`, so `v dmu` is `v^2 dv / (a y)`, and:
//!
//! * `v` has the density `v^2` from `|a - y|` to `a + y`,
//! * which leaves for `y` the density `exp(-y^2)` times `3 a y^2 + y^4 / a` where
//!   `y < a` and `3 y^3 + a^2 y` beyond.
//!
//! Each of these two forms is the larger one where the other holds, as they
//! differ by `y (y - a)^3 / a`, so either bounds the density everywhere. Each is
//! also a mixture of two gamma distributions of `y^2`. Drawing from the first for
//! a neutron faster than the atoms and from the second for a slower one keeps at
//! least 97% of the draws.
//!
//! With `v = l + d t` for `t` from 0 to 1, `v^2` is `l^2 + 2 l d t + d^2 t^2`. Each
//! term is the density of the largest of one, two or three uniform numbers, so `t`
//! is one of those, in proportion to `l^2`, `l d` and `d^2 / 3`.
//!
//! The GPU kernel draws the same numbers in the same order.

use crate::neutron::interaction::rotate_direction_fast;
use yamc_rng::next_xi;

/// Boltzmann constant in eV/K. Matches the kernel literal exactly.
const K_B: f64 = 8.617333e-5;

/// An atom that a neutron meets.
struct Meeting {
    /// Its speed, in units of the atoms' most probable speed.
    speed: f64,
    /// The speed between it and the neutron, in the same units.
    relative: f64,
    /// The cosine between its direction and the neutron's.
    mu: f64,
}

/// Draw the atom that a neutron of speed `a` meets.
fn meet_atom(a: f64, state: &mut u64) -> Meeting {
    let fast = a > 1.0;
    // The share of the mixture's first gamma distribution.
    let share = if fast {
        2.0 * a * a / (2.0 * a * a + 1.0)
    } else {
        a * a / (a * a + 3.0)
    };
    let y = loop {
        let first = next_xi(state) < share;
        // y^2 of shape 1, then 3/2 or 5/2 if fast, 1 or 2 if slow.
        let mut y_sq = -next_xi(state).ln();
        if fast {
            let c = (std::f64::consts::FRAC_PI_2 * next_xi(state)).cos();
            y_sq -= next_xi(state).ln() * c * c;
        }
        if !first {
            y_sq -= next_xi(state).ln();
        }
        let y = y_sq.sqrt();
        // Where the form drawn from is the density itself, keep it.
        if (y <= a) == fast {
            break y;
        }
        let r = y / a;
        let ratio = (3.0 * r * r + 1.0) / (r * (r * r + 3.0));
        if next_xi(state) < if fast { ratio } else { 1.0 / ratio } {
            break y;
        }
    };
    let (smaller, larger) = if y < a { (y, a) } else { (a, y) };
    let least = larger - smaller;
    let range = 2.0 * smaller;
    let two = least * least;
    let three = two + least * range;
    let pick = next_xi(state) * (three + range * range / 3.0);
    let mut t = next_xi(state);
    if pick > two {
        t = t.max(next_xi(state));
    }
    if pick > three {
        t = t.max(next_xi(state));
    }
    Meeting {
        speed: y,
        relative: least + range * t,
        // From `v^2 - l^2`, which does not cancel.
        mu: 1.0 - t * (2.0 * least + range * t) / larger,
    }
}

/// The energy and direction a neutron of `energy` heading in `direction` has
/// after scattering elastically by the cosine `mu_cm` in the centre of mass, off
/// an atom of `target_mass` neutron masses in a gas at `temperature_k`.
///
/// `None`, with nothing drawn, where the atom is taken to be at rest: without a
/// temperature, and for an atom heavier than the neutron at
/// `free_gas_threshold * kT` and above.
pub fn sample_free_gas_elastic(
    energy: f64,
    direction: [f64; 3],
    target_mass: f64,
    temperature_k: f64,
    free_gas_threshold: f64,
    mu_cm: f64,
    state: &mut u64,
) -> Option<(f64, [f64; 3])> {
    let kt = K_B * temperature_k;
    if temperature_k <= 0.0 || (target_mass > 1.0 && energy >= free_gas_threshold * kt) {
        return None;
    }
    let turn = |[x, y, z]: [f64; 3], mu: f64, state: &mut u64| {
        rotate_direction_fast(x, y, z, mu, std::f64::consts::TAU * next_xi(state))
    };

    let a = (target_mass * energy / kt).sqrt();
    let met = meet_atom(a, state);
    let atom = turn(direction, met.mu, state).map(|c| met.speed * c);

    // The neutron moves at this speed in the centre of mass, before and after.
    let per_mass = 1.0 / (target_mass + 1.0);
    let speed_cm = target_mass * per_mass * met.relative;
    let relative = [0, 1, 2].map(|k| a * direction[k] - atom[k]);
    let per_relative = 1.0 / met.relative;
    let after = turn(relative.map(|c| c * per_relative), mu_cm, state);
    let velocity = [0, 1, 2].map(|k| atom[k] + per_mass * relative[k] + speed_cm * after[k]);
    let speed_sq = velocity.iter().map(|c| c * c).sum::<f64>();
    let per_speed = 1.0 / speed_sq.sqrt();
    Some((speed_sq * kt / target_mass, velocity.map(|c| c * per_speed)))
}

#[cfg(test)]
mod tests {
    use super::*;

    const Z: [f64; 3] = [0.0, 0.0, 1.0];

    /// Whether an atom's motion is followed, checking that nothing is drawn if
    /// not.
    fn moves(energy: f64, target_mass: f64, temperature_k: f64, threshold: f64) -> bool {
        let mut state = 42;
        let out = sample_free_gas_elastic(
            energy,
            Z,
            target_mass,
            temperature_k,
            threshold,
            0.5,
            &mut state,
        );
        assert_eq!(out.is_some(), state != 42);
        out.is_some()
    }

    #[test]
    fn the_atom_moves_below_the_threshold_or_if_it_is_light() {
        assert!(moves(0.025, 56.0, 294.0, 400.0));
        assert!(!moves(0.025, 56.0, 0.0, 400.0));
        // 400 kT is about 10 eV here.
        assert!(!moves(100.0, 56.0, 294.0, 400.0));
        assert!(moves(100.0, 56.0, 294.0, 8000.0));
        assert!(moves(1.0e6, 1.0, 294.0, 400.0));
    }

    /// The atom's speeds follow the density in the module's description, summed
    /// here from its definition: the Maxwellian times the relative speed, over
    /// the cosine. The mean cube of the relative speed checks the second draw.
    #[test]
    fn atoms_are_met_in_proportion_to_their_relative_speed() {
        let mut state = yamc_rng::expand_seed(5);
        const SAMPLES: usize = 200_000;
        for a in [1e-3, 0.3, 0.999, 1.001, 3.0, 20.0, 5e3] {
            const STEPS: usize = 4000;
            const COSINES: usize = 200;
            let step = 6.0 / STEPS as f64;
            let (mut below, mut cubes) = (vec![0.0], 0.0);
            for i in 0..STEPS {
                let y = (i as f64 + 0.5) * step;
                let maxwellian = y * y * (-y * y).exp();
                let (mut speed, mut fourth) = (0.0, 0.0);
                for j in 0..COSINES {
                    let mu = (j as f64 + 0.5) / COSINES as f64 * 2.0 - 1.0;
                    let v_sq = a * a + y * y - 2.0 * a * y * mu;
                    speed += v_sq.sqrt();
                    fourth += v_sq * v_sq;
                }
                below.push(below[i] + maxwellian * speed);
                cubes += maxwellian * fourth;
            }
            let total = below[STEPS];

            let mut met: Vec<Meeting> = (0..SAMPLES).map(|_| meet_atom(a, &mut state)).collect();
            let n = SAMPLES as f64;
            let cube = met.iter().map(|m| m.relative.powi(3)).sum::<f64>() / n;
            let expected = cubes / total;
            assert!(
                (cube / expected - 1.0).abs() < 0.015,
                "{a}: {cube} against {expected}"
            );
            for m in &met {
                let v_sq = a * a + m.speed * m.speed - 2.0 * a * m.speed * m.mu;
                assert!((v_sq.sqrt() - m.relative).abs() < 1e-9 * (a + m.speed));
            }
            met.sort_by(|p, q| p.speed.total_cmp(&q.speed));
            let worst = met
                .iter()
                .enumerate()
                .map(|(i, m)| {
                    let at = (m.speed / step).min(STEPS as f64 - 1e-9);
                    let (k, f) = (at as usize, at.fract());
                    let c = (below[k] + f * (below[k + 1] - below[k])) / total;
                    (c - i as f64 / n).abs()
                })
                .fold(0.0, f64::max);
            // 1 sample in 1000 would be further off by chance.
            assert!(worst * n.sqrt() < 1.95, "{a}: {}", worst * n.sqrt());
        }
    }

    /// A cosine of one leaves the neutron as it was, whatever the atom
    /// does.
    #[test]
    fn no_turn_in_the_centre_of_mass_changes_nothing() {
        let mut state = 7;
        let direction = [0.48, -0.6, 0.64];
        for (energy, target_mass) in [(1e-3, 1.0), (0.03, 12.0), (2.0, 238.0), (1e6, 1.0)] {
            let (e, d) = sample_free_gas_elastic(
                energy,
                direction,
                target_mass,
                294.0,
                400.0,
                1.0,
                &mut state,
            )
            .unwrap();
            assert!((e / energy - 1.0).abs() < 1e-9, "{energy}: {e}");
            for k in 0..3 {
                assert!((d[k] - direction[k]).abs() < 1e-9, "{d:?}");
            }
        }
    }
}
