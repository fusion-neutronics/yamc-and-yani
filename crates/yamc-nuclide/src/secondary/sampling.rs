//! Pure sampling helpers used by reaction-product code.
//!
//! Lives here (not in yamc's `interaction` module) so reaction product
//! sampling can stand on its own without depending on transport-engine
//! types (`Particle`, etc.). yamc re-exports these under
//! `yamc::interaction` so existing call sites keep resolving.

use rand::{Rng, RngExt};

/// Sample energy from a Maxwell-Boltzmann fission spectrum (ENDF File 5,
/// Law 7) at temperature `theta`, using the standard three-uniform
/// rejection trick.
///
/// # Arguments
/// * `theta` - Maxwell distribution temperature parameter (same units as the
///   returned energy)
/// * `rng` - Random number generator
///
/// # Returns
/// Sampled energy in same units as theta
#[inline]
pub fn sample_maxwell_spectrum(theta: f64, rng: &mut impl Rng) -> f64 {
    let r1: f64 = rng.random::<f64>();
    let r2: f64 = rng.random::<f64>();
    let r3: f64 = rng.random::<f64>();

    let c = (std::f64::consts::FRAC_PI_2 * r3).cos();
    -theta * (r1.ln() + r2.ln() * c * c)
}

/// Sample from Watt fission spectrum (ENDF File 5, Law 11)
///
/// The Watt distribution is: p(E) ~ exp(-E/a) * sinh(sqrt(b*E))
/// (Watt, Phys. Rev. 87, 1037, 1952)
///
/// Sampling uses the Watt-Maxwell relationship:
///   E = w + a²b/4 + U(-1,1) * sqrt(a²b*w)
/// where w is sampled from Maxwell(a).
///
/// # Arguments
/// * `a` - Watt parameter a (in same units as desired output energy)
/// * `b` - Watt parameter b (in inverse units of energy, e.g., 1/eV)
/// * `rng` - Random number generator
///
/// # Returns
/// Sampled energy in same units as parameter a
#[inline]
pub fn sample_watt_spectrum_params(a: f64, b: f64, rng: &mut impl Rng) -> f64 {
    // First sample from Maxwell distribution with temperature a
    let w = sample_maxwell_spectrum(a, rng);

    // Apply Watt correction
    // E = w + a²b/4 + U(-1,1) * sqrt(a²b*w)
    let a2b = a * a * b;
    let u = 2.0 * rng.random::<f64>() - 1.0; // U(-1, 1)
    w + 0.25 * a2b + u * (a2b * w).sqrt()
}

/// `-ln(1 - q)`, by its series where `1 - q` would round `q` away.
#[inline]
fn neg_ln_one_minus(q: f64) -> f64 {
    if q > 1e-3 {
        -(1.0 - q).ln()
    } else {
        q * (1.0 + q * (0.5 + q * (1.0 / 3.0 + q * (0.25 + q * 0.2))))
    }
}

/// An energy of the evaporation spectrum, `p(E) ~ E exp(-E / theta)` from 0 to
/// `cap` (ENDF-6 Formats Manual, File 5, LF=9), from one uniform number. Zero
/// where the spectrum has no extent.
///
/// With `x = E / theta` the cumulative distribution is `1 - (1 + x) exp(-x)` over
/// its value at the cap. Setting that equal to `xi` leaves `x - ln(1 + x) = l`,
/// which is solved by a series about `x = 0` in `s = sqrt(2 l)`, enough on its
/// own for a small `s`, and then one step of a fourth-order Householder method.
/// The relative error is about 1e-11 at most, and 1e-9 for the last 1e-11 of
/// `xi`.
#[inline]
pub fn evaporation_energy(theta: f64, cap: f64, xi: f64) -> f64 {
    if theta <= 0.0 || cap <= 0.0 {
        return 0.0;
    }
    let y = cap / theta;
    let to_cap = if y < 0.01 {
        // The terms below cancel here, so sum the series of what is left.
        y * y * (0.5 + y * (-1.0 / 3.0 + y * (0.125 + y * (-1.0 / 30.0 + y / 144.0))))
    } else {
        1.0 - (1.0 + y) * (-y).exp()
    };
    let l = neg_ln_one_minus(xi * to_cap);
    let s = (2.0 * l).sqrt();
    let mut x = s * (1.0 + s * (1.0 / 3.0 + s * (1.0 / 36.0 + s * (-1.0 / 270.0 + s / 4320.0))));
    if s > 0.02 {
        let p = 1.0 + x;
        let miss = x - p.ln() - l;
        let r = 1.0 / x;
        let curve = miss * r * r;
        x -= miss * p * r * (1.0 - 0.5 * curve) / (1.0 - curve * (1.0 + miss * r / 3.0));
    }
    (x * theta).min(cap)
}

/// Below this slope the Kalbach-Mann angle is isotropic to within rounding.
const FLAT_SLOPE: f64 = 1e-6;

/// The cosine of a Kalbach-Mann angle, from two uniform numbers.
///
/// The distribution (ENDF-6 Formats Manual, LAW=1, LANG=2),
/// `p(mu) = a / (2 sinh a) * (cosh(a mu) + r sinh(a mu))`, is a sum of two
/// exponentials: `exp(a mu)` with weight `(1 + r) / 2` and its mirror image
/// `exp(-a mu)` with weight `(1 - r) / 2`. `xi_side` picks one of them and `xi`
/// is where its cumulative distribution is inverted.
///
/// # Arguments
/// * `r` - Precompound fraction, 0 to 1
/// * `a` - Slope
#[inline]
pub fn kalbach_mann_cosine(r: f64, a: f64, xi_side: f64, xi: f64) -> f64 {
    if a.abs() < FLAT_SLOPE {
        return 2.0 * xi - 1.0;
    }
    let floor = (-2.0 * a).exp();
    let forward = 1.0 + (floor + xi * (1.0 - floor)).ln() / a;
    let mu = if 2.0 * xi_side < 1.0 + r {
        forward
    } else {
        -forward
    };
    mu.clamp(-1.0, 1.0)
}

/// Where a point spread evenly over a disc lies across it, from 0 to 1.
#[inline]
fn across_disc(draw: &mut impl FnMut() -> f64) -> f64 {
    let radius = draw().sqrt();
    0.5 * (1.0 + radius * (std::f64::consts::TAU * draw()).cos())
}

/// The share of the greatest possible energy that one of `n_bodies` particles
/// takes in N-body phase space (ENDF-6 Formats Manual, LAW=6), or `None` when
/// the format does not define the number of bodies.
///
/// The spectrum `p(E) ~ sqrt(E) (E_max - E)^(3n/2 - 4)` makes the share follow a
/// beta distribution, `Beta(3/2, 3n/2 - 3)`:
///
/// * 3 bodies, `Beta(3/2, 3/2)`: a coordinate of a point spread evenly over a
///   disc, 2 numbers.
/// * 4 bodies, `Beta(3/2, 3)`: as the second parameter is a whole number, a
///   product of powers of uniform numbers, 3 of them.
/// * 5 bodies, `Beta(3/2, 9/2)`: the product of the 3-body share and a
///   `Beta(3, 3)`, itself such a product, 5 numbers.
///
/// `draw` supplies uniform numbers; none is taken when the answer is `None`.
#[inline]
pub fn nbody_energy_share(n_bodies: u32, mut draw: impl FnMut() -> f64) -> Option<f64> {
    match n_bodies {
        3 => Some(across_disc(&mut draw)),
        4 => Some((draw().ln() / 1.5 + draw().ln() / 2.5 + draw().ln() / 3.5).exp()),
        5 => {
            let share = across_disc(&mut draw);
            Some(share * (draw().ln() / 3.0 + draw().ln() / 4.0 + draw().ln() / 5.0).exp())
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    const SAMPLES: usize = 200_000;

    /// The largest distance between the samples' cumulative distribution and
    /// `cdf`, in units of what 1 sample in 1000 would exceed by chance.
    fn distance(mut samples: Vec<f64>, cdf: impl Fn(f64) -> f64) -> f64 {
        samples.sort_by(f64::total_cmp);
        let n = samples.len() as f64;
        let worst = samples
            .iter()
            .enumerate()
            .map(|(i, &x)| {
                let c = cdf(x);
                (c - i as f64 / n).abs().max((c - (i + 1) as f64 / n).abs())
            })
            .fold(0.0, f64::max);
        worst * n.sqrt() / 1.95
    }

    /// Caps from far below the temperature, where the spectrum is a straight
    /// line, to far above it.
    #[test]
    fn evaporation_energies_follow_the_distribution() {
        let mut rng = StdRng::seed_from_u64(9);
        let theta = 4.0e5;
        for y in [0.003f64, 0.03, 0.5, 3.0, 40.0] {
            let cap = y * theta;
            let below = |x: f64| {
                if y < 0.01 {
                    x * x * (0.5 - x / 3.0 + x * x / 8.0)
                } else {
                    1.0 - (1.0 + x) * (-x).exp()
                }
            };
            let samples = (0..SAMPLES)
                .map(|_| evaporation_energy(theta, cap, rng.random()))
                .collect();
            let d = distance(samples, |e| below(e / theta) / below(y));
            assert!(d < 1.0, "cap {y} temperatures: {d}");
        }
    }

    /// The energy solves the equation it stands for, the ends included.
    #[test]
    fn evaporation_energies_invert_the_distribution() {
        for xi in [1e-12, 1e-6, 1e-4, 2e-4, 0.01, 0.3, 0.7, 0.99, 1.0 - 1e-9] {
            let x = evaporation_energy(1.0, 1e3, xi);
            let l = -(-xi).ln_1p();
            assert!(
                (x - x.ln_1p() - l).abs() < 1e-10 * l + 1e-15 * x,
                "{xi}: {x}"
            );
        }
        assert_eq!(evaporation_energy(2.0, 1e3, 0.0), 0.0);
        let top = evaporation_energy(2.0, 3.0, 1.0);
        assert!(top <= 3.0 && top > 3.0 - 1e-9, "{top}");
        for (theta, cap) in [(0.0, 1.0), (1.0, 0.0), (1.0, -2.0)] {
            assert_eq!(evaporation_energy(theta, cap, 0.5), 0.0);
        }
    }

    /// Compound only, precompound only, mixed, and slopes on both sides of the
    /// isotropic limit.
    #[test]
    fn kalbach_mann_angles_follow_the_distribution() {
        let mut rng = StdRng::seed_from_u64(1988);
        for (r, a) in [
            (0.0, 2.0),
            (1.0, 2.0),
            (0.3, 0.1),
            (0.6, 5.0),
            (0.9, 20.0),
            (0.5, 2e-6),
            (0.5, 0.0),
        ] {
            let samples = (0..SAMPLES)
                .map(|_| kalbach_mann_cosine(r, a, rng.random(), rng.random()))
                .collect();
            let cdf = |mu: f64| {
                if a < 1e-3 {
                    return 0.5 * (1.0 + mu);
                }
                let (sinh, cosh) = (a.sinh(), a.cosh());
                ((a * mu).sinh() + sinh + r * ((a * mu).cosh() - cosh)) / (2.0 * sinh)
            };
            let d = distance(samples, cdf);
            assert!(d < 1.0, "r = {r}, a = {a}: {d}");
        }
    }

    #[test]
    fn kalbach_mann_angles_stay_in_range_at_the_ends_of_the_uniform_numbers() {
        for a in [1e-9, 1e-3, 1.0, 30.0, 800.0] {
            for side in [0.0, 1.0] {
                for xi in [0.0, 1.0] {
                    let mu = kalbach_mann_cosine(0.5, a, side, xi);
                    assert!((1.0 - 1e-9..=1.0).contains(&mu.abs()), "{a}: {mu}");
                }
            }
        }
    }

    /// Against the integral of the format's own spectrum.
    #[test]
    fn nbody_energies_follow_the_phase_space_spectrum() {
        const STEPS: usize = 20_000;
        let mut rng = StdRng::seed_from_u64(6);
        for n in 3..=5u32 {
            let mut integral = vec![0.0; STEPS + 1];
            for i in 0..STEPS {
                let v = (i as f64 + 0.5) / STEPS as f64;
                integral[i + 1] = integral[i] + v.sqrt() * (1.0 - v).powf(1.5 * f64::from(n) - 4.0);
            }
            let samples = (0..SAMPLES)
                .map(|_| nbody_energy_share(n, || rng.random()).unwrap())
                .collect();
            let d = distance(samples, |v| {
                let at = v * STEPS as f64;
                let i = (at as usize).min(STEPS - 1);
                let part = integral[i] + (at - i as f64) * (integral[i + 1] - integral[i]);
                part / integral[STEPS]
            });
            assert!(d < 1.0, "{n} bodies: {d}");
        }
    }

    #[test]
    fn nbody_draws_nothing_for_a_number_of_bodies_the_format_lacks() {
        for n in [0, 1, 2, 6] {
            assert_eq!(nbody_energy_share(n, || unreachable!()), None);
        }
    }
}
