//! The torus: its equation and where a ray crosses it, shared by the X/Y/Z arms.
//! The GPU crate has the same arithmetic as a kernel and shares the constants.

/// Implicit torus equation in axis-permuted coordinates:
/// `(rho - a)^2 / c^2 + ax^2 / b^2 - 1`, with `t1, t2` the transverse
/// displacements from the centre and `ax` the axial one. Shared by
/// X/Y/ZTorus.
pub(super) fn torus_evaluate(t1: f64, t2: f64, ax: f64, a: f64, b: f64, c: f64) -> f64 {
    let rho = (t1 * t1 + t2 * t2).sqrt();
    (rho - a).powi(2) / (c * c) + ax * ax / (b * b) - 1.0
}

/// A crossing closer than this to the one the particle has just made, as a
/// fraction of the torus size `a + c`, is that same crossing. It is far below
/// any length transport resolves: 1.4e-6 cm for a torus of major radius 907 cm
/// and minor radius 468 cm. A genuine crossing that close needs a ray within
/// about 1e-9 rad of tangent.
pub const ON_SURFACE_TOLERANCE: f64 = 1e-9;

/// Relative slack on the ball around the torus, far above round-off.
pub const BALL_SLACK: f64 = 1e-9;

/// Crossings below this distance (cm) are behind or at the particle, the
/// floor every surface solver shares.
pub const MIN_DISTANCE: f64 = 1e-12;

/// Newton's method stops when its step is this small. The error left is the
/// square of the step times a curvature, so round-off for a crossing, and
/// more than a turning point needs.
pub const CROSSING_STEP: f64 = 1e-10;
pub const TURNING_STEP: f64 = 1e-8;

/// Halving a bracket this often leaves nothing of it.
pub const MAX_STEPS: u32 = 60;

/// Distance to the first crossing of a ray with a torus, in axis-permuted
/// coordinates (`pt*`/`dt*` transverse, `pax`/`dax` axial, relative to the
/// torus centre). Shared by X/Y/ZTorus and by the GPU crate's CPU path.
///
/// **Coordinates.** The axial one is scaled by `c / b`, which makes the
/// elliptical cross-section a circle, and lengths are divided by `a + c`, so
/// that the torus fits in the unit ball. The position along the ray, `u`, is
/// measured from the point closest to the torus centre, where the ray is
/// perpendicular to the radius. So `|q|^2 = u^2 + h`, everything of interest
/// has `|u| <= 1` however far away the particle is, and the numbers stay of
/// order one.
///
/// **The torus** is where `F = |q|^2 + a^2 - c^2 - 2 a rho` is zero, with
/// `rho` the distance to the axis. `F` is negative inside.
///
/// **Separating the crossings.** Multiplying `F` by the same with `+ 2 a rho`
/// gives a quartic without a cubic term, which has all the zeros of `F`. A
/// quartic has a turning point between any two of its zeros, so between
/// neighbouring turning points `F` has one zero if its sign differs at the
/// two ends, and none otherwise. The turning points are the zeros of a cubic,
/// and are separated in the same way by its own two, which have a closed
/// form. Working outwards from the particle, the first change of sign is the
/// crossing, and nothing beyond it is computed. Each zero is found by
/// Newton's method kept inside its bracket, so it cannot fail or find a
/// different one.
///
/// **A particle on the torus.** `on_surface` is `Some(offset)` when the
/// particle has just crossed this torus and sits `offset` past the crossing
/// (transport moves it a small fixed distance past the surface; 0 for a
/// particle exactly on it). `F` is then measured from its value at the
/// crossing, at `u = s`, and the factor `u - s` is taken out by hand:
/// `rho^2` is a quadratic, so
/// `rho(u) - rho(s) = (u - s) (t (u + s) + 2 k) / (rho(u) + rho(s))`.
/// The crossing itself is then no longer a zero, and the side the particle is
/// on is right even for a ray that is all but tangent.
#[allow(clippy::too_many_arguments)]
pub fn torus_distance(
    pt1: f64,
    pt2: f64,
    pax: f64,
    dt1: f64,
    dt2: f64,
    dax: f64,
    a: f64,
    b: f64,
    c: f64,
    on_surface: Option<f64>,
) -> Option<f64> {
    let offset = on_surface.unwrap_or(0.0);
    let ax_scale = c / b;
    // Lengths along the ray in the scaled coordinates, per cm.
    let w = dax * ax_scale;
    let stretch = (dt1 * dt1 + dt2 * dt2 + w * w).sqrt();
    let per_cm = stretch / (a + c);
    let (d1, d2, d3) = (dt1 / stretch, dt2 / stretch, w / stretch);

    // The start (the crossing point, for a particle on the torus), and the
    // point of the ray closest to the centre.
    let inv = 1.0 / (a + c);
    let x = (pt1 - offset * dt1) * inv;
    let y = (pt2 - offset * dt2) * inv;
    let z = (pax - offset * dax) * ax_scale * inv;
    let start = x * d1 + y * d2 + z * d3;
    let (x, y, z) = (x - start * d1, y - start * d2, z - start * d3);
    // Once more for a far away particle, where the first pass leaves the
    // round-off of a long distance.
    let rest = x * d1 + y * d2 + z * d3;
    let start = start + rest;
    let (x, y, z) = (x - rest * d1, y - rest * d2, z - rest * d3);
    let h = x * x + y * y + z * z;

    // The part of the ray that is ahead of the particle and in the ball.
    let half_chord = (1.0 + BALL_SLACK - h).max(0.0).sqrt();
    let mut ahead = (MIN_DISTANCE + offset) * per_cm;
    if on_surface.is_some() {
        ahead = ahead.max(ON_SURFACE_TOLERANCE);
    }
    let near = (start + ahead).max(-half_chord);
    if near >= half_chord {
        return None;
    }

    // F = u^2 + g - 2 a rho, rho^2 = t u^2 + 2 k u + n.
    let a = a * inv;
    let g = h + a - c * inv; // a^2 - c^2 = a - c, as a + c = 1
    let (t, k, n) = (d1 * d1 + d2 * d2, x * d1 + y * d2, x * x + y * y);
    let rho = |u: f64| (u * (t * u + 2.0 * k) + n).max(0.0).sqrt();
    let rho_start = rho(start);
    // A change of rho per length along the ray. It is at most one, which
    // round-off could break where the ray meets the axis and both are zero.
    let rate = |change: f64, length: f64| (change / (length + 1e-300)).clamp(-1.0, 1.0);
    // F and its slope.
    let torus = |u: f64| {
        let r = rho(u);
        let value = if on_surface.is_some() {
            let sum = u + start;
            (u - start) * (sum - 2.0 * a * rate(t * sum + 2.0 * k, r + rho_start))
        } else {
            u * u + g - 2.0 * a * r
        };
        let slope = 2.0 * (u - a * rate(t * u + k, r));
        (value, slope)
    };
    // The slope of the quartic, over 4, and the slope of that.
    let (p, q) = (g - 2.0 * a * a * t, -2.0 * a * a * k);
    let turning = |u: f64| (u * (u * u + p) + q, 3.0 * u * u + p);

    let distance = |u: f64| (u - start) / per_cm - offset;
    let bend = (-p / 3.0).max(0.0).sqrt();
    let mut from = near;
    let inside = torus(near).0 < 0.0;
    let mut left = near;
    let mut left_rises = turning(left).0 > 0.0;
    for right in [-bend, bend, half_chord] {
        let right = right.clamp(left, half_chord);
        let right_rises = turning(right).0 > 0.0;
        // The next turning point, or the end of the ray.
        let to = if left_rises != right_rises {
            zero_between(left, right, right_rises, TURNING_STEP, turning)
        } else {
            right
        };
        if (torus(to).0 < 0.0) != inside {
            return Some(distance(zero_between(
                from,
                to,
                inside,
                CROSSING_STEP,
                torus,
            )));
        }
        (from, left, left_rises) = (to, right, right_rises);
    }
    // Past the last turning point. The ray leaves the ball outside the torus.
    inside.then(|| distance(zero_between(from, half_chord, true, CROSSING_STEP, torus)))
}

/// The zero of a function between `lo` and `hi`, where its sign differs.
/// `rises` is true if it goes from negative to positive; `f` gives the value
/// and the slope. Newton's method, with a step that would leave the bracket
/// replaced by halving it.
#[inline(always)]
fn zero_between(
    mut lo: f64,
    mut hi: f64,
    rises: bool,
    smallest_step: f64,
    f: impl Fn(f64) -> (f64, f64),
) -> f64 {
    let mut u = 0.5 * (lo + hi);
    for _ in 0..MAX_STEPS {
        let (value, slope) = f(u);
        if (value > 0.0) == rises {
            hi = u;
        } else {
            lo = u;
        }
        let step = value / slope;
        let next = u - step;
        if step.abs() <= smallest_step {
            return next;
        }
        u = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }
    u
}

use super::{BoundaryType, Surface, SurfaceKind};

impl Surface {
    /// Create a torus centered on the Z axis.
    /// a = major radius, b = minor radius in z direction, c = minor radius in xy plane.
    /// When b == c it is a circular torus.
    #[allow(clippy::too_many_arguments)]
    pub fn new_ztorus(
        x0: f64,
        y0: f64,
        z0: f64,
        a: f64,
        b: f64,
        c: f64,
        surface_id: Option<usize>,
        boundary: Option<BoundaryType>,
    ) -> Self {
        Surface {
            surface_id,
            kind: SurfaceKind::ZTorus {
                x0,
                y0,
                z0,
                a,
                b,
                c,
            },
            boundary: boundary.unwrap_or_default(),
            name: None,
        }
    }
    /// `XTorus`: torus about the x axis through (x0, y0, z0).
    #[allow(clippy::too_many_arguments)]
    pub fn new_xtorus(
        x0: f64,
        y0: f64,
        z0: f64,
        a: f64,
        b: f64,
        c: f64,
        surface_id: Option<usize>,
        boundary: Option<BoundaryType>,
    ) -> Self {
        Surface {
            surface_id,
            kind: SurfaceKind::XTorus {
                x0,
                y0,
                z0,
                a,
                b,
                c,
            },
            boundary: boundary.unwrap_or_default(),
            name: None,
        }
    }
    /// `YTorus`: torus about the y axis through (x0, y0, z0).
    #[allow(clippy::too_many_arguments)]
    pub fn new_ytorus(
        x0: f64,
        y0: f64,
        z0: f64,
        a: f64,
        b: f64,
        c: f64,
        surface_id: Option<usize>,
        boundary: Option<BoundaryType>,
    ) -> Self {
        Surface {
            surface_id,
            kind: SurfaceKind::YTorus {
                x0,
                y0,
                z0,
                a,
                b,
                c,
            },
            boundary: boundary.unwrap_or_default(),
            name: None,
        }
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use crate::surface::Surface;

    /// Next crossing of a ray perpendicular to the axis of a torus with
    /// `c < a`, exactly: along it `rho^2` is a quadratic in the distance
    /// and the axial coordinate is fixed, so the torus is the two
    /// circles `rho = a +- c sqrt(1 - (z/b)^2)`. `None` when the ray
    /// grazes a circle, where the next crossing is ill-conditioned.
    fn perpendicular_crossing(
        p: [f64; 3],
        d: [f64; 2],
        (a, b, c): (f64, f64, f64),
        floor: f64,
    ) -> Option<Option<f64>> {
        let zr = p[2] / b;
        if zr.abs() >= 1.0 {
            return Some(None);
        }
        let h = c * (1.0 - zr * zr).sqrt();
        let k = p[0] * d[0] + p[1] * d[1];
        let n = p[0] * p[0] + p[1] * p[1];
        let mut next: Option<f64> = None;
        for rho in [a + h, a - h] {
            let disc = k * k - n + rho * rho;
            if disc.abs() < 1e-8 * (a + c) * (a + c) {
                return None;
            }
            if disc > 0.0 {
                for s in [-k - disc.sqrt(), -k + disc.sqrt()] {
                    if s > floor && next.is_none_or(|t| s < t) {
                        next = Some(s);
                    }
                }
            }
        }
        Some(next)
    }

    /// A ray perpendicular to the axis has an exact answer to compare with.
    /// Its quartic is symmetric about its middle, which made an earlier solver
    /// miss the torus or stop at a point not on it. Rays from on and off the
    /// surface, along the plane (`dax = 0`) and as near it as `cos(pi / 2)`.
    #[test]
    fn rays_perpendicular_to_the_axis_find_the_next_crossing() {
        let mut checked = 0;
        let mut wrong = Vec::new();
        for torus @ (a, b, c) in [
            (3.0, 1.0, 1.0),
            (3.0, 0.5, 0.8),
            (1.0, 1.5, 0.9),
            (907.2, 467.7, 467.7),
            (907.2, 750.0, 467.7),
            (0.02, 0.01, 0.005),
        ] {
            let mut starts = Vec::new();
            for i in 0..24 {
                let theta = std::f64::consts::TAU * (i as f64 + 0.37) / 24.0;
                let phi = 0.3 + 0.9 * i as f64;
                let rho = a + c * theta.cos();
                starts.push((
                    [rho * phi.cos(), rho * phi.sin(), b * theta.sin()],
                    Some(0.0),
                ));
            }
            for i in 0..24 {
                let r = (a + c) * 1.4 * (i as f64 + 0.5) / 24.0;
                let z = b * (2.0 * ((i * 7) % 24) as f64 / 23.0 - 1.0) * 1.05;
                let phi = 1.1 + 0.7 * i as f64;
                starts.push(([r * phi.cos(), r * phi.sin(), z], None));
            }
            for (p, on) in starts {
                for j in 0..36 {
                    let psi = std::f64::consts::TAU * (j as f64 + 0.21) / 36.0;
                    let d = [psi.cos(), psi.sin()];
                    let floor = if on.is_some() { 1e-7 * (a + c) } else { 0.0 };
                    let Some(expect) = perpendicular_crossing(p, d, torus, floor) else {
                        continue;
                    };
                    for dax in [0.0, std::f64::consts::FRAC_PI_2.cos()] {
                        checked += 1;
                        let got =
                            super::torus_distance(p[0], p[1], p[2], d[0], d[1], dax, a, b, c, on);
                        let right = match (expect, got) {
                            (None, None) => true,
                            (Some(e), Some(g)) => (e - g).abs() <= 1e-9 * (a + c),
                            _ => false,
                        };
                        if !right {
                            wrong.push(format!("{p:?} {d:?} dax {dax:e} {torus:?} on {on:?}: {got:?}, exact {expect:?}"));
                        }
                    }
                }
            }
        }
        assert!(checked > 10_000, "only {checked} rays checked");
        assert!(
            wrong.is_empty(),
            "{} of {checked} rays wrong, first:\n{}",
            wrong.len(),
            wrong[..wrong.len().min(5)].join("\n")
        );
    }

    /// Tori with a hole, with none (`c > a`), and thin ones.
    const TORI: [(f64, f64, f64); 6] = [
        (3.0, 1.0, 1.0),
        (3.0, 0.5, 0.8),
        (1.0, 1.5, 1.5),
        (0.2, 3.0, 2.0),
        (907.2, 750.0, 467.7),
        (600.0, 3.0, 2.0),
    ];

    fn uniform(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(0x5851_F42D_4C95_7F2D)
            .wrapping_add(0x1405_7B7E_F767_814F);
        (*state >> 11) as f64 / (1_u64 << 53) as f64
    }

    fn random_direction(state: &mut u64) -> [f64; 3] {
        let mu = 2.0 * uniform(state) - 1.0;
        let phi = std::f64::consts::TAU * uniform(state);
        let s = (1.0 - mu * mu).sqrt();
        [s * phi.cos(), s * phi.sin(), mu]
    }

    /// The first crossing is where the torus function first changes sign: it
    /// has one sign up to there, by looking at 2,000 points, and the other
    /// just past it. A ray that misses never changes sign.
    #[test]
    fn nothing_is_crossed_before_the_first_crossing() {
        let state = &mut 7_u64;
        let mut hits = 0;
        for i in 0..6_000 {
            let (a, b, c) = TORI[i % TORI.len()];
            let size = a + c;
            let p = [size, size, b].map(|l| 1.3 * l * (2.0 * uniform(state) - 1.0));
            let d = random_direction(state);
            let inside = |t: f64| {
                let [x, y, z] = add(p, d, t);
                super::torus_evaluate(x, y, z, a, b, c) < 0.0
            };
            let hit = super::torus_distance(p[0], p[1], p[2], d[0], d[1], d[2], a, b, c, None);
            let end = hit.unwrap_or(6.0 * size.max(b));
            for k in 0..2_000 {
                let t = end * k as f64 / 2_000.0;
                assert_eq!(inside(t), inside(0.0), "{p:?} {d:?} {hit:?} at {t}");
            }
            if hit.is_some() {
                hits += 1;
                // Short of a second crossing, unless the ray grazes the torus.
                let past = end + 1e-9 * size;
                assert_ne!(inside(past), inside(0.0), "{p:?} {d:?} {hit:?}");
            }
        }
        assert!(hits > 1_500, "only {hits} rays hit");
    }

    /// The distance to a torus is as good from a thousand torus sizes away as
    /// the coordinates allow.
    #[test]
    fn a_far_away_start_does_not_cost_accuracy() {
        let state = &mut 11_u64;
        let mut hits = 0;
        for i in 0..20_000 {
            let (a, b, c) = TORI[i % TORI.len()];
            let size = a + c;
            let d = random_direction(state);
            let aim = [size, size, b].map(|l| l * (2.0 * uniform(state) - 1.0));
            let p = add(aim, d, -1e3 * size);
            let hit = super::torus_distance(p[0], p[1], p[2], d[0], d[1], d[2], a, b, c, None);
            let Some(t) = hit else { continue };
            hits += 1;
            // The hit is within round-off of a change of sign, if the ray
            // crosses the torus and does not graze it.
            let f = |t: f64| {
                let [x, y, z] = add(p, d, t);
                super::torus_evaluate(x, y, z, a, b, c)
            };
            let margin = 1e-10 * size;
            let slope = (f(t - margin) - f(t + margin)) / (2.0 * margin);
            if slope * c > 1e-2 {
                assert!(f(t - margin) > 0.0 && f(t + margin) < 0.0, "{p:?} {d:?}");
            }
        }
        assert!(hits > 5_000, "only {hits} rays hit");
    }

    /// Entering a torus so close to tangent that the ray leaves it again
    /// almost at once: the way out is found, not missed.
    #[test]
    fn a_ray_that_only_just_enters_finds_its_way_out() {
        let (a, b, c) = (3.0, 1.0, 1.0);
        for tilt in [1e-2, 1e-4, 1e-6, 1e-7, 1e-8] {
            // From the outermost point, along the axis and slightly inwards.
            // There the torus is a circle of radius `c`.
            let d = unit([-tilt, 0.0, 1.0]);
            let t = super::torus_distance(a + c, 0.0, 0.0, d[0], d[1], d[2], a, b, c, Some(0.0));
            let chord = -2.0 * c * d[0];
            assert!((t.unwrap() - chord).abs() < 1e-12, "{tilt}: {t:?}");
            // Outwards, there is nothing.
            let t = super::torus_distance(a + c, 0.0, 0.0, -d[0], d[1], d[2], a, b, c, Some(0.0));
            assert_eq!(t, None);
        }
    }

    /// With no major radius the torus is a sphere, and along the axis of one
    /// without a hole the ray meets its two tips.
    #[test]
    fn a_sphere_and_the_axis() {
        let along =
            |a, z: f64, on| super::torus_distance(0.0, 0.0, z, 0.0, 0.0, 1.0, a, 2.0, 2.0, on);
        assert!((along(0.0, -5.0, None).unwrap() - 3.0).abs() < 1e-14);
        assert!((along(0.0, -2.0, Some(0.0)).unwrap() - 4.0).abs() < 1e-14);
        assert_eq!(along(0.0, 2.0, Some(0.0)), None);
        // rho = 0 is on the torus where z^2 = c^2 - a^2.
        let tip = (4.0_f64 - 1.0).sqrt();
        assert!((along(1.0, -5.0, None).unwrap() - (5.0 - tip)).abs() < 1e-7);
        // Across the sphere, off its centre.
        let t = super::torus_distance(-5.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0, 2.0, None);
        assert!((t.unwrap() - (5.0 - 3.0_f64.sqrt())).abs() < 1e-14);
    }

    fn direction_fan() -> Vec<[f64; 3]> {
        let mut dirs = Vec::new();
        for i in 0..8 {
            for j in 1..8 {
                let phi = std::f64::consts::TAU * i as f64 / 8.0;
                let theta = std::f64::consts::PI * j as f64 / 8.0;
                dirs.push([
                    theta.sin() * phi.cos(),
                    theta.sin() * phi.sin(),
                    theta.cos(),
                ]);
            }
        }
        dirs
    }
    #[test]
    fn ztorus_evaluate_inside() {
        // Circular torus: major=3, minor=1, centered at origin
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        // Point at (3, 0, 0) is on the tube center (rho=3=a, z=0)
        assert!(torus.evaluate((3.0, 0.0, 0.0)) < 0.0);
    }
    #[test]
    fn ztorus_evaluate_outside() {
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        // Point at (0, 0, 0) center of the hole: rho=0, (0-3)^2/1 + 0 - 1 = 8
        assert!(torus.evaluate((0.0, 0.0, 0.0)) > 0.0);
        // Point far away
        assert!(torus.evaluate((10.0, 0.0, 0.0)) > 0.0);
    }
    #[test]
    fn ztorus_evaluate_on_surface() {
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        // Point at (4, 0, 0): rho=4, (4-3)^2/1 + 0 - 1 = 0
        assert!((torus.evaluate((4.0, 0.0, 0.0))).abs() < 1e-10);
        // Point at (2, 0, 0): rho=2, (2-3)^2/1 + 0 - 1 = 0
        assert!((torus.evaluate((2.0, 0.0, 0.0))).abs() < 1e-10);
        // Point at (3, 0, 1): rho=3, (3-3)^2/1 + 1/1 - 1 = 0
        assert!((torus.evaluate((3.0, 0.0, 1.0))).abs() < 1e-10);
    }
    #[test]
    fn ztorus_distance_from_outside_along_x() {
        // Circular torus: major=3, minor=1 at origin
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        // Ray from (10, 0, 0) in -x direction
        // Should hit outer surface at x=4, distance=6
        let d = torus.distance_to_surface([10.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
        assert!(d.is_some());
        assert!((d.unwrap() - 6.0).abs() < 1e-8);
    }
    #[test]
    fn ztorus_distance_through_hole_misses() {
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        // Ray along z-axis through center of hole: doesn't hit torus when hole radius > 0
        // Hole inner radius = a - c = 3 - 1 = 2 > 0
        let d = torus.distance_to_surface([0.0, 0.0, 10.0], [0.0, 0.0, -1.0]);
        assert!(d.is_none());
    }
    #[test]
    fn ztorus_distance_through_tube() {
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        // Ray from inside the hole at (1.5, 0, 0) in +x direction
        // Should hit inner surface of torus at x = 2 (rho = a - c = 2), distance = 0.5
        let d = torus.distance_to_surface([1.5, 0.0, 0.0], [1.0, 0.0, 0.0]);
        assert!(d.is_some());
        assert!((d.unwrap() - 0.5).abs() < 1e-8);
    }
    #[test]
    fn ztorus_bounding_box() {
        let torus = Surface::new_ztorus(1.0, 2.0, 3.0, 5.0, 2.0, 1.5, None, None);
        let bbox = torus.bounding_box(true).unwrap();
        let (lo, hi) = bbox;
        assert!((lo[0] - (1.0 - 6.5)).abs() < 1e-10);
        assert!((lo[1] - (2.0 - 6.5)).abs() < 1e-10);
        assert!((lo[2] - (3.0 - 2.0)).abs() < 1e-10);
        assert!((hi[0] - (1.0 + 6.5)).abs() < 1e-10);
        assert!((hi[1] - (2.0 + 6.5)).abs() < 1e-10);
        assert!((hi[2] - (3.0 + 2.0)).abs() < 1e-10);
    }
    #[test]
    fn ztorus_bounding_box_outside_is_none() {
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        assert!(torus.bounding_box(false).is_none());
    }
    #[test]
    fn ztorus_elliptical_evaluate() {
        // Elliptical torus: a=3, b=2 (z-extent), c=1 (xy-extent)
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 2.0, 1.0, None, None);
        // On surface: (4,0,0) -> (4-3)^2/1 + 0/4 - 1 = 0
        assert!((torus.evaluate((4.0, 0.0, 0.0))).abs() < 1e-10);
        // On surface: (3,0,2) -> (3-3)^2/1 + 4/4 - 1 = 0
        assert!((torus.evaluate((3.0, 0.0, 2.0))).abs() < 1e-10);
        // Inside: (3.5, 0, 0) -> (0.5)^2/1 + 0 - 1 = -0.75
        assert!(torus.evaluate((3.5, 0.0, 0.0)) < 0.0);
    }
    #[test]
    fn ztorus_offset_center_evaluate() {
        // Torus centered at (5, 5, 5), major=3, minor=1 (circular)
        let torus = Surface::new_ztorus(5.0, 5.0, 5.0, 3.0, 1.0, 1.0, None, None);
        // On surface: (9, 5, 5): rho = sqrt(16) = 4, (4-3)^2/1 + 0 - 1 = 0
        assert!((torus.evaluate((9.0, 5.0, 5.0))).abs() < 1e-10);
        // On surface: (3, 5, 5): rho = 2, (2-3)^2/1 + 0 - 1 = 0
        assert!((torus.evaluate((3.0, 5.0, 5.0))).abs() < 1e-10);
        // Inside tube center: (8, 5, 5): rho = 3 = a, (0)/1 + 0 - 1 = -1
        assert!(torus.evaluate((8.0, 5.0, 5.0)) < 0.0);
    }
    #[test]
    fn ztorus_offset_center_distance() {
        let torus = Surface::new_ztorus(5.0, 5.0, 5.0, 3.0, 1.0, 1.0, None, None);
        // Ray from (20, 5, 5) in -x direction, should hit outer surface at x = 5+4 = 9
        // distance = 20 - 9 = 11
        let d = torus.distance_to_surface([20.0, 5.0, 5.0], [-1.0, 0.0, 0.0]);
        assert!(d.is_some());
        assert!((d.unwrap() - 11.0).abs() < 1e-8);
    }
    #[test]
    fn ztorus_elliptical_distance() {
        // Elliptical torus: a=3, b=2 (z-extent), c=1 (xy-extent)
        let torus = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 2.0, 1.0, None, None);
        // Ray from (10, 0, 0) in -x direction, should hit outer surface at x=4 (a+c=4)
        // distance = 6
        let d = torus.distance_to_surface([10.0, 0.0, 0.0], [-1.0, 0.0, 0.0]);
        assert!(d.is_some());
        assert!((d.unwrap() - 6.0).abs() < 1e-6);
    }
    #[test]
    fn ztorus_offset_bounding_box() {
        let torus = Surface::new_ztorus(2.0, 3.0, 4.0, 5.0, 1.0, 2.0, None, None);
        // a+c = 7, b = 1
        let bbox = torus.bounding_box(true).unwrap();
        let (lo, hi) = bbox;
        assert!((lo[0] - (2.0 - 7.0)).abs() < 1e-10);
        assert!((lo[1] - (3.0 - 7.0)).abs() < 1e-10);
        assert!((lo[2] - (4.0 - 1.0)).abs() < 1e-10);
        assert!((hi[0] - (2.0 + 7.0)).abs() < 1e-10);
        assert!((hi[1] - (3.0 + 7.0)).abs() < 1e-10);
        assert!((hi[2] - (4.0 + 1.0)).abs() < 1e-10);
    }
    #[test]
    fn xy_torus_permutation_oracle() {
        // The three share one solver, called with permuted axes,
        // so X/YTorus must agree with ZTorus under coordinate
        // permutation EXACTLY (identical arithmetic): for XTorus the
        // axial coordinate is x (z's role) and the transverse pair is
        // (y, z); for YTorus the axial coordinate is y.
        let (a, b, c) = (3.0, 0.5, 0.8); // elliptical cross-section
        let zt = Surface::new_ztorus(0.0, 0.0, 0.0, a, b, c, None, None);
        let xt = Surface::new_xtorus(0.0, 0.0, 0.0, a, b, c, None, None);
        let yt = Surface::new_ytorus(0.0, 0.0, 0.0, a, b, c, None, None);
        let points = [
            [3.0, 0.0, 0.1],
            [0.5, 2.5, -0.2],
            [4.5, 1.0, 0.0],
            [0.0, 0.0, 0.0],
        ];
        for p in points {
            for d in direction_fan() {
                // ZTorus(t1=x, t2=y, ax=z) vs XTorus with (x,y,z) -> (ax, t1, t2)
                let z_ref = zt.distance_to_surface(p, d);
                let x_perm = xt.distance_to_surface([p[2], p[0], p[1]], [d[2], d[0], d[1]]);
                assert_eq!(z_ref, x_perm, "XTorus permutation mismatch at {p:?} {d:?}");
                // YTorus with (x,y,z) -> (t1, ax, t2)
                let y_perm = yt.distance_to_surface([p[0], p[2], p[1]], [d[0], d[2], d[1]]);
                assert_eq!(z_ref, y_perm, "YTorus permutation mismatch at {p:?} {d:?}");
                // evaluate must permute identically too.
                let ez = zt.evaluate((p[0], p[1], p[2]));
                let ex = xt.evaluate((p[2], p[0], p[1]));
                let ey = yt.evaluate((p[0], p[2], p[1]));
                assert_eq!(ez, ex);
                assert_eq!(ez, ey);
            }
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum Axis {
        X,
        Y,
        Z,
    }

    fn torus(axis: Axis, o: [f64; 3], a: f64, b: f64, c: f64) -> Surface {
        match axis {
            Axis::X => Surface::new_xtorus(o[0], o[1], o[2], a, b, c, None, None),
            Axis::Y => Surface::new_ytorus(o[0], o[1], o[2], a, b, c, None, None),
            Axis::Z => Surface::new_ztorus(o[0], o[1], o[2], a, b, c, None, None),
        }
    }

    /// Axis-frame `(t1, t2, ax)` to world coordinates, the inverse of
    /// the permutation each torus arm applies.
    fn to_world(axis: Axis, v: [f64; 3]) -> [f64; 3] {
        match axis {
            Axis::X => [v[2], v[0], v[1]],
            Axis::Y => [v[0], v[2], v[1]],
            Axis::Z => v,
        }
    }

    fn add(p: [f64; 3], d: [f64; 3], t: f64) -> [f64; 3] {
        [p[0] + t * d[0], p[1] + t * d[1], p[2] + t * d[2]]
    }

    fn unit(v: [f64; 3]) -> [f64; 3] {
        let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        [v[0] / n, v[1] / n, v[2] / n]
    }

    /// Point on the torus at tube angle `theta` and azimuth `phi`, its
    /// outward unit normal, and two tangent vectors.
    #[allow(clippy::too_many_arguments)]
    fn surface_frame(
        axis: Axis,
        o: [f64; 3],
        a: f64,
        b: f64,
        c: f64,
        theta: f64,
        phi: f64,
    ) -> ([f64; 3], [f64; 3], [f64; 3], [f64; 3]) {
        let rho = a + c * theta.cos();
        let local = [rho * phi.cos(), rho * phi.sin(), b * theta.sin()];
        let p = to_world(axis, local);
        let p = [p[0] + o[0], p[1] + o[1], p[2] + o[2]];
        // Gradient of (rho - a)^2 / c^2 + ax^2 / b^2.
        let gr = theta.cos() / c;
        let n = unit(to_world(
            axis,
            [gr * phi.cos(), gr * phi.sin(), theta.sin() / b],
        ));
        let around = to_world(axis, [-phi.sin(), phi.cos(), 0.0]);
        let tube = unit(to_world(
            axis,
            [
                -theta.sin() * c * phi.cos(),
                -theta.sin() * c * phi.sin(),
                theta.cos() * b,
            ],
        ));
        (p, n, around, tube)
    }

    /// Independent oracle: the first sign change of the torus function
    /// along the ray beyond `skip`, found by marching in steps of
    /// `step` and bisecting.
    fn marched_distance(
        s: &Surface,
        p: [f64; 3],
        d: [f64; 3],
        skip: f64,
        step: f64,
        t_max: f64,
    ) -> Option<f64> {
        let f = |t: f64| {
            let q = add(p, d, t);
            s.evaluate((q[0], q[1], q[2]))
        };
        let mut t0 = skip;
        let f0 = f(t0).signum();
        while t0 < t_max {
            let t1 = t0 + step;
            if f(t1).signum() != f0 {
                let (mut lo, mut hi) = (t0, t1);
                for _ in 0..200 {
                    let mid = 0.5 * (lo + hi);
                    if f(mid).signum() == f0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                return Some(0.5 * (lo + hi));
            }
            t0 = t1;
        }
        None
    }

    fn assert_close(got: Option<f64>, want: Option<f64>, tol: f64, what: &str) {
        match (got, want) {
            (None, None) => {}
            (Some(g), Some(w)) => assert!(
                (g - w).abs() <= tol * w.max(1.0),
                "{what}: got {g}, oracle {w}"
            ),
            _ => panic!("{what}: got {got:?}, oracle {want:?}"),
        }
    }

    /// Circular and elliptical tori, unit-sized and at the scale of the
    /// nested blanket tori that lost particles (major radius 907.2 cm).
    const SHAPES: [(f64, f64, f64); 5] = [
        (3.0, 1.0, 1.0),
        (3.0, 0.5, 0.8),
        (907.2, 467.7, 467.7),
        (907.2, 750.0, 467.7),
        (9.072, 3.177, 3.177),
    ];

    /// From points exactly on the torus, rays pointing in, out and
    /// obliquely, for every axis and shape: the distance flagged as on
    /// the surface matches a marching oracle, whether the particle is
    /// exactly on the surface or nudged past it as transport does.
    #[test]
    fn on_surface_rays_match_marching_oracle() {
        for axis in [Axis::X, Axis::Y, Axis::Z] {
            for (a, b, c) in SHAPES {
                let size = a + c;
                let o = [0.1 * size, -0.2 * size, 0.05 * size];
                let s = torus(axis, o, a, b, c);
                for i in 0..12 {
                    let theta = std::f64::consts::TAU * (i as f64 + 0.3) / 12.0;
                    let phi = 0.7 + 0.9 * i as f64;
                    let (p, n, t1, t2) = surface_frame(axis, o, a, b, c, theta, phi);
                    let mut dirs = vec![n, [-n[0], -n[1], -n[2]]];
                    for (sn, s1, s2) in [
                        (-1.0, 0.7, 0.3),
                        (-1.0, -0.4, 0.9),
                        (1.0, 0.7, -0.3),
                        (1.0, -1.5, 0.4),
                        (-0.2, 1.0, 0.0),
                    ] {
                        dirs.push(unit([
                            sn * n[0] + s1 * t1[0] + s2 * t2[0],
                            sn * n[1] + s1 * t1[1] + s2 * t2[1],
                            sn * n[2] + s1 * t1[2] + s2 * t2[2],
                        ]));
                    }
                    for d in dirs {
                        let oracle =
                            marched_distance(&s, p, d, 1e-6 * size, size / 4000.0, 4.0 * size);
                        let what = format!("{axis:?} a={a} b={b} c={c} theta={theta} d={d:?}");
                        let got = s.distance_to_surface_on(p, d, Some(0.0));
                        assert_close(got, oracle, 1e-9, &what);
                        // Transport moves a crossing particle 1e-8 cm past.
                        let nudged = add(p, d, 1e-8);
                        let want = oracle.map(|t| t - 1e-8);
                        assert_close(
                            s.distance_to_surface_on(nudged, d, Some(1e-8)),
                            want,
                            1e-9,
                            &what,
                        );
                        // Pointing inward the ray must leave the tube again.
                        let inward = d[0] * n[0] + d[1] * n[1] + d[2] * n[2] < 0.0;
                        assert!(!inward || got.is_some(), "{what}: inward ray found no exit");
                    }
                }
            }
        }
    }

    /// The crossing just made is dropped when flagged: the exact answer
    /// from the outer equator straight inwards is the far side of the
    /// tube, never a round-off root at the particle.
    #[test]
    fn flagged_crossing_is_dropped() {
        let s = Surface::new_ztorus(0.0, 0.0, 0.0, 907.2, 467.7, 467.7, None, None);
        let r_out = 907.2 + 467.7;
        let p = [r_out * 0.6, r_out * 0.8, 0.0];
        let d = [-0.6, -0.8, 0.0];
        let got = s.distance_to_surface_on(p, d, Some(0.0)).unwrap();
        assert!((got - 2.0 * 467.7).abs() < 1e-9, "got {got}");
        // Pointing out of the outer equator there is nothing ahead.
        assert!(s
            .distance_to_surface_on(p, [0.6, 0.8, 0.0], Some(0.0))
            .is_none());
    }

    /// The torus that lost the particle quoted in the issue: from its
    /// position on the third torus, the flagged distance is the
    /// crossing a marching oracle finds.
    #[test]
    fn issue_lost_particle_ray() {
        let s = Surface::new_ztorus(0.0, 0.0, 0.0, 907.2, 417.7, 417.7, None, None);
        let p = [6.599275977704e2, 3.515844383589e2, -3.860647593018e2];
        let d = unit([-2.626239673012e-1, 2.390925578632e-1, -9.348066113231e-1]);
        let oracle = marched_distance(&s, p, d, 1e-3, 0.05, 4000.0);
        let got = s.distance_to_surface_on(p, d, Some(0.0));
        assert_close(got, oracle, 1e-9, "issue ray");
    }

    /// Squaring the torus equation adds the mirror torus
    /// `(rho + a)^2 + z^2 = c^2`, which has real points when `c > a`.
    /// Along the x axis of a spindle torus (a = 1, c = 1.5) the mirror
    /// roots sit at x = +-0.5, inside the torus, and must be rejected.
    #[test]
    fn spindle_torus_mirror_roots_rejected() {
        for (axis, b) in [(Axis::Z, 1.5), (Axis::X, 1.5), (Axis::Y, 2.5)] {
            let s = torus(axis, [0.0; 3], 1.0, b, 1.5);
            let p = to_world(axis, [0.2, 0.0, 0.0]);
            let d = to_world(axis, [1.0, 0.0, 0.0]);
            let got = s.distance_to_surface(p, d).unwrap();
            assert!((got - 2.3).abs() < 1e-12, "{axis:?}: got {got}");
            let p = to_world(axis, [5.0, 0.0, 0.0]);
            let d = to_world(axis, [-1.0, 0.0, 0.0]);
            let got = s.distance_to_surface(p, d).unwrap();
            assert!((got - 2.5).abs() < 1e-12, "{axis:?}: got {got}");
            // From the near side, flagged, the next real crossing is the
            // far side at x = -2.5, not the mirror roots in between.
            let p = to_world(axis, [2.5, 0.0, 0.0]);
            let got = s.distance_to_surface_on(p, d, Some(0.0)).unwrap();
            assert!((got - 5.0).abs() < 1e-12, "{axis:?}: got {got}");
        }
    }

    /// Rays whose two crossings nearly coincide (grazing the outer
    /// equator from outside) still return the first one accurately.
    #[test]
    fn grazing_rays() {
        let s = Surface::new_ztorus(0.0, 0.0, 0.0, 3.0, 1.0, 1.0, None, None);
        for h in [1e-2, 1e-4, 1e-6, 1e-8] {
            let y: f64 = 4.0 - h;
            let p = [10.0, y, 0.0];
            let want = 10.0 - (16.0 - y * y).sqrt();
            let got = s.distance_to_surface(p, [-1.0, 0.0, 0.0]).unwrap();
            assert!((got - want).abs() < 1e-9, "h={h}: got {got}, want {want}");
        }
        // Missing the torus by a hair, and through the hole along the axis.
        assert!(s
            .distance_to_surface([10.0, 4.0 + 1e-6, 0.0], [-1.0, 0.0, 0.0])
            .is_none());
        assert!(s
            .distance_to_surface([0.0, 0.0, 5.0], [0.0, 0.0, -1.0])
            .is_none());
        // Through the hole off-axis, and grazing the hole's rim inside.
        let got = s
            .distance_to_surface([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
            .unwrap();
        assert!((got - 2.0).abs() < 1e-12);
        let got = s
            .distance_to_surface([0.0, -5.0, 1.0 - 1e-6], [0.0, 1.0, 0.0])
            .unwrap();
        let want = 5.0 - (3.0 + (1.0 - (1.0f64 - 1e-6).powi(2)).sqrt());
        assert!((got - want).abs() < 1e-8, "got {got}, want {want}");
    }
}
