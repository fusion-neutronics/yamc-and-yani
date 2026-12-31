//! Shared ray-surface distance helpers for the torus, quadric, and
//! cone surface arms, used by every transport dispatch site (the
//! standalone `boundary_distance` kernel, the neutron GPU kernel and
//! its CPU mirror, and the photon GPU kernel).
//!
//! Each helper returns the smallest positive intersection distance
//! `> 1e-12`, or the `1e30` MISS sentinel if the ray never hits the
//! surface forward. The `1e-12` floor matches `yamc-geo`'s surface
//! solvers so a particle sitting on a surface it just crossed doesn't
//! immediately re-cross it.
//!
//! These are faithful ports of the corresponding `yamc-geo` routines:
//! - `torus_smallest_positive()` ↔ `yamc_geo::surface::torus::torus_distance`
//! - [`quadric_smallest_positive()`] ↔ `yamc_geo::surface::quadric::distance`
//! - [`cone_smallest_positive()`] ↔ `yamc_geo::surface::cone::distance`
//!
//! The X/Y/Z tori all route through `torus_smallest_positive()` with
//! their transverse/axial coordinates permuted by the caller, exactly
//! as the CPU `SurfaceKind::{X,Y,Z}Torus` arms permute into the shared
//! `torus_distance`. Quadric and cone both reduce to a quadratic and
//! share [`quadratic_smallest_positive()`] for root selection.
//!
//! `surface_distance()` picks the arm for a surface's kind.
//!
//! Each `#[cube]` function has a `_cpu` twin (same algorithm in plain
//! Rust) so the rayon CPU transport path produces comparable results. The
//! torus's is `yamc-geo`'s own function.

use super::boundary_distance::{
    SURFACE_CONE, SURFACE_CYLINDER, SURFACE_PARAM_STRIDE, SURFACE_PLANE, SURFACE_QUADRIC,
    SURFACE_SPHERE, SURFACE_XTORUS, SURFACE_YTORUS, SURFACE_ZTORUS,
};
#[cfg(test)]
use crate::common::launch::Buffer;
use crate::common::launch::Geometry;
use crate::neutron::transport::REGION_CROSS_EPS;
use cubecl::prelude::*;
use yamc_geo::surface::torus::{
    torus_distance, BALL_SLACK, CROSSING_STEP, MAX_STEPS, MIN_DISTANCE, ON_SURFACE_TOLERANCE,
    TURNING_STEP,
};

/// Distance returned when a surface is not hit forward. Crate-internal;
/// the public dispatch sites expose their own `MISS_SENTINEL` (same value).
pub(crate) const MISS: f64 = 1e30;

/// Smallest positive root `> 1e-12` of `qa·t² + qb·t + qc = 0`, or
/// `MISS` if none. Handles the degenerate linear case (`qa ≈ 0`) and
/// prefers the nearer root, falling back to the farther one when the
/// nearer is behind the particle. Shared by the quadric and cone arms.
#[cube]
pub fn quadratic_smallest_positive(qa: f64, qb: f64, qc: f64) -> f64 {
    let mut result = 1e30_f64;
    let mut abs_qa = qa;
    if abs_qa < 0.0 {
        abs_qa = -qa;
    }
    if abs_qa < 1e-30 {
        // Degenerate to the linear equation qb·t + qc = 0.
        let mut abs_qb = qb;
        if abs_qb < 0.0 {
            abs_qb = -qb;
        }
        if abs_qb >= 1e-30 {
            let t = -qc / qb;
            if t > 1e-12 {
                result = t;
            }
        }
    } else {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc >= 0.0 {
            let sqrt_disc = disc.sqrt();
            // Divide by 2*qa (a single rounding; 2*qa is exact) rather
            // than multiplying by 0.5/qa, so the GPU path is bit-for-bit
            // identical to the CPU mirror and the yamc-geo oracle.
            let two_a = 2.0 * qa;
            let t1 = (-qb - sqrt_disc) / two_a;
            let t2 = (-qb + sqrt_disc) / two_a;
            let mut lo = t1;
            let mut hi = t2;
            if t2 < t1 {
                lo = t2;
                hi = t1;
            }
            // Prefer the nearer root; fall back to the farther one when
            // the nearer is behind the particle. Set the fallback first
            // so the nearer root overrides it (mirrors the sphere /
            // cylinder root selection in the transport kernels).
            if hi > 1e-12 {
                result = hi;
            }
            if lo > 1e-12 {
                result = lo;
            }
        }
    }
    result
}

/// A ray and a torus in the coordinates of `yamc_geo`'s `torus_distance`: the
/// torus is where `u^2 + g - 2 a rho` is zero, with `rho^2 = t u^2 + 2 k u + n`.
#[derive(CubeType)]
struct TorusRay {
    a: f64,
    g: f64,
    t: f64,
    k: f64,
    n: f64,
    /// Where the particle, or the crossing it has just made, is.
    start: f64,
    rho_start: f64,
    /// It has just crossed this torus.
    on_surface: bool,
}

/// A function's value and slope.
#[derive(CubeType)]
struct ValueSlope {
    value: f64,
    slope: f64,
}

/// `rho` at `u`, from the ray's `t`, `k` and `n`.
#[cube]
fn torus_rho(t: f64, k: f64, n: f64, u: f64) -> f64 {
    let mut squared = u * (t * u + 2.0 * k) + n;
    if squared < 0.0 {
        squared = 0.0;
    }
    squared.sqrt()
}

/// A change of `rho` per length along the ray, which is at most one.
#[cube]
#[allow(clippy::manual_clamp)]
fn torus_rate(change: f64, length: f64) -> f64 {
    let mut rate = change / (length + 1e-300);
    if rate > 1.0 {
        rate = 1.0;
    }
    if rate < -1.0 {
        rate = -1.0;
    }
    rate
}

/// The torus function (negative inside), measured from its value at the
/// crossing if the particle has just made one.
#[cube]
fn torus_function(ray: &TorusRay, u: f64) -> ValueSlope {
    let rho = torus_rho(ray.t, ray.k, ray.n, u);
    let mut value = u * u + ray.g - 2.0 * ray.a * rho;
    if ray.on_surface {
        let sum = u + ray.start;
        let rate = torus_rate(ray.t * sum + 2.0 * ray.k, rho + ray.rho_start);
        value = (u - ray.start) * (sum - 2.0 * ray.a * rate);
    }
    let slope = 2.0 * (u - ray.a * torus_rate(ray.t * u + ray.k, rho));
    ValueSlope { value, slope }
}

/// The cubic whose zeros separate the crossings.
#[cube]
fn torus_turning(ray: &TorusRay, u: f64) -> ValueSlope {
    let p = ray.g - 2.0 * ray.a * ray.a * ray.t;
    let value = u * (u * u + p) - 2.0 * ray.a * ray.a * ray.k;
    let slope = 3.0 * u * u + p;
    ValueSlope { value, slope }
}

/// 1 for a positive value, -1 for any other. The kernel compares signs with it,
/// because cubecl compiles a comparison of two `bool`s to an invalid shader.
#[cube]
fn sign_of(value: f64) -> f64 {
    let mut sign = value * 0.0 - 1.0;
    if value > 0.0 {
        sign = 1.0;
    }
    sign
}

/// The zero of the torus function, or of the cubic if `turning`, between `from`
/// and `to`, where its sign differs and is `end` at `to`. `yamc_geo`'s
/// `zero_between`.
#[cube]
fn torus_zero(ray: &TorusRay, from: f64, to: f64, end: f64, turning: bool) -> f64 {
    let mut lo = from + 0.0;
    let mut hi = to + 0.0;
    let mut u = 0.5 * (lo + hi);
    let mut smallest_step = u * 0.0 + CROSSING_STEP;
    if turning {
        smallest_step = u * 0.0 + TURNING_STEP;
    }
    let mut steps = 0u32;
    while steps < MAX_STEPS {
        let cubic = torus_turning(ray, u);
        let mut value = cubic.value + 0.0;
        let mut slope = cubic.slope + 0.0;
        if !turning {
            let f = torus_function(ray, u);
            value = f.value;
            slope = f.slope;
        }
        if sign_of(value) == end {
            hi = u;
        } else {
            lo = u;
        }
        let step = value / slope;
        let next = u - step;
        steps += 1u32;
        if step <= smallest_step && step >= -smallest_step {
            u = next;
            steps = MAX_STEPS;
        } else if next > lo && next < hi {
            u = next;
        } else {
            u = 0.5 * (lo + hi);
        }
    }
    u
}

/// Distance to the first crossing of a ray with a torus, in axis-permuted
/// coordinates: `(t1, t2)` are the transverse displacements from the torus
/// centre, `ax` the axial one, with matching direction components
/// `(dt1, dt2, dax)`. `a` is the major radius, `b` the axial minor, `c` the
/// radial minor (the `yamc-geo` convention).
///
/// The twin of `yamc_geo::surface::torus::torus_distance`, which explains the
/// method, in the same order of operations.
///
/// `on_surface_offset >= 0` says that the particle has just crossed this torus
/// and sits that far past the crossing along the ray (the transport nudge).
/// Pass a negative value when it is not on the torus.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn torus_smallest_positive(
    t1: f64,
    t2: f64,
    ax: f64,
    dt1: f64,
    dt2: f64,
    dax: f64,
    a: f64,
    b: f64,
    c: f64,
    on_surface_offset: f64,
) -> f64 {
    let on_surface = on_surface_offset >= 0.0;
    let mut offset = a * 0.0;
    if on_surface {
        offset = on_surface_offset;
    }
    let ax_scale = c / b;
    let w = dax * ax_scale;
    let stretch = (dt1 * dt1 + dt2 * dt2 + w * w).sqrt();
    let per_cm = stretch / (a + c);
    let d1 = dt1 / stretch;
    let d2 = dt2 / stretch;
    let d3 = w / stretch;

    let inv = 1.0 / (a + c);
    let x0 = (t1 - offset * dt1) * inv;
    let y0 = (t2 - offset * dt2) * inv;
    let z0 = (ax - offset * dax) * ax_scale * inv;
    let start0 = x0 * d1 + y0 * d2 + z0 * d3;
    let x1 = x0 - start0 * d1;
    let y1 = y0 - start0 * d2;
    let z1 = z0 - start0 * d3;
    let rest = x1 * d1 + y1 * d2 + z1 * d3;
    let start = start0 + rest;
    let x = x1 - rest * d1;
    let y = y1 - rest * d2;
    let z = z1 - rest * d3;
    let h = x * x + y * y + z * z;

    let mut result = a * 0.0 + MISS;
    let mut half_chord_squared = 1.0 + BALL_SLACK - h;
    if half_chord_squared < 0.0 {
        half_chord_squared = 0.0;
    }
    let half_chord = half_chord_squared.sqrt();
    let mut ahead = (MIN_DISTANCE + offset) * per_cm;
    if on_surface && ahead < ON_SURFACE_TOLERANCE {
        ahead = ON_SURFACE_TOLERANCE;
    }
    let mut near = start + ahead;
    if near < -half_chord {
        near = -half_chord;
    }
    if near < half_chord {
        let ar = a * inv;
        let g = h + ar - c * inv;
        let t = d1 * d1 + d2 * d2;
        let k = x * d1 + y * d2;
        let n = x * x + y * y;
        let ray = TorusRay {
            a: ar,
            g,
            t,
            k,
            n,
            start,
            rho_start: torus_rho(t, k, n, start),
            on_surface,
        };

        let mut bend_squared = -(ray.g - 2.0 * ar * ar * ray.t) / 3.0;
        if bend_squared < 0.0 {
            bend_squared = 0.0;
        }
        let bend = bend_squared.sqrt();
        // 1 inside the torus, -1 outside.
        let inside = sign_of(-torus_function(&ray, near).value);
        let mut from = near + 0.0;
        let mut left = near + 0.0;
        let mut left_sign = sign_of(torus_turning(&ray, left).value);
        // The bracket the first crossing is in, once `found`.
        let mut to = half_chord + 0.0;
        let mut found = false;
        let mut piece = 0u32;
        while piece < 3u32 && !found {
            let mut right = -bend;
            if piece == 1u32 {
                right = bend + 0.0;
            }
            if piece == 2u32 || right > half_chord {
                right = half_chord + 0.0;
            }
            if right < left {
                right = left + 0.0;
            }
            let right_sign = sign_of(torus_turning(&ray, right).value);
            to = right + 0.0;
            if left_sign != right_sign {
                to = torus_zero(&ray, left, right, right_sign, true);
            }
            if sign_of(-torus_function(&ray, to).value) != inside {
                found = true;
            } else {
                from = to + 0.0;
                left = right + 0.0;
                left_sign = right_sign;
            }
            piece += 1u32;
        }
        if !found && inside > 0.0 {
            // Past the last turning point. The ray leaves the ball outside.
            to = half_chord + 0.0;
            found = true;
        }
        if found {
            let u = torus_zero(&ray, from, to, inside, false);
            result = (u - start) / per_cm - offset;
        }
    }
    result
}

/// Smallest positive ray intersection with the general quadric
/// `a x² + b y² + c z² + d xy + e yz + f xz + g x + h y + j z + k = 0`.
/// `(px,py,pz)` is the ray origin (absolute coordinates), `(dx,dy,dz)`
/// the direction. Substituting `P + tD` yields `qa·t² + qb·t + qc = 0`.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn quadric_smallest_positive(
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
    g: f64,
    h: f64,
    j: f64,
    k: f64,
) -> f64 {
    let qa = a * dx * dx + b * dy * dy + c * dz * dz + d * dx * dy + e * dy * dz + f * dx * dz;
    let qb = 2.0 * (a * px * dx + b * py * dy + c * pz * dz)
        + d * (px * dy + py * dx)
        + e * (py * dz + pz * dy)
        + f * (px * dz + pz * dx)
        + g * dx
        + h * dy
        + j * dz;
    let qc = a * px * px
        + b * py * py
        + c * pz * pz
        + d * px * py
        + e * py * pz
        + f * px * pz
        + g * px
        + h * py
        + j * pz
        + k;
    quadratic_smallest_positive(qa, qb, qc)
}

/// Smallest positive ray intersection with an arbitrary-axis cone:
/// points where `|perp(p - apex)|² = tan2θ · ((p - apex)·axis)²`, on both
/// nappes (`sheet = 0`) or only where `sheet · (p - apex)·axis >= 0`
/// (`sheet = ±1`). `axis` must be a unit vector and `(dx,dy,dz)` a unit
/// direction. Port of `yamc_geo`'s cone distance, which documents the
/// method: the quadratic in `t` from the perpendicular parts as vectors,
/// and the nearest root on a nappe of the surface.
#[cube]
#[allow(clippy::too_many_arguments)]
pub fn cone_smallest_positive(
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    apx: f64,
    apy: f64,
    apz: f64,
    axx: f64,
    axy: f64,
    axz: f64,
    tan2: f64,
    sheet: f64,
) -> f64 {
    let vx = px - apx;
    let vy = py - apy;
    let vz = pz - apz;
    let s = vx * axx + vy * axy + vz * axz;
    let ds = dx * axx + dy * axy + dz * axz;
    let vpx = vx - s * axx;
    let vpy = vy - s * axy;
    let vpz = vz - s * axz;
    let dpx = dx - ds * axx;
    let dpy = dy - ds * axy;
    let dpz = dz - ds * axz;
    let qa = (dpx * dpx + dpy * dpy + dpz * dpz) - tan2 * ds * ds;
    let qb = 2.0 * ((vpx * dpx + vpy * dpy + vpz * dpz) - tan2 * s * ds);
    let qc = (vpx * vpx + vpy * vpy + vpz * vpz) - tan2 * s * s;
    let mut result = 1e30_f64;
    let mut abs_qa = qa;
    if abs_qa < 0.0 {
        abs_qa = -qa;
    }
    if abs_qa < 1e-30 {
        let mut abs_qb = qb;
        if abs_qb < 0.0 {
            abs_qb = -qb;
        }
        if abs_qb >= 1e-30 {
            let t = -qc / qb;
            if t > 1e-12 && sheet * (s + t * ds) >= 0.0 {
                result = t;
            }
        }
    } else {
        let disc = qb * qb - 4.0 * qa * qc;
        if disc >= 0.0 {
            let sqrt_disc = disc.sqrt();
            let two_a = 2.0 * qa;
            let t1 = (-qb - sqrt_disc) / two_a;
            let t2 = (-qb + sqrt_disc) / two_a;
            let mut lo = t1;
            let mut hi = t2;
            if t2 < t1 {
                lo = t2;
                hi = t1;
            }
            // The nearer root on a nappe wins; set the farther first.
            if hi > 1e-12 && sheet * (s + hi * ds) >= 0.0 {
                result = hi;
            }
            if lo > 1e-12 && sheet * (s + lo * ds) >= 0.0 {
                result = lo;
            }
        }
    }
    result
}

// ----------------------------- CPU mirrors -----------------------------

/// CPU mirror of [`quadratic_smallest_positive()`]. Same algorithm.
pub fn quadratic_smallest_positive_cpu(qa: f64, qb: f64, qc: f64) -> f64 {
    if qa.abs() < 1e-30 {
        if qb.abs() < 1e-30 {
            return MISS;
        }
        let t = -qc / qb;
        return if t > 1e-12 { t } else { MISS };
    }
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 {
        return MISS;
    }
    let sqrt_disc = disc.sqrt();
    let t1 = (-qb - sqrt_disc) / (2.0 * qa);
    let t2 = (-qb + sqrt_disc) / (2.0 * qa);
    let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
    if lo > 1e-12 {
        lo
    } else if hi > 1e-12 {
        hi
    } else {
        MISS
    }
}

/// `torus_smallest_positive()` on the CPU: `yamc_geo`'s own.
#[allow(clippy::too_many_arguments)]
pub fn torus_smallest_positive_cpu(
    t1: f64,
    t2: f64,
    ax: f64,
    dt1: f64,
    dt2: f64,
    dax: f64,
    a: f64,
    b: f64,
    c: f64,
    on_surface_offset: f64,
) -> f64 {
    let on_surface = (on_surface_offset >= 0.0).then_some(on_surface_offset);
    torus_distance(t1, t2, ax, dt1, dt2, dax, a, b, c, on_surface).unwrap_or(MISS)
}

/// CPU mirror of [`quadric_smallest_positive()`]. Same algorithm.
#[allow(clippy::too_many_arguments)]
pub fn quadric_smallest_positive_cpu(
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    a: f64,
    b: f64,
    c: f64,
    d: f64,
    e: f64,
    f: f64,
    g: f64,
    h: f64,
    j: f64,
    k: f64,
) -> f64 {
    let qa = a * dx * dx + b * dy * dy + c * dz * dz + d * dx * dy + e * dy * dz + f * dx * dz;
    let qb = 2.0 * (a * px * dx + b * py * dy + c * pz * dz)
        + d * (px * dy + py * dx)
        + e * (py * dz + pz * dy)
        + f * (px * dz + pz * dx)
        + g * dx
        + h * dy
        + j * dz;
    let qc = a * px * px
        + b * py * py
        + c * pz * pz
        + d * px * py
        + e * py * pz
        + f * px * pz
        + g * px
        + h * py
        + j * pz
        + k;
    quadratic_smallest_positive_cpu(qa, qb, qc)
}

/// CPU mirror of [`cone_smallest_positive()`]. Same algorithm.
#[allow(clippy::too_many_arguments)]
pub fn cone_smallest_positive_cpu(
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
    apx: f64,
    apy: f64,
    apz: f64,
    axx: f64,
    axy: f64,
    axz: f64,
    tan2: f64,
    sheet: f64,
) -> f64 {
    let vx = px - apx;
    let vy = py - apy;
    let vz = pz - apz;
    let s = vx * axx + vy * axy + vz * axz;
    let ds = dx * axx + dy * axy + dz * axz;
    let vpx = vx - s * axx;
    let vpy = vy - s * axy;
    let vpz = vz - s * axz;
    let dpx = dx - ds * axx;
    let dpy = dy - ds * axy;
    let dpz = dz - ds * axz;
    let qa = (dpx * dpx + dpy * dpy + dpz * dpz) - tan2 * ds * ds;
    let qb = 2.0 * ((vpx * dpx + vpy * dpy + vpz * dpz) - tan2 * s * ds);
    let qc = (vpx * vpx + vpy * vpy + vpz * vpz) - tan2 * s * s;
    let crosses = |t: f64| t > 1e-12 && sheet * (s + t * ds) >= 0.0;
    if qa.abs() < 1e-30 {
        if qb.abs() < 1e-30 {
            return MISS;
        }
        let t = -qc / qb;
        return if crosses(t) { t } else { MISS };
    }
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 {
        return MISS;
    }
    let sqrt_disc = disc.sqrt();
    let t1 = (-qb - sqrt_disc) / (2.0 * qa);
    let t2 = (-qb + sqrt_disc) / (2.0 * qa);
    let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
    if crosses(lo) {
        lo
    } else if crosses(hi) {
        hi
    } else {
        MISS
    }
}

/// Distance along a ray to surface `s`, or `MISS`. `on_surface` says that the
/// ray starts on it, having just crossed it.
#[allow(clippy::too_many_arguments)]
#[cube]
pub fn surface_distance(
    surface_types: &[u32],
    surface_params: &[f64],
    s: u32,
    on_surface: bool,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
) -> f64 {
    let surface_type = surface_types[s as usize];
    let base = s as usize * SURFACE_PARAM_STRIDE;
    let p0 = surface_params[base];
    let p1 = surface_params[base + 1];
    let p2 = surface_params[base + 2];
    let p3 = surface_params[base + 3];
    let p4 = surface_params[base + 4];
    let p5 = surface_params[base + 5];
    let p6 = surface_params[base + 6];
    let p7 = surface_params[base + 7];
    let p8 = surface_params[base + 8];
    let p9 = surface_params[base + 9];
    // A torus just crossed treats that crossing as exact.
    let mut torus_offset = p3 * 0.0 - 1.0; // runtime-typed -1 (see rt_zero)
    if on_surface {
        torus_offset = REGION_CROSS_EPS;
    }
    let mut hit = 1e30_f64;
    if surface_type == SURFACE_SPHERE {
        let qx = px - p0;
        let qy = py - p1;
        let qz = pz - p2;
        let b = 2.0 * (qx * dx + qy * dy + qz * dz);
        let cc = qx * qx + qy * qy + qz * qz - p3 * p3;
        let disc = b * b - 4.0 * cc;
        if disc >= 0.0 {
            let sqrt_disc = disc.sqrt();
            let t1 = (-b - sqrt_disc) * 0.5;
            let t2 = (-b + sqrt_disc) * 0.5;
            if t2 > 1e-12 {
                hit = t2;
            }
            if t1 > 1e-12 {
                hit = t1;
            }
        }
    }
    if surface_type == SURFACE_PLANE {
        // plane
        let n_dot_d = p0 * dx + p1 * dy + p2 * dz;
        if n_dot_d != 0.0 {
            let n_dot_p = p0 * px + p1 * py + p2 * pz;
            let t = (p3 - n_dot_p) / n_dot_d;
            // Skip surfaces we're sitting on (within 1e-12)
            // so a particle that just crossed the surface
            // doesn't immediately re-cross it.
            if t > 1e-12 {
                hit = t;
            }
        }
    }
    if surface_type == SURFACE_CYLINDER {
        // cylinder: p0..p2 origin, p3 radius, p4..p6 axis
        let qx = px - p0;
        let qy = py - p1;
        let qz = pz - p2;
        let q_dot_a = qx * p4 + qy * p5 + qz * p6;
        let mx = qx - q_dot_a * p4;
        let my = qy - q_dot_a * p5;
        let mz = qz - q_dot_a * p6;
        let d_dot_a = dx * p4 + dy * p5 + dz * p6;
        let dxp = dx - d_dot_a * p4;
        let dyp = dy - d_dot_a * p5;
        let dzp = dz - d_dot_a * p6;
        let a_q = dxp * dxp + dyp * dyp + dzp * dzp;
        let b_q = 2.0 * (dxp * mx + dyp * my + dzp * mz);
        let c_q = mx * mx + my * my + mz * mz - p3 * p3;
        if a_q > 0.0 {
            let disc = b_q * b_q - 4.0 * a_q * c_q;
            if disc >= 0.0 {
                let sqrt_disc = disc.sqrt();
                let inv_2a = 0.5 / a_q;
                let t1 = (-b_q - sqrt_disc) * inv_2a;
                let t2 = (-b_q + sqrt_disc) * inv_2a;
                if t2 > 1e-12 {
                    hit = t2;
                }
                if t1 > 1e-12 {
                    hit = t1;
                }
            }
        }
    }
    if surface_type == SURFACE_ZTORUS {
        // ZTorus: p0..p2 centre, p3 = a (major), p4 = b
        // (axial minor), p5 = c (radial minor). Axial coord
        // is z; transverse pair is (x, y).
        hit = torus_smallest_positive(
            px - p0,
            py - p1,
            pz - p2,
            dx,
            dy,
            dz,
            p3,
            p4,
            p5,
            torus_offset,
        );
    }
    if surface_type == SURFACE_XTORUS {
        // XTorus: axial coord is x; transverse pair is (y, z).
        hit = torus_smallest_positive(
            py - p1,
            pz - p2,
            px - p0,
            dy,
            dz,
            dx,
            p3,
            p4,
            p5,
            torus_offset,
        );
    }
    if surface_type == SURFACE_YTORUS {
        // YTorus: axial coord is y; transverse pair is (x, z).
        hit = torus_smallest_positive(
            px - p0,
            pz - p2,
            py - p1,
            dx,
            dz,
            dy,
            p3,
            p4,
            p5,
            torus_offset,
        );
    }
    if surface_type == SURFACE_QUADRIC {
        // Quadric: p0..p9 = a, b, c, d, e, f, g, h, j, k.
        hit = quadric_smallest_positive(
            px, py, pz, dx, dy, dz, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9,
        );
    }
    if surface_type == SURFACE_CONE {
        // Cone: p0..p2 apex, p3..p5 unit axis, p6 = tan²θ,
        // p7 = sheet (0 both nappes, ±1 one).
        hit = cone_smallest_positive(px, py, pz, dx, dy, dz, p0, p1, p2, p3, p4, p5, p6, p7);
    }
    hit
}

/// CPU twin of [`surface_distance()`].
#[allow(clippy::too_many_arguments)]
pub fn surface_distance_cpu(
    surface_types: &[u32],
    surface_params: &[f64],
    s: u32,
    on_surface: bool,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
) -> f64 {
    let surface_type = surface_types[s as usize];
    let base = s as usize * SURFACE_PARAM_STRIDE;
    let p0 = surface_params[base];
    let p1 = surface_params[base + 1];
    let p2 = surface_params[base + 2];
    let p3 = surface_params[base + 3];
    let p4 = surface_params[base + 4];
    let p5 = surface_params[base + 5];
    let p6 = surface_params[base + 6];
    let p7 = surface_params[base + 7];
    let p8 = surface_params[base + 8];
    let p9 = surface_params[base + 9];
    // A torus just crossed treats that crossing as exact.
    let torus_offset = if on_surface { REGION_CROSS_EPS } else { -1.0 };
    let mut hit = 1e30_f64;
    if surface_type == SURFACE_SPHERE {
        let qx = px - p0;
        let qy = py - p1;
        let qz = pz - p2;
        let b = 2.0 * (qx * dx + qy * dy + qz * dz);
        let cc = qx * qx + qy * qy + qz * qz - p3 * p3;
        let disc = b * b - 4.0 * cc;
        if disc >= 0.0 {
            let sqrt_disc = disc.sqrt();
            let t1 = (-b - sqrt_disc) * 0.5;
            let t2 = (-b + sqrt_disc) * 0.5;
            if t2 > 1e-12 {
                hit = t2;
            }
            if t1 > 1e-12 {
                hit = t1;
            }
        }
    }
    if surface_type == SURFACE_PLANE {
        // plane
        let n_dot_d = p0 * dx + p1 * dy + p2 * dz;
        if n_dot_d != 0.0 {
            let n_dot_p = p0 * px + p1 * py + p2 * pz;
            let t = (p3 - n_dot_p) / n_dot_d;
            // Skip surfaces we're sitting on (within 1e-12)
            // so a particle that just crossed the surface
            // doesn't immediately re-cross it.
            if t > 1e-12 {
                hit = t;
            }
        }
    }
    if surface_type == SURFACE_CYLINDER {
        // cylinder: p0..p2 origin, p3 radius, p4..p6 axis
        let qx = px - p0;
        let qy = py - p1;
        let qz = pz - p2;
        let q_dot_a = qx * p4 + qy * p5 + qz * p6;
        let mx = qx - q_dot_a * p4;
        let my = qy - q_dot_a * p5;
        let mz = qz - q_dot_a * p6;
        let d_dot_a = dx * p4 + dy * p5 + dz * p6;
        let dxp = dx - d_dot_a * p4;
        let dyp = dy - d_dot_a * p5;
        let dzp = dz - d_dot_a * p6;
        let a_q = dxp * dxp + dyp * dyp + dzp * dzp;
        let b_q = 2.0 * (dxp * mx + dyp * my + dzp * mz);
        let c_q = mx * mx + my * my + mz * mz - p3 * p3;
        if a_q > 0.0 {
            let disc = b_q * b_q - 4.0 * a_q * c_q;
            if disc >= 0.0 {
                let sqrt_disc = disc.sqrt();
                let inv_2a = 0.5 / a_q;
                let t1 = (-b_q - sqrt_disc) * inv_2a;
                let t2 = (-b_q + sqrt_disc) * inv_2a;
                if t2 > 1e-12 {
                    hit = t2;
                }
                if t1 > 1e-12 {
                    hit = t1;
                }
            }
        }
    }
    if surface_type == SURFACE_ZTORUS {
        // ZTorus: p0..p2 centre, p3 = a (major), p4 = b
        // (axial minor), p5 = c (radial minor). Axial coord
        // is z; transverse pair is (x, y).
        hit = torus_smallest_positive_cpu(
            px - p0,
            py - p1,
            pz - p2,
            dx,
            dy,
            dz,
            p3,
            p4,
            p5,
            torus_offset,
        );
    }
    if surface_type == SURFACE_XTORUS {
        // XTorus: axial coord is x; transverse pair is (y, z).
        hit = torus_smallest_positive_cpu(
            py - p1,
            pz - p2,
            px - p0,
            dy,
            dz,
            dx,
            p3,
            p4,
            p5,
            torus_offset,
        );
    }
    if surface_type == SURFACE_YTORUS {
        // YTorus: axial coord is y; transverse pair is (x, z).
        hit = torus_smallest_positive_cpu(
            px - p0,
            pz - p2,
            py - p1,
            dx,
            dz,
            dy,
            p3,
            p4,
            p5,
            torus_offset,
        );
    }
    if surface_type == SURFACE_QUADRIC {
        // Quadric: p0..p9 = a, b, c, d, e, f, g, h, j, k.
        hit = quadric_smallest_positive_cpu(
            px, py, pz, dx, dy, dz, p0, p1, p2, p3, p4, p5, p6, p7, p8, p9,
        );
    }
    if surface_type == SURFACE_CONE {
        // Cone: p0..p2 apex, p3..p5 unit axis, p6 = tan²θ,
        // p7 = sheet (0 both nappes, ±1 one).
        hit = cone_smallest_positive_cpu(px, py, pz, dx, dy, dz, p0, p1, p2, p3, p4, p5, p6, p7);
    }
    hit
}

/// The surface a ray reaches first.
#[derive(CubeType)]
pub struct NearestSurface {
    pub distance: f64,
    pub surface: u32,
}

/// The first of `cell`'s surfaces a ray reaches. `on_surface` is the one just
/// crossed, `u32::MAX` for none.
#[allow(clippy::too_many_arguments)]
#[cube]
pub(crate) fn nearest_surface(
    geometry: &Geometry,
    n_cells: u32,
    cell: u32,
    on_surface: u32,
    px: f64,
    py: f64,
    pz: f64,
    dx: f64,
    dy: f64,
    dz: f64,
) -> NearestSurface {
    let mut distance = 1e30_f64;
    let mut surface = 0u32;
    let header = n_cells + 1u32;
    let mut k = geometry.cell_surfaces[cell as usize];
    let end = geometry.cell_surfaces[(cell + 1u32) as usize];
    while k < end {
        let s = geometry.cell_surfaces[(header + k) as usize];
        let hit = surface_distance(
            &geometry.surface_types,
            &geometry.surface_params,
            s,
            on_surface == s,
            px,
            py,
            pz,
            dx,
            dy,
            dz,
        );
        if hit < distance {
            distance = hit;
            surface = s;
        }
        k += 1u32;
    }
    NearestSurface { distance, surface }
}

/// Test kernel: `torus_smallest_positive` per thread. `cases` is
/// stride-10 `[t1, t2, ax, dt1, dt2, dax, a, b, c, on_surface_offset]`.
#[cfg(test)]
#[cube(launch)]
fn torus_distance_kernel(cases: &[f64], out: &mut [f64]) {
    if ABSOLUTE_POS >= out.len() {
        terminate!();
    }
    let i = ABSOLUTE_POS * 10;
    out[ABSOLUTE_POS] = torus_smallest_positive(
        cases[i],
        cases[i + 1],
        cases[i + 2],
        cases[i + 3],
        cases[i + 4],
        cases[i + 5],
        cases[i + 6],
        cases[i + 7],
        cases[i + 8],
        cases[i + 9],
    );
}

/// Run `torus_smallest_positive()` on the GPU for the parity tests;
/// `cases` as in `torus_distance_kernel`.
#[cfg(test)]
pub fn run_torus_distance(ctx: &crate::GpuContext, cases: &[f64]) -> Vec<f64> {
    assert!(cases.len().is_multiple_of(10));
    let n = cases.len() / 10;
    let client = ctx.client();
    let cases_h = Buffer::of(&client, cases);
    let out_h = Buffer::uninit::<f64>(&client, n);
    const WG: u32 = 64;
    let groups = (n as u32).div_ceil(WG);
    torus_distance_kernel::launch(
        &client,
        CubeCount::Static(groups, 1, 1),
        CubeDim::new_1d(WG),
        cases_h.arg(),
        out_h.arg(),
    );
    out_h.read(&client)
}

// ----------------------------- Tests -----------------------------
//
// These validate the CPU mirrors against `yamc-geo`'s surface solvers
// (the oracle). The `#[cube]` twins are validated against these same
// CPU mirrors on real GPU hardware in `boundary_distance.rs`; here we
// pin the math itself, which runs on any host.

#[cfg(test)]
mod tests {
    use super::*;
    use yamc_geo::Surface;

    /// Deterministic direction fan over the unit sphere (same shape as
    /// the `yamc-geo` surface tests).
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

    /// Compare a helper distance (MISS-sentinel convention) to the
    /// `yamc-geo` oracle (`Option`), with a relative tolerance.
    fn agree(helper: f64, oracle: Option<f64>, rel_tol: f64, ctx: &str) {
        match oracle {
            Some(d) => {
                assert!(helper < MISS, "{ctx}: oracle hit at {d} but helper missed");
                let rel = (helper - d).abs() / d.abs().max(1.0);
                assert!(
                    rel < rel_tol,
                    "{ctx}: helper {helper} vs oracle {d} (rel {rel})"
                );
            }
            None => assert!(
                helper >= MISS,
                "{ctx}: oracle missed but helper hit at {helper}"
            ),
        }
    }

    #[test]
    fn quadric_matches_geo_oracle() {
        // A sphere, a plane, and a z-cylinder, each written as a general
        // quadric. The dedicated geo variants are oracle-tested against
        // each other in yamc-geo, so matching the Quadric variant pins
        // the kernel math.
        let cases: Vec<(Surface, [f64; 10])> = vec![
            // sphere r=3 at (1,-2,0.5): x²+y²+z² -2·1 x +4 y -1 z + (1+4+0.25-9)
            (
                Surface::new_quadric(
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    -2.0,
                    4.0,
                    -1.0,
                    1.0 + 4.0 + 0.25 - 9.0,
                    None,
                    None,
                ),
                [
                    1.0,
                    1.0,
                    1.0,
                    0.0,
                    0.0,
                    0.0,
                    -2.0,
                    4.0,
                    -1.0,
                    1.0 + 4.0 + 0.25 - 9.0,
                ],
            ),
            // plane 2x+3y-z-4=0
            (
                Surface::new_quadric(
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, -1.0, -4.0, None, None,
                ),
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 3.0, -1.0, -4.0],
            ),
            // z-cylinder x²+y²-4=0
            (
                Surface::new_quadric(
                    1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0, None, None,
                ),
                [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -4.0],
            ),
        ];
        let points = [[0.0, 0.0, 0.0], [5.0, 5.0, 5.0], [-3.0, 1.0, 2.0]];
        for (geo, q) in &cases {
            for p in points {
                for d in direction_fan() {
                    let oracle = geo.distance_to_surface(p, d);
                    let helper = quadric_smallest_positive_cpu(
                        p[0], p[1], p[2], d[0], d[1], d[2], q[0], q[1], q[2], q[3], q[4], q[5],
                        q[6], q[7], q[8], q[9],
                    );
                    agree(helper, oracle, 1e-9, &format!("quadric p={p:?} d={d:?}"));
                }
            }
        }
    }

    #[test]
    fn cone_matches_geo_oracle() {
        // Arbitrary-axis cone and the three axis-aligned constructors, on
        // both nappes and on each one alone. The helper does the geo
        // solver's arithmetic in the same order, so it agrees bit for bit.
        use yamc_geo::{ConeSheet, SurfaceKind};
        let apex = [0.5, -1.0, 2.0];
        let tan2 = 0.25;
        let inv = 1.0 / 3.0_f64.sqrt();
        let mut cases = vec![
            Surface::z_cone(apex[0], apex[1], apex[2], tan2, None, None),
            Surface::x_cone(apex[0], apex[1], apex[2], tan2, None, None),
            Surface::y_cone(apex[0], apex[1], apex[2], tan2, None, None),
        ];
        for sheet in [ConeSheet::Both, ConeSheet::Positive, ConeSheet::Negative] {
            cases.push(Surface::new_cone(
                apex,
                [inv, inv, inv],
                tan2,
                sheet,
                None,
                None,
            ));
            cases.push(Surface::new_cone(
                apex,
                [0.0, 0.0, -1.0],
                tan2,
                sheet,
                None,
                None,
            ));
        }
        let points = [[0.0, 0.0, 0.0], [3.0, 2.0, -4.0], [0.6, -1.0, 2.1]];
        for geo in &cases {
            let SurfaceKind::Cone {
                apex,
                axis,
                tan2_theta,
                sheet,
            } = geo.kind
            else {
                unreachable!()
            };
            let sign = match sheet {
                ConeSheet::Both => 0.0,
                ConeSheet::Positive => 1.0,
                ConeSheet::Negative => -1.0,
            };
            for p in points {
                for d in direction_fan() {
                    let oracle = geo.distance_to_surface(p, d);
                    let helper = cone_smallest_positive_cpu(
                        p[0], p[1], p[2], d[0], d[1], d[2], apex[0], apex[1], apex[2], axis[0],
                        axis[1], axis[2], tan2_theta, sign,
                    );
                    assert_eq!(
                        helper.to_bits(),
                        oracle.unwrap_or(MISS).to_bits(),
                        "cone {sheet:?} p={p:?} d={d:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn torus_matches_geo_oracle() {
        // Elliptical tori about each axis, centred off the origin.
        let (x0, y0, z0, a, b, c) = (1.0, 2.0, 3.0, 3.0, 0.5, 0.8);
        let zt = Surface::new_ztorus(x0, y0, z0, a, b, c, None, None);
        let xt = Surface::new_xtorus(x0, y0, z0, a, b, c, None, None);
        let yt = Surface::new_ytorus(x0, y0, z0, a, b, c, None, None);
        let points = [[5.0, 2.0, 3.0], [1.0, 2.0, 3.0], [-4.0, 5.0, 1.0]];
        for p in points {
            for d in direction_fan() {
                let (px, py, pz) = (p[0], p[1], p[2]);
                let (dx, dy, dz) = (d[0], d[1], d[2]);
                // ZTorus: axial = z, transverse = (x, y).
                let z_helper = torus_smallest_positive_cpu(
                    px - x0,
                    py - y0,
                    pz - z0,
                    dx,
                    dy,
                    dz,
                    a,
                    b,
                    c,
                    -1.0,
                );
                agree(z_helper, zt.distance_to_surface(p, d), 1e-7, "ztorus");
                // XTorus: axial = x, transverse = (y, z).
                let x_helper = torus_smallest_positive_cpu(
                    py - y0,
                    pz - z0,
                    px - x0,
                    dy,
                    dz,
                    dx,
                    a,
                    b,
                    c,
                    -1.0,
                );
                agree(x_helper, xt.distance_to_surface(p, d), 1e-7, "xtorus");
                // YTorus: axial = y, transverse = (x, z).
                let y_helper = torus_smallest_positive_cpu(
                    px - x0,
                    pz - z0,
                    py - y0,
                    dx,
                    dz,
                    dy,
                    a,
                    b,
                    c,
                    -1.0,
                );
                agree(y_helper, yt.distance_to_surface(p, d), 1e-7, "ytorus");
            }
        }
    }

    /// The degenerate-linear branch of the shared quadratic: a quadric
    /// with no quadratic terms (a plane) must hit at the linear root.
    #[test]
    fn quadratic_linear_branch() {
        // 2t + (-4) = 0 -> t = 2.
        assert!((quadratic_smallest_positive_cpu(0.0, 2.0, -4.0) - 2.0).abs() < 1e-12);
        // Linear root behind the particle -> miss.
        assert!(quadratic_smallest_positive_cpu(0.0, 2.0, 4.0) >= MISS);
        // No solution at all (qa = qb = 0) -> miss.
        assert!(quadratic_smallest_positive_cpu(0.0, 0.0, 1.0) >= MISS);
    }

    /// Torus test cases in axis-frame coordinates, stride 10 as the
    /// test kernel takes them, from points on circular and elliptical
    /// tori (unit-sized and at the 907 cm blanket scale) along a
    /// direction fan and a fan perpendicular to the axis: flagged exactly on
    /// the surface,
    /// flagged after the 1e-8 cm crossing nudge, and unflagged from
    /// off-surface points.
    fn torus_cases() -> Vec<[f64; 10]> {
        let mut cases = Vec::new();
        for (a, b, c) in [
            (3.0, 1.0, 1.0),
            (3.0, 0.5, 0.8),
            (907.2, 467.7, 467.7),
            (907.2, 750.0, 467.7),
            (1.0, 1.5, 1.5),
        ] {
            for i in 0..6 {
                let theta = std::f64::consts::TAU * (i as f64 + 0.3) / 6.0;
                let phi = 0.4 + 1.1 * i as f64;
                let rho = a + c * theta.cos();
                if rho < 0.0 {
                    continue; // Not on the torus, which has rho >= 0.
                }
                let p = [rho * phi.cos(), rho * phi.sin(), b * theta.sin()];
                let perpendicular = (0..24).map(|j| {
                    let psi = std::f64::consts::TAU * (j as f64 + 0.21) / 24.0;
                    [psi.cos(), psi.sin(), 0.0]
                });
                for d in direction_fan().into_iter().chain(perpendicular) {
                    cases.push([p[0], p[1], p[2], d[0], d[1], d[2], a, b, c, 0.0]);
                    let q = [p[0] + 1e-8 * d[0], p[1] + 1e-8 * d[1], p[2] + 1e-8 * d[2]];
                    cases.push([q[0], q[1], q[2], d[0], d[1], d[2], a, b, c, 1e-8]);
                    let o = [0.5 * p[0], 0.7 * p[1], 1.3 * p[2]];
                    cases.push([o[0], o[1], o[2], d[0], d[1], d[2], a, b, c, -1.0]);
                }
            }
        }
        cases
    }

    /// The CPU twin agrees with the `yamc-geo` torus distance, on and
    /// off the surface, for all three axes (the twin is called with the
    /// axis permutation each dispatch site applies).
    #[test]
    fn torus_on_surface_matches_geo_oracle() {
        for case in torus_cases() {
            let [p0, p1, p2, d0, d1, d2, a, b, c, off] = case;
            let on = (off >= 0.0).then_some(off);
            let twin = torus_smallest_positive_cpu(p0, p1, p2, d0, d1, d2, a, b, c, off);
            let ctx = format!("{case:?}");
            let zt = Surface::new_ztorus(0.0, 0.0, 0.0, a, b, c, None, None);
            agree(
                twin,
                zt.distance_to_surface_on([p0, p1, p2], [d0, d1, d2], on),
                1e-9,
                &ctx,
            );
            let xt = Surface::new_xtorus(0.0, 0.0, 0.0, a, b, c, None, None);
            let x = xt.distance_to_surface_on([p2, p0, p1], [d2, d0, d1], on);
            agree(twin, x, 1e-9, &ctx);
            let yt = Surface::new_ytorus(0.0, 0.0, 0.0, a, b, c, None, None);
            let y = yt.distance_to_surface_on([p0, p2, p1], [d0, d2, d1], on);
            agree(twin, y, 1e-9, &ctx);
        }
    }

    /// GPU twin parity for the torus: the kernel matches its CPU twin
    /// on every case, to round-off.
    #[test]
    fn gpu_torus_matches_cpu_twin() {
        let ctx = match crate::GpuContext::new() {
            Ok(c) => c,
            Err(crate::GpuInitError::NoF64Adapter) => {
                println!("no Vulkan f64 adapter -- skipping");
                return;
            }
        };
        let cases = torus_cases();
        let flat: Vec<f64> = cases.iter().flatten().copied().collect();
        let gpu = run_torus_distance(&ctx, &flat);
        for (case, g) in cases.iter().zip(&gpu) {
            let [p0, p1, p2, d0, d1, d2, a, b, c, off] = *case;
            let cpu = torus_smallest_positive_cpu(p0, p1, p2, d0, d1, d2, a, b, c, off);
            let same = *g == cpu || (g - cpu).abs() <= 1e-12 * cpu.abs().max(1.0);
            assert!(same, "{case:?}: gpu {g} cpu {cpu}");
        }
    }
}
