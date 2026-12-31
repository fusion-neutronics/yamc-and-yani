//! Low-level intersection routines: Moller-Trumbore ray-triangle,
//! tet containment, and vector math helpers.

use crate::mesh::topology::TET_FACE_VERTICES;

/// Near-coplanar tolerance for Plucker/barycentric tests.
/// 20 * f64::EPSILON ~ 4.44e-15  (from XDG constants.h)
#[cfg(any(test, not(feature = "simd")))]
pub const PLUCKER_ZERO_TOL: f64 = 20.0 * f64::EPSILON;

/// Nudge distance for stepping past a surface after crossing.
pub const SURFACE_BUMP: f64 = 1e-10;

/// Minimum positive ray parameter to accept (avoids self-intersection).
pub const RAY_MIN_T: f64 = 1e-10;

// ---------------------------------------------------------------------------
// Vector helpers
// ---------------------------------------------------------------------------

#[inline]
pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn scale(v: [f64; 3], s: f64) -> [f64; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}

#[inline]
pub fn length(v: [f64; 3]) -> f64 {
    dot(v, v).sqrt()
}

#[inline]
pub fn normalize(v: [f64; 3]) -> [f64; 3] {
    let len = length(v);
    if len < 1e-30 {
        return [0.0, 0.0, 0.0];
    }
    scale(v, 1.0 / len)
}

/// Distance between two points.
#[inline]
pub fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    length(sub(a, b))
}

// ---------------------------------------------------------------------------
// Moller-Trumbore ray-triangle intersection
// ---------------------------------------------------------------------------

/// Moller-Trumbore ray-triangle intersection.
///
/// Returns `Some(t)` where `t > RAY_MIN_T` is the distance along the ray,
/// or `None` if no hit.
///
/// The hit point is `origin + t * direction`.
///
/// When the `simd` feature is enabled, this delegates to a runtime-dispatched
/// version compiled with the best available ISA extensions (AVX2+FMA, SSE4.1).
#[cfg(feature = "simd")]
#[inline]
pub fn ray_triangle_intersect(
    origin: [f64; 3],
    direction: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> Option<f64> {
    crate::accel::simd::ray_triangle_intersect(origin, direction, v0, v1, v2)
}

/// Moller-Trumbore ray-triangle intersection (scalar fallback).
#[cfg(not(feature = "simd"))]
#[inline]
pub fn ray_triangle_intersect(
    origin: [f64; 3],
    direction: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> Option<f64> {
    let edge1 = sub(v1, v0);
    let edge2 = sub(v2, v0);
    let h = cross(direction, edge2);
    let a = dot(edge1, h);

    if a.abs() < PLUCKER_ZERO_TOL {
        return None; // Ray parallel to triangle
    }

    let f = 1.0 / a;
    let s = sub(origin, v0);
    let u = f * dot(s, h);
    if !(0.0..=1.0).contains(&u) {
        return None;
    }

    let q = cross(s, edge1);
    let v = f * dot(direction, q);
    if v < 0.0 || u + v > 1.0 {
        return None;
    }

    let t = f * dot(edge2, q);
    if t > RAY_MIN_T {
        Some(t)
    } else {
        None
    }
}

/// What one triangle adds to a crossing count (see [`ray_triangle_parity`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum ParityHit {
    /// The ray does not cross the triangle beyond the least distance asked.
    Miss,
    /// The ray crosses the triangle's interior this far along.
    Cross(f64),
    /// The ray meets the triangle within round-off of an edge or vertex, or
    /// grazes its plane, so whether it crosses the surface there, and how
    /// often, cannot be told.
    Ambiguous,
}

/// Bound on the round-off of the barycentric numerators in
/// [`ray_triangle_parity`], per unit of `(|s| + e) * e`, where `s` is the
/// origin relative to `v0`, `e = |edge1| + |edge2|`, and `|v|` is the largest
/// of a vector's components in size. The worst seen over 2e5 random rays aimed
/// at an edge, against exact rational arithmetic from the true vertices, was
/// 1.2 eps.
const PARITY_EDGE_TOL: f64 = 64.0 * f64::EPSILON;

/// Squared cosine between a ray and a triangle's normal below which the ray
/// grazes the triangle.
const PARITY_GRAZING_SQ: f64 = 1e-10;

#[inline]
fn max_abs(v: [f64; 3]) -> f64 {
    v[0].abs().max(v[1].abs()).max(v[2].abs())
}

/// Moller-Trumbore for counting crossings: the triangle `v0`, `v0 + edge1`,
/// `v0 + edge2` against the ray from `origin` along the unit `direction`,
/// where only a crossing farther along than `min_t` counts.
///
/// Triangles that share an edge or vertex each decide alone whether a ray
/// through it meets them. Round-off can have none of them say so, and the
/// ray slips through the surface; a ray that only touches the surface there,
/// at a fold, meets it once. So a ray within round-off of an edge is
/// [`ParityHit::Ambiguous`], as one grazing the triangle is. The round-off
/// bound grows with the distance from the origin to the triangle and with
/// the triangle's size, and does not depend on where the mesh sits.
#[inline]
pub(crate) fn ray_triangle_parity(
    origin: [f64; 3],
    direction: [f64; 3],
    v0: [f64; 3],
    edge1: [f64; 3],
    edge2: [f64; 3],
    min_t: f64,
) -> ParityHit {
    let h = cross(direction, edge2);
    let a = dot(edge1, h);
    let s = sub(origin, v0);
    let e = max_abs(edge1) + max_abs(edge2);
    let tol = PARITY_EDGE_TOL * (max_abs(s) + e) * e;
    // The barycentric coordinates u, v and w = 1 - u - v of where the ray
    // meets the triangle's plane, times |a|. Next to a vertex, where u or v
    // is close to 1, w keeps only the round-off of the others.
    let (area, sign) = if a < 0.0 { (-a, -1.0) } else { (a, 1.0) };
    let nu = sign * dot(s, h);
    // u alone rules out most triangles: beyond area + 2 tol, v + w is below
    // -2 tol, so one of them is below -tol.
    if nu < -tol || nu > area + 2.0 * tol {
        return ParityHit::Miss;
    }
    let q = cross(s, edge1);
    let nv = sign * dot(direction, q);
    let nw = area - nu - nv;
    if nv < -tol || nw < -tol {
        return ParityHit::Miss;
    }
    // Not a number when the ray lies in the triangle's plane.
    let t = dot(edge2, q) / a;
    if t.is_nan() || t <= min_t {
        return ParityHit::Miss;
    }
    let n = cross(edge1, edge2);
    if a * a < PARITY_GRAZING_SQ * dot(n, n) || nu <= tol || nv <= tol || nw <= tol {
        return ParityHit::Ambiguous;
    }
    ParityHit::Cross(t)
}

/// Compute the outward face normal of a triangle (not normalized to unit length).
#[inline]
pub fn triangle_normal_unnormalized(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> [f64; 3] {
    cross(sub(v1, v0), sub(v2, v0))
}

/// Compute the unit face normal of a triangle.
#[inline]
pub fn triangle_normal(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> [f64; 3] {
    normalize(triangle_normal_unnormalized(v0, v1, v2))
}

// ---------------------------------------------------------------------------
// Tetrahedron containment
// ---------------------------------------------------------------------------

/// Whether a point is in a positively oriented tetrahedron, its boundary
/// included.
///
/// It is when no face has it on the outer side. The volume it spans with a face
/// says so by its sign, which is exact here (J. R. Shewchuk, *Discrete Comput.
/// Geom.* 18 (1997) 305): the tetrahedra that share a face, an edge or a vertex
/// never contradict each other, a point of the mesh is in at least one of them,
/// and there is no tolerance to choose. The four volumes add up to the
/// tetrahedron's own, so they are all zero only when it has none, and a flat
/// tetrahedron contains nothing.
#[inline]
pub fn point_in_tet(point: [f64; 3], vertices: [[f64; 3]; 4]) -> bool {
    let [a, b, c, d] = vertices.map(|v| sub(v, point));
    let (ab, cd) = (cross(a, b), cross(c, d));
    // Six times each volume, for the faces opposite vertices 0 to 3.
    let volumes = [dot(b, cd), -dot(a, cd), dot(d, ab), -dot(c, ab)];

    // Shewchuk bounds the round-off of each by 7 half-ulps of its terms summed
    // without their signs: six products of three coordinates. Plain
    // comparisons, not `f64::max` and an early return: which way they go is
    // as good as random, so branches here cost more than the arithmetic.
    let greater = |x: f64, y: f64| if x > y { x } else { y };
    let largest = [a, b, c, d]
        .as_flattened()
        .iter()
        .fold(0.0, |most, x| greater(x.abs(), most));
    let round_off = 24.0 * f64::EPSILON * largest * largest * largest;
    let least = -volumes.iter().fold(f64::MIN, |most, v| greater(-v, most));
    least > round_off || (least >= -round_off && on_inner_sides(point, vertices))
}

/// [`point_in_tet`] in exact arithmetic, for a point within round-off of a
/// face's plane.
#[cold]
fn on_inner_sides(point: [f64; 3], vertices: [[f64; 3]; 4]) -> bool {
    let coord = |[x, y, z]: [f64; 3]| robust::Coord3D { x, y, z };
    let volumes = TET_FACE_VERTICES.map(|face| {
        let [a, b, c] = face.map(|v| coord(vertices[v]));
        robust::orient3d(a, b, c, coord(point))
    });
    volumes.iter().all(|&v| v >= 0.0) && volumes.iter().any(|&v| v > 0.0)
}

/// Ray-segment vs AABB slab test over `t` in `[0, t_max]`.
/// `bb` is `[xmin, ymin, zmin, xmax, ymax, zmax]`.
pub fn segment_hits_aabb(origin: [f64; 3], direction: [f64; 3], t_max: f64, bb: &[f64; 6]) -> bool {
    let mut t0 = 0.0_f64;
    let mut t1 = t_max;
    for i in 0..3 {
        if direction[i].abs() < 1e-300 {
            if origin[i] < bb[i] || origin[i] > bb[i + 3] {
                return false;
            }
            continue;
        }
        let inv = 1.0 / direction[i];
        let mut a = (bb[i] - origin[i]) * inv;
        let mut b = (bb[i + 3] - origin[i]) * inv;
        if a > b {
            std::mem::swap(&mut a, &mut b);
        }
        t0 = t0.max(a);
        t1 = t1.min(b);
        if t0 > t1 {
            return false;
        }
    }
    true
}

/// Signed volume contribution of a triangle for the divergence theorem.
/// `v0 . ((v1 - v0) × (v2 - v0))`
#[inline]
pub fn triangle_volume_contribution(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3]) -> f64 {
    dot(v0, cross(sub(v1, v0), sub(v2, v0)))
}

/// Tetrahedron volume: |det([v1-v0, v2-v0, v3-v0])| / 6.0
#[inline]
pub fn tet_volume(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> f64 {
    signed_tet_volume(v0, v1, v2, v3).abs()
}

/// Signed tetrahedron volume: det([v1-v0, v2-v0, v3-v0]) / 6.0.
///
/// Positive when the vertices are in right-handed (positive) order, which is
/// the orientation [`crate::mesh::topology::TET_FACE_VERTICES`] assumes when
/// it produces outward-pointing face normals.
#[inline]
pub fn signed_tet_volume(v0: [f64; 3], v1: [f64; 3], v2: [f64; 3], v3: [f64; 3]) -> f64 {
    let e0 = sub(v1, v0);
    let e1 = sub(v2, v0);
    let e2 = sub(v3, v0);
    dot(e0, cross(e1, e2)) / 6.0
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ray_triangle_hit() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [1.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0];
        let origin = [0.25, 0.25, -1.0];
        let direction = [0.0, 0.0, 1.0];
        let t = ray_triangle_intersect(origin, direction, v0, v1, v2);
        assert!(t.is_some());
        assert!((t.unwrap() - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_ray_triangle_miss() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [1.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0];
        // Ray misses triangle
        let t = ray_triangle_intersect([2.0, 2.0, -1.0], [0.0, 0.0, 1.0], v0, v1, v2);
        assert!(t.is_none());
    }

    #[test]
    fn a_tet_contains_its_inside_and_its_boundary() {
        let tet = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        for inside in [[0.1; 3], [0.25; 3], [0.33; 3], [0.0; 3], [0.5, 0.5, 0.0]] {
            assert!(point_in_tet(inside, tet), "{inside:?}");
        }
        for outside in [[0.5; 3], [1.0; 3], [-0.1, 0.0, 0.0], [-1e-300, 0.1, 0.1]] {
            assert!(!point_in_tet(outside, tet), "{outside:?}");
        }
        // Flat, so its own vertices are not in it either.
        let flat = [tet[0], tet[1], tet[2], [0.3, 0.3, 0.0]];
        assert!(!point_in_tet([0.2, 0.2, 0.0], flat));
        assert!(!point_in_tet(tet[0], flat));
    }

    #[test]
    fn tets_that_share_a_face_leave_no_gap_and_no_overlap() {
        // A tet far from the origin is cut into four by a point inside it. No
        // coordinate of the points on the cuts is exact, so round-off decides
        // the side for a test that is not itself exact.
        let mut state = 3_u64;
        let mut random = || {
            state = state.wrapping_mul(0x5851_F42D_4C95_7F2D).wrapping_add(11);
            (state >> 11) as f64 / (1_u64 << 53) as f64
        };
        let corners = [
            [901.1, -350.7, 77.3],
            [902.3, -350.9, 77.1],
            [901.4, -349.2, 77.9],
            [901.2, -350.1, 79.0],
        ];
        let between = |a: [f64; 3], b: [f64; 3], t: f64| add(scale(a, 1.0 - t), scale(b, t));
        let middle = between(
            between(corners[0], corners[1], 0.4),
            between(corners[2], corners[3], 0.7),
            0.3,
        );
        let parts: [_; 4] = std::array::from_fn(|i| {
            let mut part = corners;
            part[i] = middle;
            part
        });
        for _ in 0..20_000 {
            // On the face that parts 0 and 1 share.
            let edge = between(corners[2], corners[3], random());
            let point = between(middle, edge, 0.999 * random());
            assert!(parts.iter().any(|&p| point_in_tet(point, p)), "{point:?}");
            // The quick answer is the exact one, on the face and just off it.
            for off in [0.0, 1e-13, -1e-13, 1e-12, -1e-12, 1e-6] {
                let near = add(point, [off, -off, off]);
                for part in parts {
                    assert_eq!(point_in_tet(near, part), on_inner_sides(near, part));
                }
            }
            // In both only when it is on the face to the last bit.
            if point_in_tet(point, parts[0]) && point_in_tet(point, parts[1]) {
                let [a, b, c, d] = [middle, corners[2], corners[3], point]
                    .map(|[x, y, z]| robust::Coord3D { x, y, z });
                assert_eq!(robust::orient3d(a, b, c, d), 0.0, "{point:?}");
            }
        }
    }

    #[test]
    fn test_tet_volume() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [1.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0];
        let v3 = [0.0, 0.0, 1.0];
        let vol = tet_volume(v0, v1, v2, v3);
        assert!((vol - 1.0 / 6.0).abs() < 1e-10);
    }
}
