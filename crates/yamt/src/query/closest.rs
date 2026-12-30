//! Closest point on a triangle.
//!
//! The closest point is the foot of the perpendicular from the query point to
//! the triangle's plane when that foot is inside the triangle, and otherwise
//! lies on an edge the foot is outside of.

use crate::query::intersect::{add, cross, dot, length, scale, sub};

/// Find the closest point on a triangle (v0, v1, v2) to a query point.
///
/// Returns `(closest_point, distance)`. A triangle with no area is treated as
/// its edges.
pub fn closest_point_on_triangle(
    point: [f64; 3],
    v0: [f64; 3],
    v1: [f64; 3],
    v2: [f64; 3],
) -> ([f64; 3], f64) {
    let normal = cross(sub(v1, v0), sub(v2, v0));
    let has_area = dot(normal, normal) > 0.0;

    // Each edge, and the area the foot spans with it, signed so that it is
    // negative when the foot is outside that edge. The area across from a
    // corner is that corner's barycentric weight, times a common factor.
    let edges = [(v1, v2), (v2, v0), (v0, v1)];
    let weights = edges.map(|(from, to)| dot(cross(sub(to, from), sub(point, from)), normal));

    if has_area && weights.iter().all(|&w| w >= 0.0) {
        let total = weights[0] + weights[1] + weights[2];
        // A mean of the corners, so it stays on the triangle under round-off.
        let foot = scale(
            add(
                add(scale(v0, weights[0]), scale(v1, weights[1])),
                scale(v2, weights[2]),
            ),
            1.0 / total,
        );
        return (foot, length(sub(foot, point)));
    }

    let mut closest = (v0, f64::INFINITY);
    for ((from, to), weight) in edges.into_iter().zip(weights) {
        if has_area && weight >= 0.0 {
            continue;
        }
        let candidate = closest_point_on_segment(point, from, to);
        let distance = length(sub(candidate, point));
        if distance < closest.1 {
            closest = (candidate, distance);
        }
    }
    closest
}

/// The closest point to `point` on the segment from `from` to `to`, which may
/// have no length.
fn closest_point_on_segment(point: [f64; 3], from: [f64; 3], to: [f64; 3]) -> [f64; 3] {
    let along = sub(to, from);
    let length_squared = dot(along, along);
    if length_squared == 0.0 {
        return from;
    }
    let fraction = dot(sub(point, from), along) / length_squared;
    add(from, scale(along, fraction.clamp(0.0, 1.0)))
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_closest_point_interior() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [1.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0];
        // Point directly above triangle interior
        let (cp, dist) = closest_point_on_triangle([0.25, 0.25, 1.0], v0, v1, v2);
        assert!((cp[0] - 0.25).abs() < 1e-10);
        assert!((cp[1] - 0.25).abs() < 1e-10);
        assert!((cp[2] - 0.0).abs() < 1e-10);
        assert!((dist - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_closest_point_vertex() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [1.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0];
        // Point closest to v0
        let (cp, _dist) = closest_point_on_triangle([-1.0, -1.0, 0.0], v0, v1, v2);
        assert!((cp[0] - 0.0).abs() < 1e-10);
        assert!((cp[1] - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_closest_point_edge() {
        let v0 = [0.0, 0.0, 0.0];
        let v1 = [1.0, 0.0, 0.0];
        let v2 = [0.0, 1.0, 0.0];
        // Point below edge v0-v1
        let (cp, _dist) = closest_point_on_triangle([0.5, -1.0, 0.0], v0, v1, v2);
        assert!((cp[0] - 0.5).abs() < 1e-10);
        assert!((cp[1] - 0.0).abs() < 1e-10);
    }

    /// Uniform numbers in [-1, 1) from a fixed seed.
    fn uniform(seed: u64) -> impl FnMut() -> f64 {
        let mut state = seed;
        move || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
        }
    }

    /// A point `q` of a convex shape is the closest to `p` exactly when no
    /// corner of the shape is on `p`'s side of the plane through `q` across
    /// `p - q`. That says nothing about how `q` was found.
    #[test]
    fn no_corner_is_nearer_than_the_closest_point() {
        let mut next = uniform(1);
        for i in 0..200_000 {
            let mut corner = || [next(), next(), next()];
            let (v0, v1) = (corner(), corner());
            // Every other triangle is a sliver, down to a width of 1e-9.
            let v2 = if i % 2 == 0 {
                corner()
            } else {
                let width = 10f64.powi(-(i % 10));
                add(add(scale(v0, 0.3), scale(v1, 0.7)), scale(corner(), width))
            };
            let point = scale(corner(), 2.0);
            let (q, distance) = closest_point_on_triangle(point, v0, v1, v2);
            let away = sub(point, q);
            assert!((distance - length(away)).abs() < 1e-14);
            for v in [v0, v1, v2] {
                let beyond = dot(away, sub(v, q));
                assert!(beyond < 1e-12, "{point:?} {v0:?} {v1:?} {v2:?}: {beyond:e}");
            }
        }
    }

    #[test]
    fn a_triangle_without_area_is_its_edges() {
        let line = [[0.0; 3], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]];
        for [a, b, c] in [[0, 1, 2], [1, 2, 0], [2, 1, 0]] {
            let on_line = |p| closest_point_on_triangle(p, line[a], line[b], line[c]);
            assert_eq!(on_line([2.0, 2.0, 0.0]), ([2.0, 0.0, 0.0], 2.0));
            assert_eq!(on_line([5.0, 0.0, 0.0]), ([3.0, 0.0, 0.0], 2.0));
        }
        let spot = [1.0, 1.0, 1.0];
        assert_eq!(
            closest_point_on_triangle([1.0, 1.0, 4.0], spot, spot, spot),
            (spot, 3.0)
        );
    }
}
