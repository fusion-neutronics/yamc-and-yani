//! Cone ray-intersection and signed evaluation, on both nappes or one.
//!
//! Both work with the parts of `p - apex` and of the direction that are
//! perpendicular to the axis, as vectors, rather than as `|v|^2 - s^2`: that
//! difference cancels catastrophically when the apex is far from the point,
//! as it is for a [`super::ConicalFrustum`] whose radii nearly agree.

use super::ConeSheet;

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// `v` without its component along the unit `axis`, given `s = v . axis`.
fn perpendicular(v: [f64; 3], s: f64, axis: [f64; 3]) -> [f64; 3] {
    [v[0] - s * axis[0], v[1] - s * axis[1], v[2] - s * axis[2]]
}

/// Whether the point at axial coordinate `s` (from the apex) is on a nappe
/// of the surface. The apex itself is on both.
fn on_sheet(s: f64, sheet: ConeSheet) -> bool {
    match sheet {
        ConeSheet::Both => true,
        ConeSheet::Positive => s >= 0.0,
        ConeSheet::Negative => s <= 0.0,
    }
}

pub(super) fn distance(
    point: [f64; 3],
    direction: [f64; 3],
    apex: [f64; 3],
    axis: [f64; 3],
    tan2_theta: f64,
    sheet: ConeSheet,
) -> Option<f64> {
    // Substituting P + tD into |perp|^2 = tan2 * s^2 gives a quadratic in t.
    // A crossing counts only on a nappe of the surface: a one-sheet cone
    // skips the double cone's roots on the other nappe.
    let v = [point[0] - apex[0], point[1] - apex[1], point[2] - apex[2]];
    let s = dot(v, axis);
    let ds = dot(direction, axis);
    let vp = perpendicular(v, s, axis);
    let dp = perpendicular(direction, ds, axis);
    let qa = dot(dp, dp) - tan2_theta * ds * ds;
    let qb = 2.0 * (dot(vp, dp) - tan2_theta * s * ds);
    let qc = dot(vp, vp) - tan2_theta * s * s;
    let crosses = |t: f64| t > 1e-12 && on_sheet(s + t * ds, sheet);
    if qa.abs() < 1e-30 {
        if qb.abs() < 1e-30 {
            return None;
        }
        let t = -qc / qb;
        return crosses(t).then_some(t);
    }
    let disc = qb * qb - 4.0 * qa * qc;
    if disc < 0.0 {
        return None;
    }
    let sqrt_disc = disc.sqrt();
    let t1 = (-qb - sqrt_disc) / (2.0 * qa);
    let t2 = (-qb + sqrt_disc) / (2.0 * qa);
    let (lo, hi) = if t1 <= t2 { (t1, t2) } else { (t2, t1) };
    if crosses(lo) {
        Some(lo)
    } else if crosses(hi) {
        Some(hi)
    } else {
        None
    }
}

/// `|perp|^2 - tan2 * s * w`, with `w = s` for both nappes. A one-sheet cone
/// takes `w = |s|` (positive nappe) or `-|s|` (negative nappe): the same
/// value on its own side of the apex, and `|perp|^2 + tan2 * s^2 > 0` on the
/// other, which meets it continuously across the plane of the apex.
pub(super) fn evaluate(
    point: (f64, f64, f64),
    apex: [f64; 3],
    axis: [f64; 3],
    tan2_theta: f64,
    sheet: ConeSheet,
) -> f64 {
    let v = [point.0 - apex[0], point.1 - apex[1], point.2 - apex[2]];
    let s = dot(v, axis);
    let vp = perpendicular(v, s, axis);
    let w = match sheet {
        ConeSheet::Both => s,
        ConeSheet::Positive => s.abs(),
        ConeSheet::Negative => -s.abs(),
    };
    dot(vp, vp) - tan2_theta * s * w
}

use super::{BoundaryType, Surface, SurfaceKind};

impl Surface {
    /// Arbitrary-axis cone: `apex`, `axis` (made a unit vector, keeping its
    /// direction), `tan2_theta` (the `r2` coefficient) and the nappes it
    /// keeps. A zero axis is left as it is, for the caller to refuse.
    pub fn new_cone(
        apex: [f64; 3],
        axis: [f64; 3],
        tan2_theta: f64,
        sheet: ConeSheet,
        surface_id: Option<usize>,
        boundary: Option<BoundaryType>,
    ) -> Self {
        let norm = dot(axis, axis).sqrt();
        let axis = if norm > 0.0 {
            [axis[0] / norm, axis[1] / norm, axis[2] / norm]
        } else {
            axis
        };
        Surface {
            surface_id,
            kind: SurfaceKind::Cone {
                apex,
                axis,
                tan2_theta,
                sheet,
            },
            boundary: boundary.unwrap_or_default(),
            name: None,
        }
    }
    /// `XCone`: `(y-y0)^2 + (z-z0)^2 = r2 (x-x0)^2`, both nappes.
    pub fn x_cone(
        x0: f64,
        y0: f64,
        z0: f64,
        r2: f64,
        surface_id: Option<usize>,
        boundary: Option<BoundaryType>,
    ) -> Self {
        Self::new_cone(
            [x0, y0, z0],
            [1.0, 0.0, 0.0],
            r2,
            ConeSheet::Both,
            surface_id,
            boundary,
        )
    }
    /// `YCone`: `(x-x0)^2 + (z-z0)^2 = r2 (y-y0)^2`, both nappes.
    pub fn y_cone(
        x0: f64,
        y0: f64,
        z0: f64,
        r2: f64,
        surface_id: Option<usize>,
        boundary: Option<BoundaryType>,
    ) -> Self {
        Self::new_cone(
            [x0, y0, z0],
            [0.0, 1.0, 0.0],
            r2,
            ConeSheet::Both,
            surface_id,
            boundary,
        )
    }
    /// `ZCone`: `(x-x0)^2 + (y-y0)^2 = r2 (z-z0)^2`, both nappes.
    pub fn z_cone(
        x0: f64,
        y0: f64,
        z0: f64,
        r2: f64,
        surface_id: Option<usize>,
        boundary: Option<BoundaryType>,
    ) -> Self {
        Self::new_cone(
            [x0, y0, z0],
            [0.0, 0.0, 1.0],
            r2,
            ConeSheet::Both,
            surface_id,
            boundary,
        )
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use crate::surface::{ConeSheet, Surface};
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
    /// ZCone (x-x0)^2 + (y-y0)^2 - r2 (z-z0)^2 = 0 as a quadric:
    /// a=1, b=1, c=-r2, g=-2x0, h=-2y0, j=2 r2 z0,
    /// k = x0^2 + y0^2 - r2 z0^2.
    fn zcone_as_quadric(x0: f64, y0: f64, z0: f64, r2: f64) -> Surface {
        Surface::new_quadric(
            1.0,
            1.0,
            -r2,
            0.0,
            0.0,
            0.0,
            -2.0 * x0,
            -2.0 * y0,
            2.0 * r2 * z0,
            x0 * x0 + y0 * y0 - r2 * z0 * z0,
            None,
            None,
        )
    }
    #[test]
    fn cone_matches_quadric_oracle() {
        // The general quadric (already oracle-tested against the other
        // dedicated variants) validates the cone solver: the same
        // double cone written both ways must agree on evaluate sign and
        // ray distances.
        let (x0, y0, z0, r2) = (0.5, -1.0, 2.0, 0.25);
        let cone = Surface::z_cone(x0, y0, z0, r2, None, None);
        let quadric = zcone_as_quadric(x0, y0, z0, r2);
        let points = [
            [0.0, 0.0, 0.0],
            [0.5, -1.0, 5.0],
            [3.0, 2.0, -4.0],
            [0.6, -1.0, 2.1],
        ];
        for p in points {
            let ec = cone.evaluate((p[0], p[1], p[2]));
            let eq = quadric.evaluate((p[0], p[1], p[2]));
            assert!(
                (ec - eq).abs() < 1e-9 * ec.abs().max(1.0),
                "evaluate mismatch at {p:?}: cone {ec}, quadric {eq}"
            );
            for dir in direction_fan() {
                let dc = cone.distance_to_surface(p, dir);
                let dq = quadric.distance_to_surface(p, dir);
                match (dc, dq) {
                    // 1e-6: the two algebraic arrangements round
                    // differently for near-surface origins (observed
                    // ~1e-8 here); a real solver error is orders of
                    // magnitude larger.
                    (Some(a), Some(b)) => assert!(
                        (a - b).abs() < 1e-6 * a.max(1.0),
                        "distance mismatch at {p:?} dir {dir:?}: {a} vs {b}"
                    ),
                    (None, None) => {}
                    // A ray through the apex only touches the cone there:
                    // a double root, which rounding makes a hit in one
                    // arrangement and a miss in the other, and places to
                    // about the square root of the rounding (2e-8 here).
                    (None, Some(t)) | (Some(t), None)
                        if (0..3).all(|k| (p[k] + t * dir[k] - [x0, y0, z0][k]).abs() < 1e-6) => {}
                    other => panic!("hit/miss mismatch at {p:?} dir {dir:?}: {other:?}"),
                }
            }
        }
    }
    #[test]
    fn cone_is_double_sheeted() {
        // Both sheets exist. A +z ray from below the
        // apex of a z-cone crosses the lower sheet (negative-z half)
        // before the apex region and the upper sheet beyond it.
        let cone = Surface::z_cone(0.0, 0.0, 0.0, 1.0, None, None);
        // On-axis point below the apex is INSIDE the lower sheet
        // (evaluate < 0: perp^2 < tan2 * axial^2).
        assert!(cone.evaluate((0.0, 0.0, -3.0)) < 0.0);
        assert!(cone.evaluate((0.0, 0.0, 3.0)) < 0.0, "upper sheet interior");
        assert!(cone.evaluate((3.0, 0.0, 0.0)) > 0.0, "outside at the waist");
        // Ray through both sheets: from (-5, 0, -2) along +x crosses the
        // lower sheet twice (45-degree cone -> x = +-2 at z = -2).
        let d1 = cone
            .distance_to_surface([-5.0, 0.0, -2.0], [1.0, 0.0, 0.0])
            .expect("must hit the lower sheet");
        assert!((d1 - 3.0).abs() < 1e-12, "first crossing at x=-2, got {d1}");
    }
    #[test]
    fn axis_cone_constructors_permute() {
        // x_cone/y_cone are axis permutations of z_cone.
        let xc = Surface::x_cone(1.0, 2.0, 3.0, 0.5, None, None);
        let yc = Surface::y_cone(1.0, 2.0, 3.0, 0.5, None, None);
        let zc = Surface::z_cone(1.0, 2.0, 3.0, 0.5, None, None);
        // Points displaced along each axis from the apex are inside the
        // respective cone (axial term dominates).
        assert!(xc.evaluate((4.0, 2.0, 3.0)) < 0.0);
        assert!(yc.evaluate((1.0, 5.0, 3.0)) < 0.0);
        assert!(zc.evaluate((1.0, 2.0, 6.0)) < 0.0);
        // ... and outside the others.
        assert!(yc.evaluate((4.0, 2.0, 3.0)) > 0.0);
        assert!(zc.evaluate((4.0, 2.0, 3.0)) > 0.0);
    }

    fn one_sheet(sheet: ConeSheet) -> Surface {
        // 45 degree cone about +z with its apex at (1, -2, 3).
        Surface::new_cone([1.0, -2.0, 3.0], [0.0, 0.0, 1.0], 1.0, sheet, None, None)
    }

    #[test]
    fn one_sheet_cone_keeps_one_nappe() {
        let up = one_sheet(ConeSheet::Positive);
        let down = one_sheet(ConeSheet::Negative);
        let both = one_sheet(ConeSheet::Both);
        // On the axis above and below the apex.
        let (above, below) = ((1.0, -2.0, 6.0), (1.0, -2.0, 0.0));
        assert!(both.evaluate(above) < 0.0 && both.evaluate(below) < 0.0);
        assert!(up.evaluate(above) < 0.0 && up.evaluate(below) > 0.0);
        assert!(down.evaluate(above) > 0.0 && down.evaluate(below) < 0.0);
        // On its own side a one-sheet cone is the double cone, bit for bit.
        for p in [(2.5, -1.0, 7.0), (-4.0, 0.5, 4.0), (1.0, -2.0, 3.5)] {
            assert_eq!(up.evaluate(p), both.evaluate(p));
            let q = (p.0, p.1, 6.0 - p.2);
            assert_eq!(down.evaluate(q), both.evaluate(q));
        }
        // Continuous across the plane of the apex, where it is |perp|^2.
        let eps = 1e-9;
        for sheet in [&up, &down] {
            let lo = sheet.evaluate((4.0, -2.0, 3.0 - eps));
            let hi = sheet.evaluate((4.0, -2.0, 3.0 + eps));
            assert!((lo - 9.0).abs() < 1e-7 && (hi - 9.0).abs() < 1e-7);
        }
    }

    #[test]
    fn one_sheet_cone_crossings_are_the_double_cones_on_its_nappe() {
        // Every crossing of a one-sheet cone is the first crossing of the
        // double cone that lies on its nappe; the double cone's other
        // crossings are not crossings of it.
        let both = one_sheet(ConeSheet::Both);
        let points = [
            [1.0, -2.0, 0.0],
            [1.0, -2.0, 6.0],
            [6.0, -2.0, 3.0],
            [-3.0, 1.0, 1.0],
            [2.0, 0.0, 9.0],
        ];
        for sheet in [ConeSheet::Positive, ConeSheet::Negative] {
            let cone = one_sheet(sheet);
            let sign = if sheet == ConeSheet::Positive {
                1.0
            } else {
                -1.0
            };
            for p in points {
                for dir in direction_fan() {
                    // The double cone's crossings in order, from the
                    // single-sheet solver's own quadratic: march from one
                    // to the next.
                    let mut expected = None;
                    let mut start = p;
                    let mut travelled = 0.0;
                    while let Some(t) = both.distance_to_surface(start, dir) {
                        travelled += t;
                        let hit = [
                            p[0] + travelled * dir[0],
                            p[1] + travelled * dir[1],
                            p[2] + travelled * dir[2],
                        ];
                        if sign * (hit[2] - 3.0) >= 0.0 {
                            expected = Some(travelled);
                            break;
                        }
                        start = hit;
                    }
                    let got = cone.distance_to_surface(p, dir);
                    match (got, expected) {
                        (Some(a), Some(b)) => assert!(
                            (a - b).abs() < 1e-9 * b.max(1.0),
                            "{sheet:?} {p:?} {dir:?}: {a} vs {b}"
                        ),
                        (None, None) => {}
                        other => panic!("{sheet:?} {p:?} {dir:?}: {other:?}"),
                    }
                }
            }
        }
    }

    #[test]
    fn a_cone_whose_apex_is_far_away_keeps_its_digits() {
        // The side of a frustum with radii 5 and 5 - 1e-6 over 10 cm has its
        // apex 5e7 cm away. A point 1e-9 cm outside the side, at the base,
        // must evaluate positive, which |v|^2 - s^2 (about 2.5e15 each)
        // cannot resolve.
        let taper = 1e-6;
        let height = 10.0;
        let r1 = 5.0;
        let apex_distance = height * r1 / taper;
        let cone = Surface::new_cone(
            [0.0, 0.0, apex_distance],
            [0.0, 0.0, 1.0],
            (taper / height) * (taper / height),
            ConeSheet::Negative,
            None,
            None,
        );
        assert!(cone.evaluate((r1 + 1e-9, 0.0, 0.0)) > 0.0);
        assert!(cone.evaluate((r1 - 1e-9, 0.0, 0.0)) < 0.0);
        let d = cone
            .distance_to_surface([0.0, 0.0, 0.0], [1.0, 0.0, 0.0])
            .unwrap();
        assert!((d - r1).abs() < 1e-12, "{d}");
    }
}
