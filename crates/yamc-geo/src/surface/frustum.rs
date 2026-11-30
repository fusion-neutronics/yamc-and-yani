//! The conical frustum body: a truncated right circular cone, closed by its
//! two end planes.

use super::{BoundaryType, ConeSheet, Surface};

/// A truncated right circular cone (conical frustum): radius `r1` on its
/// base, `r2` on its top, `height` apart along `axis`, closed by the two end
/// planes: the TRC body of combinatorial geometry. Its inside is below
/// `side`, above `base` and below `top`.
///
/// `side` is a one-sheet cone whose apex lies beyond the narrower end, or a
/// cylinder when the radii are equal. A zero radius puts the apex on that
/// end, making a whole cone. The planes' normals point along `axis`.
#[derive(Debug, Clone)]
pub struct ConicalFrustum {
    pub side: Surface,
    pub base: Surface,
    pub top: Surface,
}

impl ConicalFrustum {
    /// The frustum with its base centred on `base`, its top `height` (cm)
    /// along `axis` (any length, made a unit vector), and radii `r1` (base)
    /// and `r2` (top). Every surface takes `boundary`.
    pub fn new(
        base: [f64; 3],
        axis: [f64; 3],
        height: f64,
        r1: f64,
        r2: f64,
        boundary: Option<BoundaryType>,
    ) -> Result<Self, String> {
        if !base.iter().chain(&axis).all(|x| x.is_finite()) {
            return Err(format!(
                "a ConicalFrustum needs a finite base and axis, not base {base:?} and axis {axis:?}"
            ));
        }
        let norm = (axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]).sqrt();
        if norm == 0.0 {
            return Err("a ConicalFrustum axis must be a non-zero vector".to_string());
        }
        if !(height > 0.0 && height.is_finite()) {
            return Err(format!(
                "a ConicalFrustum height must be positive and finite, not {height}"
            ));
        }
        if !(r1 >= 0.0 && r2 >= 0.0 && r1.is_finite() && r2.is_finite() && r1 + r2 > 0.0) {
            return Err(format!(
                "ConicalFrustum radii must be finite, not negative and not both zero, not r1 = {r1} and r2 = {r2}"
            ));
        }
        let a = [axis[0] / norm, axis[1] / norm, axis[2] / norm];
        let offset = a[0] * base[0] + a[1] * base[1] + a[2] * base[2];
        let plane = |d| Surface::new_plane(a[0], a[1], a[2], d, None, boundary.clone());
        let side = if r1 == r2 {
            Surface::new_cylinder(a, base, r1, None, boundary.clone())
        } else {
            // The radius r1 + (r2 - r1) s / height reaches zero at
            // s = height r1 / (r1 - r2): beyond the top when the frustum
            // narrows along the axis, behind the base when it widens. The
            // frustum is on the nappe that reaches back over it.
            let apex_s = height * r1 / (r1 - r2);
            let apex = [
                base[0] + apex_s * a[0],
                base[1] + apex_s * a[1],
                base[2] + apex_s * a[2],
            ];
            let slope = (r1 - r2) / height;
            let sheet = if r1 > r2 {
                ConeSheet::Negative
            } else {
                ConeSheet::Positive
            };
            Surface::new_cone(apex, a, slope * slope, sheet, None, boundary.clone())
        };
        Ok(ConicalFrustum {
            side,
            base: plane(offset),
            top: plane(offset + height),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ConicalFrustum;
    use crate::surface::{ConeSheet, SurfaceKind};

    fn inside(f: &ConicalFrustum, p: (f64, f64, f64)) -> bool {
        f.side.evaluate(p) < 0.0 && f.base.evaluate(p) > 0.0 && f.top.evaluate(p) < 0.0
    }

    #[test]
    fn a_frustum_holds_the_points_between_its_radii() {
        // Base radius 5 at z = 1, top radius 2 at z = 11.
        let f =
            ConicalFrustum::new([0.0, 0.0, 1.0], [0.0, 0.0, 1.0], 10.0, 5.0, 2.0, None).unwrap();
        for (z, r) in [(1.0_f64, 5.0), (6.0, 3.5), (11.0, 2.0)] {
            let zi = z.clamp(1.0 + 1e-9, 11.0 - 1e-9);
            assert!(inside(&f, (r - 1e-6, 0.0, zi)), "z = {z}");
            assert!(!inside(&f, (0.0, r + 1e-6, zi)), "z = {z}");
        }
        assert!(!inside(&f, (0.0, 0.0, 0.5)));
        assert!(!inside(&f, (0.0, 0.0, 11.5)));
        // The double cone's other nappe, beyond the apex at z = 17-2/3, is
        // above the side.
        assert!(f.side.evaluate((0.0, 0.0, 30.0)) > 0.0);
        match f.side.kind {
            SurfaceKind::Cone { apex, sheet, .. } => {
                assert!((apex[2] - (1.0 + 50.0 / 3.0)).abs() < 1e-12);
                assert_eq!(sheet, ConeSheet::Negative);
            }
            _ => panic!("the side of a frustum with unequal radii is a cone"),
        }
    }

    #[test]
    fn a_widening_frustum_takes_the_positive_nappe() {
        // Radius 1 at the base, 4 at the top, along an oblique axis.
        let axis = [1.0, 2.0, 2.0];
        let f = ConicalFrustum::new([1.0, 1.0, 1.0], axis, 6.0, 1.0, 4.0, None).unwrap();
        let a = [1.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0];
        // A direction perpendicular to the axis.
        let n = [2.0 / 3.0, -2.0 / 3.0, 1.0 / 3.0];
        let at = |s: f64, r: f64| {
            (
                1.0 + s * a[0] + r * n[0],
                1.0 + s * a[1] + r * n[1],
                1.0 + s * a[2] + r * n[2],
            )
        };
        assert!(inside(&f, at(3.0, 2.5 - 1e-6)));
        assert!(!inside(&f, at(3.0, 2.5 + 1e-6)));
        assert!(inside(&f, at(5.9, 3.95 - 1e-6)));
        match f.side.kind {
            SurfaceKind::Cone { sheet, .. } => assert_eq!(sheet, ConeSheet::Positive),
            _ => panic!("cone expected"),
        }
    }

    #[test]
    fn equal_radii_make_a_cylinder_and_a_zero_radius_a_whole_cone() {
        let f = ConicalFrustum::new([0.0; 3], [0.0, 1.0, 0.0], 3.0, 2.0, 2.0, None).unwrap();
        assert!(matches!(f.side.kind, SurfaceKind::Cylinder { .. }));
        let f = ConicalFrustum::new([0.0; 3], [0.0, 0.0, 1.0], 4.0, 2.0, 0.0, None).unwrap();
        match f.side.kind {
            SurfaceKind::Cone { apex, .. } => assert_eq!(apex, [0.0, 0.0, 4.0]),
            _ => panic!("cone expected"),
        }
        assert!(inside(&f, (0.0, 0.0, 3.9)));
        assert!(!inside(&f, (0.2, 0.0, 3.9)));
    }

    #[test]
    fn bad_frustums_are_refused() {
        let z = [0.0, 0.0, 1.0];
        assert!(ConicalFrustum::new([0.0; 3], [0.0; 3], 1.0, 1.0, 2.0, None).is_err());
        assert!(ConicalFrustum::new([0.0; 3], z, 0.0, 1.0, 2.0, None).is_err());
        assert!(ConicalFrustum::new([0.0; 3], z, -1.0, 1.0, 2.0, None).is_err());
        assert!(ConicalFrustum::new([0.0; 3], z, 1.0, -1.0, 2.0, None).is_err());
        assert!(ConicalFrustum::new([0.0; 3], z, 1.0, 0.0, 0.0, None).is_err());
        assert!(ConicalFrustum::new([0.0; 3], z, f64::NAN, 1.0, 2.0, None).is_err());
        assert!(ConicalFrustum::new([f64::INFINITY, 0.0, 0.0], z, 1.0, 1.0, 2.0, None).is_err());
    }
}
