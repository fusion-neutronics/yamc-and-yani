/// Compute circumcenter of triangle (a, b, c) in UV space.
///
/// `None` when the three points are collinear to rounding: such a triangle
/// has no circumcenter, and any point offered in its place lies on or near
/// the line through them, where inserting it cannot improve the triangle.
pub fn circumcenter(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> Option<[f64; 2]> {
    let ax = a[0] - c[0];
    let ay = a[1] - c[1];
    let bx = b[0] - c[0];
    let by = b[1] - c[1];

    let d = 2.0 * (ax * by - ay * bx);

    if d.abs() < f64::EPSILON * 1e3 {
        return None;
    }

    let a_sq = ax * ax + ay * ay;
    let b_sq = bx * bx + by * by;

    let ux = (a_sq * by - b_sq * ay) / d;
    let uy = (b_sq * ax - a_sq * bx) / d;

    Some([ux + c[0], uy + c[1]])
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn circumcenter_equilateral() {
        let a = [0.0, 0.0];
        let b = [1.0, 0.0];
        let c = [0.5, 0.866025403784];
        let cc = circumcenter(a, b, c).unwrap();
        assert!((cc[0] - 0.5).abs() < 1e-6);
        assert!((cc[1] - 0.2886751).abs() < 1e-4);
    }

    #[test]
    fn circumcenter_right_triangle() {
        let a = [0.0, 0.0];
        let b = [1.0, 0.0];
        let c = [0.0, 1.0];
        let cc = circumcenter(a, b, c).unwrap();
        // Circumcenter of right triangle is midpoint of hypotenuse
        assert!((cc[0] - 0.5).abs() < 1e-10);
        assert!((cc[1] - 0.5).abs() < 1e-10);
    }
}
