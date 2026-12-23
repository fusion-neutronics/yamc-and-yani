/// Tet mesh optimization: ODT smoothing, topological flips, sliver elimination.
use super::predicates3d::{dist_sq_3d, tet_volume};

/// Quality metric for a tetrahedron.
/// Returns a value in [0, 1] where 1 = ideal equilateral tet.
/// Uses the ratio of actual volume to the volume of an equilateral tet
/// with the same RMS edge length.
pub fn tet_quality(a: [f64; 3], b: [f64; 3], c: [f64; 3], d: [f64; 3]) -> f64 {
    let vol = tet_volume(a, b, c, d).abs();

    // RMS edge length
    let edges = [
        dist_sq_3d(a, b),
        dist_sq_3d(a, c),
        dist_sq_3d(a, d),
        dist_sq_3d(b, c),
        dist_sq_3d(b, d),
        dist_sq_3d(c, d),
    ];
    let rms_sq = edges.iter().sum::<f64>() / 6.0;
    let rms = rms_sq.sqrt();

    if rms < 1e-15 {
        return 0.0;
    }

    // Volume of ideal equilateral tet with edge length rms:
    // V_ideal = rms^3 / (6 * sqrt(2))
    let ideal_vol = rms * rms * rms / (6.0 * 2.0_f64.sqrt());

    if ideal_vol < 1e-30 {
        return 0.0;
    }

    (vol / ideal_vol).min(1.0)
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quality_equilateral() {
        // Regular tetrahedron centered at origin
        let s = 1.0;
        let a = [s, s, s];
        let b = [s, -s, -s];
        let c = [-s, s, -s];
        let d = [-s, -s, s];
        let q = tet_quality(a, b, c, d);
        assert!(
            q > 0.9,
            "Equilateral tet should have quality near 1.0, got {q}"
        );
    }

    #[test]
    fn quality_degenerate() {
        // Nearly flat tet
        let a = [0.0, 0.0, 0.0];
        let b = [1.0, 0.0, 0.0];
        let c = [0.0, 1.0, 0.0];
        let d = [0.5, 0.5, 0.001];
        let q = tet_quality(a, b, c, d);
        assert!(q < 0.1, "Flat tet should have low quality, got {q}");
    }
}
