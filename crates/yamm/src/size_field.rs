/// A regular grid of target edge lengths and metric data over UV space.
///
/// Stores first-fundamental-form metric tensor components and curvature-based
/// target edge lengths.  The CDT refinement loop interpolates this grid to
/// determine local targets and to measure UV edges in 3D.
#[derive(Clone, Debug)]
pub struct SizeField {
    /// Grid points in U direction.
    pub nu: usize,
    /// Grid points in V direction.
    pub nv: usize,
    /// UV domain bounds.
    pub u_min: f64,
    pub u_max: f64,
    pub v_min: f64,
    pub v_max: f64,
    /// Target 3D edge length at each grid point (row-major, length = nu * nv).
    pub target_h: Vec<f64>,
    /// First fundamental form E = |∂S/∂u|² at each grid point.
    pub metric_e: Vec<f64>,
    /// First fundamental form F = (∂S/∂u · ∂S/∂v) at each grid point.
    pub metric_f: Vec<f64>,
    /// First fundamental form G = |∂S/∂v|² at each grid point.
    pub metric_g: Vec<f64>,
}

impl SizeField {
    /// Bilinearly interpolate a grid value at (u, v).
    fn interp(&self, grid: &[f64], u: f64, v: f64) -> f64 {
        let fu = ((u - self.u_min) / (self.u_max - self.u_min) * (self.nu - 1) as f64)
            .clamp(0.0, (self.nu - 1) as f64);
        let fv = ((v - self.v_min) / (self.v_max - self.v_min) * (self.nv - 1) as f64)
            .clamp(0.0, (self.nv - 1) as f64);

        let iu = fu as usize;
        let iv = fv as usize;
        let iu1 = (iu + 1).min(self.nu - 1);
        let iv1 = (iv + 1).min(self.nv - 1);
        let su = fu - iu as f64;
        let sv = fv - iv as f64;

        let v00 = grid[iv * self.nu + iu];
        let v10 = grid[iv * self.nu + iu1];
        let v01 = grid[iv1 * self.nu + iu];
        let v11 = grid[iv1 * self.nu + iu1];

        (1.0 - su) * (1.0 - sv) * v00
            + su * (1.0 - sv) * v10
            + (1.0 - su) * sv * v01
            + su * sv * v11
    }

    /// Interpolate the target 3D edge length at a UV point.
    pub fn target_h_at(&self, u: f64, v: f64) -> f64 {
        self.interp(&self.target_h, u, v)
    }

    /// Compute the 3D length of a UV edge using the metric tensor at its midpoint.
    ///
    /// For a UV displacement (du, dv), the 3D length² = E·du² + 2F·du·dv + G·dv².
    pub fn edge_length_3d(&self, a: [f64; 2], b: [f64; 2]) -> f64 {
        let du = b[0] - a[0];
        let dv = b[1] - a[1];
        let um = (a[0] + b[0]) * 0.5;
        let vm = (a[1] + b[1]) * 0.5;

        let e = self.interp(&self.metric_e, um, vm);
        let f = self.interp(&self.metric_f, um, vm);
        let g = self.interp(&self.metric_g, um, vm);

        let len_sq = e * du * du + 2.0 * f * du * dv + g * dv * dv;
        if len_sq > 0.0 {
            len_sq.sqrt()
        } else {
            0.0
        }
    }
}

// ----------------------------- Tests -----------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn uniform_field(val: f64) -> SizeField {
        // 3x3 grid, unit square, uniform values
        SizeField {
            nu: 3,
            nv: 3,
            u_min: 0.0,
            u_max: 1.0,
            v_min: 0.0,
            v_max: 1.0,
            target_h: vec![val; 9],
            metric_e: vec![1.0; 9],
            metric_f: vec![0.0; 9],
            metric_g: vec![1.0; 9],
        }
    }

    #[test]
    fn interp_at_grid_point() {
        let sf = uniform_field(2.0);
        assert!((sf.target_h_at(0.0, 0.0) - 2.0).abs() < 1e-12);
        assert!((sf.target_h_at(1.0, 1.0) - 2.0).abs() < 1e-12);
        assert!((sf.target_h_at(0.5, 0.5) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn interp_linear() {
        let mut sf = uniform_field(0.0);
        // Set corner values: f(u,v) = u + v
        for iv in 0..3 {
            for iu in 0..3 {
                sf.target_h[iv * 3 + iu] = iu as f64 * 0.5 + iv as f64 * 0.5;
            }
        }
        assert!((sf.target_h_at(0.5, 0.5) - 1.0).abs() < 1e-12);
        assert!((sf.target_h_at(0.25, 0.75) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn edge_length_euclidean() {
        // With identity metric (E=1, F=0, G=1), 3D length = UV length
        let sf = uniform_field(1.0);
        let len = sf.edge_length_3d([0.0, 0.0], [3.0, 4.0]);
        assert!((len - 5.0).abs() < 1e-10);
    }

    #[test]
    fn edge_length_scaled() {
        // With E=4, F=0, G=9: length of (1,0) = 2, length of (0,1) = 3
        let sf = SizeField {
            nu: 2,
            nv: 2,
            u_min: 0.0,
            u_max: 1.0,
            v_min: 0.0,
            v_max: 1.0,
            target_h: vec![1.0; 4],
            metric_e: vec![4.0; 4],
            metric_f: vec![0.0; 4],
            metric_g: vec![9.0; 4],
        };
        assert!((sf.edge_length_3d([0.0, 0.0], [1.0, 0.0]) - 2.0).abs() < 1e-10);
        assert!((sf.edge_length_3d([0.0, 0.0], [0.0, 1.0]) - 3.0).abs() < 1e-10);
    }
}
