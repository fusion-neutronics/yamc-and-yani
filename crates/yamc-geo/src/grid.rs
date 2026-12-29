//! Regular grids of sample points: the 2D slices plots are drawn from and 3D
//! voxel grids. Pixels and voxels are the cells of a grid, so each is sampled
//! at its centre.

use std::str::FromStr;

use rayon::prelude::*;

use crate::bounding_box::BoundingBox;

type Point = (f64, f64, f64);

/// The coordinate plane a slice is parallel to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Basis {
    Xy,
    Xz,
    Yz,
}

impl Basis {
    /// The coordinate indices of the horizontal, vertical and normal axes.
    pub fn axes(self) -> [usize; 3] {
        match self {
            Basis::Xy => [0, 1, 2],
            Basis::Xz => [0, 2, 1],
            Basis::Yz => [1, 2, 0],
        }
    }

    /// The names of the horizontal, vertical and normal axes.
    pub fn labels(self) -> [&'static str; 3] {
        self.axes().map(|axis| ["x", "y", "z"][axis])
    }

    /// `"xy"`, `"xz"` or `"yz"`.
    pub fn name(self) -> &'static str {
        match self {
            Basis::Xy => "xy",
            Basis::Xz => "xz",
            Basis::Yz => "yz",
        }
    }
}

impl FromStr for Basis {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, String> {
        match s {
            "xy" => Ok(Basis::Xy),
            "xz" => Ok(Basis::Xz),
            "yz" => Ok(Basis::Yz),
            _ => Err(format!("basis must be 'xy', 'xz' or 'yz', got '{s}'")),
        }
    }
}

/// How finely a slice is sampled.
#[derive(Debug, Clone, Copy)]
pub enum Resolution {
    /// About this many pixels in all, as near square as the view allows.
    Total(usize),
    /// Horizontal and vertical pixel counts.
    Each([usize; 2]),
}

/// A rectangular view of a coordinate plane, divided into pixels.
#[derive(Debug, Clone, Copy)]
pub struct SliceGrid {
    pub basis: Basis,
    /// Centre of the view.
    pub origin: [f64; 3],
    /// Horizontal and vertical extent.
    pub width: [f64; 2],
    /// Horizontal and vertical pixel counts.
    pub pixels: [usize; 2],
}

impl SliceGrid {
    pub fn new(
        basis: Basis,
        origin: [f64; 3],
        width: [f64; 2],
        resolution: Resolution,
    ) -> Result<Self, String> {
        if !width.iter().all(|w| *w > 0.0 && w.is_finite()) {
            return Err(format!("width must be positive and finite, got {width:?}"));
        }
        let pixels = match resolution {
            Resolution::Each(pixels) => pixels,
            // As viewer.js `computePixelDims` does.
            Resolution::Total(0) => [0, 0],
            Resolution::Total(total) => {
                let total = total as f64;
                let v = (total * width[1] / width[0]).sqrt().round().max(1.0);
                [(total / v).round().max(1.0) as usize, v as usize]
            }
        };
        if pixels.contains(&0) {
            return Err("resolution must be at least one pixel each way".to_string());
        }
        Ok(SliceGrid {
            basis,
            origin,
            width,
            pixels,
        })
    }

    /// A view of what `bbox` bounds: `origin` and `width` default to its centre
    /// and size where those are finite, else to the coordinate origin and 10 cm.
    pub fn fit(
        basis: Basis,
        bbox: &BoundingBox,
        origin: Option<[f64; 3]>,
        width: Option<[f64; 2]>,
        resolution: Resolution,
    ) -> Result<Self, String> {
        let finite = |v: &f64| v.is_finite();
        let origin = origin.unwrap_or_else(|| {
            let centre = bbox.center();
            if centre.iter().all(finite) {
                centre
            } else {
                [0.0; 3]
            }
        });
        let width = width.unwrap_or_else(|| {
            let [h, v, _] = basis.axes().map(|axis| bbox.width()[axis]);
            if [h, v].iter().all(finite) {
                [h, v]
            } else {
                [10.0; 2]
            }
        });
        Self::new(basis, origin, width, resolution)
    }

    /// The centre of the pixel `col` from the left and `row` from the bottom.
    fn point(&self, row: usize, col: usize) -> Point {
        let mut p = self.origin;
        let [h, v, _] = self.basis.axes();
        for (axis, i, side) in [(h, col, 0), (v, row, 1)] {
            p[axis] += ((i as f64 + 0.5) / self.pixels[side] as f64 - 0.5) * self.width[side];
        }
        (p[0], p[1], p[2])
    }

    /// `f` at the centre of every pixel, by rows from the bottom left.
    pub fn sample<T: Send>(&self, f: impl Fn(Point) -> T + Sync) -> Vec<T> {
        let [nh, nv] = self.pixels;
        (0..nh * nv)
            .into_par_iter()
            .map(|i| f(self.point(i / nh, i % nh)))
            .collect()
    }

    /// The pixels' `n + 1` edges along the horizontal and the vertical axis.
    pub fn edges(&self) -> [Vec<f64>; 2] {
        let axes = self.basis.axes();
        [0, 1].map(|side| {
            let (n, width) = (self.pixels[side], self.width[side]);
            let low = self.origin[axes[side]] - 0.5 * width;
            (0..=n).map(|i| low + width * i as f64 / n as f64).collect()
        })
    }
}

/// A block of equal boxes along the coordinate axes.
#[derive(Debug, Clone, Copy)]
pub struct VoxelGrid {
    pub lower_left: [f64; 3],
    /// Size of a voxel along x, y and z.
    pub spacing: [f64; 3],
    /// Voxel counts along x, y and z.
    pub shape: [usize; 3],
}

impl VoxelGrid {
    /// About `total` voxels over `bbox`, as near cubes as its size allows.
    pub fn fit(bbox: &BoundingBox, total: usize) -> Result<Self, String> {
        let (width, volume) = (bbox.width(), bbox.volume());
        if volume.is_nan() || volume <= 0.0 {
            return Err("Bounding box has zero or negative volume".to_string());
        }
        let voxel = (volume / total as f64).powf(1.0 / 3.0);
        let counts = width.map(|w| (w / voxel).round_ties_even().max(1.0));
        Ok(VoxelGrid {
            lower_left: bbox.lower_left,
            spacing: [0, 1, 2].map(|i| width[i] / counts[i]),
            shape: counts.map(|n| n as usize),
        })
    }

    /// `f` at the centre of every voxel, x varying fastest and z slowest: the
    /// C order of an array indexed `[iz, iy, ix]`.
    pub fn sample<T: Send>(&self, f: impl Fn(Point) -> T + Sync) -> Vec<T> {
        let [nx, ny, nz] = self.shape;
        (0..nx * ny * nz)
            .into_par_iter()
            .map(|i| {
                let index = [i % nx, i / nx % ny, i / (nx * ny)];
                let [x, y, z] = [0, 1, 2]
                    .map(|k| self.lower_left[k] + (index[k] as f64 + 0.5) * self.spacing[k]);
                f((x, y, z))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bbox() -> BoundingBox {
        BoundingBox::new([0.0, -1.0, 2.0], [4.0, 1.0, 3.0])
    }

    #[test]
    fn pixels_are_sampled_at_the_middle_of_their_edges() {
        for (basis, name, axes) in [
            (Basis::Xy, "xy", [0, 1, 2]),
            (Basis::Xz, "xz", [0, 2, 1]),
            (Basis::Yz, "yz", [1, 2, 0]),
        ] {
            assert_eq!(name.parse(), Ok(basis));
            assert_eq!(basis.name(), name);
            let grid =
                SliceGrid::fit(basis, &bbox(), None, None, Resolution::Each([4, 2])).unwrap();
            let [h_edges, v_edges] = grid.edges();
            let (low, high) = (bbox().lower_left, bbox().upper_right);
            assert_eq!([h_edges[0], h_edges[4]], [low[axes[0]], high[axes[0]]]);
            assert_eq!([v_edges[0], v_edges[2]], [low[axes[1]], high[axes[1]]]);
            let points = grid.sample(|(x, y, z)| [x, y, z]);
            assert_eq!(points.len(), 8);
            for (i, p) in points.iter().enumerate() {
                let (row, col) = (i / 4, i % 4);
                assert_eq!(p[axes[0]], 0.5 * (h_edges[col] + h_edges[col + 1]));
                assert_eq!(p[axes[1]], 0.5 * (v_edges[row] + v_edges[row + 1]));
                assert_eq!(p[axes[2]], bbox().center()[axes[2]]);
            }
        }
    }

    #[test]
    fn a_voxel_budget_follows_the_shape_of_the_box() {
        let bbox = BoundingBox::new([1.0, 2.0, 3.0], [5.0, 4.0, 4.0]);
        let grid = VoxelGrid::fit(&bbox, 64).unwrap();
        assert_eq!(grid.shape, [8, 4, 2]);
        assert_eq!(grid.spacing, [0.5; 3]);
        assert_eq!(grid.lower_left, bbox.lower_left);
        assert_eq!(VoxelGrid::fit(&bbox, 1).unwrap().shape, [2, 1, 1]);
        let flat = BoundingBox::new([0.0; 3], [1.0, 1.0, 0.0]);
        assert!(VoxelGrid::fit(&flat, 8).is_err());
    }

    #[test]
    fn a_pixel_budget_follows_the_shape_of_the_view() {
        let pixels = |width, total| {
            SliceGrid::new(Basis::Xy, [0.0; 3], width, Resolution::Total(total))
                .unwrap()
                .pixels
        };
        assert_eq!(pixels([10.0, 10.0], 40_000), [200, 200]);
        assert_eq!(pixels([40.0, 10.0], 40_000), [400, 100]);
        // Never none, however thin the view.
        assert_eq!(pixels([1e6, 1.0], 100), [100, 1]);
    }

    #[test]
    fn an_unbounded_geometry_gets_a_default_view() {
        let infinite = BoundingBox::new([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
        let grid =
            SliceGrid::fit(Basis::Xz, &infinite, None, None, Resolution::Total(100)).unwrap();
        assert_eq!((grid.origin, grid.width), ([0.0; 3], [10.0; 2]));
    }

    #[test]
    fn a_view_of_no_size_or_no_pixels_is_refused() {
        let new = |width, resolution| SliceGrid::new(Basis::Xy, [0.0; 3], width, resolution);
        assert!(new([0.0, 1.0], Resolution::Total(100)).is_err());
        assert!(new([1.0, 1.0], Resolution::Total(0)).is_err());
        assert!(new([1.0, 1.0], Resolution::Each([5, 0])).is_err());
        assert!("zx".parse::<Basis>().is_err());
    }

    #[test]
    fn voxels_run_along_x_first() {
        let grid = VoxelGrid {
            lower_left: [0.0, 10.0, 20.0],
            spacing: [1.0, 2.0, 4.0],
            shape: [3, 2, 2],
        };
        let points = grid.sample(|p| p);
        assert_eq!(points.len(), 12);
        assert_eq!(points[0], (0.5, 11.0, 22.0));
        assert_eq!(points[1], (1.5, 11.0, 22.0));
        assert_eq!(points[3], (0.5, 13.0, 22.0));
        assert_eq!(points[6], (0.5, 11.0, 26.0));
    }
}
