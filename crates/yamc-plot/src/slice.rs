//! Sampling cell and material ids over a plane of a geometry.

use crate::viewer_html::PresampledGrid;

/// Map a basis string to axis indices and labels.
///
/// Returns `(h_idx, v_idx, fixed_idx, h_label, v_label, fixed_label)`.
pub fn basis_axes(
    basis: &str,
) -> Result<
    (
        usize,
        usize,
        usize,
        &'static str,
        &'static str,
        &'static str,
    ),
    String,
> {
    match basis {
        "xy" => Ok((0, 1, 2, "x", "y", "z")),
        "xz" => Ok((0, 2, 1, "x", "z", "y")),
        "yz" => Ok((1, 2, 0, "y", "z", "x")),
        _ => Err(format!("basis must be 'xy', 'xz', or 'yz', got '{basis}'")),
    }
}

/// Shared parameters for sample_slice functions
pub struct IdMapParams {
    pub origin: (f64, f64, f64),
    pub width: (f64, f64),
    pub pixels: (usize, usize),
    pub basis: String,
}

/// Generate a sample_slice using the provided callback for each point.
/// The callback takes a 3D point and returns (cell_id, material_id).
pub fn generate_sample_slice<F>(
    params: &IdMapParams,
    mut point_fn: F,
) -> (Vec<Vec<i32>>, Vec<Vec<i32>>)
where
    F: FnMut((f64, f64, f64)) -> (i32, i32),
{
    let (pixels_h, pixels_v) = params.pixels;
    let (width_h, width_v) = params.width;
    let origin = params.origin;

    let half_width_h = width_h / 2.0;
    let half_width_v = width_v / 2.0;

    // Create coordinate arrays centered on origin
    let h_vals: Vec<f64> = (0..pixels_h)
        .map(|i| {
            if pixels_h > 1 {
                -half_width_h + width_h * (i as f64) / ((pixels_h - 1) as f64)
            } else {
                0.0
            }
        })
        .collect();

    let v_vals: Vec<f64> = (0..pixels_v)
        .map(|i| {
            if pixels_v > 1 {
                -half_width_v + width_v * (i as f64) / ((pixels_v - 1) as f64)
            } else {
                0.0
            }
        })
        .collect();

    // Initialize result arrays
    let mut cell_ids = vec![vec![-1i32; pixels_h]; pixels_v];
    let mut material_ids = vec![vec![-1i32; pixels_h]; pixels_v];

    // Axis indices for converting 2D→3D
    let (h_idx, v_idx, _, _, _, _) = basis_axes(&params.basis).unwrap();
    let origin_arr = [origin.0, origin.1, origin.2];

    // Fill the grid
    for (i, &v) in v_vals.iter().enumerate() {
        for (j, &h) in h_vals.iter().enumerate() {
            let mut point = origin_arr;
            point[h_idx] = origin_arr[h_idx] + h;
            point[v_idx] = origin_arr[v_idx] + v;

            let (cell_id, material_id) = point_fn((point[0], point[1], point[2]));
            cell_ids[i][j] = cell_id;
            material_ids[i][j] = material_id;
        }
    }

    (cell_ids, material_ids)
}

/// Convert `(cell_ids, material_ids)` from `generate_sample_slice` to a
/// `PresampledGrid` with flat interleaved data and reversed V-axis (top-to-bottom).
pub fn to_presampled_grid(cell_ids: &[Vec<i32>], material_ids: &[Vec<i32>]) -> PresampledGrid {
    let pv = cell_ids.len();
    let ph = if pv > 0 { cell_ids[0].len() } else { 0 };
    let mut data = vec![-1i32; ph * pv * 2];
    for i in 0..pv {
        // Reverse V: row 0 in PresampledGrid = last row of id_map
        let src_row = pv - 1 - i;
        for j in 0..ph {
            let idx = (i * ph + j) * 2;
            data[idx] = cell_ids[src_row][j];
            data[idx + 1] = material_ids[src_row][j];
        }
    }
    PresampledGrid { data, ph, pv }
}

/// Convenience: generate_sample_slice + to_presampled_grid in one call.
pub fn generate_presampled_grid<F>(params: &IdMapParams, point_fn: F) -> PresampledGrid
where
    F: FnMut((f64, f64, f64)) -> (i32, i32),
{
    let (cell_ids, material_ids) = generate_sample_slice(params, point_fn);
    to_presampled_grid(&cell_ids, &material_ids)
}
