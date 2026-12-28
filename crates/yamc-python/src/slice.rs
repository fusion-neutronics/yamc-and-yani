//! Slices and voxel grids of a geometry, as `sample_slice()` and `voxelize()`
//! return them and `plot()` draws them.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use yamc::geo::{BoundingBox, Resolution, SliceGrid, VoxelGrid};
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

/// Default pixel budget of `sample_slice`: an id grid for analysis, about
/// 200 x 200.
pub const SLICE_PIXELS: usize = 40_000;

/// Default pixel budget of `plot`: a picture to look at, about 630 x 630, so
/// the PNG is a readable size without passing `resolution`.
pub const PLOT_PIXELS: usize = 400_000;

/// The `resolution` of a slice: a pixel budget or `(horizontal, vertical)`
/// pixel counts.
#[derive(FromPyObject)]
pub enum ResolutionArg {
    #[pyo3(annotation = "int")]
    Total(usize),
    #[pyo3(annotation = "tuple[int, int]")]
    Each([usize; 2]),
}

#[cfg(feature = "stub-gen")]
impl pyo3_stub_gen::PyStubType for ResolutionArg {
    fn type_input() -> pyo3_stub_gen::TypeInfo {
        usize::type_input() | <(usize, usize)>::type_input()
    }

    fn type_output() -> pyo3_stub_gen::TypeInfo {
        Self::type_input()
    }
}

/// The view `sample_slice` and `plot` are asked for: by default all of `bbox`
/// in about `pixels` pixels.
pub fn slice_grid(
    origin: Option<[f64; 3]>,
    width: Option<[f64; 2]>,
    resolution: Option<ResolutionArg>,
    basis: &str,
    bbox: &BoundingBox,
    pixels: usize,
) -> PyResult<SliceGrid> {
    let resolution = match resolution {
        None => Resolution::Total(pixels),
        Some(ResolutionArg::Total(total)) => Resolution::Total(total),
        Some(ResolutionArg::Each(each)) => Resolution::Each(each),
    };
    basis
        .parse()
        .and_then(|basis| SliceGrid::fit(basis, bbox, origin, width, resolution))
        .map_err(PyValueError::new_err)
}

/// `values`, by rows of `n`, as the nested lists Python is given.
pub fn rows<T: Copy>(values: impl IntoIterator<Item = T>, n: usize) -> Vec<Vec<T>> {
    let values: Vec<T> = values.into_iter().collect();
    values.chunks_exact(n).map(<[T]>::to_vec).collect()
}

/// What ``sample_slice()`` returns: the cell and material id at each pixel of a
/// slice, by rows from the bottom, with the pixel edges and axis labels a
/// matplotlib plot needs. An id of -1 stands for none.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "GeometrySliceData", get_all)]
pub struct PyGeometrySliceData {
    pub cell_ids: Vec<Vec<i32>>,
    pub material_ids: Vec<Vec<i32>>,
    pub h_edges: Vec<f64>,
    pub v_edges: Vec<f64>,
    /// ``(h_min, h_max, v_min, v_max)``
    pub extent: (f64, f64, f64, f64),
    pub h_label: &'static str,
    pub v_label: &'static str,
}

impl PyGeometrySliceData {
    /// Sample the cell and material ids `ids_at` gives over `grid`.
    pub fn sample(grid: &SliceGrid, ids_at: impl Fn((f64, f64, f64)) -> [i32; 2] + Sync) -> Self {
        let ids = grid.sample(ids_at);
        let [cell_ids, material_ids] =
            [0, 1].map(|which| rows(ids.iter().map(|id| id[which]), grid.pixels[0]));
        let [h_edges, v_edges] = grid.edges();
        let [h_label, v_label, _] = grid.basis.labels();
        PyGeometrySliceData {
            cell_ids,
            material_ids,
            extent: extent(&h_edges, &v_edges),
            h_edges,
            v_edges,
            h_label,
            v_label,
        }
    }
}

/// The ``(h_min, h_max, v_min, v_max)`` matplotlib's `imshow` takes.
pub fn extent(h_edges: &[f64], v_edges: &[f64]) -> (f64, f64, f64, f64) {
    let ends = |edges: &[f64]| (edges[0], edges[edges.len() - 1]);
    let ((h_min, h_max), (v_min, v_max)) = (ends(h_edges), ends(v_edges));
    (h_min, h_max, v_min, v_max)
}

#[gen_stub_pymethods]
#[pymethods]
impl PyGeometrySliceData {
    /// Which pixels border one with another id.
    ///
    /// Args:
    ///     color_by: ``"cell"`` or ``"material"``. Defaults to ``"material"``.
    ///
    /// Returns:
    ///     2D list of bools -- ``True`` at boundary pixels.
    #[pyo3(signature = (color_by="material"))]
    pub fn edges(&self, color_by: &str) -> PyResult<Vec<Vec<bool>>> {
        check_plot_colors(color_by, None)?;
        let ids = if color_by == "cell" {
            &self.cell_ids
        } else {
            &self.material_ids
        };
        let (nv, nh) = (ids.len(), ids[0].len());
        Ok((0..nv)
            .map(|i| {
                (0..nh)
                    .map(|j| {
                        let id = ids[i][j];
                        (i > 0 && ids[i - 1][j] != id)
                            || (i + 1 < nv && ids[i + 1][j] != id)
                            || (j > 0 && ids[i][j - 1] != id)
                            || (j + 1 < nh && ids[i][j + 1] != id)
                    })
                    .collect()
            })
            .collect())
    }

    fn __repr__(&self) -> String {
        format!(
            "GeometrySliceData(pixels=({}, {}), h_label='{}', v_label='{}')",
            self.cell_ids[0].len(),
            self.cell_ids.len(),
            self.h_label,
            self.v_label
        )
    }
}

/// Refuse a `color_by` or `outline` a slice plot has no rule for.
pub fn check_plot_colors(color_by: &str, outline: Option<&str>) -> PyResult<()> {
    for (what, value) in [("color_by", Some(color_by)), ("outline", outline)] {
        if let Some(value) = value.filter(|v| !["cell", "material"].contains(v)) {
            return Err(PyValueError::new_err(format!(
                "{what} must be \"cell\" or \"material\", not {value:?}"
            )));
        }
    }
    Ok(())
}

/// `inside` at every voxel of a grid: 1 for true, 0 for false, in (nz, ny, nx)
/// C-order.
pub fn voxel_mask(
    lower_left: [f64; 3],
    spacing: [f64; 3],
    (nx, ny, nz): (usize, usize, usize),
    inside: impl Fn((f64, f64, f64)) -> bool + Sync,
) -> Vec<i32> {
    VoxelGrid {
        lower_left,
        spacing,
        shape: [nx, ny, nz],
    }
    .sample(|point| i32::from(inside(point)))
}

/// Result of `Geometry.voxelize`: flat cell/material id volumes.
///
/// `cell_ids` and `material_ids` are in (nz, ny, nx) C-order, so
/// `numpy.asarray(v.cell_ids).reshape(nz, ny, nx)` gives the voxel grid with
/// `-1` where no cell is present.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "VoxelData")]
pub struct PyVoxelData {
    #[pyo3(get)]
    pub cell_ids: Vec<i32>,
    #[pyo3(get)]
    pub material_ids: Vec<i32>,
    /// Grid shape as (nx, ny, nz).
    #[pyo3(get)]
    pub shape: (usize, usize, usize),
}

#[gen_stub_pymethods]
#[pymethods]
impl PyVoxelData {
    fn __repr__(&self) -> String {
        format!(
            "VoxelData(shape=({}, {}, {}))",
            self.shape.0, self.shape.1, self.shape.2
        )
    }
}
