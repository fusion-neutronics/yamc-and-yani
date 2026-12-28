//! `MeshSliceData` -- the rich 2D return type for `Tally.extract_mesh_slice()`
//! and `TallyResult.extract_mesh_slice()` -- plus `parse_scores_arg`, the
//! score-list parser shared by the tally constructors.

use pyo3::prelude::*;
use pyo3::types::PyAny;
use yamc_tallies::tally::Score;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

pub(crate) fn mesh_error(message: String) -> PyErr {
    if message == yamc_tallies::tally::MISSING_MESH_COVARIANCE {
        pyo3::exceptions::PyNotImplementedError::new_err(message)
    } else {
        pyo3::exceptions::PyValueError::new_err(message)
    }
}

/// Rich return type for ``Tally.extract_mesh_slice()`` and
/// ``TallyResult.extract_mesh_slice()``.
///
/// Carries the voxel edges and axis labels a matplotlib plot needs beside the
/// ``values``, a 2D list of floats by rows from the bottom.
/// ``np.array(tally.extract_mesh_slice(...))`` gives them as an array.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "MeshSliceData", get_all)]
pub struct PyMeshSliceData {
    pub values: Vec<Vec<f64>>,
    pub h_edges: Vec<f64>,
    pub v_edges: Vec<f64>,
    pub extent: (f64, f64, f64, f64),
    pub h_label: &'static str,
    pub v_label: &'static str,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyMeshSliceData {
    /// Support ``np.array(mesh_slice_data)`` → 2D array of values.
    #[pyo3(signature = (dtype=None, copy=None))]
    fn __array__(
        &self,
        py: Python<'_>,
        dtype: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let np = py.import("numpy")?;
        let arr = np.call_method1("asarray", (&self.values,))?;
        if let Some(dt) = dtype {
            return Ok(arr.call_method1("astype", (dt,))?.into());
        }
        if copy == Some(true) {
            return Ok(arr.call_method0("copy")?.into());
        }
        Ok(arr.into())
    }

    fn __repr__(&self) -> String {
        let pv = self.values.len();
        let ph = if pv > 0 { self.values[0].len() } else { 0 };
        format!(
            "MeshSliceData(shape=({pv}, {ph}), h_label='{}', v_label='{}')",
            self.h_label, self.v_label
        )
    }
}

/// The values of one mesh slice, with the voxel edges and labels of `tally`'s
/// rectangular mesh along the two axes of `basis`.
pub(crate) fn mesh_slice_data(
    tally: &yamc_tallies::tally::Tally,
    values: Vec<Vec<f64>>,
    basis: &str,
) -> PyResult<PyMeshSliceData> {
    let mesh_filter = tally.get_mesh_filter().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err(
            "tally has no mesh (pass mesh= to the Tally constructor)",
        )
    })?;
    let mesh = mesh_filter.rectangular_mesh().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("mesh slice plotting requires a rectangular mesh")
    })?;
    let basis: yamc::geo::Basis = basis
        .parse()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    let [h, v, _] = basis.axes();
    let [h_label, v_label, _] = basis.labels();
    let edges = mesh.edges();
    let (h_edges, v_edges) = (edges[h].clone(), edges[v].clone());
    Ok(PyMeshSliceData {
        values,
        extent: crate::slice::extent(&h_edges, &v_edges),
        h_edges,
        v_edges,
        h_label,
        v_label,
    })
}

/// Parse one Python score, or a list of them (a mix of ints and strings), into `Vec<Score>`.
pub(crate) fn parse_scores_arg(scores: &Bound<'_, PyAny>) -> PyResult<Vec<Score>> {
    yani_python::args::one_or_many(scores)?
        .iter()
        .map(|item| {
            if item.is_instance_of::<pyo3::types::PyString>() {
                let s: String = item.extract()?;
                s.parse::<Score>()
                    .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
            } else if let Ok(i) = item.extract::<i32>() {
                Score::from_mt_number(i).map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
            } else {
                Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
                    "Score must be int or string",
                ))
            }
        })
        .collect()
}
