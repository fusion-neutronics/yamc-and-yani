//! Compiled reductions for mesh-tally VTK-HDF export.
//!
//! The Python `mesh_tally_to_vtkhdf` writer keeps the file layout and dataset
//! naming, but the numeric reduction (summing over parent-nuclide and energy
//! bins, volume normalization, scaling, and relative error) runs here. A whole
//! score block is reduced across all requested parent/energy combinations in a
//! single call, so the flat data crosses the Python<->Rust boundary once.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

fn summed_errors(
    source: Option<&Bound<'_, PyAny>>,
    score: usize,
    parent: Option<usize>,
    energy: Option<usize>,
) -> PyResult<Vec<f64>> {
    let errors = if let Some(result) =
        source.and_then(|s| s.cast::<crate::simulation::PyTallyResult>().ok())
    {
        let result = result.borrow();
        result
            .inner
            .tally
            .mesh_sum_errors(Some(&result.inner), score, parent, energy)
    } else if let Some(tally) = source.and_then(|s| s.cast::<crate::tally::PyTally>().ok()) {
        tally
            .borrow()
            .inner
            .mesh_sum_errors(None, score, parent, energy)
    } else {
        return Err(pyo3::exceptions::PyNotImplementedError::new_err(
            yamc_tallies::tally::MISSING_MESH_COVARIANCE,
        ));
    };
    errors.map(|(std, _)| std).map_err(crate::tally::mesh_error)
}

/// Reduce one score block of a mesh tally over parent/energy bins.
///
/// The block is laid out `[parent][energy][mesh]` (mesh fastest), matching the
/// tally's flat result order. For every `(parent_index, energy_index)` pair in
/// the cartesian product of `parent_iter` x `energy_iter` (parent outer, energy
/// inner), a `None` index sums that axis. Summed errors require the original
/// tally or result as `source` with recorded covariance. Pass `block_std=None`
/// for means only; the two error arrays are then empty.
///
/// When `vol` is given (length `n_mesh`), mean and std are divided by the
/// per-voxel volume; `scaling` then multiplies both. Relative error is
/// `std/abs(mean)` where mean is non-zero, else 0 (both volume and scaling cancel in
/// the ratio, matching the pure-numpy path).
///
/// Returns one `(mean, std, relative_error)` triple per combination, in the
/// same parent-outer/energy-inner order the caller iterates.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "_reduce_mesh_tally_block", signature = (block_mean, block_std, n_parent, n_energy, n_mesh, parent_iter, energy_iter, vol=None, scaling=1.0, source=None, score_index=0))]
#[allow(clippy::too_many_arguments)]
pub fn reduce_mesh_tally_block(
    block_mean: Vec<f64>,
    block_std: Option<Vec<f64>>,
    n_parent: usize,
    n_energy: usize,
    n_mesh: usize,
    parent_iter: Vec<Option<usize>>,
    energy_iter: Vec<Option<usize>>,
    vol: Option<Vec<f64>>,
    scaling: f64,
    source: Option<&Bound<'_, PyAny>>,
    score_index: usize,
) -> PyResult<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> {
    let expected = n_parent * n_energy * n_mesh;
    if block_mean.len() != expected || block_std.as_ref().is_some_and(|s| s.len() != expected) {
        return Err(PyValueError::new_err(format!(
            "block length mismatch: expected n_parent*n_energy*n_mesh = {expected}, \
             got mean={} std={}",
            block_mean.len(),
            block_std.as_ref().map_or(0, Vec::len)
        )));
    }
    if let Some(v) = &vol
        && v.len() != n_mesh
    {
        return Err(PyValueError::new_err(format!(
            "vol length {} does not match n_mesh {n_mesh}",
            v.len()
        )));
    }

    let mut out = Vec::with_capacity(parent_iter.len() * energy_iter.len());
    for &p_idx in &parent_iter {
        if let Some(p) = p_idx
            && p >= n_parent
        {
            return Err(PyValueError::new_err(format!(
                "parent index {p} out of range (n_parent={n_parent})"
            )));
        }
        for &e_idx in &energy_iter {
            if let Some(e) = e_idx
                && e >= n_energy
            {
                return Err(PyValueError::new_err(format!(
                    "energy index {e} out of range (n_energy={n_energy})"
                )));
            }
            let p_range = match p_idx {
                Some(p) => p..p + 1,
                None => 0..n_parent,
            };

            let e_range = match e_idx {
                Some(e) => e..e + 1,
                None => 0..n_energy,
            };
            let mut std = match &block_std {
                None => Vec::new(),
                Some(s) if p_range.len() == 1 && e_range.len() == 1 => {
                    let base = (p_range.start * n_energy + e_range.start) * n_mesh;
                    s[base..base + n_mesh].to_vec()
                }
                Some(_) => {
                    let s = summed_errors(source, score_index, p_idx, e_idx)?;
                    if s.len() != n_mesh {
                        return Err(PyValueError::new_err(
                            "uncertainty source has a different mesh size",
                        ));
                    }
                    s
                }
            };
            let mut mean = vec![0.0f64; n_mesh];
            for p in p_range {
                for e in e_range.clone() {
                    let base = (p * n_energy + e) * n_mesh;
                    for k in 0..n_mesh {
                        mean[k] += block_mean[base + k];
                    }
                }
            }

            if let Some(v) = &vol {
                for (value, volume) in mean.iter_mut().zip(v) {
                    *value /= volume;
                }
                for (error, volume) in std.iter_mut().zip(v) {
                    *error /= volume;
                }
            }
            if scaling != 1.0 {
                mean.iter_mut().for_each(|x| *x *= scaling);
                std.iter_mut().for_each(|x| *x *= scaling.abs());
            }
            let rel = std
                .iter()
                .zip(&mean)
                .map(|(&s, &m)| if m == 0.0 { 0.0 } else { s / m.abs() })
                .collect();
            out.push((mean, std, rel));
        }
    }
    Ok(out)
}
