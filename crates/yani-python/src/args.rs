//! Arguments both wheels read the same way.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyMapping, PyString};

/// A whole number of at least `least`, however written (`1e6` as well as
/// `1_000_000`). `name` is the argument, for the error.
pub fn whole_number(value: &Bound<'_, PyAny>, name: &str, least: usize) -> PyResult<usize> {
    let number = value
        .extract::<f64>()
        .ok()
        .filter(|_| !value.is_instance_of::<PyBool>())
        .ok_or_else(|| PyTypeError::new_err(format!("{name} must be a whole number")))?;
    if number >= least as f64 && number.fract() == 0.0 && number < 9e15 {
        Ok(number as usize)
    } else {
        Err(PyValueError::new_err(format!(
            "{name} must be a whole number of at least {least}, not {value}"
        )))
    }
}

/// A `threads=` argument: `None` uses them all.
pub fn thread_count(value: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if value.is_none() {
        return Ok(None);
    }
    whole_number(value, "threads", 1).map(Some)
}

/// The `n` of a `sample_n`.
pub fn sample_count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    whole_number(value, "n", 0)
}

/// A `samples=` argument.
pub fn samples(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    whole_number(value, "samples", 0)
}

/// A `resolution=` argument given as a number of voxels.
pub fn voxel_count(value: &Bound<'_, PyAny>) -> PyResult<usize> {
    whole_number(value, "resolution", 1)
}

/// The items of `value`, or `value` itself when it is a single one. A string
/// or a mapping is a single item.
pub fn one_or_many<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<Bound<'py, PyAny>>> {
    if value.is_instance_of::<PyString>() || value.cast::<PyMapping>().is_ok() {
        return Ok(vec![value.clone()]);
    }
    match value.try_iter() {
        Ok(items) => items.collect(),
        Err(_) => Ok(vec![value.clone()]),
    }
}
