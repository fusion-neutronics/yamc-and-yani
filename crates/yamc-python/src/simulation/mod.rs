//! Simulation runtime: the model, data config, results, and tracking.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBool;

mod model;
mod results;
mod shutdown_dose;
mod track;
mod transmutation;

/// A particle count as an argument: a whole number of at least one, however
/// written (`1e6` as well as `1_000_000`), or `None`.
fn particle_count(value: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    if value.is_none() {
        return Ok(None);
    }
    let count = value
        .extract::<f64>()
        .ok()
        .filter(|_| !value.is_instance_of::<PyBool>())
        .ok_or_else(|| PyTypeError::new_err("total_particles must be a number of particles"))?;
    if count >= 1.0 && count.fract() == 0.0 && count < 9e15 {
        Ok(Some(count as usize))
    } else {
        Err(PyValueError::new_err(format!(
            "total_particles must be positive and whole, not {value}"
        )))
    }
}

pub use model::*;
pub use results::*;
pub use shutdown_dose::*;
pub use track::*;
pub use transmutation::*;
