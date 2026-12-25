//! `pickle` and `copy` on the formats the classes already save to.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};

/// What `__reduce__` returns: `type(slf).<load>(state)`. A `methodcaller`
/// because `pickle` finds a class by name but not a static method of one.
pub type Reduced<'py> = (Bound<'py, PyAny>, Bound<'py, PyTuple>);

pub fn reduce<'py>(slf: &Bound<'py, PyAny>, load: &str, state: &[u8]) -> PyResult<Reduced<'py>> {
    let py = slf.py();
    let call = py
        .import("operator")?
        .getattr("methodcaller")?
        .call1((load, PyBytes::new(py, state)))?;
    Ok((call, PyTuple::new(py, [slf.get_type()])?))
}

/// The JSON of `value`, as the state. It is read back at once, so that what
/// JSON cannot hold (a mesh, a body) is refused here rather than by a worker.
pub fn to_state<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> PyResult<Vec<u8>> {
    let refused = |e| PyValueError::new_err(format!("cannot pickle this: {e}"));
    let state = serde_json::to_vec(value).map_err(refused)?;
    serde_json::from_slice::<T>(&state).map_err(refused)?;
    Ok(state)
}

/// What [`to_state`] wrote.
pub fn from_state<T: serde::de::DeserializeOwned>(state: &[u8]) -> PyResult<T> {
    serde_json::from_slice(state)
        .map_err(|e| PyValueError::new_err(format!("cannot unpickle: {e}")))
}
