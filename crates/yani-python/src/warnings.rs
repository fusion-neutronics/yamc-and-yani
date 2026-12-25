//! Rust warnings as Python `UserWarning`s.

use pyo3::exceptions::PyUserWarning;
use pyo3::prelude::*;

/// Run `f`, then raise each [`yamc_nuclide::output::warn`] it gave as a
/// `UserWarning` against the caller's line. They are held until `f` is done
/// because it warns from worker threads, which have no Python frame and may
/// not take the GIL. Warnings turned into errors by a filter raise from here.
pub fn warned<T>(py: Python<'_>, f: impl FnOnce() -> PyResult<T>) -> PyResult<T> {
    let (out, messages) = yamc_nuclide::output::collect_warnings(f);
    let category = py.get_type::<PyUserWarning>();
    for message in messages {
        let message = std::ffi::CString::new(message.replace('\0', ""))?;
        PyErr::warn(py, &category, &message, 1)?;
    }
    out
}
