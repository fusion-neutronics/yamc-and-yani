//! Interactive viewers and plot helpers.

mod plot;
mod tally_viewer;
mod viewer;

use pyo3::prelude::*;
use pyo3::types::PyDict;

pub use plot::*;
pub use tally_viewer::*;
pub use viewer::*;

/// What a plot's `_repr_mimebundle_` returns: `html`, flagged for an iframe.
fn isolated_html<'py>(
    py: Python<'py>,
    html: &str,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
    let (data, isolated, metadata) = (PyDict::new(py), PyDict::new(py), PyDict::new(py));
    data.set_item("text/html", html)?;
    isolated.set_item("isolated", true)?;
    metadata.set_item("text/html", isolated)?;
    Ok((data, metadata))
}
