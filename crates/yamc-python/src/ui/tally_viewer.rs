//! The plot `tally.plot()` returns, around the page `yamc-plot` makes.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

use super::isolated_html;

/// Result object for interactive tally plots.
///
/// Renders inline in Jupyter notebooks via ``_repr_html_()``.
///
/// Examples:
///     >>> plot = tally.plot(geometry=geo, basis="xy")
///     >>> plot.to_html("tally.html")   # interactive HTML
#[gen_stub_pyclass]
#[pyclass(name = "InteractiveTallyPlot", module = "yamc._core", unsendable)]
pub struct PyInteractiveTallyPlot {
    html: String,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyInteractiveTallyPlot {
    /// Jupyter rich display -- renders the interactive viewer inline.
    fn _repr_html_(&self) -> &str {
        &self.html
    }

    /// The page as an *isolated* output, which Jupyter and myst-nb put in an
    /// iframe: it is a whole HTML document, not a fragment. Takes precedence
    /// over `_repr_html_` where supported.
    #[pyo3(signature = (include=None, exclude=None))]
    #[allow(unused_variables)]
    fn _repr_mimebundle_<'py>(
        &self,
        py: Python<'py>,
        include: Option<&Bound<'py, PyAny>>,
        exclude: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyDict>)> {
        isolated_html(py, &self.html)
    }

    fn __str__(&self) -> &str {
        &self.html
    }

    fn __repr__(&self) -> String {
        format!("InteractiveTallyPlot({} bytes HTML)", self.html.len())
    }

    /// The raw HTML string.
    #[getter]
    fn html(&self) -> &str {
        &self.html
    }

    /// Save the plot as a self-contained interactive HTML page, or return
    /// its bytes when ``path`` is None.
    ///
    /// Args:
    ///     path (str | os.PathLike | None): Where to write.
    ///
    /// Returns:
    ///     bytes | None: The page when ``path`` is None.
    #[pyo3(signature = (path=None))]
    fn to_html(
        &self,
        py: pyo3::Python<'_>,
        path: Option<std::path::PathBuf>,
    ) -> pyo3::PyResult<Option<pyo3::Py<pyo3::types::PyBytes>>> {
        yani_python::file_io::write_or_return(py, path, self.html.as_bytes())
    }
}

impl PyInteractiveTallyPlot {
    pub fn new(html: String) -> Self {
        Self { html }
    }
}
