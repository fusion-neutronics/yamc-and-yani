//! The range a `Material` composition value can be given as.

use crate::stub::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// A fraction known only to lie between two limits, for use as a value in a
/// Material composition dict: an alloying range or an impurity limit from a
/// specification.
///
/// The material is built with the middle of the range. The largest component
/// given as a plain number is the balance: it takes up the change when the
/// range moves, so the fractions keep their sum, and the density stays as given.
///
/// ``Material.transmute`` with a ``DataUncertainty`` draws the fraction
/// uniformly over the range (the ``"composition"`` source), and
/// ``TransmutationResults.get_composition_effect`` gives the result at each end
/// of it. A transport uses the middle.
///
/// Examples:
///     >>> import yani
///     >>> steel = yani.Material(
///     ...     composition={"Fe": 0.88, "Cr": 0.09, "W": yani.Range(0.02, 0.03),
///     ...                  "Co": yani.Range(0.0, 0.01)},
///     ...     fraction_type="mass", density=7.8)
#[gen_stub_pyclass]
#[pyclass(name = "Range", frozen, eq, from_py_object)]
#[derive(Clone, PartialEq)]
pub struct PyRange {
    pub(crate) limits: (f64, f64),
}

#[gen_stub_pymethods]
#[pymethods]
impl PyRange {
    /// Create a range of fractions.
    ///
    /// Args:
    ///     low (float): Smallest fraction, 0 or more.
    ///     high (float): Largest fraction, above ``low``.
    #[new]
    fn new(low: f64, high: f64) -> PyResult<Self> {
        if !(low >= 0.0 && high > low && high.is_finite()) {
            return Err(PyValueError::new_err(format!(
                "a Range needs 0 <= low < high, both finite, got low={low} and high={high}"
            )));
        }
        Ok(Self {
            limits: (low, high),
        })
    }

    /// Smallest fraction.
    #[getter]
    fn low(&self) -> f64 {
        self.limits.0
    }

    /// Largest fraction.
    #[getter]
    fn high(&self) -> f64 {
        self.limits.1
    }

    fn __repr__(&self) -> String {
        format!("Range({:?}, {:?})", self.limits.0, self.limits.1)
    }
}
