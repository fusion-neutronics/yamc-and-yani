// Python bindings for the element module
// Implement PyO3 wrappers here if needed

use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use yamc_element::element::Element;

#[gen_stub_pyclass]
#[pyclass(name = "Element")]
/// Chemical element container providing isotope helper methods.
///
/// Args:
///     name (str): Element symbol (e.g. "Fe", "U", "H").
pub struct PyElement {
    pub inner: Element,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyElement {
    #[new]
    #[pyo3(text_signature = "(name)")]
    /// Create a new Element.
    ///
    /// Args:
    ///     name (str): Element symbol (e.g. "Fe", "U", "H").
    ///
    /// Raises:
    ///     ValueError: If ``name`` is not an element symbol.
    fn new(name: String) -> PyResult<Self> {
        if !yamc_nuclide::data::ELEMENT_NAMES.contains_key(name.as_str()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "{name:?} is not an element symbol, such as \"Fe\""
            )));
        }
        Ok(Self {
            inner: Element::new(name),
        })
    }

    fn __repr__(&self) -> String {
        format!("Element(name={})", self.inner.name)
    }

    /// Element symbol.
    #[getter]
    fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// Return list of isotope (nuclide) identifiers for this element.
    ///
    /// Returns:
    ///     List[str]: Isotope names sorted by mass number (e.g. ["Fe54", "Fe56"]).
    #[pyo3(text_signature = "(self)")]
    fn get_nuclides(&self) -> Vec<String> {
        self.inner.get_nuclides()
    }

    /// Microscopic cross section of the element at its natural isotopic
    /// abundance, in barns.
    ///
    /// The isotopes' cross sections weighted by their natural atom fractions,
    /// on the union of their energy grids. The data loads on first use from
    /// ``yamc.neutron_cross_section_data``, as for
    /// :meth:`Nuclide.microscopic_cross_section`.
    ///
    /// Args:
    ///     reaction (Union[int, str]): An MT number, an ENDF reaction name such
    ///         as ``"(n,2n)"``, or a tally score name such as
    ///         ``"H3-production"`` (MT 205, which ENDF calls ``"(n,Xt)"``).
    ///     temperature (Optional[str]): Temperature key (e.g. ``"294"``). If
    ///         not given, the only available temperature if there is just one,
    ///         else 294 K.
    ///
    /// Returns:
    ///     Tuple[List[float], List[float]]: (energy, cross_section):
    ///     the energy grid in eV, and the cross section on it in barns.
    ///
    /// Raises:
    ///     ValueError: If the element has no natural isotopes, the reaction name
    ///         is unknown, or no isotope has data for the reaction.
    ///
    /// Examples:
    ///     >>> li = yamc.Element("Li")
    ///     >>> energy, xs = li.microscopic_cross_section("H3-production")
    #[pyo3(signature = (reaction, temperature=None))]
    fn microscopic_cross_section(
        &self,
        #[gen_stub(override_type(type_repr = "builtins.int | builtins.str"))] reaction: &Bound<
            '_,
            PyAny,
        >,
        temperature: Option<String>,
    ) -> PyResult<(Vec<f64>, Vec<f64>)> {
        use pyo3::exceptions::{PyTypeError, PyValueError};
        // A material of the element at one atom per barn-cm has a macroscopic
        // cross section in 1/cm numerically equal to the element's
        // microscopic one in barns, with the same isotope weighting a
        // Material of the element uses.
        let nuclides = yamc_nuclide::composition::expand_element(&self.inner.name, 1.0, "atom")
            .map_err(PyValueError::new_err)?;
        let mut material =
            yamc_materials::material::Material::new(nuclides, "atom", "atom/barn-cm", Some(1.0))
                .map_err(PyValueError::new_err)?;
        let temperature = temperature.as_deref();
        let result = if let Ok(mt) = reaction.extract::<i32>() {
            material.macroscopic_cross_section(mt, temperature)
        } else if let Ok(name) = reaction.extract::<String>() {
            material.macroscopic_cross_section(name, temperature)
        } else {
            return Err(PyTypeError::new_err(
                "reaction must be an integer MT number or a string reaction name",
            ));
        };
        result
            .map(|(xs, energy)| (energy, xs))
            .map_err(PyValueError::new_err)
    }
}
