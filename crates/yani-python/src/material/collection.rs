//! Python bindings for the curated material collections.

use crate::stub::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use yamc_materials::collections::{
    fraction_type, libraries, reference_density, to_material, to_material_at_density, Conditions,
    Entry, Library,
};

use crate::material::PyMaterial;

/// A read-only, name-keyed table of published material compositions.
///
/// Indexing returns an ordinary :class:`Material`, freshly built each time,
/// so it can be renamed and mutated without affecting the collection or any
/// other lookup of the same name.
///
/// Examples:
///     >>> import yamc
///     >>> steel = yamc.materials.pnnl["Steel, Stainless 304"]
///     >>> steel.name = "firstwall_material"
///     >>> yamc.materials.pnnl.search("concrete")[:2]
///     ['Concrete, Barite (Type BA)', 'Concrete, Barytes-Limonite']
#[gen_stub_pyclass]
#[pyclass(name = "MaterialCollection", frozen)]
pub struct PyMaterialCollection {
    inner: &'static Library,
}

/// Warn, as raised by the line of Python that called.
fn warn(py: Python<'_>, message: String) -> PyResult<()> {
    let message =
        std::ffi::CString::new(message).map_err(|e| PyValueError::new_err(e.to_string()))?;
    PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyUserWarning>(),
        &message,
        1,
    )
}

impl PyMaterialCollection {
    pub fn new(inner: &'static Library) -> Self {
        PyMaterialCollection { inner }
    }

    fn entries(&self) -> &'static [Entry] {
        self.inner.entries()
    }

    fn lookup(&self, name: &str) -> PyResult<&'static Entry> {
        self.inner
            .lookup(name)
            .map_err(|e| PyKeyError::new_err(e.to_string()))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyMaterialCollection {
    /// Build the named material.
    ///
    /// Args:
    ///     name (str): The source document's name, verbatim.
    ///
    /// Returns:
    ///     Material: A new material carrying the collection's composition,
    ///     density and name, and a fresh id.
    ///
    /// Raises:
    ///     KeyError: If no entry has that name. The message suggests near
    ///         matches.
    ///     ValueError: If its density needs a temperature or a pressure, such
    ///         as that of a coolant. Use :meth:`material` for those.
    fn __getitem__(&self, name: &str) -> PyResult<PyMaterial> {
        let entry = self.lookup(name)?;
        let (mut internal, _) = to_material(entry, &Conditions::default()).map_err(|e| {
            PyValueError::new_err(format!("{e}, use material() to give the conditions"))
        })?;
        internal
            .assign_material_id(None)
            .map_err(PyValueError::new_err)?;
        Ok(PyMaterial { internal })
    }

    /// Number of materials in the collection.
    fn __len__(&self) -> usize {
        self.entries().len()
    }

    /// Whether a name is in the collection (exact match).
    fn __contains__(&self, name: &str) -> bool {
        self.inner.entry(name).is_some()
    }

    /// Iterate over the material names, in source-document order.
    fn __iter__(&self) -> NameIter {
        NameIter {
            names: self.names(),
            pos: 0,
        }
    }

    fn __repr__(&self) -> String {
        format!(
            "<MaterialCollection '{}': {} materials from {}>",
            self.inner.name,
            self.entries().len(),
            self.inner.citation
        )
    }

    /// Every material name, in source-document order.
    ///
    /// Returns:
    ///     list[str]: All names in the collection.
    fn names(&self) -> Vec<&'static str> {
        self.entries().iter().map(|e| e.name.as_str()).collect()
    }

    /// Names containing ``query``, compared case-insensitively.
    ///
    /// Args:
    ///     query (str): Substring to look for, e.g. ``"concrete"``.
    ///
    /// Returns:
    ///     list[str]: Matching names, ready to pass straight back to ``[]``.
    fn search(&self, query: &str) -> Vec<&'static str> {
        self.inner.search(query)
    }

    /// Build the named material, overriding fields the collection does not set.
    ///
    /// Equivalent to ``collection[key]`` followed by attribute assignment,
    /// except for ``density``, which :class:`Material` does not allow to be
    /// reassigned after construction. Use it for a material used at other
    /// than its reference density, e.g. a concrete at a different porosity
    /// or a steel diluted by a coolant void fraction.
    ///
    /// The density of the coolants in ``nmm`` depends on the temperature and
    /// the pressure, that of its liquid breeders on the temperature, and that
    /// of its lithium materials on the enrichment.
    ///
    /// Examples:
    ///     >>> steel = yamc.materials.pnnl.material("Steel, Stainless 316", temperature=600)
    ///     >>> porous = yamc.materials.pnnl.material(
    ///     ...     "Steel, Stainless 316", density=7000, density_units="kg/m3"
    ///     ... )
    ///     >>> helium = yamc.materials.nmm.material("He", temperature=673, pressure=8e6)
    ///     >>> breeder = yamc.materials.nmm.material("Pb-17Li", temperature=600, enrichment=90)
    ///
    /// Args:
    ///     key (str): The source document's name, verbatim.
    ///     name (Optional[str]): Rename the material, e.g. to match a mesh
    ///         geometry's material name.
    ///     density (Optional[float]): Density in ``density_units``, replacing
    ///         the collection's reference density. Warns when it is higher
    ///         than the reference density, which no void fraction or porosity
    ///         can give.
    ///     density_units (str): Units of ``density``: ``"g/cm3"`` (default),
    ///         ``"g/cc"``, ``"kg/m3"`` or ``"atom/barn-cm"``.
    ///     temperature (Optional[float]): Temperature in Kelvin. If omitted,
    ///         294 K is used, or the only temperature the nuclear data carries
    ///         when it carries just one. It also sets the density of a
    ///         material whose density depends on it, with a warning outside
    ///         the range that its equation was made for.
    ///     pressure (Optional[float]): Pressure in Pa, for a density that
    ///         depends on it.
    ///     enrichment (Optional[float]): Atom percent of the material's
    ///         ``enrichment_target``, which is Li6 for the lithium materials.
    ///         The density follows it.
    ///     volume (Optional[float]): Volume in cm³.
    ///     transmutable (bool): Mark for depletion by
    ///         ``Model.simulate_transmutation``.
    ///     id (Optional[int]): Material ID. Defaults to a fresh one, which no
    ///         earlier material was given.
    ///
    /// Returns:
    ///     Material: The material with the overrides applied.
    #[pyo3(
        signature = (key, *, name=None, density=None, density_units="g/cm3", temperature=None, pressure=None, enrichment=None, volume=None, transmutable=false, id=None),
        text_signature = "(key, *, name=None, density=None, density_units='g/cm3', temperature=None, pressure=None, enrichment=None, volume=None, transmutable=False, id=None)"
    )]
    #[allow(clippy::too_many_arguments)]
    fn material(
        &self,
        py: Python<'_>,
        key: &str,
        name: Option<String>,
        density: Option<f64>,
        density_units: &str,
        temperature: Option<f64>,
        pressure: Option<f64>,
        enrichment: Option<f64>,
        volume: Option<f64>,
        transmutable: bool,
        id: Option<u32>,
    ) -> PyResult<PyMaterial> {
        let entry = self.lookup(key)?;
        let conditions = Conditions {
            temperature,
            pressure,
            enrichment,
        };
        let mut internal = match density {
            // Rebuild at the requested density rather than mutating after the
            // fact, so the per-nuclide atom densities are consistent with it.
            Some(d) => {
                if !(d.is_finite() && d > 0.0) {
                    return Err(PyValueError::new_err(format!(
                        "density must be a positive, finite number, got {d}"
                    )));
                }
                let m = to_material_at_density(entry, enrichment, d, density_units)
                    .map_err(PyValueError::new_err)?;
                // There is none for a coolant without a temperature and pressure.
                if let Ok((reference, _)) = to_material(entry, &conditions) {
                    let reference = reference
                        .get_mass_density()
                        .map_err(PyValueError::new_err)?;
                    let ratio = m.get_mass_density().map_err(PyValueError::new_err)? / reference;
                    if ratio > 1.0 + 1e-9 {
                        warn(
                            py,
                            format!(
                                "density {d} {density_units} is {ratio:.3} times the reference \
                                 density of '{key}' ({reference:.6} g/cm3, {}); a void fraction \
                                 or porosity only lowers it",
                                self.inner.citation
                            ),
                        )?;
                    }
                }
                m
            }
            None if density_units != "g/cm3" => {
                return Err(PyValueError::new_err(
                    "density_units was given without a density",
                ));
            }
            None => {
                let (m, warning) =
                    to_material(entry, &conditions).map_err(PyValueError::new_err)?;
                if let Some(warning) = warning {
                    warn(py, warning)?;
                }
                m
            }
        };
        if let Some(n) = name {
            internal.name = Some(n);
        }
        internal.transmutable = transmutable;
        if let Some(v) = volume {
            internal.volume(Some(v)).map_err(PyValueError::new_err)?;
        }
        if let Some(t) = temperature {
            internal
                .set_temperature_k(t)
                .map_err(PyValueError::new_err)?;
        }
        internal
            .assign_material_id(id)
            .map_err(PyValueError::new_err)?;
        Ok(PyMaterial { internal })
    }

    /// The source document's own record for a material, for citation.
    ///
    /// Args:
    ///     name (str): The source document's name, verbatim.
    ///
    /// Returns:
    ///     dict: ``name``, ``number`` (the entry number in the PNNL report,
    ///     or None), ``density`` (g/cm3 with natural isotopes, or None if it
    ///     needs a temperature or a pressure), ``formula`` (or None),
    ///     ``composition`` (element symbol or nuclide name -> amount),
    ///     ``fraction`` (``"atom"`` or ``"mass"``), ``enrichment_target`` (the
    ///     isotope that ``enrichment`` is of, or None), ``source`` (the
    ///     entry's own source, or None), ``citation`` and ``url``.
    fn entry<'py>(&self, py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyDict>> {
        let e = self.lookup(name)?;
        let d = PyDict::new(py);
        d.set_item("name", &e.name)?;
        d.set_item("number", e.number)?;
        d.set_item("density", reference_density(e))?;
        d.set_item("formula", &e.formula)?;
        let comp = PyDict::new(py);
        for (k, v) in &e.composition {
            comp.set_item(k, v)?;
        }
        d.set_item("composition", comp)?;
        d.set_item("fraction", fraction_type(e))?;
        d.set_item("enrichment_target", &e.enrichment_target)?;
        // The PNNL materials only have the source of the whole collection.
        let source = (e.comment != self.inner.url).then_some(&e.comment);
        d.set_item("source", source)?;
        d.set_item("citation", self.inner.citation)?;
        d.set_item("url", self.inner.url)?;
        Ok(d)
    }

    /// Short citation for the source document, e.g. ``"PNNL-15870, Rev. 2"``.
    #[getter]
    fn citation(&self) -> &'static str {
        self.inner.citation
    }

    /// URL of the source document.
    #[getter]
    fn url(&self) -> &'static str {
        self.inner.url
    }
}

/// Iterator over a collection's material names.
#[gen_stub_pyclass]
#[pyclass]
pub struct NameIter {
    names: Vec<&'static str>,
    pos: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl NameIter {
    fn __iter__(slf: PyRef<'_, Self>) -> PyRef<'_, Self> {
        slf
    }
    fn __next__(mut slf: PyRefMut<'_, Self>) -> Option<&'static str> {
        let out = slf.names.get(slf.pos).copied();
        slf.pos += 1;
        out
    }
}

/// Names of the available material collections.
///
/// Returns:
///     list[str]: Collection names, each an attribute of ``yamc.materials``.
#[gen_stub_pyfunction]
#[pyfunction]
pub fn collections() -> Vec<&'static str> {
    libraries().iter().map(|l| l.name).collect()
}
