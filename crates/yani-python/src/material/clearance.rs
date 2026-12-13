//! Clearance indexes for a material, through the
//! `radiological-material-clearance-finder` crate.
//!
//! The crate holds the regulatory tables and the index arithmetic. What this
//! module adds is the inventory: a Material's atom densities, and the
//! half-lives of the configured transmutation chain, so the index is computed
//! from the same decay constants `activity()` and `decay_heat()` use rather
//! than the crate's own ENDF/B-VIII.0 table.

use std::collections::HashMap;

use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use radiological_material_clearance_finder as clearance;
use yamc_materials::material::Material;
use yani::ChainNuclide;

pub(crate) fn to_py_err(error: clearance::Error) -> PyErr {
    match error {
        clearance::Error::UnknownLimitSet(message) => PyKeyError::new_err(message),
        other => PyValueError::new_err(other.to_string()),
    }
}

/// The material as the clearance crate sees it, with the chain's half-lives.
pub(crate) fn inventory(
    material: &Material,
    chain: &HashMap<String, ChainNuclide>,
) -> PyResult<clearance::Material> {
    use yani_transmute::cooling_time::{clearance_decay_data, clearance_inventory};
    let densities = material
        .get_atoms_per_barn_cm()
        .map_err(PyValueError::new_err)?;
    let decay_data = clearance_decay_data(chain).map_err(to_py_err)?;
    clearance_inventory(densities, material, decay_data).map_err(to_py_err)
}

pub(crate) fn options(
    metal: bool,
    apply_default_limit: bool,
    exclude_daughters: bool,
) -> clearance::ClearanceOptions {
    clearance::ClearanceOptions {
        metal,
        apply_default_limit,
        exclude_daughters,
    }
}

fn pairs_to_dict<'py, V>(py: Python<'py>, pairs: &[(String, V)]) -> PyResult<Bound<'py, PyDict>>
where
    V: Clone + IntoPyObject<'py>,
{
    let dict = PyDict::new(py);
    for (key, value) in pairs {
        dict.set_item(key, value.clone())?;
    }
    Ok(dict)
}

/// The outcome of assessing a material against one clearance limit set.
///
/// Every regulation here uses the same arithmetic: each radionuclide's
/// activity divided by its tabulated limit, summed. The material meets the
/// limits when that sum, ``index``, is below ``threshold``. The per-nuclide
/// dicts are ordered largest first.
///
/// Examples:
///     >>> result = material.clearance_index("UK_EPR16_out_of_scope")
///     >>> result.clearable
///     False
///     >>> result.dominant(2)
///     [('Co60', 11.2...), ('Cs137', 0.029...)]
///     >>> print(result)
#[gen_stub_pyclass]
#[pyclass(name = "ClearanceResult", frozen)]
pub struct PyClearanceResult {
    pub(crate) inner: clearance::ClearanceResult,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyClearanceResult {
    /// Name of the limit set assessed against.
    #[getter]
    fn limit_set(&self) -> String {
        self.inner.limit_set.clone()
    }

    /// The sum of activity-to-limit ratios.
    #[getter]
    fn index(&self) -> f64 {
        self.inner.index
    }

    /// The value the index must stay below, normally 1.
    #[getter]
    fn threshold(&self) -> f64 {
        self.inner.threshold
    }

    /// Activity units the comparison was made in: ``"Bq/g"``, ``"Ci/m3"`` or
    /// ``"Bq"``.
    #[getter]
    fn units(&self) -> &'static str {
        self.inner.units.as_str()
    }

    /// Whether the material meets this set's limits.
    #[getter]
    fn clearable(&self) -> bool {
        self.inner.clearable()
    }

    /// Whether the regulation excludes this material outright, which for the
    /// UK sets means every radionuclide present is shorter lived than 100 s.
    #[getter]
    fn out_of_scope(&self) -> bool {
        self.inner.out_of_scope
    }

    /// Each gross limit's ratio, largest first, for a set that limits summed
    /// activity rather than each nuclide (``UK_LLW``: alpha and beta-gamma;
    /// ``UK_VLLW``: everything but H3 and C14, and those two together). Each
    /// must be met on its own, so ``index`` is the largest, and ``by_nuclide``
    /// and ``limits_used`` describe that one. Empty for a per-nuclide set.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "dict[str, float]"))]
    fn gross<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pairs_to_dict(py, &self.inner.gross)
    }

    /// Each nuclide's contribution to the index, largest first.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "dict[str, float]"))]
    fn by_nuclide<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pairs_to_dict(py, &self.inner.by_nuclide)
    }

    /// Each nuclide's activity in ``units``, largest first.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "dict[str, float]"))]
    fn activities<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pairs_to_dict(py, &self.inner.activities)
    }

    /// The limit applied to each nuclide, after any metal, per-gram, dynamic or
    /// secular equilibrium adjustment.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "dict[str, float]"))]
    fn limits_used<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pairs_to_dict(py, &self.inner.limits_used)
    }

    /// Nuclides that took the set's catch-all limit because the table does
    /// not list them.
    #[getter]
    fn defaulted(&self) -> Vec<String> {
        self.inner.defaulted.clone()
    }

    /// Nuclide to the reason its activity was left out, which is always that a
    /// parent's limit already accounts for it in full.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "dict[str, str]"))]
    fn excluded<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pairs_to_dict(py, &self.inner.excluded)
    }

    /// Nuclide to the activity a parent accounted for, where the parent could
    /// only support part of it. The remainder was assessed against the
    /// nuclide's own limit.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "dict[str, float]"))]
    fn credited<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pairs_to_dict(py, &self.inner.credited)
    }

    /// Activity present with no limit and no catch-all, so absent from the
    /// index entirely. The number to check before trusting a comfortable index.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "dict[str, float]"))]
    fn uncovered<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        pairs_to_dict(py, &self.inner.uncovered)
    }

    /// Nuclides present that the source explicitly places no limit on.
    #[getter]
    fn unlimited(&self) -> Vec<String> {
        self.inner.unlimited.clone()
    }

    /// Total activity with no limit, in ``units``.
    #[getter]
    fn uncovered_activity(&self) -> f64 {
        self.inner.uncovered_activity()
    }

    /// Share of total activity that falls outside the sum, from 0 to 1.
    #[getter]
    fn uncovered_fraction(&self) -> f64 {
        self.inner.uncovered_fraction()
    }

    /// The material's name, carried through for reporting.
    #[getter]
    fn material_name(&self) -> String {
        self.inner.material_name.clone()
    }

    /// The activity actually charged against the limit for one nuclide: its
    /// total activity, less any part a parent accounted for.
    ///
    /// Args:
    ///     nuclide (str): Nuclide name, such as ``"Co60"``.
    fn assessed_activity(&self, nuclide: &str) -> f64 {
        self.inner.assessed_activity(nuclide)
    }

    /// The nuclides contributing most to the index, largest first.
    ///
    /// Args:
    ///     count (int): How many to return.
    #[pyo3(signature = (count=10))]
    fn dominant(&self, count: usize) -> Vec<(String, f64)> {
        self.inner.dominant(count).to_vec()
    }

    /// Save the result as JSON: the limit set, material, index, threshold
    /// and units, whether it is clearable or out of scope, and per nuclide
    /// the index contributions, activities and limits used, with the
    /// defaulted, excluded, credited, uncovered and unlimited nuclides.
    ///
    /// Args:
    ///     path (str | os.PathLike | None): Where to write. None returns the
    ///         JSON as bytes instead, for a browser or Pyodide session.
    ///
    /// Returns:
    ///     bytes | None: The JSON when ``path`` is None.
    ///
    /// Examples:
    ///     >>> result.to_json("clearance.json")
    ///     >>> json.loads(result.to_json())["clearable"]
    ///     True
    #[pyo3(signature = (path=None))]
    fn to_json(
        &self,
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
    ) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
        let r = &self.inner;
        fn object<V: Clone + Into<serde_json::Value>>(pairs: &[(String, V)]) -> serde_json::Value {
            pairs
                .iter()
                .map(|(k, v)| (k.clone(), v.clone().into()))
                .collect::<serde_json::Map<_, _>>()
                .into()
        }
        let json = serde_json::json!({
            "limit_set": r.limit_set,
            "material": r.material_name,
            "index": r.index,
            "threshold": r.threshold,
            "units": r.units.as_str(),
            "clearable": r.clearable(),
            "out_of_scope": r.out_of_scope,
            "by_nuclide": object(&r.by_nuclide),
            "activities": object(&r.activities),
            "limits_used": object(&r.limits_used),
            "defaulted": r.defaulted,
            "excluded": object(&r.excluded),
            "credited": object(&r.credited),
            "uncovered": object(&r.uncovered),
            "unlimited": r.unlimited,
            "gross": object(&r.gross),
            "uncovered_fraction": r.uncovered_fraction(),
        });
        let bytes = serde_json::to_vec_pretty(&json)
            .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
        crate::file_io::write_or_return(py, path, &bytes)
    }

    fn __str__(&self) -> String {
        self.inner.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ClearanceResult('{}', index={}, clearable={})",
            self.inner.limit_set,
            self.inner.index,
            if self.inner.clearable() {
                "True"
            } else {
                "False"
            }
        )
    }
}
