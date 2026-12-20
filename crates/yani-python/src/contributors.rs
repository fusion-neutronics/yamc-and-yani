//! The dominant nuclides of a per-nuclide quantity over a series of steps.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use yamc_nuclide::config::ChainUse;

use crate::material::PyMaterial;

/// The dominant nuclides over a series of steps, and the rest summed.
///
/// The dominant nuclides are the ``count`` with the largest share of the total,
/// at any of the steps, of the quantity ``units`` measures: activity for a unit
/// such as ``"Bq"``, ``"TBq"``, ``"Ci"`` or ``"Bq/kg"``, decay heat for ``"W"``,
/// ``"MeV/s"`` or ``"W/kg"``, and contact dose rate for ``"Gy/h"`` (absorbed
/// dose in air) or ``"Sv/h"`` (effective dose), with any SI prefix. Ranking by
/// share rather than by value keeps a long-lived nuclide that carries the late
/// tail of a cooling curve, however far below the starting total that tail is.
/// The values are those ``activity``, ``decay_heat`` and ``contact_dose`` give
/// in those units (contact dose with the tabulated build-up). A sievert unit
/// followed by ``ingested`` or ``inhaled``, such as ``"Sv/kg ingested"``, is
/// the committed dose ``ingestion_dose`` or ``inhalation_dose`` gives. Every
/// other nuclide is summed into ``"other"``, so at every step the values add up
/// to the total.
///
/// Args:
///     materials: One ``Material`` per step, such as
///         ``results.step_materials(material_id=...)`` or a slice of it.
///     units: The unit to rank and report in, which also picks the quantity.
///         A total (``"Bq"``, ``"W"``) needs the material's ``volume``; per
///         volume or per mass does not.
///     count: How many nuclides to keep. Defaults to 5.
///
/// Returns:
///     dict[str, list[float]]: Nuclide to its value in ``units`` at every
///     step, in descending order of largest share (ties by name), followed by
///     ``"other"``, the sum of every nuclide not kept, at every step.
///
/// Examples:
///     >>> steps = results.step_materials(material_id=foil.id)
///     >>> series = yani.largest_contributors(steps, units="Bq")
///     >>> list(series)   # the five dominant nuclides, then "other"
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (materials, units, count=5))]
pub fn largest_contributors<'py>(
    py: Python<'py>,
    materials: Vec<PyRef<'py, PyMaterial>>,
    units: &str,
    count: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
    let steps: Vec<_> = materials.iter().map(|m| &m.internal).collect();
    let (kept, other) =
        yani_transmute::contributors::largest_contributors_in_units(&steps, units, &chain, count)
            .map_err(PyValueError::new_err)?;
    crate::intake_dose::warn_if_intake(py, units, &steps, &chain)?;
    let out = PyDict::new(py);
    for (name, series) in kept {
        out.set_item(name, series)?;
    }
    out.set_item("other", other)?;
    Ok(out)
}
