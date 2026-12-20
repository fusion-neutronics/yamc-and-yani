//! Warnings for the activity an intake dose leaves out.
//!
//! ICRP gives no dose coefficient for many short-lived nuclides, so an intake
//! dose can leave part of an inventory out. Every Python entry point that
//! evaluates one warns the same way, through [`warn_uncovered`].

use std::collections::HashMap;

use pyo3::prelude::*;
use yamc_materials::material::Material;
use yani::ChainNuclide;
use yani_transmute::intake_dose::{intake_units, uncovered_summary, Intake};

/// Warn, as a ``UserWarning``, when an intake dose over `states` (atoms/b-cm)
/// leaves out activity ICRP gives no coefficient for: 0.1% or more of a
/// state's, or any with ``verbose`` ``"data_gaps"``.
pub fn warn_uncovered<'a>(
    py: Python<'_>,
    states: impl IntoIterator<Item = &'a HashMap<String, f64>>,
    chain: &HashMap<String, ChainNuclide>,
    intake: Intake,
) -> PyResult<()> {
    let all = yamc_nuclide::output::verbose().data_gaps();
    let Some(summary) = uncovered_summary(states, chain, intake, all) else {
        return Ok(());
    };
    let message = std::ffi::CString::new(summary)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    PyErr::warn(
        py,
        &py.get_type::<pyo3::exceptions::PyUserWarning>(),
        &message,
        1,
    )
}

/// [`warn_uncovered`] over `states` when `units` names an intake dose, as
/// `"Sv ingested"` does, for the functions that take any quantity's unit.
pub fn warn_if_intake(
    py: Python<'_>,
    units: &str,
    states: &[&Material],
    chain: &HashMap<String, ChainNuclide>,
) -> PyResult<()> {
    let Some((intake, _)) = intake_units(units) else {
        return Ok(());
    };
    let densities = states
        .iter()
        .map(|m| m.get_atoms_per_barn_cm())
        .collect::<Result<Vec<_>, _>>()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    warn_uncovered(py, &densities, chain, intake)
}
