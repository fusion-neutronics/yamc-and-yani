//! What `Model.simulate_transmutation` returns: the inventories, plus the
//! model's own tallies from each step's transport.

use pyo3::exceptions::{PyIndexError, PyKeyError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use yani_python::PyTransmutationResults;

use crate::simulation::{provenance_version, PyTransportResults};
use crate::tally::PyTally;

/// The results of ``Model.simulate_transmutation``: everything
/// ``TransmutationResults`` holds, plus the model's own tallies
/// (``Model(tallies=[...])``) from each step's transport, so anything that
/// changes as the materials burn (TBR as Li6 depletes, heating, flux,
/// spectra, mesh tallies) is read off the one run.
///
/// Every step holds the whole ``TransportResults`` of that step's
/// transport, so a large mesh tally costs its size once per transport step
/// (once in all for ``method="independent"``).
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "ModelTransmutationResults", extends = PyTransmutationResults)]
pub struct PyModelTransmutationResults {
    pub tallies: yamc::StepTallies,
}

impl PyModelTransmutationResults {
    /// Wrap a finished run, stamping each step's provenance with the
    /// installed version as ``simulate_transport`` does.
    pub fn new(
        py: Python<'_>,
        results: yani_transmute::TransmutationResults,
        mut tallies: yamc::StepTallies,
    ) -> PyResult<Py<Self>> {
        let version = provenance_version();
        for run in tallies.runs.iter_mut().flat_map(|r| r.runs.iter_mut()) {
            run.yamc_version.clone_from(&version);
        }
        let base = PyTransmutationResults::from_run(py, results)?;
        Py::new(py, (Self { tallies }, base))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyModelTransmutationResults {
    /// The Arrow file the base class pickles as has no transport tallies.
    #[gen_stub(skip)]
    fn __reduce__(&self) -> PyResult<()> {
        Err(pyo3::exceptions::PyTypeError::new_err(
            "cannot pickle ModelTransmutationResults: keep the inventories with to_arrow and each \
             step's tallies with their own to_arrow",
        ))
    }

    /// The model's tallies from step ``step``'s transport, or ``None`` for a
    /// decay-only step (a ``Cooldown``, or a ``Pulse`` with rate 0), where no
    /// transport runs, and for a model with no tallies.
    ///
    /// ``step`` is indexed as ``times``, as ``get_reaction_rates`` takes it:
    /// step ``i``, from 1 to ``num_steps``, is the step that ends at
    /// ``times[i]``, and its transport ran at the composition it started
    /// from, ``get_material(id, i - 1)``. Each step's tallies are reset before
    /// its transport, so they reflect that composition only. With ``method="coupled"`` a step runs a second transport, at the
    /// composition the first one's rates predict for the end of the step,
    /// whose tallies are not kept: that composition is a stage of the solve,
    /// not a state of the material. Each of the two runs half the step's
    /// ``total_particles``.
    ///
    /// The step's source rate is already applied (``with_source_strength``,
    /// per second), so a heating tally converts straight to W with
    /// ``.to("W")``. The transmutation's internal tallies and its scouting
    /// transport are not among them.
    ///
    /// With ``method="independent"`` transport runs once, on the initial
    /// compositions, and every irradiation step returns that one run's
    /// results: they do not follow the burnup.
    ///
    /// Args:
    ///     step: The step, ``1 <= step <= num_steps``.
    ///
    /// Raises:
    ///     IndexError: For step 0, the initial composition, which no step led
    ///         to, and for a step past the last.
    ///
    /// Examples:
    ///     >>> for step in range(1, results.num_steps + 1):
    ///     ...     step_results = results.tally_results(step)
    ///     ...     if step_results is not None:
    ///     ...         print(results.times[step], step_results[tbr].mean)
    fn tally_results(slf: PyRef<'_, Self>, step: usize) -> PyResult<Option<PyTransportResults>> {
        let step = slf
            .as_super()
            .inner
            .schedule_step(None, step)
            .map_err(PyIndexError::new_err)?;
        let found = slf.tallies.get(step).map_err(PyIndexError::new_err)?;
        Ok(found.map(PyTransportResults::from))
    }

    /// ``tally``'s per-bin means and standard deviations over the steps that
    /// ran transport, in step order: ``(means, standard_deviations)``, each a
    /// list with one flat list of bins per transport step.
    ///
    /// Per source particle, as ``simulate_transport`` returns results until
    /// they are scaled, so a tritium production tally gives the TBR and TBR
    /// against irradiation time is one call. Multiply each by its step's source
    /// rate (``get_source_rates(material_id)``) for a rate per second;
    /// ``tally_results(step)`` returns each step with its rate applied and its
    /// units, and is what to use for heating in W or a dose rate.
    ///
    /// Args:
    ///     tally: One of the model's tallies.
    ///
    /// Examples:
    ///     >>> tbr_per_step, standard_deviations = results.tally_evolution(tbr)
    fn tally_evolution(&self, tally: PyTally) -> PyResult<(Vec<Vec<f64>>, Vec<Vec<f64>>)> {
        self.tallies
            .evolution(&tally.inner)
            .map_err(PyKeyError::new_err)
    }
}
