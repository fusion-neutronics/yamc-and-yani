//! `yamc.simulate_decay_photons`: the shutdown dose rate of one model over a
//! schedule whose steps may move or take out its bodies. A thin wrapper:
//! grouping the steps' layouts into configurations and their sources into
//! sets here, the methods in `yamc::shutdown_dose` (N1S) and `yamc::r2s`.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};

use yamc::geometry::body::Placement;
use yamc::shutdown_dose::{Layout, Step};
use yani_python::distribution::{PyDoseResult, PyNeutronSource, PyPulseSchedule};

use crate::geometry::{PyRegularCylindricalMesh, PyRegularRectangularMesh};
use crate::simulation::PyModel;
use crate::tally::PyTally;
use crate::variance_reduction::PyWeightWindowBounds;

/// Simulate the shutdown dose rate of a machine over its irradiation and
/// cooling schedule, in one transport run.
///
/// The machine is ``model``. Its components that move or are taken out
/// between steps are ``yamc.Body`` objects placed in host cells, and each
/// step of ``schedule`` says where they sit (``Pulse(layout=...)``,
/// ``Cooldown(layout=...)``; a step without a layout keeps the previous
/// step's). A pulse irradiates with its ``source``, or the model's own when it
/// has none. Every step is observed at its end.
///
/// Each history transports one source neutron per irradiation (a distinct
/// layout and source among the pulses) with decay photons (N1S). Every decay
/// photon is then carried, with its emitter, to where that emitter is in each
/// layout the schedule is observed in (moved with its body, or nowhere for a
/// body taken out) and transported there. Activation in a host cell's own
/// material (air or water around the bodies) that a body has moved onto is
/// displaced to a uniform point of the host's remaining space, as a
/// well-mixed gas or liquid would be, so it keeps its activity and is never
/// born inside the body. The history's dose at the end of
/// every step is formed from the per-radionuclide time correction factors of
/// each irradiation's own pulses. Nothing is held between the irradiation and
/// the observation, so memory does not grow with the run.
///
/// ``standard_deviation`` is the standard error of the whole calculation: the spread of
/// those per-history doses, so it covers the neutron and the photon transport
/// and the correlation between radionuclides, irradiations and layouts that
/// one history carries. For a machine that never changes the estimate is
/// that of the single-model N1S run (``use_decay_photons`` with
/// ``schedule.time_correct_tally``): the same expectation and the same
/// standard error. As there, only the decay photons themselves score, not the
/// photons they make. The copies of one decay photon in different layouts use
/// the same random numbers, so differences between layouts are estimated with
/// less noise than separate runs give. Runs on the CPU, under MPI as well:
/// histories are split across ranks by global index, so any rank count gives
/// the serial answer.
///
/// With ``method="r2s"`` (cell-based rigorous two-step) the inventory of every
/// material-filled cell is solved instead, through the whole schedule with the
/// cell's own neutron spectrum, so activation products that are themselves
/// activated and burnup are included. Each step then gets a photon transport
/// of its own, every cell emitting its decay photons at that time uniformly
/// over its volume (split cells where the flux varies steeply), moved with its
/// body, and a host's activation a body now covers displaced as above. The
/// pulses must all irradiate one layout with one source. A cell's
/// volume is estimated by sampling unless ``Cell(volume=...)`` gives it.
///
/// With ``method="r2s"`` and a ``mesh`` (cell-under-mesh R2S), every part of
/// a material-filled cell under a voxel is solved instead, with reaction rates
/// scored during the transport from the flights inside it at the energies they
/// flew at, as a cell's are, and emits uniformly over that part, so the source
/// follows the flux gradient through thick cells without splitting them. The
/// parts' volumes are estimated by sampling each voxel. Voxels no neutron
/// reaches are not activated.
///
/// With R2S, ``standard_deviation`` is the photon transport's statistical error given
/// the solved inventories; the neutron transport's is not included.
///
/// With ``data_uncertainty``, the dose's nuclear-data uncertainty is drawn
/// too, ``samples`` replicas (32 when not set) in the one run, and reported
/// as ``.data_standard_deviation`` and ``.total_standard_deviation``.
/// With N1S each history carries a likelihood-ratio weight per replica from
/// the neutron cross sections (transport and the reactions that make each
/// emitter), and each replica's dose is time corrected with that replica's
/// half-lives and decay photon normalisations. With R2S each region's
/// inventory is solved per replica as ``Model.transmute`` solves it (cross
/// sections, flux spectrum, half-lives, branching, yields), and each decay
/// photon carries its emission rate in every replica over the nominal one
/// through the photon transport, a ``mesh``'s regions each from the replica
/// rates tallied inside it; the decay photon spectra are held at nominal.
/// Either way the replicas' spread is taken with the Monte Carlo noise in it
/// removed, and the correlation between radionuclides and steps is kept.
///
/// Args:
///     model: The machine: geometry (with bodies to move), materials, and
///         the neutron source of pulses that give none. Its tallies are not
///         used; it is not modified.
///     schedule: A ``PulseSchedule`` of ``Pulse`` and ``Cooldown`` steps.
///     tallies: Tallies of the decay photons, each with
///         ``particle="photon"`` (or photon ``dose_coefficients``) and without
///         ``parent_nuclides`` (the result is split by radionuclide anyway).
///         Any score works: a dose, a flux, a spectrum, heating. Each needs a
///         unique ``name``.
///     total_particles: Histories (each one source neutron per irradiation),
///         or ``None`` for no cap. With R2S, the neutron histories and each
///         step's photon histories.
///     max_runtime: Wall-time budget for the whole calculation: seconds, or a
///         ``(value, unit)`` tuple such as ``(10, "min")``. At least one of
///         ``total_particles`` and ``max_runtime`` is needed.
///     seed: Base random seed.
///     threads: Worker threads; ``None`` uses all cores.
///     method: ``"n1s"`` (one-step) or ``"r2s"`` (cell inventories, one
///         photon run per step).
///     mesh: With ``method="r2s"``, a mesh over the activated components for
///         cell-under-mesh R2S, each element's part of every material-filled
///         cell activated on the element's neutron spectrum: a
///         ``RegularRectangularMesh``, a ``RegularCylindricalMesh``, or a tet
///         ``MeshGeometry`` (every tet, each inside one cell, as the model's
///         own tet mesh is). ``None`` activates whole cells.
///     weight_windows: With ``method="n1s"``, the
///         ``DecayPhotonWeightWindows`` that
///         ``yamc.generate_decay_photon_weight_windows`` made for this
///         model, schedule and tallies; the model must then carry no weight
///         windows of its own. ``None`` runs with the model's weight windows,
///         if it carries any, else analog.
///     data_uncertainty: A ``DataUncertainty`` to draw the nuclear data
///         with; it must include ``cross_sections`` in its ``sources`` (the
///         default, every source). ``None`` draws nothing.
///
/// Returns:
///     ``{tally name: DoseResult}``, each with one row per schedule step:
///     ``.mean`` / ``.standard_deviation`` / ``.by_nuclide`` / ``.times``, in
///     ``.units`` (the tally's unit times the pulses' rate, per second);
///     ``.to("uSv/h")`` converts a mesh dose tally to a dose rate. With
///     N1S, ``.variance_of_variance`` says per step and bin whether
///     ``standard_deviation`` can be trusted, and ``.diagnose()`` returns what the run
///     found: what the weight windows did, and the steps a few histories
///     carry (``step_undersampled``), with what to change. The run prints
///     the warnings. With ``data_uncertainty``, ``.data_standard_deviation``,
///     ``.total_standard_deviation`` (the two in quadrature) and
///     ``.data_uncertainty_info`` (``samples``, ``sources``,
///     ``not_perturbed``, ``half_lives_perturbed``).
///
/// Examples:
///     >>> plug = yamc.Body(name="plug", cells=plug_cells)
///     >>> model = yamc.Model(geometry=yamc.Geometry([yamc.Cell(region=hall, bodies=[plug])]),
///     ...                    source=dt_source)
///     >>> schedule = yamc.PulseSchedule([
///     ...     yamc.Pulse(rate=1e18, duration=(1, "a")),
///     ...     yamc.Cooldown(duration=(1, "d"), layout={"plug": (0, 0, 300)}),
///     ...     yamc.Cooldown(duration=(7, "d"), layout={"plug": None}),
///     ... ])
///     >>> dose = yamc.simulate_decay_photons(model, schedule, tallies=[dose_tally],
///     ...                                    total_particles=100_000)
///     >>> dose["dose"].to("uSv/h").mean[-1]
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (model, schedule, tallies, total_particles=None, seed=1, threads=None, method="n1s", mesh=None, max_runtime=None, weight_windows=None, data_uncertainty=None))]
#[allow(clippy::too_many_arguments)]
pub fn simulate_decay_photons(
    py: Python<'_>,
    model: &PyModel,
    schedule: &PyPulseSchedule,
    tallies: Vec<PyRef<'_, PyTally>>,
    total_particles: Option<usize>,
    seed: u64,
    threads: Option<usize>,
    method: &str,
    #[gen_stub(override_type(
        type_repr = "RegularRectangularMesh | RegularCylindricalMesh | MeshGeometry | None"
    ))]
    mesh: Option<&Bound<'_, PyAny>>,
    #[gen_stub(override_type(type_repr = "float | tuple[float, str] | None"))] max_runtime: Option<
        &Bound<'_, PyAny>,
    >,
    weight_windows: Option<PyRef<'_, PyDecayPhotonWeightWindows>>,
    data_uncertainty: Option<yani_python::data_uncertainty::PyDataUncertainty>,
) -> PyResult<BTreeMap<String, PyDoseResult>> {
    if data_uncertainty
        .as_ref()
        .is_some_and(|d| d.convergence_given)
    {
        return Err(PyValueError::new_err(
            "data_uncertainty: simulate_decay_photons draws a fixed number of replicas \
             (samples, 32 when not set) and does not stop on convergence; remove convergence",
        ));
    }
    let data = data_uncertainty.as_ref().map(|d| &d.inner);
    let mesh = mesh.map(r2s_mesh).transpose()?;
    if method == "r2s" && weight_windows.is_some() {
        return Err(PyValueError::new_err(
            "weight_windows are for method=\"n1s\": R2S runs a photon transport per step",
        ));
    }
    match (method, &mesh) {
        ("r2s", _) | ("n1s", None) => {}
        ("n1s", Some(_)) => {
            return Err(PyValueError::new_err(
                "mesh is for method=\"r2s\" (cell-under-mesh); N1S photons are born where \
                 their reactions happen and need no mesh",
            ));
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "method must be \"n1s\" or \"r2s\", got \"{method}\""
            )));
        }
    }
    let (total_particles, max_runtime) =
        run_limits(total_particles, max_runtime, "simulate_decay_photons")?;
    let py_tallies = tallies;
    let (names, tallies) = named_tallies(&py_tallies)?;
    let (configurations, sources, steps) = schedule_parts(py, schedule)?;

    let settings = yamc::model::TransportSettings {
        total_particles,
        seed,
        threads,
        max_runtime,
        data_uncertainty: None,
        convergence: Default::default(),
        weight_window_maps: false,
    };
    let model = &model.inner;
    let windows = weight_windows.as_ref().map(|w| &w.inner);
    let dose = py
        .detach(|| match method {
            "n1s" => yamc::shutdown_dose::simulate_decay_photons(
                model,
                &configurations,
                &sources,
                &steps,
                &tallies,
                &settings,
                windows,
                data,
            ),
            _ => yamc::r2s::simulate_r2s(
                model,
                &configurations,
                &sources,
                &steps,
                &tallies,
                &settings,
                mesh.as_ref(),
                data,
            ),
        })
        .map_err(PyValueError::new_err)?;
    // The pulses' rates are particles per second, so the dose is each tally's
    // unit at a strength of one particle per second.
    let per_second = yamc_tallies::SourceStrength::new(1.0, yamc_tallies::StrengthPer::Second)
        .map_err(PyValueError::new_err)?;
    // Each tally's result carries what the run found about the windows and
    // about that tally's steps.
    let findings_for = |name: &str| -> PyResult<Py<PyAny>> {
        let dicts = dose
            .findings
            .iter()
            .filter(|f| f.tally.as_deref().is_none_or(|t| t == name))
            .map(|f| crate::simulation::finding_dict(py, f))
            .collect::<PyResult<Vec<_>>>()?;
        Ok(PyList::new(py, dicts)?.into_any().unbind())
    };
    names
        .into_iter()
        .zip(&py_tallies)
        .zip(dose.tallies)
        .map(|((name, tally), d)| {
            let data = d
                .data_standard_deviation
                .map(|rows| (rows, d.standard_deviation.clone()));
            PyDoseResult::from_rows(
                py,
                d.mean,
                d.standard_deviation,
                d.by_nuclide,
                dose.times.clone(),
                yamc_tallies::units::result_units(&tally.inner, Some(per_second)),
                tally
                    .mesh_element_volumes()
                    .or_else(|| cell_bin_volumes(model, &tally.inner)),
            )?
            .with_run(
                py,
                d.variance_of_variance,
                findings_for(&name)?,
                dose.weight_window_counts
                    .as_ref()
                    .map(|c| {
                        crate::simulation::results::weight_window_counts_dict(py, c)
                            .map(|d| d.into_any().unbind())
                    })
                    .transpose()?,
            )
            .and_then(|r| match (data, &dose.data_uncertainty) {
                (Some((rows, standard_deviation)), Some(info)) => {
                    r.with_data_uncertainty(py, rows, &standard_deviation, data_info(py, info)?)
                }
                _ => Ok(r),
            })
            .map(|r| (name, r))
        })
        .collect()
}

/// What a shutdown dose's nuclear-data draws covered, as a dict.
fn data_info(
    py: Python<'_>,
    info: &yamc::shutdown_dose::DoseDataUncertainty,
) -> PyResult<Py<PyAny>> {
    let d = PyDict::new(py);
    d.set_item("samples", info.samples)?;
    d.set_item("sources", info.sources.clone())?;
    d.set_item("not_perturbed", info.not_perturbed.clone())?;
    d.set_item("half_lives_perturbed", info.half_lives_perturbed.clone())?;
    Ok(d.into_any().unbind())
}

/// The volume of each of one score's bins of a cell-filtered `tally`, from
/// its cells' volumes, as a transport result has them; `None` when any of
/// its cells has no volume.
fn cell_bin_volumes(model: &yamc::model::Model, tally: &yamc_tallies::Tally) -> Option<Vec<f64>> {
    let cells = &tally.get_cell_filter()?.cell_ids;
    let volumes: Vec<f64> = cells
        .iter()
        .map(|&id| model.cell_volume(id))
        .collect::<Option<_>>()?;
    let block = tally.num_bins() / tally.scores.len().max(1);
    // the bins after the cell axis, which vary faster
    let after = block / (tally.num_surface_bins() * tally.num_cosine_bins() * cells.len()).max(1);
    Some(
        (0..block)
            .map(|b| volumes[(b / after.max(1)) % volumes.len()])
            .collect(),
    )
}

/// `total_particles` and `max_runtime` checked: at least one given, a
/// positive particle count, the runtime in seconds.
fn run_limits(
    total_particles: Option<usize>,
    max_runtime: Option<&Bound<'_, PyAny>>,
    what: &str,
) -> PyResult<(Option<usize>, Option<f64>)> {
    if total_particles == Some(0) {
        return Err(PyValueError::new_err(
            "total_particles must be positive (use None for no particle cap)",
        ));
    }
    let max_runtime = max_runtime
        .map(crate::distribution::parse_duration)
        .transpose()?;
    if total_particles.is_none() && max_runtime.is_none() {
        return Err(PyValueError::new_err(format!(
            "{what} needs total_particles, max_runtime or both"
        )));
    }
    Ok((total_particles, max_runtime))
}

/// The tallies' names (each needed, and unique) and the tallies.
fn named_tallies(
    tallies: &[PyRef<'_, PyTally>],
) -> PyResult<(Vec<String>, Vec<Arc<yamc_tallies::Tally>>)> {
    let mut names = Vec::with_capacity(tallies.len());
    for t in tallies {
        let name = t.inner.name.clone().ok_or_else(|| {
            PyValueError::new_err("give each tally a name: the results are keyed by it")
        })?;
        if names.contains(&name) {
            return Err(PyValueError::new_err(format!(
                "two tallies are named '{name}'"
            )));
        }
        names.push(name);
    }
    Ok((names, tallies.iter().map(|t| t.inner.clone()).collect()))
}

/// The schedule's distinct layouts as configurations (numbered in order of
/// first use), its pulses' distinct sources (by identity) as source sets,
/// and its steps.
#[allow(clippy::type_complexity)]
fn schedule_parts(
    py: Python<'_>,
    schedule: &PyPulseSchedule,
) -> PyResult<(
    Vec<Layout>,
    Vec<Vec<yamc_source::source::ParticleSource>>,
    Vec<Step>,
)> {
    let mut configurations: Vec<Layout> = Vec::new();
    let mut source_objs: Vec<Py<PyAny>> = Vec::new();
    let mut sources: Vec<Vec<yamc_source::source::ParticleSource>> = Vec::new();
    let mut steps: Vec<Step> = Vec::new();
    for s in schedule.dose_steps(py) {
        let layout = s
            .layout
            .iter()
            .map(|(name, m)| {
                m.map(Placement::new)
                    .transpose()
                    .map(|p| (name.clone(), p))
                    .map_err(|e| PyValueError::new_err(format!("layout['{name}']: {e}")))
            })
            .collect::<PyResult<Layout>>()?;
        let configuration = match configurations.iter().position(|c| *c == layout) {
            Some(i) => i,
            None => {
                configurations.push(layout);
                configurations.len() - 1
            }
        };
        let source = match &s.source {
            None => None,
            Some(obj) => {
                let obj = obj.bind(py);
                Some(match source_objs.iter().position(|o| o.bind(py).is(obj)) {
                    Some(i) => i,
                    None => {
                        let src = obj.cast::<PyNeutronSource>().map_err(|_| {
                            PyTypeError::new_err("a pulse's source must be a NeutronSource")
                        })?;
                        sources.push(vec![src.borrow().inner.clone()]);
                        source_objs.push(obj.clone().unbind());
                        sources.len() - 1
                    }
                })
            }
        };
        steps.push(Step {
            rate: s.rate,
            duration: s.duration,
            configuration,
            source: if s.rate > 0.0 { source } else { None },
        });
    }
    Ok((configurations, sources, steps))
}

/// Generate weight windows for ``yamc.simulate_decay_photons`` (N1S) of
/// ``model`` over ``schedule``, aimed at the dose in ``tallies`` at every
/// step.
///
/// A shutdown dose history moves neutrons in each irradiation's layout and
/// copies of their decay photons in each observed layout, and a copy counts
/// towards each step's dose with its radionuclide's time correction factor.
/// The windows follow that: there is a neutron window for each irradiated
/// layout and a photon window for each observed one, and a decay photon's
/// weight counts against its photon window times what its radionuclide adds
/// to the steps' doses (each over that dose), so a photon from a nuclide
/// that has decayed away by the steps observed is rouletted as it is born
/// and one from a nuclide that dominates is split.
///
/// The generation runs, within the budget: neutron flux windows (DeGVR, in
/// the first irradiated layout, a fifth of the time); a pilot run of the
/// schedule for each step's dose in every tally bin (a quarter of what is
/// left); and an importance run of the schedule that credits every score
/// with what it adds to each step's dose over that dose. Its first quarter
/// runs under the flux windows alone, every decay photon transported to the
/// end; the rest runs under windows from that quarter, which roulette most
/// decay photons as they are born, and so runs many more histories in its
/// time. The windows are the inverse importances, from both parts; a
/// neutron window bin without a resolved importance keeps its flux window,
/// and a photon one the pass entered gets one from the weight that entered
/// it. A photon window bin whose importance depends on direction gets a
/// direction lobe, and a run sends the copies of a decay photon born there
/// into it more often, their weight adjusted to match.
/// The window mesh is that of ``Model.generate_weight_windows`` without a
/// ``mesh``: mean free path cubes over the model.
///
/// Args:
///     model: The machine, as given to ``simulate_decay_photons``. It must
///         carry no weight windows.
///     schedule: The ``PulseSchedule`` the dose will be run over. The
///         windows serve only schedules whose steps sit in the same layouts
///         (every body placed, moved or taken out alike).
///     tallies: The dose tallies, as given to ``simulate_decay_photons``.
///     total_particles: Histories, instead of or as well as
///         ``max_runtime``: a quarter for the pilot, the rest for the
///         importance run, a quarter of that for its first part (the flux
///         windows take what DeGVR needs).
///     seed: Base random seed. The pilot and the importance run's two
///         parts each derive a seed of their own from it.
///     threads: Worker threads; ``None`` uses all cores.
///     max_runtime: Wall-time budget for the whole generation: seconds or a
///         ``(value, unit)`` tuple. A few minutes, more for a large model:
///         ``generation["importance"]["resolved_score_share"]`` says, per
///         window, how much of the dose's paths the windows rest on an
///         importance along, and the generation warns (``diagnose()``) where
///         that is under half.
///
/// Returns:
///     DecayPhotonWeightWindows: Give them to
///     ``simulate_decay_photons(..., weight_windows=...)``; save them with
///     ``to_arrow``.
///
/// Examples:
///     >>> ww = yamc.generate_decay_photon_weight_windows(
///     ...     model, schedule, tallies=[dose_tally], max_runtime=(5, "min"))
///     >>> dose = yamc.simulate_decay_photons(model, schedule, tallies=[dose_tally],
///     ...     max_runtime=(1, "h"), weight_windows=ww)
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (model, schedule, tallies, total_particles=None, seed=1, threads=None, max_runtime=None))]
pub fn generate_decay_photon_weight_windows(
    py: Python<'_>,
    model: &PyModel,
    schedule: &PyPulseSchedule,
    tallies: Vec<PyRef<'_, PyTally>>,
    total_particles: Option<usize>,
    seed: u64,
    threads: Option<usize>,
    #[gen_stub(override_type(type_repr = "float | tuple[float, str] | None"))] max_runtime: Option<
        &Bound<'_, PyAny>,
    >,
) -> PyResult<PyDecayPhotonWeightWindows> {
    let (total_particles, max_runtime) = run_limits(
        total_particles,
        max_runtime,
        "generate_decay_photon_weight_windows",
    )?;
    let (_, tallies) = named_tallies(&tallies)?;
    let (configurations, sources, steps) = schedule_parts(py, schedule)?;
    let settings = yamc::model::TransportSettings {
        total_particles,
        seed,
        threads,
        max_runtime,
        data_uncertainty: None,
        convergence: Default::default(),
        weight_window_maps: false,
    };
    let model = &model.inner;
    let inner = py
        .detach(|| {
            yamc::shutdown_dose_windows::generate_decay_photon_weight_windows(
                model,
                &configurations,
                &sources,
                &steps,
                &tallies,
                &settings,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok(PyDecayPhotonWeightWindows { inner })
}

/// Weight windows for a shutdown dose run, from
/// ``yamc.generate_decay_photon_weight_windows``: a neutron window for each
/// irradiated layout of the schedule, a photon window for each observed one,
/// and the per-step weights a decay photon's weight is scaled by against
/// them. Give them to ``simulate_decay_photons(..., weight_windows=...)``.
#[gen_stub_pyclass]
#[pyclass(
    module = "yamc._core",
    name = "DecayPhotonWeightWindows",
    from_py_object
)]
#[derive(Clone)]
pub struct PyDecayPhotonWeightWindows {
    pub inner: yamc::shutdown_dose_windows::DoseWindows,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyDecayPhotonWeightWindows {
    /// The window for ``particle`` (``"neutron"`` or ``"photon"``) in the
    /// layout of schedule step ``step``, as a ``WeightWindowBounds`` (to
    /// plot or inspect); ``None`` where there is none (no neutron window in
    /// a layout that is never irradiated).
    pub fn window(&self, particle: &str, step: usize) -> PyResult<Option<PyWeightWindowBounds>> {
        let particle = crate::variance_reduction::particle_type_from_str(particle)?;
        let configuration = *self.inner.step_configurations.get(step).ok_or_else(|| {
            PyValueError::new_err(format!(
                "step {step} is past the schedule's {} steps",
                self.inner.step_configurations.len()
            ))
        })?;
        Ok(self
            .inner
            .window(particle, configuration)
            .map(|w| PyWeightWindowBounds {
                inner: w.clone(),
                generation: None,
            }))
    }

    /// Per schedule step, the weight ``u_s`` of its dose in a decay photon's
    /// class factor ``sum_s TCF(s) u_s`` (relative within a layout).
    #[getter]
    pub fn step_weights(&self) -> Vec<f64> {
        self.inner.step_weights.clone()
    }

    /// How the windows were made: ``mesh_shape``; ``flux`` (the DeGVR
    /// pass's ``density_reduction`` and histories); ``pilot``,
    /// ``importance`` (the importance run's first part, under the flux
    /// windows alone) and ``importance_rest`` (the rest, under windows from
    /// the first part, with ``under_interim_windows`` false where the first
    /// part resolved no neutron importance and the rest ran under the flux
    /// windows too) (their ``histories`` and ``transport_time``; the
    /// ``particles`` they transported, sources, decay photons, copies and
    /// split copies, with ``particles_per_history`` and
    /// ``max_particles_per_history``; ``split_copies`` and
    /// ``histories_at_split_budget``; and in ``importance`` the
    /// ``photon_copies`` each decay photon was
    /// followed as and, per window, the ``known_share`` of its bins that
    /// rest on a resolved importance and the ``resolved_score_share`` of the
    /// score it credited that passed through those bins); ``fields``, the
    /// ``particle`` and ``layout`` of each window, in the order of those
    /// lists, and its bins with a direction lobe (``lobes``);
    /// ``source_scale``; ``step_weights``; ``seconds``. ``None`` for
    /// windows not generated.
    ///
    /// ``resolved_score_share`` is the one to watch: most bins of a large
    /// mesh are rarely entered and never resolve however well the windows
    /// serve the dose, but where the paths that score cross bins without an
    /// importance, runs of those steps can be carried by a few heavy
    /// histories.
    #[getter]
    pub fn generation<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        self.inner
            .report
            .as_ref()
            .map(|r| py.import("json")?.call_method1("loads", (r.to_string(),)))
            .transpose()
    }

    /// Check how the windows were generated: a window (a particle in one
    /// layout) resting on an importance along less than half of the paths
    /// that scored in the importance pass (``importance_paths_unresolved``,
    /// a warning the generation also prints). Returns findings, the dicts
    /// ``TransportResults.diagnose()`` describes; none for windows not
    /// generated.
    pub fn diagnose<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        yamc::ww_diagnose::check_dose_generation(&self.inner)
            .iter()
            .map(|f| crate::simulation::finding_dict(py, f))
            .collect()
    }

    /// Save the windows to an Arrow IPC file, for ``from_arrow`` to load in
    /// another session.
    ///
    /// Args:
    ///     path (str | os.PathLike | None): Where to write.
    ///
    /// Returns:
    ///     bytes | None: The file's bytes when ``path`` is None.
    #[pyo3(signature = (path=None))]
    pub fn to_arrow(
        &self,
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
    ) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
        let bytes = self.inner.to_arrow_bytes().map_err(PyValueError::new_err)?;
        yani_python::file_io::write_or_return(py, path, &bytes)
    }

    /// Load windows that ``to_arrow`` saved.
    ///
    /// Args:
    ///     source (str | os.PathLike | bytes): A file path, or the bytes
    ///         ``to_arrow()`` returned.
    #[classmethod]
    pub fn from_arrow(
        _cls: &Bound<'_, pyo3::types::PyType>,
        source: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let bytes = yani_python::file_io::read_source(source)?;
        let inner = yamc::shutdown_dose_windows::DoseWindows::from_arrow_bytes(&bytes)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    pub fn __repr__(&self) -> String {
        let count = |p| {
            self.inner
                .fields
                .iter()
                .filter(|f| f.window.particle == p)
                .count()
        };
        format!(
            "DecayPhotonWeightWindows(steps={}, neutron_windows={}, photon_windows={})",
            self.inner.step_configurations.len(),
            count(yamc_particle::particle::ParticleType::Neutron),
            count(yamc_particle::particle::ParticleType::Photon),
        )
    }
}

/// The mesh R2S activates on, from the yamc mesh object given as `mesh=`.
fn r2s_mesh(mesh: &Bound<'_, PyAny>) -> PyResult<yamc::r2s::R2sMesh> {
    use yamc::r2s::R2sMesh;
    if let Ok(m) = mesh.extract::<PyRef<'_, PyRegularRectangularMesh>>() {
        return Ok(R2sMesh::Rectangular(m.internal.clone()));
    }
    if let Ok(m) = mesh.extract::<PyRef<'_, PyRegularCylindricalMesh>>() {
        return Ok(R2sMesh::Cylindrical(m.internal.clone()));
    }
    #[cfg(feature = "mesh")]
    if let Ok(m) = mesh.extract::<PyRef<'_, crate::geometry::PyMeshGeometry>>() {
        return Ok(R2sMesh::Tetrahedral(Arc::clone(&m.inner.mesh)));
    }
    Err(PyTypeError::new_err(
        "mesh must be a RegularRectangularMesh, RegularCylindricalMesh or MeshGeometry",
    ))
}
