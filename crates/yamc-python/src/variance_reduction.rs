//! Python bindings for variance-reduction technique configuration.
//!
//! `Model(variance_reduction=[...])` takes a list of technique objects
//! (`SurvivalBiasing` and `WeightWindowBounds` today; source biasing joins
//! later). Techniques compose; the list order carries no meaning.

use pyo3::prelude::*;
use pyo3::types::PyDict;
use yamc::variance_reduction::{
    SurvivalBiasing, VarianceReduction, WeightWindowBounds, WeightWindowGeneratorDeGVR,
};
use yamc_particle::particle::ParticleType;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

use crate::geometry::PyRegularRectangularMesh;

/// Survival biasing (implicit capture) with weight-cutoff Russian roulette.
///
/// Absorption never terminates the particle; instead each collision
/// multiplies its weight by the scattering probability and the particle
/// always scatters. A particle whose weight drops below ``weight_cutoff``
/// plays roulette: it survives with probability ``weight / weight_survive``
/// (continuing at ``weight_survive``) or is killed, conserving weight in
/// expectation.
///
/// Args:
///     weight_cutoff: Weight below which a particle plays Russian roulette
///         (default: 0.25).
///     weight_survive: Weight given to a particle that survives roulette
///         (default: 1.0). Must be >= ``weight_cutoff``.
///
/// Examples:
///     >>> model = yamc.Model(
///     ...     geometry=geometry,
///     ...     source=source,
///     ...     variance_reduction=[yamc.SurvivalBiasing()],
///     ... )
///     >>> model.simulate_transport(total_particles=100_000)
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "SurvivalBiasing", from_py_object)]
#[derive(Clone)]
pub struct PySurvivalBiasing {
    pub inner: SurvivalBiasing,
}

#[gen_stub_pymethods]
#[pymethods]
impl PySurvivalBiasing {
    #[new]
    #[pyo3(signature = (weight_cutoff=0.25, weight_survive=1.0))]
    pub fn new(weight_cutoff: f64, weight_survive: f64) -> PyResult<Self> {
        let inner = SurvivalBiasing {
            weight_cutoff,
            weight_survive,
        };
        inner
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Russian-roulette trigger weight.
    #[getter]
    pub fn weight_cutoff(&self) -> f64 {
        self.inner.weight_cutoff
    }

    #[setter(weight_cutoff)]
    pub fn set_weight_cutoff(&mut self, value: f64) -> PyResult<()> {
        if value <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "weight_cutoff must be > 0 (got {value})"
            )));
        }
        self.inner.weight_cutoff = value;
        Ok(())
    }

    /// Weight assigned to roulette survivors.
    #[getter]
    pub fn weight_survive(&self) -> f64 {
        self.inner.weight_survive
    }

    #[setter(weight_survive)]
    pub fn set_weight_survive(&mut self, value: f64) -> PyResult<()> {
        if value <= 0.0 {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "weight_survive must be > 0 (got {value})"
            )));
        }
        self.inner.weight_survive = value;
        Ok(())
    }

    pub fn __repr__(&self) -> String {
        format!(
            "SurvivalBiasing(weight_cutoff={}, weight_survive={})",
            self.inner.weight_cutoff, self.inner.weight_survive
        )
    }
}

/// Extract a rectangular mesh, naming the limitation when it is not one.
///
/// pyo3's own refusal for a typed argument reads
/// `TypeError: 'RegularCylindricalMesh' object is not an instance of
/// 'RegularRectangularMesh'`, which describes a type mismatch rather than
/// saying weight windows are rectangular-mesh-only and that there is nothing
/// the caller can pass instead today. The GPU dispatch refusals name their
/// limitation and their remedy; this matches them.
///
/// The cost is that pyo3-stub-gen cannot see through `PyAny`, so both callers
/// carry `#[gen_stub(override_type(type_repr = "RegularRectangularMesh"))]` on
/// the argument to put the real static type back. Without it the stub says
/// `typing.Any`, which silences the type checker entirely and leaves it
/// disagreeing with the docstring right above it. The negative
/// cases in `packages/yamc/tests/typing/sample_errors.py` are what keep
/// the override honest.
fn rectangular_mesh(mesh: &Bound<'_, PyAny>, owner: &str) -> PyResult<PyRegularRectangularMesh> {
    mesh.extract::<PyRegularRectangularMesh>().map_err(|_| {
        pyo3::exceptions::PyTypeError::new_err(format!(
            "{owner} requires a RegularRectangularMesh, got {}. Weight windows are \
             defined on a rectangular mesh only; there is no cylindrical or \
             unstructured weight-window path yet.",
            mesh.get_type()
                .name()
                .map(|n| n.to_string())
                .unwrap_or_else(|_| "an unknown type".to_string())
        ))
    })
}

/// A mesh-based weight-window map, applied at collisions and as particles
/// enter window voxels (see ``checks``): a particle whose
/// weight exceeds the local upper bound is split into equal-weight copies
/// (capped by ``max_split``), one at or below the lower bound plays Russian
/// roulette (survivor weight ``survival_factor * lower``), and one below
/// ``weight_floor`` plays roulette with the floor as its survivor weight.
/// Bounds are given per (energy group, voxel),
/// flat, indexed ``group * num_voxels + voxel``; a negative lower bound is
/// the "no window" sentinel. Add to ``Model(variance_reduction=[...])``; one
/// entry per particle type is allowed, and two for the same particle is
/// rejected rather than silently shadowed.
///
/// A mesh smaller than the geometry is allowed and unbiased: a particle
/// outside it gets no window and behaves analog. That is easy to do by
/// accident and hard to notice, since the only symptom is that the window did
/// not help, so the coverage is reported at the start of a run when
/// ``verbose`` includes ``"summary"``.
///
/// Args:
///     mesh: RegularRectangularMesh the windows are defined on.
///     lower_bounds: Lower bound per (group, voxel), flat.
///     upper_bounds: Upper bound per (group, voxel), flat. If omitted, it is
///         ``ratio * lower_bounds`` (sentinels preserved).
///     ratio: Upper/lower ratio used when ``upper_bounds`` is omitted
///         (default 5.0).
///     energy_bins: Energy group edges in eV, ascending. None = single group.
///     particle: ``"neutron"`` (default) or ``"photon"``.
///     survival_factor: Roulette survivor weight = factor * lower (default 3).
///     max_split: Maximum copies produced in one split event (default 10).
///     weight_floor: Absolute weight below which a particle plays roulette
///         with the floor as its survivor weight (default 1e-38).
///     checks: Where the windows are checked, any of ``"collision"``,
///         ``"entry"`` (as a particle enters a window voxel, against that
///         voxel's window) and ``"exit"`` (as it leaves one, against the
///         window it leaves). At collisions only, a particle crossing several
///         voxels in one flight (a duct, a void, thin material) keeps the
///         weight of its last collision however far the windows fall on the
///         way; checks at crossings correct that, at the cost of stopping the
///         flight at the face. Unbiased either way. ``None`` (default):
///         ``["collision", "entry"]`` under ``tracking_mode="surface"``, and
///         ``["collision"]`` under delta tracking, which has no flight from
///         face to face to stop at. Checks set to include ``"entry"`` or
///         ``"exit"`` need surface tracking.
///     crossing_factor: At a crossing, act only when the weight is more than
///         this factor outside the window (default 3; 1 acts whenever it is
///         outside). A larger factor leaves small corrections to the next
///         collision and stops flights only where the windows have moved
///         far.
///     interpolated: Blend the window at a point between the centres of the
///         eight voxels around it (the bounds' logarithms, weighted
///         trilinearly) instead of taking the window of the voxel the point
///         is in, so windows that fall steeply from voxel to voxel fall
///         smoothly rather than in steps at the faces (default False).
///     scatter_aim: Aim scatters at the cell and mesh tally regions the
///         scattered particle can reach uncollided (default True): with
///         photon windows a photon's coherent and incoherent scatters and
///         the photons born evenly over directions (prompt photons, a
///         positron's two annihilation photons), with neutron windows a
///         neutron's elastic scatters. The outcome is kept from several
///         physical draws by its importance and the weight corrected, so
///         every result's expectation is unchanged; it catches the particle
///         a wall scatters into a duct's narrow streaming cone, which windows
///         alone leave to arrive unsplit and far above them.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "WeightWindowBounds", from_py_object)]
#[derive(Clone)]
pub struct PyWeightWindowBounds {
    pub inner: WeightWindowBounds,
    /// The report of the `Model.generate_weight_windows` call that returned
    /// these windows; `None` on any other window.
    pub generation: Option<WindowGeneration>,
}

/// A DeGVR generation's report, and which of its particle fields a window is.
#[derive(Clone)]
pub struct WindowGeneration {
    pub report: yamc::model::DeGVRReport,
    pub field: usize,
}

/// Window checks from the names in `checks` (`None`: the default for the
/// tracking, see `WeightWindowBounds::checks_for`).
fn window_checks(
    checks: Option<&[String]>,
) -> PyResult<Option<yamc::variance_reduction::WindowChecks>> {
    let Some(checks) = checks else {
        return Ok(None);
    };
    let mut out = yamc::variance_reduction::WindowChecks {
        collision: false,
        entry: false,
        exit: false,
    };
    for name in checks {
        match name.as_str() {
            "collision" => out.collision = true,
            "entry" => out.entry = true,
            "exit" => out.exit = true,
            other => {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "checks takes \"collision\", \"entry\" and \"exit\", got {other:?}"
                )));
            }
        }
    }
    out.validate()
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok(Some(out))
}

/// One pass of a DeGVR generation, for the field a window came from.
fn degvr_pass_dict<'py>(
    py: Python<'py>,
    pass: &yamc::model::DeGVRPass,
    field: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("n_histories", pass.n_histories)?;
    d.set_item("stop_reason", pass.stop_reason.name())?;
    d.set_item("transport_time", pass.transport_secs)?;
    d.set_item("bin_relative_error", pass.bin_relative_error.get(field))?;
    let stats = pass
        .weight_window_counts
        .as_ref()
        .map(|c| crate::simulation::weight_window_counts_dict(py, c))
        .transpose()?;
    d.set_item("weight_window_stats", stats)?;
    Ok(d)
}

#[gen_stub_pymethods]
#[pymethods]
impl PyWeightWindowBounds {
    #[new]
    #[pyo3(signature = (mesh, lower_bounds, upper_bounds=None, ratio=5.0, energy_bins=None, particle="neutron", survival_factor=3.0, max_split=10, weight_floor=1e-38, checks=None, crossing_factor=3.0, interpolated=false, scatter_aim=true))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        #[gen_stub(override_type(type_repr = "RegularRectangularMesh"))] mesh: &Bound<'_, PyAny>,
        lower_bounds: Vec<f64>,
        upper_bounds: Option<Vec<f64>>,
        ratio: f64,
        energy_bins: Option<Vec<f64>>,
        particle: &str,
        survival_factor: f64,
        max_split: u32,
        weight_floor: f64,
        #[gen_stub(override_type(
            type_repr = "typing.Sequence[typing.Literal[\"collision\", \"entry\", \"exit\"]] | None"
        ))]
        checks: Option<Vec<String>>,
        crossing_factor: f64,
        interpolated: bool,
        scatter_aim: bool,
    ) -> PyResult<Self> {
        let particle = particle_type_from_str(particle)?;
        let upper_bounds = match upper_bounds {
            Some(u) => u,
            None => {
                if ratio <= 1.0 {
                    return Err(pyo3::exceptions::PyValueError::new_err(format!(
                        "ratio must be > 1 when upper_bounds is omitted (got {ratio})"
                    )));
                }
                lower_bounds
                    .iter()
                    .map(|&lo| if lo < 0.0 { lo } else { ratio * lo })
                    .collect()
            }
        };
        let inner = WeightWindowBounds {
            mesh: rectangular_mesh(mesh, "WeightWindowBounds")?
                .internal
                .clone(),
            particle,
            energy_bins,
            lower_bounds,
            upper_bounds,
            survival_factor,
            max_split,
            weight_floor,
            checks: window_checks(checks.as_deref())?,
            crossing_factor,
            interpolated,
            scatter_aim,
            direction_lobes: None,
        };
        inner
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            inner,
            generation: None,
        })
    }

    /// How ``Model.generate_weight_windows`` made these windows, as a dict.
    /// Only the windows it returns carry it: windows built by hand, and the
    /// copies ``Model.variance_reduction`` returns, give ``None``.
    ///
    /// - ``density_reduction``: the factor N. ``optical_depth``: the
    ///   estimate an automatic N came from, ``None`` when N was given.
    /// - ``fiducial`` and ``asymptotic``: one dict per pass, with
    ///   ``n_histories``, ``stop_reason`` (as ``TransportResults.stop_reason``),
    ///   ``transport_time`` in seconds, ``bin_relative_error`` and
    ///   ``weight_window_stats`` (as ``TransportResults.weight_window_stats``;
    ///   ``None`` for the fiducial pass, which runs without windows).
    ///   ``bin_relative_error`` is the relative error 95% of this particle's
    ///   scored window-mesh bins reached, which ``relative_error`` watches;
    ///   with ``energy_bins="auto"``, of its flux summed over energy, which
    ///   the stop watches there rather than the fine groups. When the
    ///   probe's windows stood in for the chosen mesh's flux passes
    ///   (``mesh["probe_guided"]``), these are the probe's passes.
    /// - ``local``: for windows generated with ``targets``, a dict with the
    ///   ``targets``' cell ids, the ``reverse`` pass from them, the ``ramp``
    ///   of passes (each with its ``density_factor``), ``corridor_voxels``
    ///   of the ``scored_voxels``, and for a coupled run's windows the
    ///   full-density ``importance`` pass that estimated both particles'
    ///   forward importances (``None`` otherwise). ``fiducial`` is then the analog pass from the
    ///   sources and ``asymptotic`` the full-density pass. ``None`` for global
    ///   windows.
    /// - ``importance``: with ``importance=True``, the full-density pass that
    ///   estimated the windows' forward importances, with ``tallies``, the
    ///   names of the model's tallies it credited (empty when it credited the
    ///   flux in the window mesh: a model without tallies, or none of whose
    ///   tallies scored), ``unreached_tallies``, the model's tallies it never
    ///   scored and so did not credit, ``known_share``, the share of this
    ///   particle's window bins whose window came from an importance (the
    ///   rest kept their flux-based windows), ``unresolved_raised``, how
    ///   many of those flux-based windows were raised to the lowest window an
    ///   importance set in their energy group, ``peaks_lowered``, how many
    ///   of its windows sat more than ``max_split`` above the median of their
    ///   neighbours and were lowered to that, ``troughs_raised``, how
    ///   many sat more than ``max_split`` cubed below it and were raised to
    ///   that (the windows the source particles start in are never moved),
    ///   ``lobes``, for windows that depend on direction, a dict with
    ///   ``bins``, how many window bins have a direction lobe,
    ///   ``median_concentration`` and ``max_concentration`` (a lobe of
    ///   concentration k falls by e at about ``sqrt(2 / k)`` radians from its
    ///   peak) and ``median_share``, or ``None`` for windows without lobes (see
    ///   ``direction_lobes``), and ``tally_estimates``, the model's tallies
    ///   as the pass estimated them under its own windows: a dict by tally
    ///   name of ``mean`` and ``standard_deviation`` per bin and ``n_histories``
    ///   (tallies of more than 100,000 bins left out). A run with these
    ///   windows compares its tallies with them
    ///   (``tally_disagrees_with_generation``), and
    ///   ``tally_means_from_probe``, whether the bin means its scores were
    ///   weighted by came from the adapted mesh's probe rather than a first
    ///   quarter of the pass (whose histories and time its ``n_histories``
    ///   and ``transport_time`` count); ``None`` otherwise.
    /// - ``fine_energy_bins``: with ``energy_bins="auto"``, the groups both
    ///   passes scored this particle in (two per decade), or with
    ///   ``importance=True`` the groups its importance was estimated in (one
    ///   per decade or two), which these windows' ``energy_bins`` were merged
    ///   from; ``None`` otherwise.
    /// - ``window_relative_error``: for each window bin, flat in the order of
    ///   ``lower_bounds``, the relative error of the extrapolated flux the
    ///   window was built from, NaN where there is no window. The
    ///   extrapolation ``F (H / F)^(N - 1)`` multiplies the passes' errors by
    ///   about N, so a bin both passes resolved to 10% carries a window
    ///   uncertain by about half at N = 5. ``None`` for windows saved before it
    ///   was recorded.
    /// - ``source_scale``: the factor the windows were scaled by so the
    ///   source particles start at their survival weight
    ///   (``survival_factor * lower``) on average, the geometric mean over
    ///   4096 sampled source particles. Generation first scales each energy
    ///   group to its flux peak, which puts a point source in a void there
    ///   already (a factor of 1); a source spread over voxels of different
    ///   flux, such as a plasma, moves the windows. ``None`` for a particle no
    ///   source emits (the photons of a coupled run), whose windows stay
    ///   scaled to the flux peak, and for windows saved before it was
    ///   recorded.
    /// - ``mesh``: when the generation chose the window mesh (no ``mesh``
    ///   given), how: ``probe_shape``, the voxels of the coarse mesh a short
    ///   probe generation ran on (``None`` without a probe: windows not from
    ///   importances, or with ``targets``), ``probe_seconds``, its wall-clock
    ///   time, ``gradient``, along x, y and z the importance gradient
    ///   (e-folds per cm) below which 95% of the response crossed the probe's
    ///   voxel faces (``None`` without a probe, whose mesh is
    ///   mean-free-path cubes, or when the probe resolved no importance; a
    ///   probe without a gradient on any axis leaves the coarsest mesh,
    ///   about 1,000 near cubes), ``widths``,
    ///   the chosen voxel widths (cm), and ``probe_guided``, whether the
    ///   probe's windows stood in for the chosen mesh's flux passes, with its
    ///   importance pass refining under them (a model with tallies whose
    ///   probe's flux passes reached their relative error; otherwise the
    ///   chosen mesh ran its own). ``None`` for a mesh the generator was
    ///   given. After a density ramp, ``widths`` are the ramp's mesh and the
    ///   rest the first generation's probe.
    /// - ``density_ramp``: for windows from a density ramp (a model whose
    ///   ``optical_depth`` is above 50, too deep for one generation), one dict
    ///   per density they were generated at, in order, as a pass dict with
    ///   its ``density_factor``, the fraction of the model's density: the
    ///   first is the importance pass of a whole generation at that density,
    ///   each later one an importance pass under the windows before it
    ///   carried up, and the last is ``importance``. ``fiducial`` and
    ///   ``asymptotic`` are the first generation's. ``None`` otherwise.
    /// - ``decay_photons``: whether the model's photons were its decay
    ///   photons (``use_decay_photons=True``). Their windows aim at the dose
    ///   of every emitter as the run scores it, before any time correction
    ///   (``diagnose()`` notes it).
    /// - ``pilots``: the two short runs of the model's tallies after the
    ///   generation, each for 5% of its budget, that the windows' gain is
    ///   weighed against their generation with (``diagnose()``'s
    ///   ``analog_break_even``): ``generation_time``, the generation's
    ///   wall-clock seconds, these runs aside, and ``analog`` and
    ///   ``windowed``, the run without windows and the one under these
    ///   windows (all the generated ones), each with ``n_histories``,
    ///   ``transport_time`` and ``tally_estimates`` (as in ``importance``).
    ///   ``None`` for a model without tallies.
    ///
    /// A pass that stopped on ``total_particles`` or ``max_runtime`` with
    /// ``bin_relative_error`` above the target left these windows on a flux
    /// field that had not converged.
    #[getter]
    pub fn generation<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(g) = &self.generation else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("density_reduction", g.report.density_reduction)?;
        d.set_item("optical_depth", g.report.optical_depth)?;
        d.set_item(
            "fiducial",
            degvr_pass_dict(py, &g.report.fiducial, g.field)?,
        )?;
        d.set_item(
            "asymptotic",
            degvr_pass_dict(py, &g.report.asymptotic, g.field)?,
        )?;
        d.set_item(
            "fine_energy_bins",
            g.report.fine_energy_bins.get(g.field).cloned().flatten(),
        )?;
        d.set_item(
            "window_relative_error",
            g.report
                .window_relative_error
                .get(g.field)
                .filter(|e| !e.is_empty())
                .cloned(),
        )?;
        d.set_item(
            "source_scale",
            g.report.source_scale.get(g.field).copied().flatten(),
        )?;
        let local = match &g.report.local {
            Some(l) => {
                let ld = PyDict::new(py);
                ld.set_item("targets", l.targets.clone())?;
                ld.set_item("reverse", degvr_pass_dict(py, &l.reverse, g.field)?)?;
                let ramp = pyo3::types::PyList::empty(py);
                for (density, pass) in &l.ramp {
                    let pd = degvr_pass_dict(py, pass, g.field)?;
                    pd.set_item("density_factor", density)?;
                    ramp.append(pd)?;
                }
                ld.set_item("ramp", ramp)?;
                ld.set_item("corridor_voxels", l.corridor_voxels)?;
                ld.set_item("scored_voxels", l.scored_voxels)?;
                let importance = l
                    .importance
                    .as_ref()
                    .map(|p| degvr_pass_dict(py, p, 0))
                    .transpose()?;
                ld.set_item("importance", importance)?;
                Some(ld)
            }
            None => None,
        };
        d.set_item("local", local)?;
        let density_ramp = match &g.report.density_ramp {
            Some(steps) => {
                let ramp = pyo3::types::PyList::empty(py);
                for (density, pass) in steps {
                    let pd = degvr_pass_dict(py, pass, g.field)?;
                    pd.set_item("density_factor", density)?;
                    ramp.append(pd)?;
                }
                Some(ramp)
            }
            None => None,
        };
        d.set_item("density_ramp", density_ramp)?;
        let importance = g
            .report
            .importance
            .as_ref()
            .map(|p| -> PyResult<_> {
                let pd = degvr_pass_dict(py, p, g.field)?;
                pd.set_item("tallies", g.report.importance_tallies.clone())?;
                pd.set_item("unreached_tallies", g.report.importance_unreached.clone())?;
                pd.set_item(
                    "known_share",
                    g.report.importance_known_share.get(g.field).copied(),
                )?;
                pd.set_item(
                    "peaks_lowered",
                    g.report.importance_peaks_lowered.get(g.field).copied(),
                )?;
                pd.set_item(
                    "troughs_raised",
                    g.report.importance_troughs_raised.get(g.field).copied(),
                )?;
                pd.set_item(
                    "unresolved_raised",
                    g.report.importance_unresolved_raised.get(g.field).copied(),
                )?;
                let lobes = self
                    .inner
                    .direction_lobes
                    .as_ref()
                    .map(|lobes| -> PyResult<_> {
                        let mut k: Vec<f64> =
                            lobes.iter().flatten().map(|l| l.concentration).collect();
                        k.sort_by(f64::total_cmp);
                        let ld = PyDict::new(py);
                        ld.set_item("bins", k.len())?;
                        ld.set_item(
                            "median_concentration",
                            (!k.is_empty()).then(|| k[k.len() / 2]),
                        )?;
                        ld.set_item("max_concentration", k.last().copied())?;
                        let mut a: Vec<f64> = lobes.iter().flatten().map(|l| l.share).collect();
                        a.sort_by(f64::total_cmp);
                        ld.set_item("median_share", (!a.is_empty()).then(|| a[a.len() / 2]))?;
                        Ok(ld)
                    })
                    .transpose()?;
                pd.set_item("lobes", lobes)?;
                let estimates = PyDict::new(py);
                for e in &g.report.tally_estimates {
                    let ed = PyDict::new(py);
                    ed.set_item("mean", e.mean.clone())?;
                    ed.set_item("standard_deviation", e.standard_deviation.clone())?;
                    ed.set_item("n_histories", e.n_histories)?;
                    estimates.set_item(&e.tally, ed)?;
                }
                pd.set_item("tally_estimates", estimates)?;
                pd.set_item(
                    "tally_means_from_probe",
                    g.report.importance_tally_means_from_probe,
                )?;
                Ok(pd)
            })
            .transpose()?;
        d.set_item("importance", importance)?;
        let mesh = g
            .report
            .mesh
            .as_ref()
            .map(|m| -> PyResult<_> {
                let md = PyDict::new(py);
                md.set_item("probe_shape", m.probe_shape.map(|s| s.to_vec()))?;
                md.set_item("probe_seconds", m.probe_seconds)?;
                md.set_item("gradient", m.gradient.map(|g| g.to_vec()))?;
                md.set_item("widths", m.widths.to_vec())?;
                md.set_item("probe_guided", m.probe_guided)?;
                Ok(md)
            })
            .transpose()?;
        d.set_item("mesh", mesh)?;
        d.set_item("decay_photons", g.report.decay_photons)?;
        let run = |r: &yamc::model::PilotRun| -> PyResult<_> {
            let rd = PyDict::new(py);
            rd.set_item("n_histories", r.n_histories)?;
            rd.set_item("transport_time", r.transport_secs)?;
            let estimates = PyDict::new(py);
            for e in &r.tally_estimates {
                let ed = PyDict::new(py);
                ed.set_item("mean", e.mean.clone())?;
                ed.set_item("standard_deviation", e.standard_deviation.clone())?;
                ed.set_item("n_histories", e.n_histories)?;
                estimates.set_item(&e.tally, ed)?;
            }
            rd.set_item("tally_estimates", estimates)?;
            Ok(rd)
        };
        let pilots = g
            .report
            .pilots
            .as_ref()
            .map(|p| -> PyResult<_> {
                let pd = PyDict::new(py);
                pd.set_item("generation_time", p.generation_secs)?;
                pd.set_item("analog", run(&p.analog)?)?;
                pd.set_item("windowed", run(&p.windowed)?)?;
                Ok(pd)
            })
            .transpose()?;
        d.set_item("pilots", pilots)?;
        Ok(Some(d))
    }

    /// Check these windows on their own, before any run: the checks of
    /// ``Model.check_weight_windows()`` that need no source (a weight floor
    /// above some windows, steps larger than ``max_split`` between neighbouring
    /// voxels or energy groups, bins without a window) and, for windows
    /// ``Model.generate_weight_windows`` returned, how the generation went: a
    /// pass cut short before it converged (``generation_cut_short``), a
    /// density ramp whose first generation stopped before its tallies reached
    /// its target (``density_ramp_cut_short``), window bins whose
    /// extrapolated flux is uncertain by more than 100%
    /// (``noisy_windows``), photon windows a decay-photon model's generation
    /// aimed at every emitter before time correction
    /// (``decay_photons_not_time_corrected``), and a tally an analog run
    /// converges on so fast that the windows pay for their generation in one
    /// run only below 1% relative error on it, or never
    /// (``analog_break_even``). Returns findings, the dicts
    /// ``TransportResults.diagnose()`` describes.
    pub fn diagnose<'py>(&self, py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let mut findings = yamc::ww_diagnose::check_windows(&[&self.inner], &[], None);
        if let Some(g) = &self.generation {
            findings.extend(yamc::ww_diagnose::check_generation(
                &self.inner,
                &g.report,
                g.field,
            ));
        }
        findings
            .iter()
            .map(|f| crate::simulation::finding_dict(py, f))
            .collect()
    }

    /// Lower window bounds, flat over (group, voxel): index
    /// ``group * mesh.num_bins + voxel``, with ``voxel = (iz * ny + iy) * nx +
    /// ix``, so ``numpy.reshape(lower_bounds, (n_groups, nz, ny, nx))`` lays
    /// them out on the mesh. A negative bound marks a voxel without a window.
    #[getter]
    pub fn lower_bounds(&self) -> Vec<f64> {
        self.inner.lower_bounds.clone()
    }

    /// Upper window bounds, laid out as ``lower_bounds``.
    #[getter]
    pub fn upper_bounds(&self) -> Vec<f64> {
        self.inner.upper_bounds.clone()
    }

    /// Particle type these windows apply to (``"neutron"`` or ``"photon"``).
    #[getter]
    pub fn particle(&self) -> String {
        match self.inner.particle {
            ParticleType::Neutron => "neutron".to_string(),
            ParticleType::Photon => "photon".to_string(),
        }
    }

    /// A SHA-256 hex digest of everything that decides what these windows do:
    /// the mesh, particle, energy bins, bounds, direction lobes and settings. A run records
    /// the fingerprint of each particle's windows in ``results.runs`` (its
    /// ``weight_windows``), so results can be traced to the windows behind
    /// them; ``to_arrow`` and ``from_arrow`` keep it.
    #[getter]
    pub fn fingerprint(&self) -> String {
        self.inner.fingerprint()
    }

    /// Roulette survivor factor.
    #[getter]
    pub fn survival_factor(&self) -> f64 {
        self.inner.survival_factor
    }

    /// Maximum copies produced in one split event.
    #[getter]
    pub fn max_split(&self) -> u32 {
        self.inner.max_split
    }

    /// Absolute weight below which a particle plays roulette, the floor being
    /// its survivor weight.
    #[getter]
    pub fn weight_floor(&self) -> f64 {
        self.inner.weight_floor
    }

    /// Where the windows are checked: any of ``"collision"``, ``"entry"`` and
    /// ``"exit"``, or ``None`` for the default (``["collision", "entry"]``
    /// under surface tracking, ``["collision"]`` under delta tracking; see
    /// the class docstring). Settable, for example on generated windows:
    /// ``windows.checks = ["collision", "exit"]``.
    #[getter]
    pub fn checks(&self) -> Option<Vec<&'static str>> {
        let c = self.inner.checks?;
        Some(
            [
                (c.collision, "collision"),
                (c.entry, "entry"),
                (c.exit, "exit"),
            ]
            .into_iter()
            .filter_map(|(on, name)| on.then_some(name))
            .collect(),
        )
    }

    #[setter]
    pub fn set_checks(
        &mut self,
        #[gen_stub(override_type(
            type_repr = "typing.Sequence[typing.Literal[\"collision\", \"entry\", \"exit\"]] | None"
        ))]
        checks: Option<Vec<String>>,
    ) -> PyResult<()> {
        self.inner.checks = window_checks(checks.as_deref())?;
        Ok(())
    }

    /// At a voxel crossing, the factor the weight must be outside the window
    /// by before the check acts (1: whenever it is outside; default 3).
    /// Settable.
    #[getter]
    pub fn crossing_factor(&self) -> f64 {
        self.inner.crossing_factor
    }

    #[setter]
    pub fn set_crossing_factor(&mut self, factor: f64) -> PyResult<()> {
        if !(factor >= 1.0 && factor.is_finite()) {
            return Err(pyo3::exceptions::PyValueError::new_err(format!(
                "crossing_factor must be finite and at least 1, got {factor}"
            )));
        }
        self.inner.crossing_factor = factor;
        Ok(())
    }

    /// Whether the window at a point is blended between the centres of the
    /// eight voxels around it rather than taken from the voxel the point is
    /// in (see the constructor). Settable.
    #[getter]
    pub fn interpolated(&self) -> bool {
        self.inner.interpolated
    }

    #[setter]
    pub fn set_interpolated(&mut self, interpolated: bool) {
        self.inner.interpolated = interpolated;
    }

    /// Whether scatters are aimed at the tally regions the scattered
    /// particle can reach uncollided (see the constructor). Settable.
    #[getter]
    pub fn scatter_aim(&self) -> bool {
        self.inner.scatter_aim
    }

    #[setter]
    pub fn set_scatter_aim(&mut self, scatter_aim: bool) {
        self.inner.scatter_aim = scatter_aim;
    }

    /// Windows that depend on where a particle heads: per bin (``group *
    /// num_voxels + voxel``), ``None`` or the lobe of its importance over
    /// directions as ``(mean, concentration, scale, share)``. ``mean`` is the
    /// unit direction the importance peaks in, ``concentration`` how narrow
    /// the lobe is (a von Mises-Fisher concentration, at least 1), ``scale``
    /// the importance averaged over the directions particles enter the bin
    /// with, over its average over all directions, and ``share`` how much of
    /// the importance the lobe carries (0.1 to 0.9, measured per bin). The
    /// importance toward ``u`` is ``(1 - share) + share * g(u)`` of its
    /// average, ``g`` the lobe's density relative to an even one. ``scale``
    /// over it, at most 2 and at most ``1 / (1 - share)`` (off the directions
    /// particles entered with, the model is an extrapolation), is the factor
    /// on the window there. A particle heading into the lobe is worth more than
    /// the average there and meets a lower bound lowered by it, so it is not
    /// rouletted up to a weight far above what its path is worth; its upper
    /// bound stays, as copies split from it would head the same way and, along
    /// a duct, reach the tally together. One heading away meets both bounds
    /// raised. A prompt
    /// photon emitted evenly over directions in a bin with a lobe is sent into
    /// it more often, its weight divided by the importance toward the direction
    /// drawn, so tallies stay unbiased (a source's particles are not). Windows
    /// generated from importances get a lobe in each bin enough scores credit.
    /// ``None`` for one window in every direction. Settable, to a list of
    /// ``len(lower_bounds)`` lobes or ``None`` (windows that ignore direction).
    #[getter]
    #[allow(clippy::type_complexity)]
    pub fn direction_lobes(&self) -> Option<Vec<Option<([f64; 3], f64, f64, f64)>>> {
        self.inner.direction_lobes.as_ref().map(|lobes| {
            lobes
                .iter()
                .map(|l| l.map(|l| (l.mean, l.concentration, l.scale, l.share)))
                .collect()
        })
    }

    #[setter]
    #[allow(clippy::type_complexity)]
    pub fn set_direction_lobes(
        &mut self,
        lobes: Option<Vec<Option<([f64; 3], f64, f64, f64)>>>,
    ) -> PyResult<()> {
        let lobes = lobes.map(|lobes| {
            lobes
                .into_iter()
                .map(|l| {
                    l.map(|(mean, concentration, scale, share)| {
                        yamc::variance_reduction::DirectionLobe {
                            mean,
                            concentration,
                            scale,
                            share,
                        }
                    })
                })
                .collect()
        });
        let old = std::mem::replace(&mut self.inner.direction_lobes, lobes);
        if let Err(e) = self.inner.validate() {
            self.inner.direction_lobes = old;
            return Err(pyo3::exceptions::PyValueError::new_err(e));
        }
        Ok(())
    }

    /// The mesh the windows are defined on.
    #[getter]
    pub fn mesh(&self) -> PyRegularRectangularMesh {
        PyRegularRectangularMesh {
            internal: self.inner.mesh.clone(),
        }
    }

    /// Energy group edges in eV, or ``None`` for one group spanning all
    /// energies.
    #[getter]
    pub fn energy_bins(&self) -> Option<Vec<f64>> {
        self.inner.energy_bins.clone()
    }

    /// Write the windows to a VTK-HDF file for ParaView, as cell data on their
    /// mesh, NaN where a voxel has no window.
    ///
    /// Windows with energy bins get a set of arrays per group
    /// (``lower_bound_E0``, ...), with the group's edges as attributes.
    /// Beside ``lower_bound`` and ``upper_bound``, windows from
    /// ``Model.generate_weight_windows`` have ``window_relative_error``, how
    /// uncertain each window's flux is. Windows with ``direction_lobes`` have
    /// ``lobe_direction``, the unit vector each bin's importance peaks in
    /// (zero without a lobe, so ParaView's glyphs show the rest as arrows),
    /// ``lobe_concentration``, ``lobe_scale`` and ``lobe_share``.
    ///
    /// Args:
    ///     path: Output file path (recommended extension: ``.vtkhdf``).
    ///     results: A run with ``weight_window_maps=True`` that used these
    ///         windows. Its map is written beside them, an array per counter
    ///         (``checks``, ``split_copies``, ``roulette_kills``, ...), and
    ///         per tally where its scores came from (``second_moment_share
    ///         <tally>`` and ``mean_share <tally>``).
    ///     length_unit: Unit of the written positions, which files written
    ///         with the same unit share when they are opened together. The
    ///         data arrays do not change with it.
    ///
    /// Raises:
    ///     ValueError: ``results`` has no map for these windows' particle, or
    ///         its run used other windows.
    #[pyo3(signature = (path, *, results=None, length_unit="cm"))]
    pub fn to_vtkhdf(
        &self,
        path: std::path::PathBuf,
        results: Option<PyRef<'_, crate::simulation::PyTransportResults>>,
        #[gen_stub(override_type(type_repr = "typing.Literal['mm', 'cm', 'm', 'km']"))]
        length_unit: &str,
    ) -> PyResult<()> {
        let relative_error = self.generation.as_ref().and_then(|g| {
            let errors = g.report.window_relative_error.get(g.field)?;
            (!errors.is_empty()).then_some(errors.as_slice())
        });
        let run = results.as_ref().map(|results| {
            let maps = results.weight_window_maps.as_slice();
            (maps, results.inner.runs.as_slice())
        });
        yamc_vtkhdf::write_weight_windows(&path, &self.inner, relative_error, run, length_unit)
            .map_err(yani_python::vtkhdf_error)
    }

    /// The window a particle at ``position`` with ``energy`` gets, as
    /// ``(lower, upper)``, or ``None`` where it gets none: outside the mesh or
    /// the energy bins, or in a voxel without a window. With ``interpolated``
    /// it is the window blended between the voxel centres around
    /// ``position``.
    ///
    /// Args:
    ///     position: ``(x, y, z)`` in cm.
    ///     energy: Energy in eV.
    pub fn window(&self, position: [f64; 3], energy: f64) -> Option<(f64, f64)> {
        self.inner.window(position, energy)
    }

    /// Save the windows, with how they were generated, to an Arrow IPC file,
    /// for ``from_arrow`` to load in another session: generation is the
    /// expensive part of using weight windows.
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
        let generation = self
            .generation
            .as_ref()
            .map(|g| (g.report.clone(), g.field));
        let bytes = self
            .inner
            .to_arrow_bytes(generation.as_ref())
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        yani_python::file_io::write_or_return(py, path, &bytes)
    }

    /// Load windows that ``to_arrow`` saved, ``generation`` included.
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
        let (inner, generation) = WeightWindowBounds::from_arrow_bytes(&bytes)
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            inner,
            generation: generation.map(|(report, field)| WindowGeneration { report, field }),
        })
    }

    #[gen_stub(skip)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<yani_python::pickle::Reduced<'py>> {
        let state = slf.call_method0("to_arrow")?;
        yani_python::pickle::reduce(slf.as_any(), "from_arrow", state.extract()?)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "WeightWindowBounds(particle={}, n_groups={}, num_voxels={}, survival_factor={}, max_split={}, weight_floor={})",
            self.particle(),
            self.inner.n_groups(),
            self.inner.num_voxels(),
            self.inner.survival_factor,
            self.inner.max_split,
            yani_python::html_repr::num(self.inner.weight_floor),
        )
    }
}

/// DeGVR (Density-extrapolation Global Variance Reduction) weight-window
/// generator. Pass to ``Model.generate_weight_windows(...)``, which runs two
/// reduced-density passes internally and returns a ``WeightWindowBounds`` for a
/// clean production run.
///
/// Args:
///     mesh: RegularRectangularMesh the windows are generated on. None
///         (default): chosen at generation, over the geometry's bounding
///         box. With windows from importances (``energy_bins="auto"``, no
///         ``targets``), a short probe generation on about 8,000 cubes first
///         measures, along each axis, how fast the importance changes where
///         the response flows, and each axis gets voxels across which the
///         importance falls about fivefold: thin through a shield, wide across it, narrow
///         across a duct and long along it. No axis's voxels are more than 8
///         times wider than another's, and the mesh has 1,000 to 50,000
///         voxels. The probe takes a fifth of ``max_runtime``. When the
///         probe resolves no gradient, the problem was too deep for it, and
///         the mesh is the coarsest, about 1,000 near cubes, so the rest of
///         the generation spreads its histories over the fewest bins.
///         Otherwise (windows not from importances, or with ``targets``) the
///         voxels are cubes
///         about one mean free path of the source particle wide, at the
///         source energy, in its most attenuating material (about 10 cm for
///         14 MeV neutrons in concrete), with the same voxel limits; photons
///         made in the run follow the neutrons that make them, so a coupled
///         generation's cubes are the neutrons'. The windows' ``mesh`` is the
///         one chosen, and ``generation["mesh"]`` says how.
///     energy_bins: ``"auto"`` (default), energy group edges in eV,
///         ascending, or None for a single group of flux-based windows,
///         quicker to generate. Groups' windows are aligned to the
///         single-group windows: each group
///         takes its own extrapolated flux's shape only where that flux
///         attenuates with density (not where collisions build it up, as for
///         slowed-down neutrons) and is resolved (relative error below
///         100%), scaled to agree with the single-group windows there, and
///         the single-group windows elsewhere.
///         ``"auto"`` chooses the groups during generation: both passes score
///         each particle's flux in fine groups (two per decade), and adjacent
///         groups whose aligned windows agree within ``ratio`` in every voxel
///         are merged. The windows returned carry the chosen groups as their
///         ``energy_bins`` (each particle its own), and ``generation`` lists
///         the fine groups they were chosen from.
///     particle: ``"neutron"`` or ``"photon"``, or a list such as
///         ``["neutron", "photon"]`` to generate a window per particle from a
///         single coupled generation. A single string returns one
///         ``WeightWindowBounds``; a list returns a list, in the given order.
///         None (default): chosen at generation from the model, the particles
///         its sources emit, and photons too when it transports secondary
///         photons and a tally scores them (one with a photon filter or none),
///         neutrons first. One particle returns one ``WeightWindowBounds``;
///         both return a list.
///     density_reduction: Factor N; the fiducial pass uses ``density / N`` and
///         the asymptotic pass ``density / (N / 2)``. None (default) = auto:
///         N is computed from a particle-free optical-depth ray-trace of the
///         problem (source to deepest voxel; the max over requested particles).
///         Pass a float to override.
///     ratio: Upper/lower ratio of the generated windows (default 5).
///     survival_factor: Roulette survivor factor (default 3).
///     max_split: Maximum copies per split event (default 10).
///     weight_floor: Absolute weight floor (default 1e-38).
///     photon_energy: Representative photon energy in eV for the auto-N
///         ray-trace of a photon window. None (default) = auto: the source
///         energy for a photon source, else ~1 MeV for neutron-driven secondary
///         / decay photons. Only affects the auto ``density_reduction``, never
///         bias.
///     targets: Cells the windows should serve, for example a detector
///         behind a shield. None (default) makes global windows, which spread
///         the effort to reach every voxel evenly. With targets, generation
///         runs an analog pass from the sources and one from the targets, takes
///         the voxels where their fluxes' product is largest as the corridor
///         particles take to the targets, and raises the windows outside it, so
///         the effort goes along it; then it builds the windows through passes
///         at densities rising to the full one. For the particle the sources
///         emit, with given ``energy_bins``; or, with
///         ``particle=["neutron", "photon"]`` in a coupled run, for both: a
///         last full-density pass estimates each particle's forward importance
///         for the targets (the score a particle in each window bin goes on to
///         make, its photons' included), and both windows are the inverse of
///         it, on one scale, within 100-fold of the corridor's neutron
///         windows.
///     importance: Build windows from forward importances instead of the
///         extrapolated flux. None (default) is True with
///         ``energy_bins="auto"`` and False otherwise. After the two passes, one
///         more at full density, under the flux-based windows of the
///         importance's energy groups, credits what the model's tallies score
///         to the window bins the scoring track and its ancestors entered (a
///         photon's ancestors being the neutrons that made it), each score
///         weighted by the inverse of its bin's mean, so every bin of every
///         tally counts for the same relative error (a N1S tally's emitters
///         in one bin count as one, weighted by their summed mean, as parts
///         of one dose). A model without tallies
///         gets windows for the flux in every voxel of the mesh instead. Each
///         bin's window is the inverse of its importance. With
///         ``energy_bins="auto"`` the groups are chosen from the importances:
///         those of one group per decade or two, with the tallies' energy
///         edges, merged where they agree.
///         The extra pass runs at most as long as the two before it took,
///         for each energy group.
#[gen_stub_pyclass]
#[pyclass(
    module = "yamc._core",
    name = "WeightWindowGeneratorDeGVR",
    from_py_object
)]
#[derive(Clone)]
pub struct PyWeightWindowGeneratorDeGVR {
    pub inner: WeightWindowGeneratorDeGVR,
    /// Whether `particle` was given as a list (vs a single string). Records the
    /// caller's intent so the `particle` getter and `generate_weight_windows`
    /// return the matching shape (a list request always yields a list, even of
    /// one, while a string request yields a scalar). Not part of the serialized
    /// Rust config; a Python-ergonomics flag only.
    pub particle_is_list: bool,
    /// Whether `mesh` was left out, so `generate_weight_windows` chooses it
    /// (`Model::generate_weight_windows_on_adapted_mesh`); `inner.mesh` is a
    /// placeholder until then.
    pub mesh_auto: bool,
    /// Whether `particle` was left out, so `generate_weight_windows` chooses
    /// the particles from the model (`Model::default_window_particles`) and
    /// returns a list; `inner.particles` is a placeholder until then.
    pub particle_auto: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyWeightWindowGeneratorDeGVR {
    #[new]
    #[pyo3(signature = (mesh=None, energy_bins=Some(EnergyBinsArg::Text("auto".to_string())), particle=None, density_reduction=None, ratio=5.0, survival_factor=3.0, max_split=10, weight_floor=1e-38, photon_energy=None, targets=None, importance=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        #[gen_stub(override_type(type_repr = "RegularRectangularMesh | None"))] mesh: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(
            type_repr = "typing.Sequence[builtins.float] | typing.Literal['auto'] | None",
            imports = ("builtins", "typing")
        ))]
        energy_bins: Option<EnergyBinsArg>,
        #[gen_stub(override_type(
            type_repr = "typing.Optional[builtins.str | typing.Sequence[builtins.str]]",
            imports = ("builtins", "typing")
        ))]
        particle: Option<Bound<'_, PyAny>>,
        density_reduction: Option<f64>,
        ratio: f64,
        survival_factor: f64,
        max_split: u32,
        weight_floor: f64,
        photon_energy: Option<f64>,
        #[gen_stub(override_type(type_repr = "typing.Sequence[Cell] | None", imports = ("typing")))]
        targets: Option<Vec<pyo3::PyRef<'_, crate::geometry::PyCell>>>,
        importance: Option<bool>,
    ) -> PyResult<Self> {
        let particle_auto = particle.is_none();
        let (particles, particle_is_list) = parse_particles(particle)?;
        let targets: Vec<u32> = targets
            .unwrap_or_default()
            .iter()
            .map(|c| {
                c.id().ok_or_else(|| {
                    pyo3::exceptions::PyValueError::new_err("a target cell has no id")
                })
            })
            .collect::<PyResult<_>>()?;
        let (energy_bins, auto_energy_groups) = match energy_bins {
            None => (None, false),
            Some(EnergyBinsArg::Text(s)) if s == "auto" => (None, true),
            Some(EnergyBinsArg::Text(s)) => {
                return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                    "energy_bins must be a list of group edges in eV, 'auto' or None, not {s:?}"
                )));
            }
            Some(EnergyBinsArg::Edges(b)) => (Some(b), false),
        };
        // Local windows (`targets`) do not choose energy groups yet: with
        // them, "auto" is one group of the local method.
        let auto_energy_groups = auto_energy_groups && targets.is_empty();
        let mesh_auto = mesh.is_none();
        let inner = WeightWindowGeneratorDeGVR {
            mesh: match mesh {
                Some(m) => rectangular_mesh(m, "WeightWindowGeneratorDeGVR")?
                    .internal
                    .clone(),
                // Replaced by the model's default at generation.
                None => yamc_tallies::RegularRectangularMesh::new([0.0; 3], [1.0; 3], [1, 1, 1]),
            },
            energy_bins,
            particles,
            photon_energy,
            density_reduction,
            ratio,
            survival_factor,
            max_split,
            weight_floor,
            auto_energy_groups,
            targets,
            // Automatic groups are chosen from importances unless asked not
            // to: groups chosen from the flux's shape did not help.
            importance: importance.unwrap_or(auto_energy_groups),
        };
        inner
            .validate()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        Ok(Self {
            inner,
            particle_is_list,
            mesh_auto,
            particle_auto,
        })
    }

    /// Whether the windows come from forward importances (see the
    /// constructor).
    #[getter]
    pub fn importance(&self) -> bool {
        self.inner.importance
    }

    /// Density-reduction factor N (None = auto, computed at generation time).
    #[getter]
    pub fn density_reduction(&self) -> Option<f64> {
        self.inner.density_reduction
    }

    /// Representative photon energy (eV) for the auto-N ray-trace, or None (auto).
    #[getter]
    pub fn photon_energy(&self) -> Option<f64> {
        self.inner.photon_energy
    }

    /// Particle type(s), round-tripping the constructor form: a single
    /// ``"neutron"`` / ``"photon"`` string when a string was passed, else a
    /// ``list[str]`` in request order (a list request always reads back as a
    /// list, even of one).
    #[getter]
    pub fn particle<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        if self.particle_auto {
            return Ok(py.None().into_bound(py));
        }
        let names: Vec<String> = self.inner.particles.iter().map(|p| p.to_string()).collect();
        if self.particle_is_list {
            Ok(names.into_pyobject(py)?.into_any())
        } else {
            Ok(names
                .into_iter()
                .next()
                .unwrap()
                .into_pyobject(py)?
                .into_any())
        }
    }

    pub fn __repr__(&self) -> String {
        let dr = match self.inner.density_reduction {
            Some(n) => n.to_string(),
            None => "auto".to_string(),
        };
        let particles: Vec<&str> = self.inner.particles.iter().map(|p| p.as_str()).collect();
        let pe = match self.inner.photon_energy {
            Some(e) => e.to_string(),
            None => "auto".to_string(),
        };
        format!(
            "WeightWindowGeneratorDeGVR(particle={:?}, density_reduction={}, ratio={}, survival_factor={}, max_split={}, photon_energy={})",
            particles, dr, self.inner.ratio, self.inner.survival_factor, self.inner.max_split, pe,
        )
    }
}

/// Map a particle-type name to the enum, rejecting anything else.
pub(crate) fn particle_type_from_str(s: &str) -> PyResult<ParticleType> {
    s.parse().map_err(pyo3::exceptions::PyValueError::new_err)
}

/// `WeightWindowGeneratorDeGVR`'s `energy_bins`: group edges, or a word
/// (only `"auto"` is accepted). A Rust type of its own so the argument's
/// default, `"auto"`, can differ from an explicit `None`, one group.
#[derive(FromPyObject, IntoPyObject, Clone)]
pub enum EnergyBinsArg {
    Edges(Vec<f64>),
    Text(String),
}

/// Parse the DeGVR generator's `particle` argument into the resolved particle
/// list and whether it was given as a **list** (vs a single string): a single
/// string (`"photon"`) -> `(vec![Photon], false)`, a list of strings
/// (`["neutron", "photon"]`) -> `(vec![...], true)`, or `None` (defaults to
/// `(vec![Neutron], false)`). The is-list flag drives the return/getter shape so
/// a list request round-trips as a list even of one. A single string is tried
/// before the list form (a Python `str` is itself an iterable of 1-char strings,
/// so the order matters).
fn parse_particles(obj: Option<Bound<'_, PyAny>>) -> PyResult<(Vec<ParticleType>, bool)> {
    let Some(obj) = obj else {
        return Ok((vec![ParticleType::Neutron], false));
    };
    if let Ok(s) = obj.extract::<String>() {
        return Ok((vec![particle_type_from_str(&s)?], false));
    }
    if let Ok(list) = obj.extract::<Vec<String>>() {
        if list.is_empty() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "particle list must not be empty",
            ));
        }
        let particles = list
            .iter()
            .map(|s| particle_type_from_str(s))
            .collect::<PyResult<Vec<_>>>()?;
        return Ok((particles, true));
    }
    Err(pyo3::exceptions::PyTypeError::new_err(
        "particle must be a string or a list of strings ('neutron' / 'photon')",
    ))
}

/// Parse a Python `variance_reduction` value, one technique or a sequence of
/// them, into the Rust configuration, enforcing per-type multiplicity (at
/// most one `SurvivalBiasing`). One technique is taken as a list of one, so
/// what `generate_weight_windows` returns, a window or a list of them, can be
/// passed straight on. The per-entry `extract` keeps the door open for
/// further technique types.
/// The model's tallies as the generation of the first windows in `value`
/// that kept any estimated them (see `DeGVRReport::tally_estimates`): a run
/// with these windows compares its tallies with them. Empty for windows
/// built by hand or not from importances.
pub fn generation_tally_estimates(
    value: Option<&Bound<'_, PyAny>>,
) -> Vec<yamc::ww_diagnose::TallyEstimate> {
    let entries: Vec<Bound<'_, PyAny>> = match value {
        None => Vec::new(),
        Some(v) if v.is_none() => Vec::new(),
        Some(v) if v.is_instance_of::<PyWeightWindowBounds>() => vec![v.clone()],
        Some(v) => match v.try_iter() {
            Ok(it) => it.filter_map(Result::ok).collect(),
            Err(_) => Vec::new(),
        },
    };
    entries
        .iter()
        .filter_map(|e| e.extract::<PyWeightWindowBounds>().ok())
        .filter_map(|w| w.generation.map(|g| g.report.tally_estimates))
        .find(|e| !e.is_empty())
        .unwrap_or_default()
}

pub fn parse_variance_reduction(
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<VarianceReduction>> {
    let entries: Vec<Bound<'_, PyAny>> =
        match value {
            None => Vec::new(),
            Some(v) if v.is_none() => Vec::new(),
            Some(v)
                if v.is_instance_of::<PySurvivalBiasing>()
                    || v.is_instance_of::<PyWeightWindowBounds>()
                    || v.is_instance_of::<crate::simulation::PyDecayPhotonWeightWindows>() =>
            {
                vec![v.clone()]
            }
            Some(v) => {
                v.try_iter()
                    .map_err(|_| {
                        pyo3::exceptions::PyTypeError::new_err(format!(
                    "variance_reduction must be a SurvivalBiasing, a WeightWindowBounds, a \
                     DecayPhotonWeightWindows or a list of them (got {})",
                    v.get_type().name().map(|n| n.to_string()).unwrap_or_default()
                ))
                    })?
                    .collect::<PyResult<_>>()?
            }
        };
    let mut parsed = Vec::with_capacity(entries.len());
    let mut survival_count = 0usize;
    // Windows already taken, so a second one for the same particle is caught
    // here rather than silently shadowed. Only the first entry for a particle
    // is ever consulted at a collision, so two is ambiguous input: nothing
    // downstream can tell which the caller meant.
    let mut window_particles: Vec<ParticleType> = Vec::new();
    for entry in &entries {
        if let Ok(sb) = entry.extract::<PySurvivalBiasing>() {
            survival_count += 1;
            parsed.push(VarianceReduction::SurvivalBiasing(sb.inner));
        } else if let Ok(ww) = entry.extract::<PyWeightWindowBounds>() {
            let particle = ww.inner.particle;
            if window_particles.contains(&particle) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "variance_reduction may contain at most one WeightWindowBounds per \
                     particle type (got two for {particle:?}). Several entries are allowed \
                     so that one window can be given per particle; two for the same particle \
                     is ambiguous, and only the first would be applied."
                )));
            }
            window_particles.push(particle);
            parsed.push(VarianceReduction::WeightWindowBounds(Box::new(ww.inner)));
        } else if let Ok(w) =
            entry.extract::<PyRef<'_, crate::simulation::PyDecayPhotonWeightWindows>>()
        {
            parsed.push(VarianceReduction::DoseWindows(Box::new(w.inner.clone())));
        } else if entry.is_instance_of::<pyo3::types::PyList>()
            || entry.is_instance_of::<pyo3::types::PyTuple>()
        {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "variance_reduction entries must be SurvivalBiasing, WeightWindowBounds or \
                 DecayPhotonWeightWindows, not a list. generate_weight_windows returns a list (one window per particle) \
                 for a coupled generation: pass it as variance_reduction=windows, or add its \
                 entries to the list.",
            ));
        } else {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "variance_reduction entries must be SurvivalBiasing, WeightWindowBounds or \
                 DecayPhotonWeightWindows (got {})",
                entry.get_type().name()?
            )));
        }
    }
    if survival_count > 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "variance_reduction may contain at most one SurvivalBiasing entry (got {survival_count})"
        )));
    }
    let schedule_windows = parsed
        .iter()
        .filter(|v| matches!(v, VarianceReduction::DoseWindows(_)))
        .count();
    if schedule_windows > 1 {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "variance_reduction may contain at most one DecayPhotonWeightWindows (got \
             {schedule_windows})"
        )));
    }
    if schedule_windows == 1 && !window_particles.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "variance_reduction holds a DecayPhotonWeightWindows, which has the windows of \
             every particle and layout of its schedule, and a WeightWindowBounds as well: \
             keep one",
        ));
    }
    Ok(parsed)
}
