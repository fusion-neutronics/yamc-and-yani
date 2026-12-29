//! `TransmutationResults`: the per-timestep inventories a transmutation
//! produces, whether it was driven by transport or by a supplied spectrum.

use crate::stub::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList};
use std::collections::{BTreeMap, HashMap};
use yamc_nuclide::config::ChainUse;
use yani_transmute::uncertainty_report::InfoReport;
use yani_transmute::{Estimate, LineEstimate, TransmutationResults};

use crate::material::PyMaterial;

/// A quantity's value, and the spread the nuclear-data ensemble puts on it.
///
/// ``nominal`` is the unperturbed run, and is present whether or not
/// uncertainty was asked for. ``mean`` and ``standard_deviation`` are ``None`` below two
/// replicas: a spread over fewer than two samples is unmeasured, not zero, and
/// reporting it as zero would read as a quantity known exactly.
///
/// A quantity a decay photon intensity enters (contact dose, the photon
/// spectrum, and the decay heat through its gamma part) has a range rather
/// than one spread when the ``"decay_photon_lines"`` source is on, because
/// the decay data do not state how a nuclide's photon intensities are
/// correlated. ``standard_deviation`` is the lower end, every unstated correlation taken
/// as zero, and ``standard_deviation_correlated`` the upper end, every one taken as one;
/// ``standard_deviation_range`` gives both. For any other quantity, or with the source
/// off, the two are equal.
#[gen_stub_pyclass]
#[pyclass(name = "Estimate", frozen)]
#[derive(Clone)]
pub struct PyEstimate {
    inner: Estimate,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyEstimate {
    /// The quantity from the unperturbed inventory.
    #[getter]
    fn nominal(&self) -> f64 {
        self.inner.nominal
    }

    /// The ensemble mean, or None below two replicas.
    ///
    /// Worth comparing against ``nominal``: activity and decay heat are linear
    /// in the atom densities, so the two agree to within the sampling error,
    /// and a gap between them says the perturbation is biased rather than
    /// merely wide.
    #[getter]
    fn mean(&self) -> Option<f64> {
        self.inner.mean
    }

    /// The ensemble's sample standard deviation, or None below two replicas.
    ///
    /// The lower end of ``standard_deviation_range``: where the ``"decay_photon_lines"``
    /// source is drawn, the correlations the decay data leave unstated
    /// between a nuclide's photon intensities are taken as zero, which is the
    /// evaluation read literally.
    #[getter]
    fn standard_deviation(&self) -> Option<f64> {
        self.inner.standard_deviation
    }

    /// The ensemble's sample standard deviation with those correlations taken
    /// as one, or None below two replicas: within each nuclide the lines of a
    /// spectrum, the spectrum's normalisation and its lines, and its gamma and
    /// x-ray spectra all move together. The upper end of ``standard_deviation_range``.
    ///
    /// Evaluated on the same inventories as ``standard_deviation``, so the two differ by
    /// the line data alone. Equal to ``standard_deviation`` for activity, or when the
    /// ``"decay_photon_lines"`` source is not drawn.
    #[getter]
    fn standard_deviation_correlated(&self) -> Option<f64> {
        self.inner.standard_deviation_correlated
    }

    /// ``(standard_deviation, standard_deviation_correlated)``, the range every non-negative
    /// correlation between a nuclide's photon intensities gives, or None below
    /// two replicas.
    ///
    /// Negative correlations are not considered: what the intensities leave
    /// unstated is a shared normalisation, which moves every line it scales
    /// the same way and cannot anticorrelate them.
    #[getter]
    fn standard_deviation_range(&self) -> Option<(f64, f64)> {
        Some((
            self.inner.standard_deviation?,
            self.inner.standard_deviation_correlated?,
        ))
    }

    /// ``standard_deviation`` as a fraction of ``nominal``, or None if either is absent.
    #[getter]
    fn relative_standard_deviation(&self) -> Option<f64> {
        self.inner.relative_standard_deviation()
    }

    /// ``standard_deviation_correlated`` as a fraction of ``nominal``, or None if either
    /// is absent.
    #[getter]
    fn relative_standard_deviation_correlated(&self) -> Option<f64> {
        self.inner.relative_standard_deviation_correlated()
    }

    /// The standard error of ``standard_deviation``: how far another ensemble of the
    /// same size could put it, or None below four replicas.
    ///
    /// It allows for a heavy tail, ``Var(s^2) = s^4 (2/(n-1) + kappa/n)`` with
    /// ``kappa`` the sample excess kurtosis, so a lognormal-tailed quantity
    /// reads as less settled than a Gaussian one at the same replica count.
    #[getter]
    fn standard_deviation_standard_error(&self) -> Option<f64> {
        self.inner.standard_deviation_standard_error
    }

    /// How many replicas the ensemble held.
    #[getter]
    fn replicas(&self) -> usize {
        self.inner.replicas
    }

    /// The replicas' median, or None below two replicas.
    ///
    /// Read it beside ``mean`` where a channel's relative sigma is near one or
    /// above. Such a cross section is drawn from a lognormal whose median is
    /// ``1/sqrt(1 + sigma**2)`` of its mean (0.01 at sigma = 100), so its
    /// spread comes from a few very large draws: ``mean`` and ``standard_deviation``
    /// rest on the replicas that drew one, and ``median`` and ``interval``
    /// do not. Over the replicas as solved, Monte Carlo noise included.
    #[getter]
    fn median(&self) -> Option<f64> {
        self.inner.median
    }

    /// ``(low, high)``, the replicas' 15.87th and 84.13th percentiles, or None
    /// below two replicas.
    ///
    /// The interval a normal output gives as ``mean -/+ standard_deviation``. Off-centre
    /// on ``median`` for a skewed output, which ``standard_deviation`` cannot show.
    #[getter]
    fn interval(&self) -> Option<(f64, f64)> {
        self.inner.interval
    }

    /// The replicas' standard deviation as they were solved, before any Monte
    /// Carlo noise was removed, or None below two replicas. Equal to
    /// ``standard_deviation`` where no noise was measured.
    #[getter]
    fn replica_spread(&self) -> Option<f64> {
        self.inner.replica_spread
    }

    /// The standard deviation of the Monte Carlo noise removed from
    /// ``replica_spread``, so ``standard_deviation**2 = replica_spread**2 - noise**2``
    /// (floored at zero), or None where it was not measured.
    ///
    /// With transport replica weights each replica's tallied shift from the
    /// nominal is resolved only to the transport's history count. Each
    /// replica is solved a second time from the even half of the histories,
    /// and the spread of the difference measures that noise.
    #[getter]
    fn noise(&self) -> Option<f64> {
        self.inner.noise
    }

    /// Whether the noise removed exceeded a quarter of the variance left: the
    /// sigma is then mostly what more transport histories would sharpen.
    #[getter]
    fn noise_dominated(&self) -> bool {
        self.inner.noise_dominated()
    }

    fn __repr__(&self) -> String {
        let correlated = match (
            self.inner.standard_deviation,
            self.inner.standard_deviation_correlated,
        ) {
            (Some(low), Some(high)) if high != low => {
                format!(", standard_deviation_correlated={high:.4e}")
            }
            _ => String::new(),
        };
        let order = match (self.inner.median, self.inner.interval) {
            (Some(median), Some((lo, hi))) => {
                format!(", median={median:.4e}, interval=({lo:.4e}, {hi:.4e})")
            }
            _ => String::new(),
        };
        match (self.inner.standard_deviation, self.inner.standard_deviation_standard_error) {
            (Some(sigma), Some(se)) => format!(
                "Estimate(nominal={:.4e}, standard_deviation={:.4e} +/- {:.2e}{correlated}{order}, replicas={})",
                self.inner.nominal, sigma, se, self.inner.replicas
            ),
            (Some(sigma), None) => format!(
                "Estimate(nominal={:.4e}, standard_deviation={:.4e}{correlated}{order}, replicas={})",
                self.inner.nominal, sigma, self.inner.replicas
            ),
            (None, _) => format!(
                "Estimate(nominal={:.4e}, standard_deviation=None, replicas={})",
                self.inner.nominal, self.inner.replicas
            ),
        }
    }
}

impl From<Estimate> for PyEstimate {
    fn from(inner: Estimate) -> Self {
        Self { inner }
    }
}

/// One decay-photon line, with the ensemble's spread on its emission rate and
/// on the energy it is emitted at.
///
/// The set of lines is not the same in every replica: a nuclide that falls
/// below the density floor in one draw takes its lines out of that draw. The
/// spectrum is reported over the union, a line missing from a replica counts as
/// a zero in it, and ``emitting`` says how many replicas emitted it at all --
/// which is the difference between a line that is dim and a line that is
/// sometimes not there.
#[gen_stub_pyclass]
#[pyclass(name = "LineEstimate", frozen)]
#[derive(Clone)]
pub struct PyLineEstimate {
    inner: LineEstimate,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyLineEstimate {
    /// Nominal line energy [eV], the one the evaluation states. Lines are
    /// matched across replicas on it.
    #[getter]
    fn energy(&self) -> f64 {
        self.inner.energy
    }

    /// The mean energy the emitting replicas drew for this line [eV], or None
    /// below two of them. Equal to ``energy`` unless the
    /// ``"decay_photon_lines"`` source drew line energies.
    #[getter]
    fn energy_mean(&self) -> Option<f64> {
        self.inner.energy_estimate.mean
    }

    /// The sample standard deviation of the drawn energy over the emitting
    /// replicas [eV], or None below two of them. Zero unless the
    /// ``"decay_photon_lines"`` source drew line energies.
    #[getter]
    fn energy_standard_deviation(&self) -> Option<f64> {
        self.inner.energy_estimate.standard_deviation
    }

    /// Emission rate from the unperturbed inventory [photons/s].
    #[getter]
    fn nominal(&self) -> f64 {
        self.inner.estimate.nominal
    }

    /// The ensemble mean [photons/s], or None below two replicas.
    #[getter]
    fn mean(&self) -> Option<f64> {
        self.inner.estimate.mean
    }

    /// The ensemble's sample standard deviation [photons/s], or None below
    /// two replicas.
    ///
    /// The lower end of ``standard_deviation_range``: where the ``"decay_photon_lines"``
    /// source is drawn, the correlations the decay data leave unstated
    /// between a nuclide's photon intensities are taken as zero, which is the
    /// evaluation read literally.
    #[getter]
    fn standard_deviation(&self) -> Option<f64> {
        self.inner.estimate.standard_deviation
    }

    /// The ensemble's sample standard deviation with those correlations taken
    /// as one, or None below two replicas: within each nuclide the lines of a
    /// spectrum, the spectrum's normalisation and its lines, and its gamma and
    /// x-ray spectra all move together. The upper end of ``standard_deviation_range``.
    ///
    /// Evaluated on the same inventories as ``standard_deviation``, so the two differ by
    /// the line data alone. Equal to ``standard_deviation`` when the
    /// ``"decay_photon_lines"`` source is not drawn.
    #[getter]
    fn standard_deviation_correlated(&self) -> Option<f64> {
        self.inner.estimate.standard_deviation_correlated
    }

    /// ``(standard_deviation, standard_deviation_correlated)``, the range every non-negative
    /// correlation between a nuclide's photon intensities gives, or None below
    /// two replicas.
    ///
    /// Negative correlations are not considered: what the intensities leave
    /// unstated is a shared normalisation, which moves every line it scales
    /// the same way and cannot anticorrelate them.
    #[getter]
    fn standard_deviation_range(&self) -> Option<(f64, f64)> {
        Some((
            self.inner.estimate.standard_deviation?,
            self.inner.estimate.standard_deviation_correlated?,
        ))
    }

    /// ``standard_deviation`` as a fraction of ``nominal``, or None if either is absent.
    #[getter]
    fn relative_standard_deviation(&self) -> Option<f64> {
        self.inner.estimate.relative_standard_deviation()
    }

    /// ``standard_deviation_correlated`` as a fraction of ``nominal``, or None if either
    /// is absent.
    #[getter]
    fn relative_standard_deviation_correlated(&self) -> Option<f64> {
        self.inner.estimate.relative_standard_deviation_correlated()
    }

    /// The standard error of ``standard_deviation``, or None below four replicas (see
    /// ``Estimate.standard_deviation_standard_error``).
    #[getter]
    fn standard_deviation_standard_error(&self) -> Option<f64> {
        self.inner.estimate.standard_deviation_standard_error
    }

    /// How many replicas the ensemble held.
    #[getter]
    fn replicas(&self) -> usize {
        self.inner.estimate.replicas
    }

    /// Replicas that emitted this line at a positive rate.
    ///
    /// Below ``replicas`` when the emitter dropped out of some draws. A line
    /// with ``emitting`` far below ``replicas`` has a mean that is mostly
    /// zeros, and its spread says more about whether the line is there than
    /// about how bright it is.
    #[getter]
    fn emitting(&self) -> usize {
        self.inner.emitting
    }

    fn __repr__(&self) -> String {
        format!(
            "LineEstimate(energy={:.4e}, nominal={:.4e}, emitting={}/{})",
            self.inner.energy,
            self.inner.estimate.nominal,
            self.inner.emitting,
            self.inner.estimate.replicas
        )
    }
}

impl From<LineEstimate> for PyLineEstimate {
    fn from(inner: LineEstimate) -> Self {
        Self { inner }
    }
}

/// Which derived quantity an accessor is after.
#[derive(Clone, Copy)]
enum Derived {
    Activity,
    DecayHeat,
    ContactDose {
        quantity: yani_decay::DoseQuantity,
        /// From the quantity's own unit to the one asked for.
        factor: f64,
        build_up: yani_decay::BuildUp,
    },
}

/// Results from a transmutation calculation.
///
/// Contains material compositions at each timestep for all transmuted materials.
/// Index 0 is the initial composition, index i is after timestep[i-1], and a
/// negative step counts from the end: -1 is the final state.
///
/// A method given a ``material_id`` the result does not hold raises
/// ``KeyError``, and one given a step it does not reach ``IndexError``.
/// ``None`` means the run did not compute what was asked for.
#[gen_stub_pyclass]
#[pyclass(name = "TransmutationResults", subclass, from_py_object)]
#[derive(Clone)]
pub struct PyTransmutationResults {
    pub inner: TransmutationResults,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTransmutationResults {
    /// What the result rests on that the nuclear data does not give, per
    /// material ID.
    ///
    /// A product whose decay the decay library has no record for is never
    /// booked onto another nuclide: its fate is unknown, so it is counted as
    /// produced and kept out of the inventory (``get_material`` does not hold
    /// it). Fission in a nuclide the library gives no yields for has unknown
    /// products. Each material's entry is a dict:
    ///
    /// - ``decay_library``: the decay data the run read, as configured;
    /// - ``volume``: the material's volume in cm^3, or ``None``;
    /// - ``fate_unknown``: per nuclide, ``atoms_per_barn_cm`` at each state
    ///   (index 0 is the initial composition), ``production_rate`` over the
    ///   step that ends at each state (0 at the initial composition) and
    ///   ``activity_bound`` at each state, both per barn-cm per second, and ``produced_by`` (``"<parent> <reaction>"``,
    ///   ``"<parent> decay"`` or ``"<parent> fission"``). The bound holds
    ///   whatever the half-life: activity is never more than the largest
    ///   production rate so far, taken here over each step's average;
    /// - ``fission_without_yields``: per nuclide, its ``fission_rate`` over
    ///   the step that ends at each state, per barn-cm per second;
    /// - ``unknown_fission_share``: for the step that ends at each state, the
    ///   share of the whole fission rate whose products are unknown.
    ///
    /// Every list is indexed as ``times``; a per-step one is 0 at index 0.
    ///
    /// Every entry names a gap of the library the run read, which is what its
    /// evaluators would need to fill it. A material whose answer rests on
    /// nothing missing has empty ``fate_unknown`` atoms and no
    /// ``fission_without_yields``.
    #[getter]
    fn data_gaps<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        // The per-step lists are indexed as `times`, like every other: entry
        // 0 is the initial composition, which no step led to.
        let per_state = |v: &[f64]| {
            std::iter::once(0.0)
                .chain(v.iter().copied())
                .collect::<Vec<_>>()
        };
        let out = PyDict::new(py);
        for (id, gaps) in &self.inner.data_gaps {
            let d = PyDict::new(py);
            d.set_item("decay_library", gaps.decay_library.as_deref())?;
            d.set_item("volume", gaps.volume)?;
            let fate = PyDict::new(py);
            for (name, f) in gaps.produced() {
                let e = PyDict::new(py);
                e.set_item("atoms_per_barn_cm", f.atoms_per_barn_cm.clone())?;
                e.set_item("production_rate", per_state(&f.production_rate))?;
                e.set_item("activity_bound", f.activity_bound.clone())?;
                e.set_item("produced_by", f.produced_by.clone())?;
                fate.set_item(name, e)?;
            }
            d.set_item("fate_unknown", fate)?;
            let fission = PyDict::new(py);
            for (name, f) in &gaps.fission_without_yields {
                let e = PyDict::new(py);
                e.set_item("fission_rate", per_state(&f.fission_rate))?;
                fission.set_item(name, e)?;
            }
            d.set_item("fission_without_yields", fission)?;
            d.set_item(
                "unknown_fission_share",
                per_state(&gaps.unknown_fission_share),
            )?;
            out.set_item(id, d)?;
        }
        Ok(out)
    }

    /// Cumulative times [s], one per state: 0 for the initial composition,
    /// then the end of each step.
    ///
    /// Every per-step list and every ``step`` argument shares this index:
    /// ``step`` 0 is the initial composition and ``step`` ``i`` the state at
    /// ``times[i]``, which step ``i`` ends in. Something that belongs to a
    /// step rather than a state, such as its duration, its source rate or its
    /// reaction rates, is reported at the state the step ends in.
    ///
    /// Raises when a batch solved its materials on different timelines;
    /// ``get_material_times(material_id)`` gives each one's.
    #[getter]
    fn times(&self) -> PyResult<Vec<f64>> {
        self.one_timeline("times")?;
        Ok(self.inner.times.clone())
    }

    /// Cumulative times [s] of ``material_id``'s states, indexed as its
    /// per-step lists: ``times`` when every material shares one timeline, and
    /// that material's own when a batch solved materials on different ones.
    /// Empty if the material is not in the results.
    #[pyo3(name = "get_material_times")]
    fn times_of(&self, material_id: u32) -> PyResult<Vec<f64>> {
        self.known_material(material_id)?;
        Ok(self.inner.times_of(material_id).to_vec())
    }

    /// Duration of each step [s], indexed as ``times``: entry ``i`` is the
    /// step that ends at ``times[i]``, and entry 0, the initial composition
    /// that no step led to, is 0.
    ///
    /// Raises when a batch solved its materials on different timelines, as
    /// ``times`` does.
    #[getter]
    fn timesteps(&self) -> PyResult<Vec<f64>> {
        self.one_timeline("timesteps")?;
        Ok(std::iter::once(0.0)
            .chain(self.inner.timesteps.iter().copied())
            .collect())
    }

    /// Time since shutdown for each state, indexed as ``times``.
    ///
    /// Shutdown is the end of the material's last step with a non-zero source
    /// rate, so a cooling curve's x axis is one call; a state before it has a
    /// negative time. A schedule that never irradiates cools from the start.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     units (str): Time unit, ``"s"`` by default, or ``"h"``, ``"d"``,
    ///         ``"a"`` for years and the like.
    ///
    /// Returns:
    ///     list[float]: Empty if the material is not in the results, as for
    ///     ``step_materials``.
    ///
    /// Examples:
    ///     >>> # A single pulse then cooling: step 1 is shutdown, cooling follows.
    ///     >>> years = results.cooling_times(m.id, units="a")[2:]
    ///     >>> doses = [mat.contact_dose(units="uSv/h") for mat in results.step_materials(m.id)[2:]]
    #[pyo3(signature = (material_id, units="s"))]
    fn cooling_times(&self, material_id: u32, units: &str) -> PyResult<Vec<f64>> {
        self.known_material(material_id)?;
        let factor = yamc_units::convert("s", units).map_err(PyValueError::new_err)?;
        Ok(self
            .inner
            .cooling_times(material_id)
            .into_iter()
            .map(|t| t * factor)
            .collect())
    }

    /// The rate each step drove a material at, indexed as ``times``: entry
    /// ``i`` is the step that ends at ``times[i]``, zero for a cooldown, and
    /// entry 0, the initial composition, is zero.
    ///
    /// A spectrum solve (``Material.transmute``, ``transmute``) gives each
    /// material's own flux magnitude in n/cm^2/s, which differs between
    /// materials given their own schedules. ``Model.simulate_transmutation``
    /// gives the source strength in n/s, the same for every material.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///
    /// Returns:
    ///     List of rates, or None if the material is not in the results.
    fn get_source_rates(&self, material_id: u32) -> PyResult<Vec<f64>> {
        self.known_material(material_id)?;
        Ok(self
            .inner
            .get_source_rates(material_id)
            .map(|r| std::iter::once(0.0).chain(r.iter().copied()).collect())
            .unwrap_or_default())
    }

    /// Where a nuclide's uncertainty at one step comes from.
    ///
    /// Present when the run was asked for it with
    /// ``DataUncertainty(attribution=True)``, and ``None`` otherwise. A dict:
    ///
    /// - ``variance``: the total, resampled, the square of
    ///   ``get_nuclide_uncertainty``;
    /// - ``by_source``: each source alone, resampled the same way, so this
    ///   says how much is statistical and how much is each kind of nuclear
    ///   data. The sources are independent and these sum to the total;
    /// - ``unattributed``: what that sum leaves, interaction and sampling
    ///   noise, small when the attribution holds;
    /// - ``contributors``: first order, a list of ``(source, nuclide,
    ///   reaction, variance)``, the largest for this nuclide first. Within the cross sections
    ///   a nuclide's whole evaluation has ``reaction`` of ``None`` and each
    ///   channel alone names it; a half-life has ``None``. A decay branching
    ///   contributor is a two-mode parent's one degree of freedom, with
    ///   ``reaction`` of ``None``. It says which evaluation to look at; the
    ///   total is the resampled one.
    /// - ``linearity``: how well that first order explains the replicas, per
    ///   source and as ``"all"`` for every source together. Each replica's
    ///   first-order prediction is the nominal plus every sensitivity times
    ///   that replica's own change in its input, so no extra solve is made.
    ///   Per entry: ``r2`` (squared correlation between replicas and
    ///   predictions), ``residual_share`` (the share of the variance first
    ///   order does not account for), ``by_contributor`` (``{source:
    ///   {nuclide: r2}}``, each contributor's term alone), ``ranking_agrees``
    ///   (whether the first-order top contributor is also the best
    ///   correlated), and ``flagged`` (``residual_share`` above 0.1, or the
    ///   ranking disagrees: read the contributors with care). First order has
    ///   terms only for ``cross_sections``, ``half_life`` and
    ///   ``decay_branching``. ``None`` for every other source
    ///   (``flux_spectrum``, ``statistical``, ``decay_energy``,
    ///   ``decay_photon_lines``, ``fission_yield``), and for ``"all"`` when
    ///   any applied source is one of those; absent for a nuclide with no
    ///   spread. The default source set applies several of them, so with the
    ///   defaults ``"all"`` is ``None``: restrict ``DataUncertainty(sources=...)``
    ///   to ``cross_sections``, ``half_life`` and ``decay_branching`` (or a
    ///   subset) for an ``"all"`` entry.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: Nuclide name.
    ///     step: As in ``get_nuclide_uncertainty``: 0 is the initial
    ///         composition, which carries none.
    fn get_uncertainty_breakdown<'py>(
        &self,
        py: Python<'py>,
        material_id: u32,
        nuclide: &str,
        step: isize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let step = self.state(material_id, step)?;
        known_nuclide(nuclide)?;
        let Some(b) = self.inner.uncertainty_breakdown(material_id, nuclide, step) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("variance", b.variance)?;
        let by = PyDict::new(py);
        for (name, v) in &b.by_source {
            by.set_item(name, v)?;
        }
        d.set_item("by_source", by)?;
        d.set_item("unattributed", b.unattributed)?;
        d.set_item("contributors", b.contributors)?;
        let linearity = PyDict::new(py);
        for (source, l) in &b.linearity {
            match l {
                None => linearity.set_item(source, py.None())?,
                Some(l) => {
                    let e = PyDict::new(py);
                    e.set_item("r2", l.r2)?;
                    e.set_item("residual_share", l.residual_share)?;
                    let mut by: std::collections::BTreeMap<
                        &str,
                        std::collections::BTreeMap<&str, f64>,
                    > = std::collections::BTreeMap::new();
                    for ((s, n), r2) in &l.by_contributor {
                        by.entry(s.as_str()).or_default().insert(n.as_str(), *r2);
                    }
                    e.set_item("by_contributor", by)?;
                    e.set_item("ranking_agrees", l.ranking_agrees)?;
                    e.set_item("flagged", l.flagged)?;
                    linearity.set_item(source, e)?;
                }
            }
        }
        d.set_item("linearity", linearity)?;
        Ok(Some(d))
    }

    /// The statistical uncertainty of each transport-tallied reaction rate
    /// at one step.
    ///
    /// Present for ``Model.simulate_transmutation`` run with
    /// ``data_uncertainty`` including the ``"statistical"`` source, and
    /// ``None`` otherwise. Each entry is ``(nuclide, reaction, target, rate,
    /// standard_deviation)`` in 1/s per atom: a reaction total has ``target`` of ``None``,
    /// an isomeric partial names its final state. The rates are the tally's,
    /// scaled by the step's source rate, exactly as the step's solve used them
    /// before the branching fold.
    ///
    /// The rates are correlated, having been scored by the same histories,
    /// and the inventory sigmas are computed with those correlations. These
    /// standard deviations alone do not carry them.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: The step that ends at ``times[step]``, as
    ///         ``get_reaction_rates`` takes it.
    fn get_reaction_rate_uncertainty(
        &self,
        material_id: u32,
        step: isize,
    ) -> PyResult<Option<Vec<(String, String, Option<String>, f64, f64)>>> {
        let step = self.state(material_id, step)?;
        let step = self
            .inner
            .schedule_step(Some(material_id), step)
            .map_err(PyIndexError::new_err)?;
        let Some(covariance) = self.inner.rate_covariance.get(&material_id) else {
            return Ok(None);
        };
        let Some(&rate) = self
            .inner
            .get_source_rates(material_id)
            .and_then(|r| r.get(step))
        else {
            return Ok(None);
        };
        Ok(Some(
            (0..covariance.len())
                .map(|i| {
                    let label = &covariance.labels[i];
                    (
                        label.nuclide.clone(),
                        label.kind.clone(),
                        label.target.clone(),
                        covariance.rates[i] * rate,
                        covariance.standard_deviation(i) * rate,
                    )
                })
                .collect(),
        ))
    }

    /// How much of the multigroup collapse work was shared, or ``None`` for a
    /// transport-coupled solve, which does none.
    ///
    /// A dict with ``performed``, the collapses actually run, and
    /// ``requested``, one per distinct spectrum per material. Materials with
    /// the same spectrum, composition, temperature and shielding collapse to
    /// the same rates and share one, so ``performed`` below ``requested`` is
    /// the saving ``transmute`` made over solving them one at a time.
    #[getter]
    fn collapse_reuse<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let Some(reuse) = self.inner.collapse_reuse else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("performed", reuse.performed)?;
        d.set_item("requested", reuse.requested)?;
        Ok(Some(d))
    }

    /// The nuclear-data release of each library this calculation read, as a
    /// dict keyed by keyword, or by the folder's absolute path for a local
    /// release folder. A library is listed when the transmutation chain was
    /// built from it or the materials' cross sections were loaded from it,
    /// and not because another calculation in the same process read it. Each
    /// value is a dict
    /// with ``release`` (the release identifier), ``manifest_sha256`` (the
    /// hash of that release's manifest, which pins every file in it),
    /// ``format_version``, ``offline`` (True when the data origin was
    /// unreachable and the newest complete cached release was used, always
    /// False for a local folder), ``converters`` (every build that
    /// wrote the release's files, as its manifest lists them, such as
    /// ``"yani-python 0.22.1 (core 250c439e...)"``; empty for a release
    /// published before releases listed them), ``locally_processed`` and
    /// ``library``. A transmutation subsection read from a local directory
    /// that is not a release folder (one ``convert_transmutation`` wrote) is
    /// keyed by that directory's absolute path, with ``locally_processed``
    /// True, ``library`` and ``release`` the library and ``data_version`` its
    /// converter recorded, and ``manifest_sha256`` the sha256 of its files.
    /// For a release ``locally_processed`` is False and ``library`` empty.
    /// ``citations`` is what to cite for the library's data, a list of dicts
    /// with ``reference`` and ``doi`` (the references its makers ask for), and
    /// ``terms`` what its data is redistributed under; both are empty for a
    /// library converted under a name of its own. Cite every library a
    /// calculation read: see "Cite the nuclear data you use" on the nuclear
    /// data libraries page.
    #[getter]
    fn data_releases<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for (keyword, release) in &self.inner.data_releases {
            let d = PyDict::new(py);
            d.set_item("release", &release.release)?;
            d.set_item("manifest_sha256", &release.manifest_sha256)?;
            d.set_item("format_version", release.format_version)?;
            d.set_item("offline", release.offline)?;
            d.set_item("converters", &release.converters)?;
            d.set_item("locally_processed", release.locally_processed)?;
            d.set_item("library", &release.library)?;
            let citations = pyo3::types::PyList::empty(py);
            for c in &release.citations {
                let entry = PyDict::new(py);
                entry.set_item("reference", &c.reference)?;
                entry.set_item("doi", &c.doi)?;
                citations.append(entry)?;
            }
            d.set_item("citations", citations)?;
            d.set_item("terms", &release.terms)?;
            out.set_item(keyword, d)?;
        }
        Ok(out)
    }

    /// Number of steps; ``times`` and every per-step list hold one more
    /// entry, for the initial composition.
    ///
    /// Raises when a batch solved its materials on different timelines, as
    /// ``times`` does.
    #[getter]
    fn num_steps(&self) -> PyResult<usize> {
        self.one_timeline("num_steps")?;
        Ok(self.inner.num_steps())
    }

    /// Get the evolution of a specific nuclide over all timesteps.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: Nuclide name (e.g., "Co60").
    ///
    /// Returns:
    ///     List of atom densities [atoms/barn-cm] at each time point
    ///     (index 0 = initial, index i = after step i).
    fn get_nuclide_evolution(&self, material_id: u32, nuclide: &str) -> PyResult<Vec<f64>> {
        self.known_material(material_id)?;
        known_nuclide(nuclide)?;
        Ok(self
            .inner
            .get_nuclide_evolution(material_id, nuclide)
            .unwrap_or_default())
    }

    /// Get nuclide density at a specific timestep.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: Nuclide name (e.g., "U235").
    ///     step: Timestep index (0 = initial).
    ///
    /// Returns:
    ///     Atom density [atoms/barn-cm]; 0.0 for a nuclide it does not hold.
    fn get_nuclide_density(&self, material_id: u32, nuclide: &str, step: isize) -> PyResult<f64> {
        let step = self.state(material_id, step)?;
        known_nuclide(nuclide)?;
        Ok(self
            .inner
            .get_nuclide_density(material_id, nuclide, step)
            .unwrap_or(0.0))
    }

    /// Get the nuclear-data standard deviation on a nuclide density.
    ///
    /// The spread over an ensemble of solves with the activation cross sections
    /// resampled from their MF=33 covariance. In the same units as
    /// ``get_nuclide_density``, so the pair reads as ``mean ± sigma``. With
    /// transport replica weights the Monte Carlo noise of the replicas'
    /// tallies is removed from it (see ``get_nuclide_uncertainty_noise``).
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: Nuclide name (e.g., "Mn56").
    ///     step: Timestep index (0 = initial).
    ///
    /// Returns:
    ///     Standard deviation [atoms/barn-cm], or None if the transmutation was
    ///     run without ``data_uncertainty``. Step 0 is the initial composition,
    ///     whose only spread is that of the components given as a ``Range``.
    ///
    ///     A nuclide whose evaluation carries no covariance also reports 0.0.
    ///     That is not a claim of certainty -- check
    ///     ``get_data_uncertainty_info(material_id)["no_covariance_data"]``,
    ///     which lists exactly
    ///     those nuclides.
    fn get_nuclide_uncertainty(
        &self,
        material_id: u32,
        nuclide: &str,
        step: isize,
    ) -> PyResult<Option<f64>> {
        let step = self.state(material_id, step)?;
        known_nuclide(nuclide)?;
        Ok(self
            .inner
            .get_nuclide_uncertainty(material_id, nuclide, step))
    }

    /// Get the standard error of ``get_nuclide_uncertainty``: how far another
    /// ensemble of the same size could put that sigma.
    ///
    /// It allows for a heavy tail, through the replicas' sample kurtosis, so a
    /// lognormal-tailed density reads as less settled than a Gaussian one at
    /// the same replica count.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: Nuclide name.
    ///     step: As in ``get_nuclide_uncertainty``.
    ///
    /// Returns:
    ///     The standard error [atoms/barn-cm], or None if the transmutation was
    ///     run without ``data_uncertainty`` or with fewer than four replicas.
    ///     Step 0 reports 0.0 unless the composition was drawn.
    fn get_nuclide_uncertainty_standard_error(
        &self,
        material_id: u32,
        nuclide: &str,
        step: isize,
    ) -> PyResult<Option<f64>> {
        let step = self.state(material_id, step)?;
        known_nuclide(nuclide)?;
        Ok(self
            .inner
            .get_nuclide_uncertainty_standard_error(material_id, nuclide, step))
    }

    /// Get what ``get_nuclide_uncertainty`` is made of: the replicas' spread
    /// as solved, and the Monte Carlo noise removed from it.
    ///
    /// With transport replica weights, each replica's tallied shift from the
    /// nominal carries Monte Carlo noise, which inflates the replicas' spread
    /// at low history counts. Each replica is then solved a second time from
    /// the even half of the transport's histories, and the spread of the
    /// difference between the two solves measures that noise, independent of
    /// every data draw. ``get_nuclide_uncertainty`` is
    /// ``sqrt(replica_spread**2 - noise**2)``, zero where the noise is the
    /// larger.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: Nuclide name.
    ///     step: As in ``get_nuclide_uncertainty``.
    ///
    /// Returns:
    ///     ``(replica_spread, noise)`` [atoms/barn-cm], noise 0.0 where it was
    ///     not measured, or None if the transmutation was run without
    ///     ``data_uncertainty``. Step 0 has no noise.
    fn get_nuclide_uncertainty_noise(
        &self,
        material_id: u32,
        nuclide: &str,
        step: isize,
    ) -> PyResult<Option<(f64, f64)>> {
        let step = self.state(material_id, step)?;
        known_nuclide(nuclide)?;
        Ok(self
            .inner
            .get_nuclide_uncertainty_noise(material_id, nuclide, step))
    }

    /// Get the standard deviation of a nuclide's density at every timestep.
    ///
    /// Parallel to ``get_nuclide_evolution``, leading zero included, so the two
    /// can be zipped without an index correction.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: Nuclide name.
    ///
    /// Returns:
    ///     List of standard deviations [atoms/barn-cm], or None if the
    ///     transmutation was run without ``data_uncertainty``.
    fn get_nuclide_uncertainty_evolution(
        &self,
        material_id: u32,
        nuclide: &str,
    ) -> PyResult<Option<Vec<f64>>> {
        self.known_material(material_id)?;
        known_nuclide(nuclide)?;
        Ok(self
            .inner
            .get_nuclide_uncertainty_evolution(material_id, nuclide))
    }

    /// Every replica's inventory at one timestep.
    ///
    /// For a quantity that has to be evaluated per sample rather than from the
    /// mean. Activity, decay heat and the decay-photon spectrum are all
    /// functions of a whole inventory, so evaluating one of them once per entry
    /// here and taking the spread keeps the correlations between nuclides.
    /// Taking the mean inventory and evaluating once throws them away, and
    /// summing per-nuclide sigmas in quadrature assumes an independence that the
    /// resampling exists precisely to avoid assuming.
    ///
    /// These are the replicas as solved. With transport replica weights their
    /// spread still holds the Monte Carlo noise that the sigmas this class
    /// reports have removed (see ``get_nuclide_uncertainty_noise``).
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial, which has no ensemble).
    ///
    /// Returns:
    ///     List of ``{nuclide: density}`` dicts, one per replica, or None if the
    ///     transmutation was run without ``data_uncertainty``.
    fn get_uncertainty_inventories(
        &self,
        material_id: u32,
        step: isize,
    ) -> PyResult<Option<Vec<HashMap<String, f64>>>> {
        let step = self.state(material_id, step)?;
        Ok(self.inner.uncertainty_inventories(material_id, step))
    }

    /// Activity at one timestep [Bq], with the nuclear-data spread on it.
    ///
    /// Evaluated once per replica and summed within each, so the correlations
    /// between nuclides survive. Doing it any other way gives a plausible
    /// number that is wrong in a specific direction: evaluating from the mean
    /// inventory gives no spread at all, and adding the per-nuclide sigmas in
    /// quadrature double-counts a variance that partly cancels, since every
    /// Mn56 atom in an irradiated iron foil came out of an Fe56 atom.
    ///
    /// The volume is taken from the stored step material, so the nominal value
    /// and every replica are scaled by the same one.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition). The composition at
    ///         step 0 is an input, but each replica evaluates it with its own
    ///         sampled half-lives, so the activity at step 0 has a spread
    ///         whenever the ``"half_life"`` source is sampled, or the
    ///         composition was given with a ``Range``.
    ///     by_nuclide (bool): Return a ``dict[str, Estimate]`` instead of one
    ///         ``Estimate`` for the total. These do not add up to the total in
    ///         quadrature, and are not meant to.
    ///
    /// Returns:
    ///     Estimate | dict[str, Estimate] | None: None if the transmutation
    ///     was run without ``data_uncertainty``.
    ///
    ///     units (str): As ``Material.activity`` takes it: the total, ``"Bq"``
    ///         (the default) or a scaled one such as ``"TBq"``, needs the
    ///         material's ``volume``; per volume (``"Bq/cm3"``) or per mass
    ///         (``"Bq/kg"``) does not.
    ///
    /// Raises:
    ///     ValueError: if a total is asked for and the material has no
    ///         ``volume`` in cm^3, or ``units`` is not an activity.
    #[pyo3(signature = (material_id, step, *, by_nuclide=false, units="Bq"))]
    fn get_activity_uncertainty(
        &self,
        py: Python<'_>,
        material_id: u32,
        step: isize,
        by_nuclide: bool,
        units: &str,
    ) -> PyResult<Py<PyAny>> {
        let step = self.state(material_id, step)?;
        self.derived(
            py,
            material_id,
            step,
            by_nuclide,
            Derived::Activity,
            Some(units),
        )
    }

    /// Decay heat at one timestep [W], with the nuclear-data spread on it.
    ///
    /// See ``get_activity_uncertainty``: same ensemble, same rule, and the
    /// quantity the FNS decay-heat benchmarks are written against. A calculated
    /// band beside the measured one is what turns a C/E into a statement about
    /// whether the disagreement is larger than the data uncertainty allows.
    ///
    /// Args:
    ///     material_id: Material ID number.
    /// With the ``"decay_photon_lines"`` source on, each replica's gamma decay
    /// energy E_EM follows its drawn photon lines and continua rather than an
    /// independent ``"decay_energy"`` draw, so its gamma heat and its contact
    /// dose come from the same draw of one evaluation. E_EM moves by the drawn
    /// change in the photon energy per decay (each line's energy times its
    /// intensity, plus each continuum's energy integral), and the part of E_EM
    /// the tabulated spectra do not carry is held at nominal. The beta and
    /// alpha parts keep their ``"decay_energy"`` draws. The heat then has a
    /// range, ``Estimate.standard_deviation`` to ``Estimate.standard_deviation_correlated``, from the
    /// photon intensities' unstated correlations.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition). As in
    ///         ``get_activity_uncertainty``, step 0 has a spread whenever the
    ///         ``"half_life"``, ``"decay_energy"`` or ``"decay_photon_lines"``
    ///         source is sampled.
    ///     by_nuclide (bool): Return a ``dict[str, Estimate]`` of W by nuclide
    ///         instead of one ``Estimate`` for the total.
    ///
    /// Returns:
    ///     Estimate | dict[str, Estimate] | None: None if the transmutation
    ///     was run without ``data_uncertainty``.
    ///
    ///     units (str): As ``Material.decay_heat`` takes it: the total,
    ///         ``"W"`` (the default) or a scaled one such as ``"kW"``, needs the
    ///         material's ``volume``; per volume (``"W/cm3"``) or per mass
    ///         (``"W/kg"``) does not.
    ///
    /// Raises:
    ///     ValueError: if a total is asked for and the material has no
    ///         ``volume`` in cm^3, or ``units`` is not a power.
    #[pyo3(signature = (material_id, step, *, by_nuclide=false, units="W"))]
    fn get_decay_heat_uncertainty(
        &self,
        py: Python<'_>,
        material_id: u32,
        step: isize,
        by_nuclide: bool,
        units: &str,
    ) -> PyResult<Py<PyAny>> {
        let step = self.state(material_id, step)?;
        self.derived(
            py,
            material_id,
            step,
            by_nuclide,
            Derived::DecayHeat,
            Some(units),
        )
    }

    /// What each composition range does to a result: its value with the
    /// component at the low and at the high end of its ``Range``.
    ///
    /// The other ranges are at their middles and the nuclear data at its
    /// nominal values, so the difference between the two is that component's
    /// alone (and the balance's, which makes room for it). The two ends are
    /// solved in full, so they are exact whatever the size of the range. On a
    /// coupled transport run each end is transported too, on the nominal seed,
    /// so the difference also holds the Monte Carlo noise of those transports.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition).
    ///     quantity (str): ``"activity"``, ``"decay_heat"`` or
    ///         ``"contact_dose"``.
    ///     units (str | None): As ``Material.activity``, ``Material.decay_heat``
    ///         or ``Material.contact_dose`` takes it; ``None`` (the default)
    ///         for Bq, W or Gy/h.
    ///
    /// Returns:
    ///     dict[str, tuple[float, float]] | None: by composition key, the value
    ///     at the low and at the high end. ``None`` if the run drew no
    ///     composition range.
    ///
    /// Raises:
    ///     ValueError: if ``quantity`` or ``units`` is not one of these, or a
    ///         total in Bq or W is asked for and the material has no ``volume``.
    #[pyo3(signature = (material_id, step, quantity, *, units=None))]
    fn get_composition_effect(
        &self,
        material_id: u32,
        step: isize,
        quantity: &str,
        units: Option<&str>,
    ) -> PyResult<Option<std::collections::BTreeMap<String, (f64, f64)>>> {
        let step = self.state(material_id, step)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        let ends = self
            .inner
            .composition_effect(material_id, step, &chain, quantity, units)
            .map_err(PyValueError::new_err)?;
        Ok((!ends.is_empty()).then(|| {
            ends.into_iter()
                .map(|(key, low, high)| (key, (low, high)))
                .collect()
        }))
    }

    /// Contact dose rate at one timestep, with the nuclear-data spread on it.
    ///
    /// The one derived quantity here that is **not** linear in the atom
    /// densities. The material attenuates its own decay photons, so the
    /// emitters sit in the numerator and the whole inventory in the
    /// denominator: a replica that makes more of an emitter also absorbs more
    /// of it. Scaling the nominal dose by the density spread would report the
    /// activity's uncertainty, which is wrong by the whole value; evaluating
    /// per replica gets the cancellation for free.
    ///
    /// Needs no ``volume``, unlike the other three, because the estimate takes
    /// the material for a half-space.
    ///
    /// The band is the spread of the replicas' inventories (each with its own
    /// half-lives when the ``"half_life"`` source is on), and of their decay
    /// photon line intensities and energies and continuum normalisations when
    /// the ``"decay_photon_lines"`` source is on. The photon attenuation
    /// (XCOM), air energy absorption (NIST SRD 126), ICRP-116 dose
    /// coefficients and the build-up factors are held at their nominal values
    /// and contribute nothing to it.
    ///
    /// With the ``"decay_photon_lines"`` source on, the band is a range:
    /// ``Estimate.standard_deviation`` takes each nuclide's photon intensities as
    /// independent where the decay data state no correlation, and
    /// ``Estimate.standard_deviation_correlated`` as fully correlated (the lines of a
    /// spectrum, its normalisation and lines, and its gamma and x-ray
    /// spectra). ENDF/B-VIII.1 folds each spectrum's normalisation sigma into
    /// every line's, so a multi-line emitter's range there is wide;
    /// ``get_data_uncertainty_info`` names those spectra under
    /// ``decay_photon_spectra_folded``.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition). As in
    ///         ``get_activity_uncertainty``, step 0 has a spread whenever the
    ///         ``"half_life"`` or ``"decay_photon_lines"`` source is sampled.
    ///     units (str): As ``Material.contact_dose`` takes it: a rate in Sv
    ///         (``"uSv/h"``) for the effective dose, or in Gy (``"Gy/h"``, the
    ///         default) for the absorbed dose in air.
    ///     build_up (float | None): As ``Material.contact_dose`` takes it:
    ///         ``None`` (the default) for the tabulated build-up per line and
    ///         material, or a constant factor.
    ///     by_nuclide (bool): Return a ``dict[str, Estimate]`` instead of one
    ///         ``Estimate`` for the total.
    ///
    /// Returns:
    ///     Estimate | dict[str, Estimate] | None: None if the transmutation
    ///     was run without ``data_uncertainty``.
    #[pyo3(signature = (material_id, step, *, units="Gy/h", build_up=None, by_nuclide=false))]
    fn get_contact_dose_uncertainty(
        &self,
        py: Python<'_>,
        material_id: u32,
        step: isize,
        units: &str,
        build_up: Option<f64>,
        by_nuclide: bool,
    ) -> PyResult<Py<PyAny>> {
        let step = self.state(material_id, step)?;
        let (quantity, factor) =
            yani_decay::DoseQuantity::from_units(units).map_err(PyValueError::new_err)?;
        let build_up = yani_decay::BuildUp::new(build_up).map_err(PyValueError::new_err)?;
        self.derived(
            py,
            material_id,
            step,
            by_nuclide,
            Derived::ContactDose {
                quantity,
                factor,
                build_up,
            },
            None,
        )
    }

    /// The decay-photon spectrum at one timestep, line by line, with the
    /// nuclear-data spread on each emission rate.
    ///
    /// Ascending in energy and coincident lines summed, exactly as
    /// ``Material.decay_photon_spectrum`` returns them, and over the union of
    /// the lines the nominal run and every replica emit. A line a replica does
    /// not emit counts as a zero in it -- the same rule the densities follow,
    /// and the only one under which two lines' spreads are taken over the same
    /// sample -- and ``LineEstimate.emitting`` reports how many replicas
    /// emitted it, which is what the zero-fill would otherwise hide. Lines
    /// only, as there: a photon continuum is not a line and is not reported
    /// here.
    ///
    /// The band is the spread of the replicas' inventories (each with its own
    /// half-lives when the ``"half_life"`` source is on), and of each line's
    /// intensity per decay when the ``"decay_photon_lines"`` source is on.
    /// That source draws each line's energy too, so lines are matched across
    /// replicas on their nominal energy, and ``LineEstimate.energy_standard_deviation``
    /// gives the spread of the energy drawn. A line's rate spread is a range,
    /// ``LineEstimate.standard_deviation`` to ``LineEstimate.standard_deviation_correlated``, for the
    /// reason ``get_contact_dose_uncertainty`` gives.
    ///
    ///     >>> lines = results.get_decay_photon_spectrum_uncertainty(mid, step)
    ///     >>> [(l.energy, l.nominal, l.standard_deviation) for l in lines[:2]]
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition). As in
    ///         ``get_activity_uncertainty``, step 0 has a spread whenever the
    ///         ``"half_life"`` or ``"decay_photon_lines"`` source is sampled.
    ///
    ///     units (str): The unit of the emission rates, as
    ///         ``Material.decay_photon_spectrum`` takes it: ``"1/s"`` (the
    ///         total, the default), per volume (``"1/(s cm3)"``) or per mass
    ///         (``"1/(s kg)"``). Energies stay in eV.
    ///
    /// Returns:
    ///     list[LineEstimate] | None: None if the transmutation was run without
    ///     ``data_uncertainty``.
    ///
    /// Raises:
    ///     ValueError: if a total is asked for and the material has no
    ///         ``volume`` in cm^3.
    #[pyo3(signature = (material_id, step, *, units="1/s"))]
    fn get_decay_photon_spectrum_uncertainty(
        &self,
        material_id: u32,
        step: isize,
        units: &str,
    ) -> PyResult<Option<Vec<PyLineEstimate>>> {
        let step = self.state(material_id, step)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        Ok(self
            .inner
            .photon_spectrum_uncertainty_in(material_id, step, &chain, units)
            .map_err(PyValueError::new_err)?
            .map(|lines| lines.into_iter().map(PyLineEstimate::from).collect()))
    }

    /// Hydrogen and helium gas production in appm, at every time point.
    ///
    /// appm is gas atoms per million **initial** atoms of the material, so the
    /// denominator stays fixed as the material transmutes. The gas is what the
    /// inventory already holds: H1, H2, H3, He3 and He4 emitted by reactions
    /// and by decays, so tritium decaying to He3 during a cooldown shows up as
    /// He3 there.
    ///
    ///     >>> gas = results.get_gas_production(material_id=mid)
    ///     >>> gas["He4"][-1], gas["H"][-1]
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     produced (bool): Subtract the gas the material started with (water,
    ///         polymers, lithium compounds), the default, so index 0 is zero
    ///         and each value is what the schedule made by then. A nuclide
    ///         consumed faster than it is made reads negative, as H1 in water
    ///         can through H1(n,gamma)H2. ``False`` gives the gas present,
    ///         starting inventory included.
    ///
    /// Returns:
    ///     dict[str, list[float]] | None: appm keyed ``"H1"``, ``"H2"``,
    ///     ``"H3"``, ``"He3"``, ``"He4"`` and the totals ``"H"`` (H1 + H2 + H3)
    ///     and ``"He"`` (He3 + He4). Each list is parallel to ``times``, as
    ///     ``get_nuclide_evolution`` is: index 0 is the initial composition,
    ///     index i is after step i. None if the material is not in the results.
    ///
    /// Raises:
    ///     ValueError: if the chain the solve used has no entry for one of the
    ///         five gas nuclides. The solve follows an emitted particle only
    ///         when the chain has it, so that gas was dropped and a zero would
    ///         be wrong rather than measured. The message names the missing
    ///         nuclides.
    #[pyo3(signature = (material_id, *, produced=true))]
    fn get_gas_production(
        &self,
        material_id: u32,
        produced: bool,
    ) -> PyResult<Option<BTreeMap<String, Vec<f64>>>> {
        self.known_material(material_id)?;
        self.inner
            .gas_production(material_id, produced)
            .map_err(PyValueError::new_err)
    }

    /// Gas production in appm at one timestep, with the nuclear-data spread
    /// on it.
    ///
    /// See ``get_gas_production`` for the quantity. Evaluated on every
    /// replica's inventory against the composition it started from, the same in
    /// each unless one was given with a ``Range``, and the totals ``"H"`` and ``"He"`` are
    /// summed within a replica before the spread is taken, as
    /// ``get_activity_uncertainty`` does.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition).
    ///     produced (bool): As in ``get_gas_production``.
    ///
    /// Returns:
    ///     dict[str, Estimate] | None: keyed as ``get_gas_production``; None if
    ///     the transmutation was run without ``data_uncertainty``.
    ///
    /// Raises:
    ///     ValueError: as ``get_gas_production``, or if there is no such step.
    #[pyo3(signature = (material_id, step, *, produced=true))]
    fn get_gas_production_uncertainty(
        &self,
        material_id: u32,
        step: isize,
        produced: bool,
    ) -> PyResult<Option<BTreeMap<String, PyEstimate>>> {
        let step = self.state(material_id, step)?;
        Ok(self
            .inner
            .gas_production_uncertainty(material_id, step, produced)
            .map_err(PyValueError::new_err)?
            .map(|by_key| {
                by_key
                    .into_iter()
                    .map(|(key, estimate)| (key, PyEstimate::from(estimate)))
                    .collect()
            }))
    }

    /// What the nuclear-data uncertainty covered for one material, and what it
    /// did not.
    ///
    /// ``None`` when the transmutation was run without ``data_uncertainty``, or
    /// the material is not in the results.
    /// Otherwise a dict whose job is to make gaps visible rather than let them
    /// read as confidence:
    ///
    /// - ``perturbed`` / ``no_covariance_data``: which nuclides had usable
    ///   MF=33 covariance and which had none.
    /// - ``rate_fraction_covered_total``: the per-channel shares below,
    ///   averaged with each channel weighted by the production it drove (the
    ///   rate this run used times parent density): the share of the
    ///   production driven from energies where a covariance states a nonzero
    ///   variance. ``None`` on a decay-only schedule; on a transport run,
    ///   where the shares are of the dilute rate over the tally spectrum and
    ///   the covered share of the tallied production is not computed; and
    ///   under the ``1/E`` within-group weight (Rust API only), whose shares
    ///   are not exact where a covariance edge cuts a group. ``None`` too when
    ///   a channel is listed in ``partials_above_rate`` or
    ///   ``partials_below_rate``, whose rate is not the one its share is of:
    ///   the ``(n,n')`` of a nuclide with a metastable, whose rate is the
    ///   MF=10 production of the metastables while its covariance is MT 4's.
    ///   Read this before any sigma here. It is a different and much sharper
    ///   question than how many nuclides carry MF=33: an evaluation can state
    ///   covariance for every isotope in the material and none for the
    ///   channel making the product of interest, and the count then reads as
    ///   full coverage while the ensemble perturbs almost nothing.
    /// - ``rate_fraction_covered``: per nuclide and channel, the share of the
    ///   reaction rate from energies where the evaluation states a nonzero
    ///   variance for it, the rate being the dilute one on a dilute run and
    ///   the shielded one on a self-shielded run. Below one means part of the
    ///   rate carries no stated uncertainty and dilutes the sigma; on a
    ///   transport run it is a share of the dilute rate over the tally
    ///   spectrum, and the dilution applied differs from it. An
    ///   interval the covariance grid spans with a variance of zero counts as
    ///   uncovered: ENDF/B-VIII.1 W186 ``(n,gamma)`` states zero from 1e-5 eV
    ///   to 10 keV, where nearly all of its capture rate is. Every consumed
    ///   self-covariance block counts where it states a nonzero variance,
    ///   relative (LB=1 to 6), absolute (LB=0) and short-range (LB=8) alike.
    ///   Exact under the default flat within-group weight; under the ``1/E``
    ///   weight (Rust API only) the rate of a group a covariance edge cuts is
    ///   split by energy width, not lethargy, so the share is off there.
    /// - ``partials_above_rate``: per nuclide and channel, where the partial
    ///   rates the covariance was weighted with, zero variance intervals
    ///   included, add up to more than the rate it was divided by, their
    ///   ratio to it. Each entry is a channel whose sigma is overstated. Three
    ///   known causes: a tallied rate on a transport run, which the transport
    ///   can self-shield within its bins, against partials weighted flat
    ///   within each bin; a grafted ``(n,n')``, whose rate is the metastables'
    ///   MF=10 production while the partials are MT 4's; and the ``1/E``
    ///   within-group weight (Rust API only) with a covariance edge inside a
    ///   group. The share in ``rate_fraction_covered`` is of the fold's own
    ///   rate, not of the listed rate, and under the ``1/E`` weight it is off
    ///   as well wherever an edge cuts a group. On a channel derived through
    ///   an NC block, the partials of the reactions the block names are
    ///   checked the same way, and the check is also that they add up to the
    ///   one it derives over the block's range; a sum above it lands here.
    /// - ``partials_below_rate``: keyed the same way, where a covariance grid
    ///   spans the whole flux range and its partial rates add up to less than
    ///   the rate, their ratio to it: a channel whose sigma is understated.
    ///   The ``1/E`` weight gives one for a reaction falling with energy when
    ///   a covariance edge cuts a group. A grid that stops short of the flux
    ///   range cannot be checked from below, since rate from outside it
    ///   rightly leaves its partials short. A derived channel whose NC block
    ///   names reactions adding up to less than the one it derives lands here
    ///   too: ENDF/B-VIII.1 O16 ``(n,d)`` above 20 MeV, whose cross section
    ///   holds MT 660 to 669 while the block names 650 to 659.
    /// - ``derived_opposing_uncorrelated``: keyed the same way, for a channel
    ///   derived through an NC block whose terms name two reactions with
    ///   opposite signs, each with a variance of its own, and no covariance
    ///   between them: the ``[a, b]`` pairs. The absent block is read as zero,
    ///   since ENDF-102 33.3.2 a.1 lets a tape leave a zero covariance
    ///   unstated, and with opposing signs that reading sets the sigma.
    ///   FENDL-3.2d and TENDL-2017 H2 ``(n,2n)`` is ``σ_1 - σ_2 - σ_102`` and
    ///   folds to about 22% at 14 MeV and thousands of percent near
    ///   threshold, the tape's literal statement. Counted in ``has_gaps``.
    /// - ``lumped_covariance_not_assignable``: keyed ``"Nuclide MT852"``, a
    ///   lumped reaction (MT 851-870) with several components, to their kinds
    ///   (``"MT91"`` for one that is not a channel). ENDF-102 33.2.3 states
    ///   its covariance for the sum of the components and for none of them. A
    ///   lump with one component is that component, and its covariance is
    ///   folded as the component's. A lump an LTY=0 block names is folded
    ///   through that derivation, with its cross section the sum of its
    ///   components': ENDF/B-VIII.1 and TENDL-2017 U235 and U238 MT 4 is MT 51
    ///   plus MT 851. A component with no covariance of its own takes the
    ///   lump's relative perturbation, so the components of one lump move
    ///   together and their sum moves as the lump's covariance states, as
    ///   NJOY's ERRORR leaves a lump and SANDY applies it: ENDF/B-VIII.1,
    ///   FENDL-3.2d and JEFF-4.0 W180 to W186 give ``(n,2n)`` only as MT 852,
    ///   the sum of MT 16 and 41. A level sum with no covariance of its own is
    ///   derived from its levels, each reading its own blocks or its lump's,
    ///   so W186 ``(n,p)`` reads MT 855, the sum of MT 600 and 649. Listed
    ///   here is only a lump with a block that is not relative, absolute or
    ///   short-range, which states the sum's spread in barns and nothing of how
    ///   it splits, where the fold reaches a component; no library yani reads
    ///   has one. Counted in ``has_gaps``.
    /// - ``unsupported_layouts``: covariance blocks that were present but not
    ///   consumed, counted once per spectrum, so a run over several spectra
    ///   counts the same block once for each.
    /// - ``skipped_nc``: per nuclide, NC blocks (a covariance derived from
    ///   other reactions) that could not be derived. An LTY=0 block is
    ///   derived from the NI covariances of the reactions it names, cross
    ///   blocks included, over its own energy range: ENDF/B-VIII.1 O16
    ///   ``(n,p)`` is stated only that way. Left here are LTY 1 to 4 (a
    ///   covariance from a measurement's ratio to another evaluation's
    ///   standard, which no library yani reads states), a block in a
    ///   cross-reaction subsection, one whose list of reactions is empty or
    ///   does not match its coefficients, one whose own energy range is empty,
    ///   one naming a reaction with no cross section, and one met only
    ///   circularly.
    /// - ``skipped_cross_material``: per nuclide, blocks on a reaction the
    ///   fold reaches (a channel, or one a channel is derived from) that
    ///   correlate it with another evaluation, not applied: the evaluation
    ///   they name is not in the run (or carries no covariance, so its MAT is
    ///   not known), or one of the two reactions has no relative covariance to
    ///   correlate. A block naming the nuclide's own MAT is its own evaluation
    ///   and is folded. ``applied_cross_material``: the same count for the
    ///   blocks applied, whose two nuclides are drawn jointly, one draw per
    ///   replica shared by every material of the run. ``skipped_other_file``:
    ///   blocks whose partner is not a cross section, which no library yani
    ///   reads states.
    /// - ``mirrored_disagree``: keyed ``"Nuclide (n,a) (n,b)"``, where a pair
    ///   stored in both orientations has copies that are not each other's
    ///   transpose, the largest difference relative to the largest entry.
    ///   The copy in the lower MT's section is the one folded.
    /// - ``malformed_blocks``: covariance blocks not consumed because they
    ///   break ENDF-102's rules for their layout: arrays that disagree with
    ///   their declared sizes, an LB=0 to 2 block carrying a second energy
    ///   table, an LB=3 or 4 block without one or whose tables share no
    ///   energy range, or an LB=8 variance stated between two reactions.
    /// - ``covariance_source``: where each perturbed nuclide's covariance came
    ///   from, ``"<library>, MAT <n>"``, the library being the one its data
    ///   folder records (``"unknown"`` when none is recorded).
    /// - ``covariance_warnings``: perturbed nuclides whose library documents
    ///   a problem with this covariance, each with what it says and where:
    ///   every FENDL-3.2 covariance, which its own paper says should not be
    ///   used, and the ENDF/B-VIII.1 evaluations its release paper names (Fe,
    ///   Cr covariances reused from VIII.0; Cu with no fast-range covariance;
    ///   Ta, W, Pb resolved-resonance covariance flagged as too low; the Ta181
    ///   unresolved covariance overwritten). The evaluation is still sampled as
    ///   it is; any warning makes ``has_gaps`` true.
    /// - ``covariance_repaired``: nuclides the material can populate (bounded
    ///   at or above the solver's density floor over the schedule at nominal
    ///   rates; a replica's rates can sit above them) whose evaluated cell
    ///   covariance was not positive semi-definite past round-off, with a
    ///   channel a draw can move (a positive rate on a spectrum the schedule
    ///   irradiates with). Past round-off means the correlation matrix of the
    ///   cells has an eigenvalue below ``-m * 1e-12`` (``m`` the number of
    ///   cells with a positive stated variance), or a cell is stated with a
    ///   negative variance, or a zero one and a covariance to another cell.
    ///   The correlation matrix is replaced by the nearest correlation
    ///   matrix and rescaled by the evaluated sigmas, so every cell keeps its
    ///   evaluated sigma and only correlations move (a cell stated at zero or
    ///   negative variance is held at nominal); a channel folding several
    ///   cells can still be sampled at a sigma other than its evaluation's,
    ///   either way, and any makes ``has_gaps`` true.
    ///   ``covariance_repairs`` gives one dict per repaired populated nuclide
    ///   and spectrum, including repairs no draw can move, with ``lambda_min``
    ///   (the most negative eigenvalue of the cells' correlation matrix before
    ///   the repair), ``largest_correlation_change`` and
    ///   ``correlation_frobenius_change`` (the largest and the Frobenius
    ///   change of that correlation matrix), ``cells`` (in the coupled blocks
    ///   repaired), ``held_cells``, ``converged`` and, per channel keyed by
    ///   kind,
    ///   ``evaluated_variance`` (the folded diagonal as stated, which can be
    ///   negative), ``evaluated_sigma`` (``None`` when that variance is
    ///   negative) and ``sampled_sigma``. A repair of a nuclide outside the
    ///   populated bound has no dict; ``covariance_repaired_outside_bound``
    ///   names those with a channel a draw can move. The bound holds at
    ///   nominal rates only and a replica's rates can populate them, so any
    ///   also makes ``has_gaps`` true. On a self-shielded run a nuclide in
    ///   ``shielding_pointwise`` is listed wherever its field needed a repair,
    ///   since every partial it draws reaches its flux shapes.
    ///   ``covariance_repaired_reactions`` maps each of these nuclides to the
    ///   reactions (MT) its repair touched, each a dict of ``cells`` (whose
    ///   correlations moved), ``held_cells`` (held at nominal: their stated
    ///   variance is negative, or zero with a covariance, and no draw carries
    ///   it; every positive stated variance is kept) and
    ///   ``largest_correlation_change``. Each such nuclide is also named once
    ///   on standard error with its library, so the evaluation can be fixed.
    /// - ``worst_sigma_change``: the largest ``|sampled / evaluated sigma -
    ///   1|`` over the repaired channels of populated nuclides with a
    ///   positive rate on a spectrum the schedule irradiates with,
    ///   ``float('inf')`` when a repair gave a spread to a channel whose stated
    ///   variance is zero or negative. ``rate_weighted_sigma_change`` is the
    ///   weighted mean of ``|sampled / evaluated sigma - 1|`` over every
    ///   sampled channel of a populated nuclide, each weighted by its unit-flux
    ///   rate times its spectrum's fluence in the schedule times its parent's
    ///   initial density, so it covers first-generation reactions only (a
    ///   produced nuclide carries no weight), shows the decomposition's
    ///   round-off on matrices that needed no repair, and is ``None`` when no
    ///   weighted channel has an evaluated sigma. Both can be
    ///   ``float('inf')``, which strict JSON does not accept.
    /// - ``sigma_at_least_one`` / ``sigma_at_least_ten``: sampled channels of
    ///   populated nuclides with a positive rate on a spectrum the schedule
    ///   irradiates with, keyed ``"Nuclide (n,x)"``, whose folded relative
    ///   sigma as evaluated, before any repair, is at least one or ten. At that
    ///   width the answer depends on the lognormal chosen to carry the
    ///   evaluation's two moments, not on the evaluation alone.
    ///   ``sigma_at_least_one_outside_bound`` is the same for nuclides outside
    ///   the populated bound, whose wide channels a replica's draw can take
    ///   past it; the ten-or-more subset reads off its values.
    /// - ``lognormal_not_carried``: nuclides whose evaluated relative
    ///   covariance is not a lognormal's, keyed by nuclide, each with
    ///   ``cells`` (cells whose sampled sigma or correlation differs from the
    ///   evaluated one), ``largest_sigma_change`` (the largest
    ///   ``|sampled / evaluated sigma - 1|``), ``largest_correlation_change``
    ///   and ``log_space_repair`` (``None``, or a dict with the keys of a
    ///   repair above, of the log-space correlation matrix).
    ///   Two fully correlated cells with different sigmas, or an
    ///   anticorrelation with ``1 + C <= 0``, are not, and the nearest
    ///   lognormal is sampled: where the log-space covariance is not PSD its
    ///   correlation matrix is replaced by the nearest correlation matrix,
    ///   which keeps every sigma. A property of the distribution rather than a
    ///   defect of the data, so not a gap. ``flux_lognormal_not_carried`` is
    ///   the same for a stated flux covariance, keyed by spectrum index,
    ///   whose ``log_space_repair`` is always ``None``: a flux covariance's
    ///   log-space negative eigenvalues are clipped.
    /// - ``cross_material_adjusted``: keyed by a group of nuclides drawn jointly
    ///   through cross-material covariance, their names joined by ``+``
    ///   (``"U235+U238"``), where the covariance stated between their interval
    ///   averages is not admissible beside each one's own and the closest
    ///   admissible one was drawn instead, each own covariance kept exactly
    ///   and the correlations between the averages fitted to the stated ones
    ///   (each clipped to one first) in the Frobenius norm:
    ///   ``relative_change`` (``||X' - X|| / ||X||`` of the drawn against the
    ///   stated log-space covariance between the averages),
    ///   ``least_relative_change`` (the same with each stated entry only
    ///   clipped to a correlation of one: no admissible draw goes below it),
    ///   ``largest_stated_correlation`` (past one where an entry alone is
    ///   inadmissible), ``largest_correlation_change`` (the largest move of a
    ///   correlation from its stated value clipped to one), ``iterations``
    ///   and ``converged`` (the fit's; its result is admissible either way).
    ///   ENDF/B-VIII.1 U235 and U238 fission read about 0.31.
    ///   Counted in ``has_gaps``.
    /// - ``rates_sampled``: cross-section rate draws made, each read off one
    ///   draw of the nuclide's cross sections. ``rates_floored`` counts those
    ///   that came out negative and were floored at zero, which only a channel
    ///   subtracting reactions or reading an additive (absolute or
    ///   short-range) covariance can.
    /// - ``cross_section_points_floored``: the cross-section grid values a
    ///   replica's draw took below zero and that were floored at zero, over
    ///   every replica: with ``method="coupled"``, and on a self-shielded run,
    ///   whose replicas perturb the cross sections point by point.
    /// - ``shielding_recollapses`` / ``shielding_recollapse_seconds``: with
    ///   ``self_shielding_chord`` or ``self_shielding_shape`` and the
    ///   ``"cross_sections"`` source, each replica perturbs the cross sections
    ///   themselves and solves every shielded collapse again, so a larger
    ///   capture deepens its own flux dip and the elastic and total uncertainty
    ///   reach the rates through the shape. These count the collapses re-solved
    ///   (one per replica per collapse) and the seconds spent perturbing and
    ///   re-solving, summed over threads. ``shielding_pointwise`` names the
    ///   nuclides perturbed point by point: every partial (elastic among them)
    ///   from its covariance cells and, where they are sampled, its resonance
    ///   parameters, with its total rebuilt from the partials.
    ///   ``shielding_rate_level`` maps each nuclide of a shielded collapse that
    ///   is not to why: its cross sections enter the mixture total at nominal,
    ///   and its rates take their draw at the rate level on the re-solved shapes.
    /// - ``half_lives_perturbed`` / ``no_half_life_uncertainty``: with the
    ///   ``"half_life"`` source, which reachable unstable nuclides had their
    ///   half-life sampled and which state no sigma to sample from.
    ///   ``half_life_uncertainty_not_carried`` names those whose stated sigma
    ///   no draw can carry (not finite, or not finite relative to the
    ///   half-life), held at nominal and counted as a gap.
    ///   ``half_lives_sampled`` counts the draws made. Each is a lognormal
    ///   matched to the evaluation's mean and sigma, so none can go
    ///   non-positive and none is floored.
    /// - ``decay_energies_perturbed`` / ``no_decay_energy_uncertainty``: the
    ///   same for the ``"decay_energy"`` source, drawn per nuclide as a
    ///   lognormal with the stated mean and sigma, per component where the
    ///   data splits it. ``decay_energy_uncertainty_not_carried`` names those
    ///   with a sigma stated on a zero energy, or not finite, which no draw
    ///   can carry; that energy is held at nominal and counted as a gap.
    /// - ``decay_photon_lines_perturbed`` /
    ///   ``no_decay_photon_line_uncertainty``: the same for the
    ///   ``"decay_photon_lines"`` source, over the reachable unstable
    ///   nuclides with decay photon data.
    ///   ``decay_photon_line_uncertainty_not_carried`` names those with a
    ///   sigma stated on a zero value, or not finite, which no draw can carry;
    ///   that value is held at nominal and counted as a gap.
    ///   ``decay_photon_spectra_folded`` maps each perturbed nuclide with a
    ///   spectrum written the ENDF/B way (a normalisation of 1 with no sigma,
    ///   its sigma folded into every line's dRI) to the radiation of each such
    ///   spectrum (``"gamma"``, ``"xray"``). How much of those dRI the lines
    ///   share is not stated, so they are where most of the range between a
    ///   photon output's ``standard_deviation`` and ``standard_deviation_correlated`` comes from.
    /// - ``fission_yields_perturbed`` / ``no_fission_yield_uncertainty``: the
    ///   same for the ``"fission_yield"`` source, over the reachable
    ///   parents the run gives a fission rate (one that never fissions is
    ///   not drawn). ``fission_yield_uncertainty_not_carried`` names
    ///   those with a DY on a zero yield, or not finite, which is held while
    ///   the parent's other yields are drawn.
    ///   ``fission_yields_mapping_mismatch`` names those whose tape yields,
    ///   named and summed by the converter's rule, do not give back the yields
    ///   the solver reads; they are held rather than drawn through a mapping
    ///   their yields were not built with. Each is counted as a gap.
    /// - ``decay_branchings_perturbed``: with the ``"decay_branching"``
    ///   source, the reachable multi-mode parents whose split was sampled. Held
    ///   at their evaluated ratios, each a gap: ``no_decay_branching_uncertainty``
    ///   (no mode states a sigma, or one does beside two or more that do not)
    ///   and ``decay_branchings_too_wide`` (every mode that could move states
    ///   a sigma no ratio with its mean can have). Sampled but short of the
    ///   stated sigmas, each a gap too: ``decay_branchings_partly_held`` (one
    ///   or more modes held at their ratios, for such a sigma or for stating
    ///   none) and ``decay_branchings_sigma_adjusted`` (a mode drawn more than
    ///   0.1% from its stated sigma: the largest exceeds the sum of the
    ///   others', or the complement's needs a correlation non-negative ratios
    ///   cannot carry). ``decay_branchings_floored`` /
    ///   ``decay_branchings_sampled`` count draws whose complement was pulled
    ///   back above zero and draws made.
    /// - ``isomer_branchings_perturbed``: with the ``"isomer_branching"``
    ///   source, the reachable reactions, as ``"Parent reaction"``, whose
    ///   isomeric split was drawn from the MF=40 covariance of at least one of
    ///   their final states. ``no_isomer_branching_uncertainty`` lists those
    ///   whose split can move but whose evaluation states no MF=40 on any
    ///   state the run folds, held at their nominal shares, a gap.
    ///   ``isomer_branching_blocks_not_used`` gives, per parent, the MF=40
    ///   blocks not used, counted by why, a gap.
    ///   ``isomer_branching_covariance_repaired`` and
    ///   ``isomer_branching_lognormal_not_carried`` are the MF=40 matrices
    ///   repaired to the nearest correlation matrix (a gap) and those not a
    ///   lognormal's (not a gap), with the same entries as
    ///   ``covariance_repairs`` and ``lognormal_not_carried``.
    ///   ``isomer_production_sigma`` gives, as ``"Parent reaction Product"``,
    ///   the relative sigma MF=40 states for the product's production, folded
    ///   against the spectrum (the largest over the run's spectra).
    ///   ``isomer_branchings_sampled`` counts the draws, one per drawn parent
    ///   per replica. ``isomer_branchings_clipped`` gives, as
    ///   ``"Parent reaction Product"``, how many list draws (one per replica
    ///   per spectrum) scaled the product's drawn production back to the
    ///   drawn reaction total, the stated productions of its list having
    ///   come out above it; a product never clipped is absent.
    /// - ``damage_energy``: with ``displacement_damage=True`` and the
    ///   ``"cross_sections"`` source, per nuclide of the starting composition
    ///   ``{"explained": ..., "sigma": ...}``: the share of its stored MT=444
    ///   rate its reactions' deposits reproduce, the part a draw moves (the
    ///   rest, fission's share above all, is held, a gap), and the relative
    ///   sigma of its drawn damage-energy rate, each weighted over the spectra
    ///   by fluence.
    /// - ``statistical_rates``: with the ``"statistical"`` source on a
    ///   transport run, how many tallied rates were sampled from their
    ///   covariance; ``statistical_floored`` / ``statistical_sampled`` count
    ///   draws that came out negative and were floored.
    /// - ``resonance_parameters``: per nuclide with resonance parameters
    ///   (MF=2 and MF=32) and a rate in this run, how its resonance-range
    ///   uncertainty was sampled. ``method`` is ``"parameters sampled"``
    ///   (drawn per replica and the cross sections rebuilt from them, on a
    ///   transport run against the flux it tallied through the resonances) or
    ///   ``"first-order rows"`` (the MF=32 rows of ``covariance.arrow``),
    ///   ``reason`` why the parameters were not sampled (``None`` where they
    ///   were), and ``ranges`` one sampler report per sampled range:
    ///   ``isotope`` and ``range`` indices, the ``gaussian``, ``lognormal``
    ///   and ``held`` parameter counts, ``zero_mean_widths`` (widths stated
    ///   with a zero mean and a nonzero sigma, held at zero) and
    ///   ``negative_mean_widths`` (drawn as signed), each with ``index``,
    ///   ``location``, ``quantity``, ``value`` and ``sigma``,
    ///   ``zero_variance_with_covariance``, ``unattainable_pairs``, and
    ///   ``stated_repair`` / ``transformed_repair`` (the nearest-correlation
    ///   repair of the stated and of the log-space matrix, each with
    ///   ``lambda_min``, ``frobenius_change``, ``max_change``, ``parameters``,
    ///   ``iterations`` and ``converged``, ``None`` where none was needed).
    ///   How far the draws' parameter correlations are from the evaluated
    ///   ones, in the parameters themselves after both repairs and the
    ///   lognormal transform, reads off ``largest_correlation_change`` (the
    ///   largest change of one correlation) and
    ///   ``correlation_frobenius_change``, per range and per nuclide over its
    ///   ranges; every drawn parameter keeps its evaluated mean and sigma, so
    ///   that is the whole of the difference in the first two moments. Widths
    ///   stay lognormal, so a pair no lognormal carries
    ///   (``unattainable_pairs``) is where it is largest. Empty on a transport
    ///   run, which keeps the rows.
    /// - ``composition_ranges``: by composition key, the ``(low, high)`` each
    ///   component given as a ``Range`` was drawn over, and
    ///   ``composition_balance``, the component that takes up the change
    ///   (``None`` when none was drawn).
    /// - ``not_perturbed``: every input this run held at its nominal value,
    ///   such as any MF=32 resonance-parameter covariance neither sampled nor
    ///   in the library's ``covariance.arrow``, the photon and dose data, the
    ///   material composition that was not given as a ``Range``, any source
    ///   switched off, and, where they
    ///   applied, the cross sections a self-shielded run's mixture total holds
    ///   at nominal (``shielding_rate_level``), the flux's response to a
    ///   perturbed cross section on a transport run, and the per-branch decay
    ///   emission of a parent whose branching was drawn.
    /// - ``samples`` / ``converged`` / ``convergence`` / ``hit_cap`` /
    ///   ``stopped_early`` / ``unconverged``: how many replicas ran; whether
    ///   every tracked sigma reached the target, ``convergence``, for the
    ///   standard error of a sigma relative to it; whether the 1024-replica
    ///   cap stopped the run first; whether Ctrl-C stopped it at a block
    ///   boundary, with the replicas done then; and, worst first, every sigma that missed, as dicts of
    ///   ``output`` (``"density"``, ``"activity"``, ``"decay_heat"`` or
    ///   ``"decay_photon_rate"``), ``nuclide`` (``None`` for a total),
    ///   ``step`` and the ``relative_standard_error`` it reached. Listed with
    ///   a fixed ``samples`` too, where ``hit_cap`` is never set.
    /// - ``noise_removed`` / ``noisy``: whether the Monte Carlo noise in the
    ///   replicas' spread was measured and removed from every sigma (with
    ///   transport replica weights, each replica is solved a second time from
    ///   the even half of the transport's histories, see
    ///   ``get_nuclide_uncertainty_noise``), and, the largest share first,
    ///   every tracked sigma whose removed noise variance exceeded a quarter
    ///   of the variance left, as dicts of ``output``, ``nuclide``, ``step``,
    ///   ``replica_spread``, ``noise`` and ``standard_deviation`` (the sigma reported).
    ///   Those sigmas would sharpen most with more transport histories.
    ///
    /// Args:
    ///     material_id: Material ID number.
    fn get_data_uncertainty_info<'py>(
        &self,
        py: Python<'py>,
        material_id: u32,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.known_material(material_id)?;
        match self.inner.uncertainty_info.get(&material_id) {
            None => Ok(None),
            Some(info) => {
                let report = crate::data_uncertainty::report_to_python(py, &InfoReport(info))?;
                Ok(Some(report.cast_into()?))
            }
        }
    }

    /// What the self-shielding did for one material.
    ///
    /// Present for every material of a spectrum solve, shielded or not, and
    /// ``None`` for a transport-coupled solve or a material not in the
    /// results. ``chord_cm`` of ``None`` means the run was dilute and
    /// nothing was corrected; otherwise it says how: the ``method`` and
    /// ``chord_cm`` used, which nuclides were ``shielded``, which were
    /// ``not_shielded`` and why, and ``strongest_factor``, the smallest factor
    /// any group average was multiplied by. A run reporting ``1.0`` there
    /// shielded nothing in practice, which is a different statement from not
    /// having tried.
    ///
    /// ``would_shield`` is the other direction, and is filled only on a dilute
    /// run: nuclides whose own resonances are structured enough to have
    /// suppressed a reaction, each mapped to how strongly.
    ///
    /// It is an indicator, not a correction and not a bound. There is no
    /// geometry in it: the weight is ``1 / (1 + N * sigma_x)`` on that one
    /// reaction and that nuclide's own density, which fixes the background at
    /// 1/cm, while the correction proper uses ``1 / chord_cm`` against the
    /// material's total. So the number scales with how strongly a nuclide's own
    /// resonances could bite without predicting what a given lump would see,
    /// and it can sit either side of the real factor: a lump thinner than a
    /// centimetre of chord shields less, and a material whose other nuclides
    /// dominate the total at the resonance dips the flux further than this one
    /// reaction can express.
    ///
    /// On the FNS tungsten foil, ``would_shield`` reads 0.634 for W186 while
    /// the slowing-down correction on the same foil and spectrum saturates at
    /// 0.730 from a millimetre of chord upward. Read it as "this answer may be
    /// high, and this is a resonance absorber", which is the warning a dilute
    /// run should carry rather than silence. Read the size of the effect off a
    /// shielded run, by asking for one.
    ///
    /// Args:
    ///     material_id: Material ID number.
    fn get_self_shielding_info<'py>(
        &self,
        py: Python<'py>,
        material_id: u32,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.known_material(material_id)?;
        let Some(info) = self.inner.shielding_info.get(&material_id) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("method", info.method.clone())?;
        d.set_item("chord_cm", info.chord_cm)?;
        let mut shielded = info.shielded.clone();
        shielded.sort();
        shielded.dedup();
        d.set_item("shielded", shielded)?;
        let not = PyDict::new(py);
        for (name, why) in info.not_shielded.iter() {
            not.set_item(name, why)?;
        }
        d.set_item("not_shielded", not)?;
        d.set_item("strongest_factor", info.strongest_factor)?;
        let would = PyDict::new(py);
        for (name, factor) in info.would_shield.iter() {
            would.set_item(name, factor)?;
        }
        d.set_item("would_shield", would)?;
        Ok(Some(d))
    }

    /// Which transmutation products had their cross sections loaded, and
    /// which were left out below ``product_threshold``.
    ///
    /// A product is loaded once its atom fraction, or its share of the
    /// activity, decay heat or decay photon power, reaches the threshold at
    /// any state of the schedule; one left out is still produced, decays and
    /// is reported, and only its own neutron reactions are dropped.
    ///
    /// Keys: ``threshold``; ``rounds``, the screening solves run;
    /// ``closure``, how many nuclides with neutron reactions the chain
    /// reaches from the composition, which is what loading without screening
    /// fetched; ``loaded``, the sorted nuclides whose cross sections drive
    /// the solve; ``unavailable``, products that crossed the threshold but
    /// the library has no data for; ``below_threshold``, each product left
    /// out mapped to its largest atom fraction over the schedule; and
    /// ``dropped_fraction``, the sum of those, which bounds the share of the
    /// material's atoms the left-out reactions could have moved before
    /// multiplying by the share of them that react.
    ///
    /// ``None`` for a material not in the results, and for one a
    /// transport-coupled solve did not irradiate.
    ///
    /// Args:
    ///     material_id: Material ID number.
    fn get_product_screening_info<'py>(
        &self,
        py: Python<'py>,
        material_id: u32,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.known_material(material_id)?;
        let Some(info) = self.inner.product_screening.get(&material_id) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("threshold", info.threshold)?;
        d.set_item("rounds", info.rounds)?;
        d.set_item("closure", info.closure)?;
        d.set_item("loaded", info.loaded().into_iter().collect::<Vec<_>>())?;
        d.set_item(
            "unavailable",
            info.unavailable.iter().cloned().collect::<Vec<_>>(),
        )?;
        let below = PyDict::new(py);
        for (name, fraction) in &info.below_threshold {
            below.set_item(name, fraction)?;
        }
        d.set_item("below_threshold", below)?;
        d.set_item("dropped_fraction", info.dropped_fraction())?;
        Ok(Some(d))
    }

    /// How far each transport-coupled step's corrector moved from its
    /// predictor, against how far the transports' statistical noise alone
    /// would move it.
    ///
    /// A ``method="coupled"`` irradiation step runs two transports: one at
    /// the composition the step starts from, whose rates held constant
    /// predict the end of the step, and one at that prediction, after which
    /// the step is solved again with the rates running linearly in time from
    /// the first transport's to the second's. The prediction is first order
    /// in the step and the corrected answer second, so their difference
    /// measures the integration error. It also carries the two transports'
    /// Monte Carlo noise, which is worked out by solving the same pair again
    /// on rates drawn from each transport's statistical uncertainty. A
    /// difference well above its noise is integration error, which shorter
    /// steps would reduce; one at its noise says shorter steps would change
    /// nothing, and only more particles would.
    ///
    /// Each step's entry is a dict with ``density``, the largest
    /// ``|corrected - predicted| / corrected`` over the nuclides holding at
    /// least a millionth of the material's atoms, ``density_nuclide``, the
    /// nuclide it is on, ``density_noise``, the standard deviation the noise
    /// puts on that nuclide's difference (on the same relative scale),
    /// ``activity``, the difference weighted by each nuclide's decay
    /// constant, ``sum(lambda * |corrected - predicted|) / sum(lambda *
    /// corrected)``, and ``activity_noise``, the same measure of the noise
    /// part. A noise is ``None`` when a transport ran too few particles to
    /// estimate its uncertainty.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///
    /// Returns:
    ///     list[dict | None] | None: indexed as ``times``, entry ``i`` for the
    ///     step that ends there, and ``None`` for the initial composition and
    ///     for a decay-only step. ``None`` for a
    ///     material not in the results, and for every material of a solve that
    ///     is not transport-coupled, whose rates do not change over a step.
    ///
    /// Examples:
    ///     >>> estimates = results.get_step_estimates(material_id=1)
    ///     >>> for step, e in enumerate(estimates or []):
    ///     ...     if e is not None:
    ///     ...         print(step, e["density_nuclide"], e["density"], e["density_noise"])
    fn get_step_estimates<'py>(
        &self,
        py: Python<'py>,
        material_id: u32,
    ) -> PyResult<Option<Bound<'py, PyList>>> {
        self.known_material(material_id)?;
        let Some(steps) = self.inner.step_estimates.get(&material_id) else {
            return Ok(None);
        };
        let out = PyList::empty(py);
        out.append(py.None())?;
        for estimate in steps {
            let Some(e) = estimate else {
                out.append(py.None())?;
                continue;
            };
            let d = PyDict::new(py);
            d.set_item("density", e.density)?;
            d.set_item("density_nuclide", e.density_nuclide.as_deref())?;
            d.set_item("density_noise", e.density_noise)?;
            d.set_item("activity", e.activity)?;
            d.set_item("activity_noise", e.activity_noise)?;
            out.append(d)?;
        }
        Ok(Some(out))
    }

    /// Get material composition at a specific timestep as a dict.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial).
    ///
    /// Returns:
    ///     Dict of nuclide -> density [atoms/barn-cm].
    fn get_material_nuclides(
        &self,
        material_id: u32,
        step: isize,
    ) -> PyResult<HashMap<String, f64>> {
        let step = self.state(material_id, step)?;
        let mat = self
            .inner
            .get_material(material_id, step)
            .expect("state() checked it");
        Ok(mat.nuclides.clone())
    }

    /// Get material composition at a specific timestep.
    ///
    /// The material keeps ``material_id``, so it can stand in for the
    /// original in a model. Placed beside the original it needs an id of its
    /// own, since a geometry refuses two different materials with one id.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial).
    ///
    /// Returns:
    ///     Material object with composition at that timestep.
    fn get_material(&self, material_id: u32, step: isize) -> PyResult<PyMaterial> {
        let step = self.state(material_id, step)?;
        let mat = self
            .inner
            .get_material(material_id, step)
            .expect("state() checked it");
        Ok(PyMaterial {
            internal: mat.clone(),
        })
    }

    /// Composition at every state, indexed as ``times``: entry 0 is the
    /// initial composition and entry ``i`` the state step ``i`` ends in, so
    /// ``zip(results.cooling_times(mid), results.step_materials(mid))`` pairs
    /// each with its time. Each keeps ``material_id``, as ``get_material``
    /// says.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///
    /// Returns:
    ///     List[Material]: One material per state.
    fn step_materials(&self, material_id: u32) -> PyResult<Vec<PyMaterial>> {
        self.known_material(material_id)?;
        Ok(self
            .inner
            .materials(material_id)
            .iter()
            .map(|m| PyMaterial {
                internal: m.clone(),
            })
            .collect())
    }

    /// Final composition for a material, after the last step. It keeps
    /// ``material_id``, as ``get_material`` says.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///
    /// Returns:
    ///     Material at the end of the schedule.
    fn get_final_material(&self, material_id: u32) -> PyResult<PyMaterial> {
        self.known_material(material_id)?;
        let mat = self
            .inner
            .get_final_material(material_id)
            .expect("known_material() checked it");
        Ok(PyMaterial {
            internal: mat.clone(),
        })
    }

    /// Cumulative NRT displacements per atom (dpa) over the schedule.
    ///
    /// Present when the transmute call was given
    /// ``displacement_damage=True``, and ``None`` otherwise. One value per
    /// state, aligned with ``times``: entry 0 is the initial composition and
    /// is zero, and entry ``i`` is the total after schedule step ``i - 1``.
    /// Cooldowns add nothing.
    ///
    /// For an element ``X`` it is the damage energy deposited per atom of
    /// ``X``, from ``X``'s own nuclides, converted with ``X``'s displacement
    /// threshold energy as ``0.8 * E_damage / (2 * E_d)`` (the NRT model,
    /// ASTM E521). The material total, with ``element`` omitted, is the
    /// atom-fraction-weighted sum over elements: each element's recoils are
    /// treated as slowing down among atoms of their own kind, which reduces to
    /// the elemental value for a pure element and leaves out energy transfer
    /// between elements in a cascade. MT=444 is already integrated over the
    /// recoil spectrum, so the per-recoil threshold steps of the NRT model
    /// (no displacement below ``E_d``, one up to ``2 * E_d / 0.8``) are not
    /// applied, which is the standard practice for a damage-energy cross
    /// section. The ``E_d`` used and its source are in
    /// ``get_displacement_damage_info``, and the nuclear-data spread, when
    /// ``data_uncertainty`` was given too, in ``get_dpa_uncertainty``.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     element: Element symbol, e.g. ``"W"``, for that element's dpa;
    ///         omit it for the material total.
    ///
    /// Returns:
    ///     List of cumulative dpa, one per state, or None if damage was not
    ///     asked for or the material is not in the results.
    ///
    /// Raises:
    ///     ValueError: If ``element`` has no dpa: it is not in the material
    ///         on an irradiated step, or it has no displacement threshold
    ///         energy. With ``element`` omitted, if an element the material
    ///         starts with has none, naming it and its atom fraction: each
    ///         other element's dpa is still given.
    #[pyo3(signature = (material_id, element = None))]
    fn get_dpa(&self, material_id: u32, element: Option<&str>) -> PyResult<Option<Vec<f64>>> {
        self.known_material(material_id)?;
        let Some(damage) = self.inner.get_displacement_damage(material_id) else {
            return Ok(None);
        };
        match element {
            None => damage
                .total_dpa()
                .map(|dpa| Some(dpa.to_vec()))
                .map_err(PyValueError::new_err),
            Some(el) => damage
                .element_dpa
                .get(el)
                .cloned()
                .map(Some)
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "no dpa for element {el:?}; elements with dpa: {}",
                        damage
                            .element_dpa
                            .keys()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                }),
        }
    }

    /// Cumulative damage energy deposited per atom [eV] over the schedule.
    ///
    /// The quantity dpa is computed from, kept separate so the displacement
    /// model can be changed without the data: each nuclide's MT=444
    /// damage-energy cross section [eV barn] folded against the pulse
    /// spectrum by the same collapse as the reaction rates, times the flux
    /// magnitude and the step duration, at each step's composition. Indexed
    /// as ``get_dpa``. For an element it is per atom of that element; the
    /// material total weights the elements by atom fraction, so it is per atom
    /// of the material.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     element: Element symbol for that element's damage energy; omit it
    ///         for the material total.
    ///
    /// Returns:
    ///     List of cumulative damage energy [eV per atom], one per state, or
    ///     None if damage was not asked for or the material is not in the
    ///     results.
    ///
    /// Raises:
    ///     ValueError: If ``element`` is not in the material on an irradiated
    ///         step.
    #[pyo3(signature = (material_id, element = None))]
    fn get_damage_energy(
        &self,
        material_id: u32,
        element: Option<&str>,
    ) -> PyResult<Option<Vec<f64>>> {
        self.known_material(material_id)?;
        let Some(damage) = self.inner.get_displacement_damage(material_id) else {
            return Ok(None);
        };
        match element {
            None => Ok(Some(damage.damage_energy.clone())),
            Some(el) => damage
                .element_damage_energy
                .get(el)
                .cloned()
                .map(Some)
                .ok_or_else(|| {
                    PyValueError::new_err(format!(
                        "no damage energy for element {el:?}; elements present: {}",
                        damage
                            .element_damage_energy
                            .keys()
                            .cloned()
                            .collect::<Vec<_>>()
                            .join(", ")
                    ))
                }),
        }
    }

    /// NRT dpa at one timestep, with the nuclear-data spread on it.
    ///
    /// Present when the transmute call was given both
    /// ``displacement_damage=True`` and ``data_uncertainty``. Each replica's
    /// dpa is accumulated over its own inventory, with each starting nuclide's
    /// damage-energy rate moved by the replica's draw:
    ///
    /// - ``"cross_sections"``: MT=444 has no covariance of its own, but it is
    ///   the sum over reactions of each cross section times the damage energy
    ///   that reaction deposits, so a draw moves it by each reaction's deposit
    ///   times its drawn change. The elastic and inelastic reactions, which
    ///   carry most of it, are drawn with the activation channels as one
    ///   evaluation. What no reaction's deposit reproduces (fission's share)
    ///   is held; ``get_data_uncertainty_info(...)["damage_energy"]`` says how much
    ///   that is per nuclide.
    /// - ``"flux_spectrum"``: the damage energy's own per-group terms under
    ///   the replica's flux draw, where the spectrum has a sigma.
    ///
    /// Transmutation products' damage energy, short-range (LB=8) covariance
    /// and the displacement threshold energies are held at nominal.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition, which has no dpa).
    ///     element: Element symbol for that element's dpa; omit it for the
    ///         material total.
    ///
    /// Returns:
    ///     Estimate | None: None if damage or uncertainty was not asked for,
    ///     or the material is not in the results.
    ///
    /// Raises:
    ///     ValueError: If ``element`` has no dpa, or there is no such step.
    #[pyo3(signature = (material_id, step, element = None))]
    fn get_dpa_uncertainty(
        &self,
        material_id: u32,
        step: isize,
        element: Option<&str>,
    ) -> PyResult<Option<PyEstimate>> {
        let step = self.state(material_id, step)?;
        self.inner
            .dpa_uncertainty(material_id, step, element)
            .map(|e| e.map(PyEstimate::from))
            .map_err(PyValueError::new_err)
    }

    /// Damage energy per atom [eV] at one timestep, with the nuclear-data
    /// spread on it.
    ///
    /// The same replicas as ``get_dpa_uncertainty``, before the NRT
    /// conversion, so its relative spread is the dpa's for a pure element.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: Timestep index (0 = initial composition).
    ///     element: Element symbol for that element's damage energy; omit it
    ///         for the material total.
    ///
    /// Returns:
    ///     Estimate | None: None if damage or uncertainty was not asked for,
    ///     or the material is not in the results.
    ///
    /// Raises:
    ///     ValueError: If ``element`` is not in the material on an irradiated
    ///         step, or there is no such step.
    #[pyo3(signature = (material_id, step, element = None))]
    fn get_damage_energy_uncertainty(
        &self,
        material_id: u32,
        step: isize,
        element: Option<&str>,
    ) -> PyResult<Option<PyEstimate>> {
        let step = self.state(material_id, step)?;
        self.inner
            .damage_energy_uncertainty(material_id, step, element)
            .map(|e| e.map(PyEstimate::from))
            .map_err(PyValueError::new_err)
    }

    /// What the displacement damage was computed with, and what it could not
    /// count.
    ///
    /// ``None`` unless the transmute call was given
    /// ``displacement_damage=True``. A dict:
    ///
    /// - ``model``: ``"NRT"``, and ``efficiency``: ``0.8``.
    /// - ``displacement_energies``: per element with dpa,
    ///   ``{"energy": E_d in eV, "source": ...}``, where ``source`` is
    ///   ``"ASTM E521"``, ``"OECD-NEA 2015"`` (Table 2.4 of NEA/NSC/DOC(2015)9,
    ///   for an element ASTM E521 does not cover) or ``"user"``.
    /// - ``without_damage_energy``: nuclides present on an irradiated step
    ///   whose data has no MT=444, each with the largest atom fraction it
    ///   reached there. Their damage energy is not counted, so a large entry
    ///   here means the totals are low by about that share. Only
    ///   transmutation products can appear: a nuclide of the starting
    ///   composition without MT=444 is refused.
    /// - ``without_displacement_energy``: transmutation-product elements with
    ///   no displacement threshold energy (hydrogen and helium, typically),
    ///   each with the largest atom fraction reached. Their damage energy is
    ///   counted in ``get_damage_energy``; they add nothing to ``get_dpa``.
    ///   Pass ``displacement_energies`` to include them.
    ///
    /// Args:
    ///     material_id: Material ID number.
    fn get_displacement_damage_info<'py>(
        &self,
        py: Python<'py>,
        material_id: u32,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        self.known_material(material_id)?;
        let Some(damage) = self.inner.get_displacement_damage(material_id) else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        d.set_item("model", "NRT")?;
        d.set_item("efficiency", yamc_element::displacement::NRT_EFFICIENCY)?;
        let energies = PyDict::new(py);
        for (el, ed) in &damage.displacement_energies {
            let entry = PyDict::new(py);
            entry.set_item("energy", ed.energy_ev)?;
            entry.set_item("source", ed.source.label())?;
            energies.set_item(el, entry)?;
        }
        d.set_item("displacement_energies", energies)?;
        let without = PyDict::new(py);
        for (name, fraction) in &damage.without_damage_energy {
            without.set_item(name, fraction)?;
        }
        d.set_item("without_damage_energy", without)?;
        let without = PyDict::new(py);
        for (el, fraction) in &damage.without_displacement_energy {
            without.set_item(el, fraction)?;
        }
        d.set_item("without_displacement_energy", without)?;
        Ok(Some(d))
    }

    /// Per-edge reaction rates the solve drove one step with.
    ///
    /// The rate of each individual production edge, which the solve computes to
    /// build the burnup matrix and would otherwise discard. Without it a consumer
    /// can enumerate the routes into a product but not weight them, so a route
    /// carrying 99.9% and one carrying 0.1% look alike.
    ///
    /// Both methods report the same quantity in the same shape.
    /// ``method="coupled"`` takes the rates from that step's transport tallies
    /// and ``method="independent"`` from the single transport's multigroup fold
    /// scaled by the step's source rate; either way the edge rate is that rate
    /// times the branching of the chain the step was solved with, isomeric
    /// overlay included.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: The step ending at ``get_material_times(material_id)[step]``.
    ///         Step 0 is the initial composition, which no step led to.
    ///
    /// Returns:
    ///     dict[str, dict[str, list[tuple[str | None, float]]]]: parent
    ///     nuclide -> reaction kind -> [(target, rate [1/s])]. A ``target`` of
    ///     ``None`` is a channel naming no single product, which in practice
    ///     means fission, whose products come from the yields rather than from
    ///     an edge. Empty for a decay-only step.
    ///
    /// Raises:
    ///     KeyError: For a material the result does not hold.
    ///     IndexError: For step 0 or a step past this material's last state.
    ///
    /// Examples:
    ///     >>> rates = results.get_reaction_rates(material_id=1, step=1)
    ///     >>> rates["Fe56"]["(n,gamma)"]
    ///     [('Fe57', 1.7e-09)]
    ///     >>> # share of Mn56 production arriving down each route
    ///     >>> into_mn56 = [
    ///     ...     (parent, kind, rate)
    ///     ...     for parent, kinds in rates.items()
    ///     ...     for kind, edges in kinds.items()
    ///     ...     for target, rate in edges
    ///     ...     if target == "Mn56"
    ///     ... ]
    #[gen_stub(override_return_type(
        type_repr = "dict[str, dict[str, list[tuple[str | None, float]]]]"
    ))]
    fn get_reaction_rates(
        &self,
        py: Python<'_>,
        material_id: u32,
        step: isize,
    ) -> PyResult<Py<PyAny>> {
        let step = self.state(material_id, step)?;
        let step = self
            .inner
            .schedule_step(Some(material_id), step)
            .map_err(PyIndexError::new_err)?;
        let edges = self.inner.get_reaction_rates(material_id, step);
        let out = PyDict::new(py);
        for (parent, kinds) in edges.into_iter().flatten() {
            let per_kind = PyDict::new(py);
            for (kind, targets) in kinds {
                let list = PyList::empty(py);
                for (target, rate) in targets {
                    list.append((target.as_deref(), rate)).unwrap();
                }
                per_kind.set_item(kind.as_str(), list).unwrap();
            }
            out.set_item(parent.as_str(), per_kind).unwrap();
        }
        Ok(out.into_any().unbind())
    }

    /// One channel's reaction rate over one step, resolved onto the groups of
    /// the spectrum that drove it.
    ///
    /// ``get_reaction_rates`` answers with one number per edge, already
    /// collapsed against the whole spectrum. That number cannot say which part
    /// of the spectrum made it, and where a cross section spans decades the two
    /// readings are different physics: an effective ``W186(n,gamma)`` of 57 mb
    /// against a spectrum 89% of which sits in 12-16 MeV and 0.7% of which is
    /// below 100 keV is either a fast-capture rate or a resonance-region rate,
    /// and only the breakdown says which. A disagreement can then be pinned on
    /// resonance processing rather than guessed at, and a covariance grid that
    /// stops short of the spectrum can be checked against where the rate
    /// actually is.
    ///
    /// The per-group entries sum to the collapsed rate for the same channel, to
    /// floating-point rounding, because both come from the same walk of the
    /// same cross sections with the same self-shielding weighting.
    ///
    /// Nothing is stored for this. The breakdown is re-derived from the
    /// spectrum when asked for, which is one reaction over the group structure;
    /// keeping it for every channel would be tens of megabytes on a 709-group
    /// structure, and a run that never asks should not pay that.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     nuclide: The parent the reaction happens on, e.g. ``"W186"``.
    ///     kind: The reaction, spelled as the chain spells it, e.g.
    ///         ``"(n,gamma)"``.
    ///     step: The step that ends at ``times[step]``, as
    ///         ``get_reaction_rates`` takes it.
    ///
    /// Returns:
    ///     dict | None: ``boundaries``, the group boundaries [eV] ascending and
    ///     one longer than the rates, and ``rates``, each group's contribution
    ///     to the rate [1/s]. None when the material, the step, the nuclide or
    ///     the channel is unknown; for a step that drove no flux, whether by
    ///     being a cooldown or by carrying a zero rate; for ``(n,n')``, whose
    ///     rate comes from the branching overlay's partials rather than from a
    ///     group average; and for a transport-coupled solve, which scores its
    ///     rates at the collision energy and keeps no group structure to
    ///     resolve them onto.
    ///
    /// Examples:
    ///     >>> spectrum = results.get_reaction_rate_spectrum(
    ///     ...     material_id=1, nuclide="W186", kind="(n,gamma)", step=1
    ///     ... )
    ///     >>> sum(spectrum["rates"])  # the collapsed rate
    ///     1.9e-09
    ///     >>> # where in energy that rate came from
    ///     >>> below_100_keV = sum(
    ///     ...     r
    ///     ...     for lo, r in zip(spectrum["boundaries"], spectrum["rates"])
    ///     ...     if lo < 1.0e5
    ///     ... )
    fn get_reaction_rate_spectrum(
        &self,
        py: Python<'_>,
        material_id: u32,
        nuclide: &str,
        kind: &str,
        step: isize,
    ) -> PyResult<Option<Py<PyAny>>> {
        let step = self.state(material_id, step)?;
        known_nuclide(nuclide)?;
        let step = self
            .inner
            .schedule_step(Some(material_id), step)
            .map_err(PyIndexError::new_err)?;
        if self
            .inner
            .detached()
            .is_some_and(|d| d.nuclide_data().contains(&material_id))
        {
            return Err(detached_error("get_reaction_rate_spectrum", "nuclear data"));
        }
        let Some(spectrum) =
            self.inner
                .get_reaction_rate_spectrum(material_id, nuclide, kind, step)
        else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        out.set_item("boundaries", spectrum.boundaries)?;
        out.set_item("rates", spectrum.rates)?;
        Ok(Some(out.into_any().unbind()))
    }

    /// Flux-weighted isomeric branching at one step.
    ///
    /// Which state a reaction leaves its product in is energy dependent, so the
    /// single number describing a spectrum is the branching collapsed against
    /// it, and that number exists only inside a solve. The chain file carries
    /// the unweighted ratios, and where the branching overlay supplies the
    /// split it carries a placeholder instead: on TENDL-2025 the dominant
    /// tungsten channel reads ``W186 (n,2n) -> W185 1.000000`` and
    /// ``W186 (n,2n) -> W185_m1 0.000000`` in the file, and the overlay
    /// replaces both at solve time with roughly the 54/46 that spectrum gives.
    /// On a foil whose decay heat comes from an isomer, that difference is the
    /// whole answer.
    ///
    /// Only channels landing in more than one final state appear. A channel
    /// with one product has no branching to report, and listing it at 1.0
    /// buries the ones that do; ``get_reaction_rates`` has the unnormalised
    /// edges if the rest is wanted.
    ///
    /// This is the number that says whether a disagreement belongs to a cross
    /// section or to a branching ratio, which are different data and different
    /// fixes.
    ///
    /// Channels come back ordered by production, the channel's rate times its
    /// parent's atom density at the start of the step. A rate on its own is per
    /// atom of the parent, so ordering on it promotes whatever sits on a trace
    /// isotope: on an FNS tungsten foil ``W180(n,2n)`` has the highest per-atom
    /// rate of any channel in the foil, and W180 is 0.12% of it, so by what it
    /// made the channel falls to fifth, two orders of magnitude below the
    /// ``W186(n,2n)`` carrying most of that foil's decay heat.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: The step that ends at ``times[step]``, as
    ///         ``get_reaction_rates`` takes it.
    ///
    /// Returns:
    ///     list[dict] | None: one entry per splitting channel, most produced
    ///     first, each with ``parent``, ``reaction``, ``production`` and
    ///     ``split``. ``split`` is [(target, fraction)] summing to one and
    ///     ordered with the largest share first. Empty for a decay-only step,
    ///     and None if the run recorded no branching. A parent absent
    ///     from the step's starting composition has production 0.0 and sorts
    ///     last rather than being dropped.
    ///
    /// Examples:
    ///     >>> results.get_isomeric_branching(material_id=1, step=1)[0]
    ///     {'parent': 'W186', 'reaction': '(n,2n)', 'production': 9.35e-14,
    ///      'split': [('W185_m1', 0.535), ('W185', 0.465)]}
    fn get_isomeric_branching(
        &self,
        py: Python<'_>,
        material_id: u32,
        step: isize,
    ) -> PyResult<Option<Py<PyAny>>> {
        let step = self.state(material_id, step)?;
        self.require_chain("get_isomeric_branching")?;
        let step = self
            .inner
            .schedule_step(Some(material_id), step)
            .map_err(PyIndexError::new_err)?;
        let Some(channels) = self.inner.get_isomeric_branching(material_id, step) else {
            return Ok(None);
        };
        let out = PyList::empty(py);
        for channel in &channels {
            let row = PyDict::new(py);
            row.set_item("parent", channel.parent.as_str()).unwrap();
            row.set_item("reaction", channel.reaction.as_str()).unwrap();
            row.set_item("production", channel.production).unwrap();
            let split = PyList::empty(py);
            for (target, fraction) in &channel.split {
                split.append((target.as_str(), fraction)).unwrap();
            }
            row.set_item("split", split).unwrap();
            out.append(row).unwrap();
        }
        Ok(Some(out.into_any().unbind()))
    }

    /// What the isomeric-branching rule did over one step's spectrum.
    ///
    /// The branching evaluation gives the split and the cross-section library
    /// the total. How a list's values are read is decided by how the
    /// evaluation gives them, which the converter records: a complete MF=10
    /// list (its ground state listed) and every MF=9 list are shares of the
    /// transport total, applied at each energy; an MF=10 list of isomers only,
    /// and every ``(n,n')`` list, are absolute productions, the ground state
    /// taking the rest. This says, per channel, which of those applied and how
    /// much of the parent's removal rate rests on anything the evaluation
    /// does not give.
    ///
    /// It also says where each split came from. With several branching
    /// sources (``transmutation_branch_ratios = ["irdff-ii", "endf-b8.1"]``)
    /// each channel takes its split from the first source that evaluates it,
    /// and its ``source`` names that one. ``mixed`` is True when the splits
    /// come from more than one library, or a split from a library other than
    /// its reaction's total, so a mixed run reads as one at the top of the
    /// report.
    ///
    /// An MF=9 list that splits its reaction evenly between its states from
    /// the bottom of its grid, where its own split above says otherwise, gives
    /// a placeholder there and not a value (JEFF-4.0's Ta181 ``(n,gamma)``, 0.5
    /// to the 16-minute Ta182 isomer up to thermal and 2.4e-5 from 1 keV). The
    /// rule holds the evaluation's own split below it, the channel's
    /// ``placeholder`` says so, and the solve warns naming the library: the
    /// data is read as published, and the fix is the evaluation's.
    ///
    /// A reaction no branching source gives a split for books every atom it
    /// makes to the product's ground state, and yani takes no split from
    /// anywhere else. ``missing`` lists each such reaction whose product has
    /// an isomer in the decay data (ENDF/B-VIII.1 alone gives Nb93 ``(n,2n)``
    /// none, so none of it reaches the 10-day Nb92 isomer), and the solve
    /// warns naming the branching source. A product the decay data has no
    /// isomer of has nothing to split and is not listed.
    ///
    /// MT=5, ``(n,anything)``, is the ``(n,X)`` reaction: its residuals, read
    /// from the reaction library's MF=6 MT=5, are shares of the MT=5 total
    /// at each energy (``file`` 6, ``representation`` ``"share"``), and its
    /// light particles H1 to He4 are their multiplicities times that total
    /// (``representation`` ``"multiplicity"``, each state's ``share`` the
    /// multiplicity folded over the spectrum, which can exceed one).
    ///
    /// A run refuses when the clipped or held production of its channels,
    /// each parent weighted by its density, is more than 0.1% of the
    /// material's neutron removal rate; each channel's ``clipped_share`` and
    /// ``extrapolated_share`` are of its own parent's removal. A multiplicity above what the target's nucleons allow is
    /// clipped like any other impossible value. ``unmodelled_mt5`` lists the
    /// parents whose MT=5 residuals the chain does not model, with the reason;
    /// on a reactions subsection that carries MT=5, a run warns when those
    /// of the material's own nuclides carry more than 0.1% of the material's
    /// removal rate (a reactions library that gives no MT=5 products is
    /// reported only).
    /// The solve continues with an incomplete inventory: absent residuals are
    /// not invented, and the missing removal fraction does not bound activity
    /// or decay-heat error. The clipped/held production refusals are unchanged.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: The step that ends at ``times[step]``, as
    ///         ``get_reaction_rates`` takes it.
    ///
    /// Returns:
    ///     dict | None: ``channels``, ``dropped``, ``unmodelled_mt5``,
    ///     ``missing``, ``sources`` and ``mixed``, or
    ///     None if the run recorded no branching. Each channel has
    ///     ``parent``, ``reaction``, ``mt``, ``file`` (6, 9 or 10),
    ///     ``representation`` (``"share"``, ``"absolute"`` or
    ///     ``"multiplicity"``), ``complete``,
    ///     ``completeness_source``, ``denominator``, ``states`` (each with
    ///     ``target``, ``lfs``, ``level_route``, ``level_energy_difference``
    ///     and ``share``, its share of the reaction), ``removal_share`` (the
    ///     reaction's share of the parent's removal rate), ``clipped_share``
    ///     and ``extrapolated_share`` (of the same removal rate),
    ///     ``own_total_excess`` (``(energy_ev, ratio)`` where the listed values
    ///     most exceed the evaluation's own total, or None),
    ///     ``normalisation``, ``source`` (the branching source the split came
    ///     from, as named in ``transmutation_branch_ratios``, or None for an
    ///     ``(n,X)`` channel, whose products come from the reactions
    ///     subsection), ``cross_section_library`` (where the reaction's
    ///     total came from, or None where that is not known) and
    ///     ``placeholder`` (None, or ``library``, ``mt``, the MT of its MF=9
    ///     section, ``even_from`` and ``even_to``, the energies in eV the list
    ///     splits evenly between, ``held_from``, the energy whose split is held
    ///     below it, ``held``, ``[(target, share)]`` in that split, and
    ///     ``material_share``, the reaction's share of the material's neutron
    ///     removal). ``sources`` lists
    ///     the branching sources the channels used, in the configured order,
    ///     and ``mixed`` says whether the run mixes libraries as above. Each
    ///     dropped channel has ``parent``,
    ///     ``reaction``, ``target``, ``reason`` and ``removal_share`` (None
    ///     where it cannot be folded). ``unmodelled_mt5`` is
    ///     ``[(nuclide, share, reason)]``, MT=5's share of the removal rate
    ///     of each parent whose MT=5 residuals are not modelled, largest
    ///     first. Each ``missing`` reaction has ``parent``, ``reaction``,
    ///     ``product`` (the ground state it was booked to), ``isomers`` (the
    ///     product's isomers in the decay data), ``removal_share`` (of the
    ///     parent's removal rate) and ``material_share`` (of the material's),
    ///     largest first. Empty for a decay-only step.
    ///
    /// Examples:
    ///     >>> report = results.get_branching_report(material_id=1, step=1)
    ///     >>> report["channels"][0]["representation"]
    ///     'absolute'
    ///     >>> # A Nb93 foil, transmutation_branch_ratios = ["irdff-ii", "endf-b8.1"]
    ///     >>> [(c["reaction"], c["source"]) for c in report["channels"] if c["parent"] == "Nb93"]
    ///     [('(n,2n)', 'irdff-ii'), ('(n,gamma)', 'irdff-ii'), ("(n,n')", 'irdff-ii')]
    ///     >>> report["mixed"]
    ///     True
    fn get_branching_report<'py>(
        &self,
        py: Python<'py>,
        material_id: u32,
        step: isize,
    ) -> PyResult<Option<Bound<'py, PyDict>>> {
        let step = self.state(material_id, step)?;
        let step = self
            .inner
            .schedule_step(Some(material_id), step)
            .map_err(PyIndexError::new_err)?;
        let Some(report) = self.inner.get_branching_report(material_id, step) else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        let channels = PyList::empty(py);
        for c in &report.channels {
            let d = PyDict::new(py);
            d.set_item("parent", c.parent.as_str())?;
            d.set_item("reaction", c.reaction.as_str())?;
            d.set_item("mt", c.mt)?;
            d.set_item("file", c.file)?;
            d.set_item("representation", c.representation.as_str())?;
            d.set_item("complete", c.complete)?;
            d.set_item("completeness_source", c.completeness_source.as_str())?;
            d.set_item("denominator", c.denominator.as_str())?;
            let states = PyList::empty(py);
            for s in &c.states {
                let sd = PyDict::new(py);
                sd.set_item("target", s.target.as_str())?;
                sd.set_item("lfs", s.lfs.clone())?;
                sd.set_item("level_route", s.level_route.clone())?;
                sd.set_item("level_energy_difference", s.level_energy_difference.clone())?;
                sd.set_item("share", s.share)?;
                states.append(sd)?;
            }
            d.set_item("states", states)?;
            d.set_item("removal_share", c.removal_share)?;
            d.set_item("clipped_share", c.clipped_share)?;
            d.set_item("extrapolated_share", c.extrapolated_share)?;
            d.set_item("own_total_excess", c.own_total_excess)?;
            d.set_item("normalisation", c.normalisation.clone())?;
            d.set_item("source", c.source.clone())?;
            d.set_item("cross_section_library", c.cross_section_library.clone())?;
            let placeholder = match &c.placeholder {
                Some(p) => {
                    let pd = PyDict::new(py);
                    pd.set_item("library", p.library.as_str())?;
                    pd.set_item("mt", p.mt)?;
                    pd.set_item("even_from", p.even_from)?;
                    pd.set_item("even_to", p.even_to)?;
                    pd.set_item("held_from", p.held_from)?;
                    pd.set_item("held", p.held.clone())?;
                    pd.set_item("material_share", p.material_share)?;
                    Some(pd)
                }
                None => None,
            };
            d.set_item("placeholder", placeholder)?;
            channels.append(d)?;
        }
        out.set_item("channels", channels)?;
        out.set_item("sources", report.sources.clone())?;
        out.set_item("mixed", report.mixed)?;
        let dropped = PyList::empty(py);
        for c in &report.dropped {
            let d = PyDict::new(py);
            d.set_item("parent", c.parent.as_str())?;
            d.set_item("reaction", c.reaction.as_str())?;
            d.set_item("target", c.target.clone())?;
            d.set_item("reason", c.reason.as_str())?;
            d.set_item("removal_share", c.removal_share)?;
            dropped.append(d)?;
        }
        out.set_item("dropped", dropped)?;
        let mt5: Vec<(String, f64, String)> = report
            .unmodelled_mt5
            .iter()
            .map(|u| (u.nuclide.clone(), u.share, u.reason.clone()))
            .collect();
        out.set_item("unmodelled_mt5", mt5)?;
        let missing = PyList::empty(py);
        for m in self
            .inner
            .get_missing_splits(material_id, step)
            .unwrap_or_default()
        {
            let d = PyDict::new(py);
            d.set_item("parent", m.parent)?;
            d.set_item("reaction", m.reaction)?;
            d.set_item("product", m.product)?;
            d.set_item("isomers", m.isomers)?;
            d.set_item("removal_share", m.removal_share)?;
            d.set_item("material_share", m.material_share)?;
            missing.append(d)?;
        }
        out.set_item("missing", missing)?;
        Ok(Some(out))
    }

    /// Where a product came from: the routes from what the material started
    /// with to the product's inventory at ``times[step]``, each with exactly
    /// what it contributed.
    ///
    /// Each route is solved through every step up to ``step``, burnup,
    /// branching and decay included, so the routes sum to what the solve made
    /// of the product rather than to a first-order estimate. Walks that go
    /// round loops on the way count towards the route left when the loops are
    /// cut out. The search follows routes down to whatever depth explains
    /// 99.9% of the product, listing none under a billionth of it. Most
    /// products take milliseconds; one far shorter-lived than its step can
    /// take seconds, and the search then stops after a fixed amount of work
    /// with what it has, which ``explained`` shows.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     product: The nuclide whose inventory is being explained.
    ///     step: The state at ``times[step]``, 1 or later.
    ///
    /// Returns:
    ///     dict | None: ``routes``, largest first, each a dict with ``route``
    ///     (the string the published tables print, e.g.
    ///     ``"W186(n,2n)W185_m1(IT)W185"``), ``steps`` (the same as
    ///     ``(parent, kind, target)`` triples), ``density`` (atoms per
    ///     barn-cm of the product that arrived this way), ``share`` (of
    ///     ``produced``) and ``looped`` (the share of ``density`` that went
    ///     round a loop); ``produced``, atoms per barn-cm of the product the
    ///     material did not start with; and ``explained``, the share of
    ///     ``produced`` the routes account for, short of one by what fission
    ///     made, which no route follows. A product the material did not make
    ///     has no routes, ``produced`` 0 and ``explained`` 1. None if the
    ///     result holds no such material or step.
    ///
    /// Raises:
    ///     IndexError: If ``step`` is 0, the initial composition, or past the
    ///         last state.
    ///     ValueError: If continuous processing fed, drained or transferred
    ///         to the material, which no route follows.
    ///
    /// Examples:
    ///     A tungsten foil after six years at 1e11 n/cm2/s:
    ///
    ///     >>> paths = results.get_production_routes(1, "W185", 1)
    ///     >>> for r in paths["routes"]:
    ///     ...     print(f"{r['route']:<32} {r['share']:.1%}")
    ///     W184(n,gamma)W185                85.6%
    ///     W186(n,2n)W185                   7.2%
    ///     W186(n,2n)W185_m1(IT)W185        6.4%
    ///     W184(n,gamma)W185_m1(IT)W185     0.8%
    fn get_production_routes(
        &self,
        py: Python<'_>,
        material_id: u32,
        product: &str,
        step: isize,
    ) -> PyResult<Option<Py<PyAny>>> {
        let step = self.state(material_id, step)?;
        self.require_chain("get_production_routes")?;
        let step = self
            .inner
            .schedule_step(Some(material_id), step)
            .map_err(PyIndexError::new_err)?;
        let Some(found) = self
            .inner
            .get_production_routes(material_id, product, step)
            .map_err(PyValueError::new_err)?
        else {
            return Ok(None);
        };
        let out = PyDict::new(py);
        set_routes(&out, &found)?;
        Ok(Some(out.into_any().unbind()))
    }

    /// The nuclides that make up 99% of a decay quantity at ``times[step]``,
    /// largest first, each with the routes that made it.
    ///
    /// The quantity is what ``units`` measures: activity for ``"Bq"``,
    /// ``"Ci"`` or ``"Bq/kg"``, decay heat for ``"W"`` or ``"W/kg"``, and
    /// contact dose rate for ``"Sv/h"`` (effective dose) or ``"Gy/h"``
    /// (absorbed dose in air), with any SI prefix. The values are those
    /// ``activity``, ``decay_heat`` and ``contact_dose`` give in those units.
    /// A sievert unit followed by ``ingested`` or ``inhaled``, such as
    /// ``"Sv/kg inhaled"``, ranks by the committed dose ``ingestion_dose`` or
    /// ``inhalation_dose`` gives.
    ///
    /// Args:
    ///     material_id: Material ID number.
    ///     step: The state at ``times[step]``, 1 or later.
    ///     units: The unit to rank and report in, which also picks the
    ///         quantity. A total (``"Bq"``, ``"W"``) needs the material's
    ///         ``volume``; per volume or per mass does not.
    ///
    /// Returns:
    ///     list[dict] | None: one dict per nuclide, with ``nuclide``,
    ///     ``value`` (in ``units``), ``share`` (of the material's total), and
    ///     ``routes``, ``produced`` and ``explained`` as
    ///     ``get_production_routes`` gives them. None if the result holds no
    ///     such material or step.
    ///
    /// Raises:
    ///     IndexError: If ``step`` is 0, the initial composition, or past the
    ///         last state.
    ///     ValueError: If ``units`` measures none of these quantities, or
    ///         continuous processing fed, drained or transferred to the
    ///         material.
    ///
    /// Examples:
    ///     The same tungsten foil a year after shutdown:
    ///
    ///     >>> for d in results.get_dominant_nuclides(1, 2, units="uSv/h"):
    ///     ...     print(d["nuclide"], f"{d['share']:.1%}", d["routes"][0]["route"])
    ///     Ta182 54.7% W182(n,p)Ta182
    ///     W181 44.8% W182(n,2n)W181
    fn get_dominant_nuclides(
        &self,
        py: Python<'_>,
        material_id: u32,
        step: isize,
        units: &str,
    ) -> PyResult<Option<Py<PyAny>>> {
        let step = self.state(material_id, step)?;
        self.require_chain("get_dominant_nuclides")?;
        let step = self
            .inner
            .schedule_step(Some(material_id), step)
            .map_err(PyIndexError::new_err)?;
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        let Some(found) = self
            .inner
            .get_dominant_nuclides(material_id, step, units, &chain)
            .map_err(PyValueError::new_err)?
        else {
            return Ok(None);
        };
        if let Some(state) = self.inner.get_material(material_id, step + 1) {
            crate::intake_dose::warn_if_intake(py, units, &[state], &chain)?;
        }
        let out = PyList::empty(py);
        for d in &found {
            let entry = PyDict::new(py);
            entry.set_item("nuclide", &d.nuclide)?;
            entry.set_item("value", d.value)?;
            entry.set_item("share", d.share)?;
            set_routes(&entry, &d.routes)?;
            out.append(entry)?;
        }
        Ok(Some(out.into_any().unbind()))
    }

    /// Save the result as an Arrow IPC file.
    ///
    /// One file holds one result. Every file has the same schema, so the
    /// files of a run split into parts read back as one table with
    /// ``polars.scan_ipc("parts/*.arrow")`` or ``pyarrow.dataset``: one row
    /// per stored number, with columns ``material_id``, ``material_name``,
    /// ``step``, ``quantity`` (``"density"``, ``"reaction_rate"``,
    /// ``"removal_rate"`` or ``"source_rate"``), ``nuclide``, ``reaction``, ``product`` and
    /// ``value``. Everything else the result holds is in the schema metadata,
    /// so ``TransmutationResults.from_arrow`` gives back the same result.
    ///
    /// The file pins, rather than stores, the transmutation chain and the
    /// nuclear data the run read; see ``from_arrow``.
    ///
    /// Args:
    ///     path (str | os.PathLike | None): Where to write. None returns the
    ///         file's bytes instead, for a browser or Pyodide session with no
    ///         file system to write to.
    ///
    /// Returns:
    ///     bytes | None: The file's bytes when ``path`` is None.
    ///
    /// Examples:
    ///     >>> results.to_arrow("part_1.arrow")
    ///     >>> data = results.to_arrow()
    #[pyo3(signature = (path=None))]
    fn to_arrow(
        &self,
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
    ) -> PyResult<Option<Py<PyBytes>>> {
        let bytes = self.inner.to_arrow_bytes().map_err(PyValueError::new_err)?;
        crate::file_io::write_or_return(py, path, &bytes)
    }

    /// Load a result that ``to_arrow`` saved.
    ///
    /// Every getter answers as it did on the saved result, but four of them
    /// re-derive from data the run read rather than from what it computed:
    /// ``get_production_routes``, ``get_dominant_nuclides`` and
    /// ``get_isomeric_branching`` walk the transmutation chain, and
    /// ``get_reaction_rate_spectrum`` reads the initial composition's cross
    /// sections. The file pins both: the chain by
    /// a sha256 of its contents, and each nuclide by the file it was read
    /// from (for a library keyword, a folder of the release the run used).
    /// On load the chain is assembled from the configured
    /// ``yamc.transmutation_*`` sources and kept only if it is the same data,
    /// and each nuclide is read again from its file. Whatever cannot be
    /// reattached is reported in one ``UserWarning``, and the getters that
    /// need it raise ``RuntimeError`` rather than answer from other data.
    ///
    /// Args:
    ///     source (str | os.PathLike | bytes): A file path, or the bytes
    ///         ``to_arrow()`` returned.
    ///
    /// Returns:
    ///     TransmutationResults: The saved result.
    ///
    /// Raises:
    ///     ValueError: If ``source`` is not a transmutation results file, or
    ///         is from another format version.
    ///
    /// Examples:
    ///     >>> results = yani.TransmutationResults.from_arrow("part_1.arrow")
    #[staticmethod]
    fn from_arrow(py: Python<'_>, source: &Bound<'_, PyAny>) -> PyResult<Self> {
        let bytes = crate::file_io::read_source(source)?;
        let mut inner =
            TransmutationResults::from_arrow_bytes(&bytes).map_err(PyValueError::new_err)?;
        let problems = inner.reattach();
        if !problems.is_empty() {
            let message = format!(
                "The loaded transmutation result could not be given back all the data its \
                 run read, so get_production_routes, get_dominant_nuclides, \
                 get_isomeric_branching and get_reaction_rate_spectrum raise where they \
                 would need it. Every other \
                 getter answers as saved.\n  {}",
                problems.join("\n  ")
            );
            let message = std::ffi::CString::new(message)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
            PyErr::warn(
                py,
                &py.get_type::<pyo3::exceptions::PyUserWarning>(),
                &message,
                1,
            )?;
        }
        Ok(Self { inner })
    }

    /// List of material IDs that were transmuted.
    #[getter]
    fn material_ids(&self) -> Vec<u32> {
        self.inner.materials.keys().copied().collect()
    }

    #[gen_stub(skip)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<crate::pickle::Reduced<'py>> {
        let state = slf
            .borrow()
            .inner
            .to_arrow_bytes()
            .map_err(pyo3::exceptions::PyValueError::new_err)?;
        crate::pickle::reduce(slf.as_any(), "from_arrow", &state)
    }

    fn __repr__(&self) -> String {
        let steps = if self.inner.own_timelines.is_empty() {
            self.inner.num_steps().to_string()
        } else {
            "per material".to_string()
        };
        format!(
            "TransmutationResults(steps={steps}, materials={})",
            self.inner.materials.len()
        )
    }

    /// Rich display (Jupyter, and ``show()`` in yamc-online): per material,
    /// each state's time, activity, decay heat and the nuclide with the most
    /// activity. Totals when the material has a ``volume``, per cm³ when not.
    /// Without decay data configured, only the times and nuclide counts.
    fn _repr_html_(&self) -> String {
        use crate::html_repr::{card, esc, num, table};
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)
            .ok()
            .map(|c| c.chain);
        let mut ids: Vec<u32> = self.inner.materials.keys().copied().collect();
        ids.sort_unstable();
        let body: String = ids
            .iter()
            .map(|&id| {
                let states = self.inner.materials(id);
                let name = states[0].name.clone().unwrap_or_else(|| format!("material {id}"));
                let per_cm3 = if states[0].volume.is_some() { "" } else { "/cm3" };
                let rows: Vec<Vec<String>> = states
                    .iter()
                    .zip(self.inner.times_of(id))
                    .enumerate()
                    .map(|(i, (m, &t))| {
                        let atoms = m.get_atoms_per_barn_cm().unwrap_or_default();
                        let mut row = vec![i.to_string(), esc(&duration(t)), atoms.len().to_string()];
                        if let Some(chain) = &chain {
                            let volume = m.volume.unwrap_or(1.0);
                            let act = yani_decay::activity_by_nuclide(&atoms, volume, chain);
                            let heat = yani_decay::decay_heat_by_nuclide(&atoms, volume, chain);
                            let top = act
                                .iter()
                                .filter(|(_, a)| **a > 0.0)
                                .max_by(|a, b| a.1.total_cmp(b.1))
                                .map(|(n, a)| format!("{} {:.0}%", esc(n), 100.0 * a / yani_decay::total(&act)))
                                .unwrap_or_default();
                            row.extend([num(yani_decay::total(&act)), num(yani_decay::total(&heat)), top]);
                        }
                        row
                    })
                    .collect();
                let (bq, w) = (format!("activity (Bq{per_cm3})"), format!("decay heat (W{per_cm3})"));
                let mut headers = vec!["state", "time", "nuclides"];
                if chain.is_some() {
                    headers.extend([bq.as_str(), w.as_str(), "most activity"]);
                }
                format!(
                    "<div style=\"margin:4px 0 8px;\"><div style=\"font-weight:600;margin-bottom:2px;\">{}</div>{}</div>",
                    esc(&name),
                    table(&headers, &rows, 2)
                )
            })
            .collect();
        card(
            "TransmutationResults",
            &format!(
                "{} material(s); state 0 is the initial composition",
                ids.len()
            ),
            &body,
        )
    }
}

/// A time in seconds in the largest unit it fills at least once, to four
/// significant figures.
fn duration(seconds: f64) -> String {
    const UNITS: [(&str, f64); 5] = [
        ("y", 365.25 * 86400.0),
        ("d", 86400.0),
        ("h", 3600.0),
        ("min", 60.0),
        ("s", 1.0),
    ];
    let (unit, size) = UNITS
        .into_iter()
        .find(|(_, size)| seconds >= *size)
        .unwrap_or(("s", 1.0));
    let v = seconds / size;
    let decimals = (3.0 - v.abs().log10().floor()).clamp(0.0, 3.0) as usize;
    let text = format!("{v:.decimals$}");
    let text = if text.contains('.') {
        text.trim_end_matches('0').trim_end_matches('.')
    } else {
        &text
    };
    format!("{text} {unit}")
}

impl PyTransmutationResults {
    /// ``KeyError`` for a material this result does not hold.
    fn known_material(&self, material_id: u32) -> PyResult<()> {
        if self.inner.materials.contains_key(&material_id) {
            return Ok(());
        }
        let mut ids: Vec<u32> = self.inner.materials.keys().copied().collect();
        ids.sort_unstable();
        Err(PyKeyError::new_err(format!(
            "no material with id {material_id} in this result, which holds {ids:?}"
        )))
    }

    /// The state index ``step`` names in ``material_id``'s results, counting
    /// from the end when it is negative.
    fn state(&self, material_id: u32, step: isize) -> PyResult<usize> {
        self.known_material(material_id)?;
        let states = self.inner.materials(material_id).len();
        let index = if step < 0 {
            step + states as isize
        } else {
            step
        };
        if (0..states as isize).contains(&index) {
            return Ok(index as usize);
        }
        Err(PyIndexError::new_err(format!(
            "step {step} is out of range: material {material_id} has states 0 (initial) to {}",
            states as isize - 1
        )))
    }

    /// Refuse a getter that answers for every material at once when the
    /// materials do not share one timeline.
    fn one_timeline(&self, getter: &str) -> PyResult<()> {
        if self.inner.own_timelines.is_empty() {
            return Ok(());
        }
        let mut ids: Vec<u32> = self.inner.materials.keys().copied().collect();
        ids.sort_unstable();
        Err(PyValueError::new_err(format!(
            "{getter}: materials {ids:?} were solved on different timelines; \
             get_material_times(material_id) gives each one's"
        )))
    }
}

/// ``ValueError`` for a name that is not a nuclide's, which would otherwise read
/// as one that was not produced.
fn known_nuclide(name: &str) -> PyResult<()> {
    if yani::chain::is_nuclide_name(name) {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "{name:?} is not a nuclide name: give one such as \"Co60\" or \"Ag110_m1\""
    )))
}

/// The error a getter raises on a loaded result its data was not reattached
/// to.
fn detached_error(getter: &str, what: &str) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(format!(
        "{getter} re-derives from the {what} the run read, which this result was saved \
         without and could not be given back on load (the warning from \
         TransmutationResults.from_arrow said why). Configure the same data and load the \
         file again."
    ))
}

impl PyTransmutationResults {
    fn require_chain(&self, getter: &str) -> PyResult<()> {
        if self.inner.detached().is_some_and(|d| d.chain()) {
            return Err(detached_error(getter, "transmutation chain"));
        }
        Ok(())
    }

    /// Wrap a finished solve, warning (a ``UserWarning`` each) when its
    /// answer rests on data the libraries do not give, when it holds a split
    /// in place of a placeholder in the branching data, and when a reaction
    /// whose product has an isomer has no split: on every one
    /// with ``verbose`` ``"data_gaps"``, else on those large enough to
    /// matter. Every transmutation entry point of both packages returns
    /// through this, so they warn alike.
    pub fn from_run(py: Python<'_>, inner: TransmutationResults) -> PyResult<Self> {
        let all = yamc_nuclide::output::verbose().data_gaps();
        let summaries = [
            inner.data_gaps_summary(all),
            inner.placeholder_summary(all),
            inner.missing_split_summary(all),
        ];
        for summary in summaries.into_iter().flatten() {
            let message = std::ffi::CString::new(summary)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
            PyErr::warn(
                py,
                &py.get_type::<pyo3::exceptions::PyUserWarning>(),
                &message,
                1,
            )?;
        }
        Ok(Self { inner })
    }

    /// Shared body of the two derived-quantity accessors.
    ///
    /// Not a `#[pymethods]` entry: it exists only so the two differ in nothing
    /// but which `yani-transmute` call they make.
    fn derived(
        &self,
        py: Python<'_>,
        material_id: u32,
        step: usize,
        by_nuclide: bool,
        which: Derived,
        units: Option<&str>,
    ) -> PyResult<Py<PyAny>> {
        let chain = crate::distribution::resolve_chain(ChainUse::Decay)?.chain;
        // A contact dose is converted by a constant factor; activity and decay
        // heat by the core, which knows the volume and the density.
        let dose_factor = match which {
            Derived::ContactDose { factor, .. } => factor,
            _ => 1.0,
        };
        let unit = units.unwrap_or_default();
        if by_nuclide {
            let breakdown = match which {
                Derived::Activity => {
                    self.inner
                        .activity_uncertainty_by_nuclide_in(material_id, step, &chain, unit)
                }
                Derived::DecayHeat => {
                    self.inner
                        .decay_heat_uncertainty_by_nuclide_in(material_id, step, &chain, unit)
                }
                Derived::ContactDose {
                    quantity, build_up, ..
                } => self.inner.contact_dose_uncertainty_by_nuclide(
                    material_id,
                    step,
                    &chain,
                    quantity,
                    build_up,
                ),
            }
            .map_err(PyValueError::new_err)?;
            let Some(breakdown) = breakdown else {
                return Ok(py.None());
            };
            let out = PyDict::new(py);
            for (nuclide, estimate) in breakdown {
                out.set_item(
                    nuclide,
                    Py::new(py, PyEstimate::from(estimate.scaled(dose_factor)))?,
                )?;
            }
            Ok(out.into_any().unbind())
        } else {
            let total = match which {
                Derived::Activity => {
                    self.inner
                        .activity_uncertainty_in(material_id, step, &chain, unit)
                }
                Derived::DecayHeat => {
                    self.inner
                        .decay_heat_uncertainty_in(material_id, step, &chain, unit)
                }
                Derived::ContactDose {
                    quantity, build_up, ..
                } => self.inner.contact_dose_uncertainty(
                    material_id,
                    step,
                    &chain,
                    quantity,
                    build_up,
                ),
            }
            .map_err(PyValueError::new_err)?;
            match total {
                None => Ok(py.None()),
                Some(estimate) => {
                    Ok(Py::new(py, PyEstimate::from(estimate.scaled(dose_factor)))?.into_any())
                }
            }
        }
    }
}

/// `routes`, `produced` and `explained` of `found`, into `out`.
fn set_routes(out: &Bound<'_, PyDict>, found: &yani_transmute::ProductionRoutes) -> PyResult<()> {
    let routes = PyList::empty(out.py());
    for r in &found.routes {
        let d = PyDict::new(out.py());
        d.set_item("route", r.text())?;
        d.set_item("steps", &r.steps)?;
        d.set_item("density", r.density)?;
        d.set_item("share", r.share)?;
        d.set_item("looped", r.looped)?;
        routes.append(d)?;
    }
    out.set_item("routes", routes)?;
    out.set_item("produced", found.produced)?;
    out.set_item("explained", found.explained)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_duration_is_in_the_largest_unit_it_fills() {
        for (seconds, text) in [
            (0.0, "0 s"),
            (0.5, "0.5 s"),
            (90.0, "1.5 min"),
            (30.0 * 86400.0, "30 d"),
            (1e4 * 365.25 * 86400.0, "10000 y"),
        ] {
            assert_eq!(super::duration(seconds), text);
        }
    }
}
