use crate::stub::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rand::RngExt;
use std::collections::HashMap;
use std::sync::Arc;
use yamc_source::distribution::energy::{Discrete, Histogram, Normal, Uniform};
use yamc_source::plasma::{
    fusion_neutron_fractions, fusion_neutron_mean_energy, fusion_neutron_rate,
    fusion_neutron_spectrum, NeutronPeak, TabulatedEnergy,
};

use super::source::source_energy_distribution_into_py;
use super::tokamak::{parse_fuel, parse_reaction, reactants, value_error};

/// Resolve a `boundaries` argument into explicit energy edges (eV).
///
/// Accepts either a named built-in group structure (e.g. `"CCFE-709"`,
/// resolved via [`yamc_nuclide::group_structures::get_group_structure`]) or an
/// explicit ascending list of edges.
fn resolve_group_boundaries(ob: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    // A named group structure (checked first: a str does not extract as Vec<f64>).
    if let Ok(name) = ob.extract::<String>() {
        return yamc_nuclide::group_structures::get_group_structure(&name)
            .map(|edges| edges.to_vec())
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>);
    }
    if let Ok(edges) = ob.extract::<Vec<f64>>() {
        return Ok(edges);
    }
    Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
        "boundaries must be a list of energy edges (eV, ascending) or the name \
         of a built-in group structure (e.g. 'CCFE-709', 'VITAMIN-J-175')",
    ))
}

/// Discrete energy distribution with specific energies and their probabilities.
#[gen_stub_pyclass]
#[pyclass(name = "Discrete", from_py_object)]
#[derive(Clone)]
pub struct PyDiscrete {
    pub inner: Discrete,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyDiscrete {
    /// Create a discrete energy distribution.
    ///
    /// Args:
    ///     energies: List of energy values in eV.
    ///     probabilities: Relative probability for each energy. Normalized
    ///         internally, so only the relative values matter.
    ///
    /// Returns:
    ///     Discrete: A discrete energy distribution.
    ///
    /// Raises:
    ///     ValueError: If energies and probabilities have different lengths, if
    ///                 any energy or probability is NaN or infinite, if any
    ///                 probability is negative, or if all are zero. The
    ///                 message names the entry and its value.
    ///
    /// Examples:
    ///     >>> import yamc
    ///     >>> # 14.06 MeV neutrons (D-T fusion)
    ///     >>> energy_dist = sources.Discrete([14.06e6], [1.0])
    #[new]
    pub fn new(energies: Vec<f64>, probabilities: Vec<f64>) -> PyResult<Self> {
        match Discrete::new(energies, probabilities) {
            Ok(dist) => Ok(PyDiscrete { inner: dist }),
            Err(e) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(e)),
        }
    }

    /// Sample an energy value from the distribution.
    ///
    /// Returns:
    ///     float: Sampled energy in eV.
    pub fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    /// Get the energy values.
    ///
    /// Returns:
    ///     List[float]: Energy values in eV.
    #[getter]
    pub fn energies(&self) -> Vec<f64> {
        self.inner.energies().to_vec()
    }

    /// Get the probability values.
    ///
    /// Returns:
    ///     List[float]: Probability for each energy.
    #[getter]
    pub fn probabilities(&self) -> Vec<f64> {
        self.inner.probabilities().to_vec()
    }

    /// Rich Jupyter display: the (energy, probability) points as a table.
    pub fn _repr_html_(&self) -> String {
        use crate::html_repr::{card, num, table};
        let e = self.energies();
        let p = self.probabilities();
        let limit = 6usize;
        let mut rows: Vec<Vec<String>> = Vec::new();
        for i in 0..e.len().min(limit) {
            rows.push(vec![num(e[i]), num(p[i])]);
        }
        let mut body = table(&["energy (eV)", "probability"], &rows, 0);
        if e.len() > limit {
            body.push_str(&format!(
                "<div style=\"color:#656d76;font-size:11px;margin-top:4px;\">… {} more</div>",
                e.len() - limit
            ));
        }
        card("Discrete", &format!("{} point(s)", e.len()), &body)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Discrete(energies={:?}, probabilities={:?})",
            self.inner.energies(),
            self.inner.probabilities()
        )
    }
}

/// Histogram (piecewise-constant) energy distribution over energy bins.
#[gen_stub_pyclass]
#[pyclass(name = "Histogram", from_py_object)]
#[derive(Clone)]
pub struct PyHistogram {
    pub inner: Histogram,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyHistogram {
    /// Create a histogram (piecewise-constant) energy distribution.
    ///
    /// Each bin ``i`` spans ``boundaries[i]`` to ``boundaries[i + 1]`` and holds
    /// probability mass ``probabilities[i]``; an energy is sampled by choosing a
    /// bin in proportion to its mass and then drawing uniformly within it.
    ///
    /// Args:
    ///     boundaries: Either explicit energy bin edges in eV (length ``n + 1``,
    ///         strictly ascending) or the name of a built-in group structure
    ///         (e.g. ``"CCFE-709"``, ``"VITAMIN-J-175"``), whose edges are used.
    ///     probabilities: Relative probability mass for each of the ``n`` bins.
    ///         Normalized internally, so only the relative values matter (a raw
    ///         multigroup flux per group can be passed directly).
    ///
    /// Returns:
    ///     Histogram: A histogram energy distribution.
    ///
    /// Raises:
    ///     ValueError: If a named group structure is unknown, if ``boundaries``
    ///         is not exactly one longer than ``probabilities``, if the
    ///         boundaries are not strictly ascending, if any probability is
    ///         negative, or if all are zero.
    ///
    /// Examples:
    ///     >>> import yamc
    ///     >>> # 30% of source neutrons in [0, 1] MeV, 70% in [1, 20] MeV
    ///     >>> energy_dist = yamc.sources.Histogram([0.0, 1e6, 20e6], [0.3, 0.7])
    ///     >>> # or from a named group structure (709 per-group weights)
    ///     >>> energy_dist = yamc.sources.Histogram("CCFE-709", flux_709)
    #[new]
    pub fn new(boundaries: &Bound<'_, PyAny>, probabilities: Vec<f64>) -> PyResult<Self> {
        let edges = resolve_group_boundaries(boundaries)?;
        match Histogram::new(edges, probabilities) {
            Ok(dist) => Ok(PyHistogram { inner: dist }),
            Err(e) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(e)),
        }
    }

    /// Sample an energy value from the distribution.
    ///
    /// Returns:
    ///     float: Sampled energy in eV.
    pub fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    /// Get the bin boundaries.
    ///
    /// Returns:
    ///     List[float]: Energy bin edges in eV, length ``n + 1``.
    #[getter]
    pub fn boundaries(&self) -> Vec<f64> {
        self.inner.boundaries().to_vec()
    }

    /// Get the per-bin probabilities, as supplied.
    ///
    /// Returns:
    ///     List[float]: Relative probability mass for each bin.
    #[getter]
    pub fn probabilities(&self) -> Vec<f64> {
        self.inner.probabilities().to_vec()
    }

    /// Rich Jupyter display: the per-bin (range, probability) rows as a table.
    pub fn _repr_html_(&self) -> String {
        use crate::html_repr::{card, num, table};
        let b = self.boundaries();
        let p = self.probabilities();
        let limit = 6usize;
        let mut rows: Vec<Vec<String>> = Vec::new();
        for i in 0..p.len().min(limit) {
            rows.push(vec![
                format!("{} - {}", num(b[i]), num(b[i + 1])),
                num(p[i]),
            ]);
        }
        let mut body = table(&["energy bin (eV)", "probability"], &rows, 0);
        if p.len() > limit {
            body.push_str(&format!(
                "<div style=\"color:#656d76;font-size:11px;margin-top:4px;\">… {} more</div>",
                p.len() - limit
            ));
        }
        card("Histogram", &format!("{} bin(s)", p.len()), &body)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Histogram(boundaries={:?}, probabilities={:?})",
            self.inner.boundaries(),
            self.inner.probabilities()
        )
    }
}

/// Uniform energy distribution between two bounds.
#[gen_stub_pyclass]
#[pyclass(name = "Uniform", from_py_object)]
#[derive(Clone)]
pub struct PyUniform {
    pub inner: Uniform,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyUniform {
    /// Create a uniform energy distribution.
    ///
    /// Args:
    ///     low: Lower energy bound in eV.
    ///     high: Upper energy bound in eV.
    ///
    /// Returns:
    ///     Uniform: A uniform energy distribution.
    ///
    /// Raises:
    ///     ValueError: If low or high is NaN or infinite, or if low >= high
    ///         (lower bound must be less than upper bound).
    ///
    /// Examples:
    ///     >>> import yamc
    ///     >>> # Uniform distribution from 1 MeV to 20 MeV
    ///     >>> energy_dist = sources.Uniform(1e6, 20e6)
    #[new]
    pub fn new(low: f64, high: f64) -> PyResult<Self> {
        match Uniform::new(low, high) {
            Ok(dist) => Ok(PyUniform { inner: dist }),
            Err(e) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(e)),
        }
    }

    /// Sample an energy value from the distribution.
    ///
    /// Returns:
    ///     float: Sampled energy in eV, uniformly distributed between low and high.
    pub fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    /// Get the lower energy bound.
    ///
    /// Returns:
    ///     float: Lower bound in eV.
    #[getter]
    pub fn low(&self) -> f64 {
        self.inner.a()
    }

    /// Get the upper energy bound.
    ///
    /// Returns:
    ///     float: Upper bound in eV.
    #[getter]
    pub fn high(&self) -> f64 {
        self.inner.b()
    }

    /// Rich Jupyter display: the low / high bounds.
    pub fn _repr_html_(&self) -> String {
        use crate::html_repr::{card, kv, num};
        let body = kv(&[("low", num(self.inner.a())), ("high", num(self.inner.b()))]);
        card("Uniform", "", &body)
    }

    pub fn __repr__(&self) -> String {
        format!("Uniform(low={}, high={})", self.inner.a(), self.inner.b())
    }
}

/// Normal (Gaussian) energy distribution.
#[gen_stub_pyclass]
#[pyclass(name = "Normal", from_py_object)]
#[derive(Clone)]
pub struct PyNormal {
    pub inner: Normal,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyNormal {
    /// Create a normal (Gaussian) energy distribution.
    ///
    /// Args:
    ///     mean: Mean energy in eV.
    ///     standard_deviation: Standard deviation in eV (must be positive).
    ///
    /// Returns:
    ///     Normal: A normal energy distribution.
    ///
    /// Raises:
    ///     ValueError: If mean or standard_deviation is NaN or infinite, or if standard_deviation is
    ///         not positive.
    ///
    /// Examples:
    ///     >>> import yamc
    ///     >>> # Normal distribution centered at 14.06 MeV
    ///     >>> energy_dist = sources.Normal(14.06e6, 0.1e6)
    #[new]
    pub fn new(mean: f64, standard_deviation: f64) -> PyResult<Self> {
        match Normal::new(mean, standard_deviation) {
            Ok(dist) => Ok(PyNormal { inner: dist }),
            Err(e) => Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(e)),
        }
    }

    /// Sample an energy value from the distribution.
    ///
    /// Returns:
    ///     float: Sampled energy in eV.
    pub fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(&mut rng)
    }

    /// Get the mean energy.
    ///
    /// Returns:
    ///     float: Mean energy in eV.
    #[getter]
    pub fn mean(&self) -> f64 {
        self.inner.mean_val()
    }

    /// Get the standard deviation.
    ///
    /// Returns:
    ///     float: Standard deviation in eV.
    #[getter]
    pub fn standard_deviation(&self) -> f64 {
        self.inner.standard_deviation()
    }

    /// Rich Jupyter display: the mean and standard deviation.
    pub fn _repr_html_(&self) -> String {
        use crate::html_repr::{card, kv, num};
        let body = kv(&[
            ("mean", num(self.inner.mean_val())),
            ("standard_deviation", num(self.inner.standard_deviation())),
        ]);
        card("Normal", "", &body)
    }

    pub fn __repr__(&self) -> String {
        format!(
            "Normal(mean={}, standard_deviation={})",
            self.inner.mean_val(),
            self.inner.standard_deviation()
        )
    }
}

/// Energy distribution given by its density at a list of energies, linear in between.
#[gen_stub_pyclass]
#[pyclass(name = "Tabular", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyTabular {
    pub inner: Arc<TabulatedEnergy>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTabular {
    /// Create a tabulated energy distribution.
    ///
    /// Args:
    ///     energies: Energies in eV, at least two and strictly ascending.
    ///     density: Relative probability density at each energy. Normalized
    ///         internally, so only the relative values matter.
    ///
    /// Raises:
    ///     ValueError: If the lengths differ, the energies are not strictly
    ///         ascending, or a density is negative or they are all zero.
    ///
    /// Examples:
    ///     >>> import yamc
    ///     >>> # A triangle from 1 to 3 MeV
    ///     >>> energy_dist = yamc.sources.Tabular([1e6, 2e6, 3e6], [0, 1, 0])
    #[new]
    pub fn new(energies: Vec<f64>, density: Vec<f64>) -> PyResult<Self> {
        let inner = TabulatedEnergy::new(energies, density).map_err(value_error)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Sample an energy value from the distribution.
    ///
    /// Returns:
    ///     float: Sampled energy in eV.
    pub fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(|| rng.random())
    }

    /// The energies in eV.
    #[getter]
    pub fn energies(&self) -> Vec<f64> {
        self.inner.energies().to_vec()
    }

    /// Probability density (1/eV) at each energy, which integrates to 1.
    #[getter]
    pub fn density(&self) -> Vec<f64> {
        self.inner.density().to_vec()
    }

    pub fn __repr__(&self) -> String {
        tabular_repr(&self.inner)
    }
}

pub(crate) fn tabular_repr(table: &TabulatedEnergy) -> String {
    let energies = table.energies();
    format!(
        "Tabular({} energies from {} to {})",
        energies.len(),
        energies[0],
        energies[energies.len() - 1]
    )
}

/// The energies of D-T or D-D neutrons from a plasma.
///
/// The speed that the reaction gives a neutron adds to the thermal speed of the
/// ions, so the speed of these neutrons is a Gaussian and not their energy. That
/// makes the peak slightly lopsided: more neutrons are far above the mean than far
/// below it. `fusion_neutron_spectrum` gives the peak for an ion temperature.
#[gen_stub_pyclass]
#[pyclass(name = "NeutronPeak", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyNeutronPeak {
    pub inner: NeutronPeak,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyNeutronPeak {
    /// Create the peak with a mean and standard deviation.
    ///
    /// Args:
    ///     mean: Mean energy in eV.
    ///     standard_deviation: Standard deviation in eV, above 0 and less than the mean.
    ///
    /// Raises:
    ///     ValueError: If the standard deviation is not above 0 and less than the mean.
    ///
    /// Examples:
    ///     >>> import yamc
    ///     >>> energy_dist = yamc.sources.NeutronPeak(14.1e6, 0.3e6)
    #[new]
    pub fn new(mean: f64, standard_deviation: f64) -> PyResult<Self> {
        let inner =
            NeutronPeak::from_mean_and_std_dev(mean, standard_deviation).map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Sample an energy value from the distribution.
    ///
    /// Returns:
    ///     float: Sampled energy in eV.
    pub fn sample(&self) -> f64 {
        let mut rng = rand::rng();
        self.inner.sample(|| rng.random())
    }

    /// Probability density (1/eV) at an energy, which integrates to 1.
    ///
    /// Args:
    ///     energy: Energy in eV.
    pub fn density(&self, energy: f64) -> f64 {
        self.inner.density(energy)
    }

    /// Mean energy in eV.
    #[getter]
    pub fn mean(&self) -> f64 {
        self.inner.mean()
    }

    /// Standard deviation in eV.
    #[getter]
    pub fn standard_deviation(&self) -> f64 {
        self.inner.std_dev()
    }

    pub fn __repr__(&self) -> String {
        neutron_peak_repr(&self.inner)
    }
}

pub(crate) fn neutron_peak_repr(peak: &NeutronPeak) -> String {
    format!(
        "NeutronPeak(mean={}, standard_deviation={})",
        peak.mean(),
        peak.std_dev()
    )
}

/// The energies of the neutrons from a fusion reaction in a plasma.
///
/// D-T and D-D neutrons have a slightly lopsided peak, with the mean and width of
/// Ballabio et al. (Nucl. Fusion 38, 1998). T-T makes two neutrons that share
/// its energy with the alpha particle, so theirs is a continuum up to about
/// 9.4 MeV.
///
/// Args:
///     ion_temp: Ion temperature of the plasma in eV.
///     reactants: Fusion reactants, 'DD', 'DT' or 'TT' (default: 'DT').
///
/// Returns:
///     NeutronPeak | Tabular: The neutron energy distribution (in eV), a
///             NeutronPeak for 'DD' and 'DT' and a Tabular for 'TT'.
///
/// Raises:
///     ValueError: If ion_temp is not above 0 and at most 100 keV, or reactants
///             is invalid.
///
/// Examples:
///     >>> import yamc
///     >>> # D-T fusion neutron spectrum at 20 keV ion temperature
///     >>> energy_dist = yamc.sources.fusion_neutron_spectrum(20000.0)
///     >>> # D-D fusion neutron spectrum
///     >>> energy_dist = yamc.sources.fusion_neutron_spectrum(20000.0, reactants='DD')
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "fusion_neutron_spectrum", signature = (ion_temp, reactants="DT"))]
#[gen_stub(override_return_type(type_repr = "NeutronPeak | Tabular"))]
pub fn py_fusion_neutron_spectrum(
    py: Python<'_>,
    ion_temp: f64,
    reactants: &str,
) -> PyResult<Py<PyAny>> {
    let reaction = parse_reaction(reactants)?;
    let energy = fusion_neutron_spectrum(ion_temp, reaction).map_err(value_error)?;
    source_energy_distribution_into_py(py, energy)
}

/// Neutrons per second from a plasma that makes a given fusion power.
///
/// The power is shared between D-T, D-D and T-T reactions as the fuel and the
/// ion temperature have it, so this also counts the power of the D-D branch
/// without a neutron. Pass the result to ``with_source_strength`` to turn a
/// tally into a rate.
///
/// Args:
///     fusion_power: Fusion power of the plasma in W, alpha particles included.
///     ion_temp: Ion temperature of the plasma in eV.
///     fuel: Atom fraction of each fuel isotope, "D" and "T", which must sum to
///             1 (default: half of each).
///
/// Returns:
///     float: Neutrons per second.
///
/// Raises:
///     ValueError: If fusion_power is negative, ion_temp is not above 0 and at
///             most 100 keV, or the fuel fractions do not sum to 1.
///
/// Examples:
///     >>> import yamc
///     >>> # A 500 MW D-T plasma at 20 keV
///     >>> rate = yamc.sources.fusion_neutron_rate(500e6, 20000.0)
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "fusion_neutron_rate", signature = (fusion_power, ion_temp, fuel=None))]
pub fn py_fusion_neutron_rate(
    fusion_power: f64,
    ion_temp: f64,
    fuel: Option<HashMap<String, f64>>,
) -> PyResult<f64> {
    fusion_neutron_rate(fusion_power, ion_temp, parse_fuel(fuel)?).map_err(value_error)
}

/// Mean energy of all the neutrons from a plasma.
///
/// Args:
///     ion_temp: Ion temperature of the plasma in eV.
///     fuel: Atom fraction of each fuel isotope, "D" and "T", which must sum to
///             1 (default: half of each).
///
/// Returns:
///     float: The mean energy in eV, over the neutrons of D-T, D-D and T-T.
///
/// Raises:
///     ValueError: If ion_temp is not above 0 and at most 100 keV, or the fuel
///             fractions do not sum to 1.
///
/// Examples:
///     >>> import yamc
///     >>> energy = yamc.sources.fusion_neutron_mean_energy(20000.0)
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "fusion_neutron_mean_energy", signature = (ion_temp, fuel=None))]
pub fn py_fusion_neutron_mean_energy(
    ion_temp: f64,
    fuel: Option<HashMap<String, f64>>,
) -> PyResult<f64> {
    fusion_neutron_mean_energy(ion_temp, parse_fuel(fuel)?).map_err(value_error)
}

/// The share of the neutrons from a plasma that each fusion reaction makes.
///
/// These are the strengths to give sources of ``fusion_neutron_spectrum``. They
/// count neutrons rather than reactions: T-T makes two.
///
/// Args:
///     ion_temp: Ion temperature of the plasma in eV.
///     fuel: Atom fraction of each fuel isotope, "D" and "T", which must sum to
///             1 (default: half of each).
///
/// Returns:
///     dict[str, float]: The share of 'DT', 'DD' and 'TT' neutrons, which sum
///             to 1.
///
/// Raises:
///     ValueError: If ion_temp is not above 0 and at most 100 keV, or the fuel
///             fractions do not sum to 1.
///
/// Examples:
///     >>> import yamc
///     >>> sources = [
///     ...     yamc.NeutronSource(
///     ...         energy=yamc.sources.fusion_neutron_spectrum(20000.0, reactants),
///     ...         strength=fraction,
///     ...     )
///     ...     for reactants, fraction in yamc.sources.fusion_neutron_fractions(20000.0).items()
///     ... ]
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(name = "fusion_neutron_fractions", signature = (ion_temp, fuel=None))]
#[gen_stub(override_return_type(type_repr = "dict[str, float]"))]
pub fn py_fusion_neutron_fractions<'py>(
    py: Python<'py>,
    ion_temp: f64,
    fuel: Option<HashMap<String, f64>>,
) -> PyResult<Bound<'py, PyDict>> {
    let fractions = PyDict::new(py);
    for (reaction, fraction) in
        fusion_neutron_fractions(ion_temp, parse_fuel(fuel)?).map_err(value_error)?
    {
        fractions.set_item(reactants(reaction), fraction)?;
    }
    Ok(fractions)
}
