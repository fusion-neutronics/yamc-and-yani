//! `DataUncertainty`: ask a transmutation for nuclear-data uncertainty.
//!
//! Optional everywhere it appears. Without it nothing is read, folded,
//! factorized or sampled, and the inventories are bit-identical to a build that
//! never had this feature.

use crate::stub::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use yani_transmute::uncertainty::{
    check_convergence, DataUncertainty, Source, DEFAULT_CONVERGENCE,
};

/// Request nuclear-data uncertainty on a transmutation.
///
/// Pass one to :meth:`Material.transmute` and the result carries a standard
/// deviation on every nuclide density alongside the mean.
///
/// What it can cover, by source (``DataUncertainty.available_sources()``):
///
/// - ``"cross_sections"``: the activation cross sections, sampled from the
///   ENDF MF=33 covariance folded against this material's own spectrum, and
///   where the library folder carries the evaluation's resonance parameters
///   (MF=2 and MF=32, ``resonance_parameters.arrow``), the parameters
///   themselves: each replica draws them from their covariance, rebuilds the
///   resonance range's cross sections from the draw and Doppler broadens the
///   change to the temperature in use, so the resonance range's uncertainty
///   is exact in the parameters rather than first order. On a
///   transport-coupled run the change is folded against the flux the
///   transport tallied on the nuclide's own energy grid through its
///   resonances, so a self-shielded resonance is weighted with its own flux
///   dip. A nuclide whose parameters cannot be sampled keeps the first-order
///   MF=32 rows of ``covariance.arrow``, and the report says which and why;
/// - ``"flux_spectrum"``: the spectrum itself, from the per-bin
///   ``flux_standard_deviation`` given on a ``Pulse``;
/// - ``"half_life"``: every reachable nuclide's half-life, from the decay
///   data's own standard deviation. A replica's half-lives are used in its
///   solve AND in the activity, decay heat and dose evaluated from it, so a
///   saturated activity (``lambda N = R``) is correctly insensitive to its
///   own half-life rather than inheriting the density's spread;
/// - ``"decay_branching"``: the decay branching ratios of every reachable
///   parent with several modes and a stated sigma, drawn so the parent's
///   total is kept and every ratio stays between zero and it: each mode but
///   one from a logit-normal with the evaluated ratio as its mean and the
///   stated sigma as its standard deviation, the last their complement,
///   coupled so the modes carry the zero-sum covariance of largest entropy
///   that realises every stated sigma (for two or three modes the only one).
///   A small branch with a large relative sigma is drawn skewed, never below
///   zero. A largest sigma above the sum of the others' is drawn as that sum;
///   a single mode stating no sigma is the complement of the rest when it is
///   the largest or the only way to trade; a mode whose sigma no ratio with
///   its mean can have (``sigma**2 >= b * (T - b)``), and a mode stating none
///   otherwise, are held at their ratios and the rest share what is left.
///   The report names every parent short of its stated sigmas by why;
/// - ``"composition"``: every component of the material given as a ``Range``,
///   drawn uniformly over it, the largest component without one taking up the
///   change. Only what the user gives as a range is drawn, never an isotopic
///   abundance. It applies to ``Material.transmute`` without self-shielding
///   and to a coupled transport run, which transports every replica on its
///   own composition. A self-shielded solve, ``method="independent"`` and a
///   shutdown dose take their reaction rates at one composition, so they
///   raise for a material with ranges unless ``sources`` leaves
///   ``"composition"`` out, which holds the material at the middle of its
///   ranges.
///   ``TransmutationResults.get_composition_effect`` gives the result at each
///   end of each range;
/// - ``"statistical"``: the Monte Carlo uncertainty of transport-tallied
///   reaction rates, from their per-history covariance, drawn independently
///   for each material since their tallies are separate estimates. It
///   applies to ``Model.simulate_transmutation``, as ``"flux_spectrum"``
///   applies only to ``Material.transmute``; each call ignores the other's,
///   and the report's ``sources`` lists what actually applied;
/// - ``"decay_energy"``: each nuclide's mean decay energy, from the sigma the
///   decay data gives each recoverable-heat component (beta, gamma, alpha),
///   or the total's where it gives no split. It moves decay heat only: a decay
///   energy never enters the solve, so the inventory and activity are
///   untouched;
/// - ``"decay_photon_lines"``: each decay photon spectrum's normalisation
///   (FD for lines, FC for a continuum), one draw per spectrum common to all
///   its lines, and each line's own intensity (dRI) and energy (dER), from
///   the decay data's MT=457 sigmas. It moves the decay photon spectrum, the
///   contact dose and, through the gamma decay energy E_EM, which follows
///   each replica's drawn lines in place of a ``"decay_energy"`` draw, the
///   decay heat; no photon enters the solve. The decay data do not state how
///   a nuclide's photon intensities are correlated beyond the normalisation
///   (between the lines' dRI, between a normalisation and its lines, between
///   gamma and x-ray spectra), so each output is evaluated at both ends:
///   ``Estimate.standard_deviation`` takes them independent and
///   ``Estimate.standard_deviation_correlated`` fully correlated. A N1S dose
///   (``PulseSchedule.time_correct_tally``) draws the normalisations alone;
/// - ``"fission_yield"``: each fissioning parent's independent yields (MT=454),
///   from the DY the evaluation states on each, drawn on the tape's own
///   products and summed onto the chain's the way the converter summed the
///   nominal yields. No evaluation states a correlation between yields, so
///   each is drawn independently and the yields of a draw are not
///   renormalised. An actinide that borrows another's yields shares its draw.
///   Needs a chain that carries the evaluated yields
///   (``fission_yields/evaluated_yields.arrow``); without one every parent is
///   listed under ``no_fission_yield_uncertainty``;
/// - ``"isomer_branching"``: the isomeric split of every reachable reaction
///   whose evaluation states the MF=40 covariance of its final states'
///   production cross sections (the MF=10 partials of the branching
///   subsection, from its ``branching_covariance.arrow``). Each stated
///   state's production is drawn on the covariance's own energy grid, folded
///   against the same spectrum and weight as the nominal split, and the
///   split re-made from the draw by the nominal branching rule. Where the
///   list names its ground state only the shares move, and they still sum to
///   one, while the reaction's total stays the cross sections' (MF=33), so
///   the uncertainty of the total is not counted twice. An isomer listed
///   alone, and every ``(n,n')`` isomer, is an absolute production: it is
///   made at its drawn value, the ground state taking the rest of the total,
///   so its own MF=40 sigma replaces the MF=33 sigma of its reaction that it
///   carries with ``"cross_sections"`` alone, and can be the smaller. Applies
///   to ``Material.transmute``; a transport run's split comes from tallied
///   partials and is held.
///
/// Each cross-section draw is a lognormal multiplier with the covariance's
/// own mean and variance, so a sampled rate is never negative and nothing is
/// floored. The correlated Gaussian deviates are kept (a Gaussian copula), so
/// the ordering between channels is preserved, but the Pearson correlations
/// come out weaker than evaluated as the sigmas grow. Half-lives and decay
/// energies are drawn the same way, one nuclide at a time: the decay data
/// states a mean and a sigma for each and no correlation, so the draws carry
/// exactly what the evaluation states and are never negative. So are the decay
/// photon normalisations, intensities and energies, with the one correlation
/// the data does state, a spectrum's normalisation common to its lines, and
/// the ones it does not state bounded rather than assumed.
///
/// Held at their nominal values, with uncertainties of their own that this
/// does not propagate:
///
/// - the decay branching ratios ``"decay_branching"`` does not sample (a
///   sigma wider than the ratio allows, or no sigma to draw), and the per-decay
///   photon lines and decay energy of a drawn parent, which follow its
///   nominal branching;
/// - the isomeric split of a reaction whose evaluation states no MF=40
///   covariance on any of its states, listed in
///   ``no_isomer_branching_uncertainty``, and
///   MF=40 blocks ``"isomer_branching"`` cannot use (another evaluation's
///   partner, a partner that is not an MF=10 production, NC, absolute and
///   short-range layouts, a state the branching rule folds no curve for),
///   counted in ``isomer_branching_blocks_not_used``;
/// - covariance correlating an evaluation with one the run does not hold
///   (MAT1 naming a material not in the run, counted in
///   ``skipped_cross_material``), covariance with a quantity that is not a
///   cross section (XMF1 not 0 or 3), covariance derived from other sections
///   by an NC block that cannot be derived (LTY 1-4, or an LTY=0 block
///   counted in ``skipped_nc``), the covariance of a lumped reaction
///   (MT=851-870) stated in barns, listed in
///   ``lumped_covariance_not_assignable``, and the resonance-parameter
///   covariance (MF=32) of a range neither sampled nor in
///   ``covariance.arrow``: a library converted before the converter wrote
///   either, or a resonance range whose formalism ``endf`` does not
///   reconstruct. No library yani reads states an XMF1 other than 0 or 3,
///   an NC block with LTY 1-4, or a lump in barns. What is sampled is each
///   reaction's explicit MF=33 blocks, the resonance parameters where the
///   folder carries them and otherwise the resonance-range blocks the
///   converter derives from MF=32 and writes beside them, the blocks of a
///   lumped reaction for each of its components (one component is the lump;
///   several each take the lump's relative perturbation, moving together),
///   for a level sum with no covariance of its own its levels' (W186
///   ``(n,p)`` as the lumped MT 855 of MT 600 and 649), and for a reaction
///   an LTY=0 NC block states as a sum of others (ENDF/B-VIII.1 O16 (n,p) as
///   MT 600 to 603, U235 MT 4 as MT 51 plus the lumped MT 851), the
///   covariance derived from the named reactions' own blocks and the cross
///   blocks between them. A block correlating two evaluations the run both
///   holds (the neutron standards: ENDF/B-VIII.1 U235 fission with U238
///   fission and capture, Pu239 fission, Au197 capture and Li6 (n,t)) is
///   applied, counted in ``applied_cross_material``: the two nuclides are
///   drawn jointly, one draw per replica shared by every material;
/// - with ``self_shielding_chord`` or ``self_shielding_shape``, the cross
///   sections of a nuclide not loaded whole (a product the material starts
///   without) in the mixture total every flux shape is solved from, listed in
///   ``shielding_rate_level``, and the shape's response in the damage energy.
///   Every other nuclide's partials, elastic among them, are perturbed point
///   by point with its sampled resonance parameters, its total rebuilt from
///   them, and every flux shape and rate re-solved per replica
///   (``shielding_recollapses``);
/// - on a transport run, the flux's response to a perturbed cross section:
///   there is one transport, not one per replica. The tallied values
///   themselves are still drawn by the ``"statistical"`` source;
/// - the decay photon spectrum covariance and continuum shape (MF=8 MT=457
///   LCOV, which no library states), photon attenuation (XCOM), air energy
///   absorption (NIST SRD 126), the ICRP-116 fluence-to-dose coefficients and
///   the contact-dose build-up factor;
/// - the material's composition where it is not given as a ``Range``, its
///   density, natural isotopic abundances and the
///   AME2020 atomic masses used to convert mass fractions;
/// - any source switched off with ``sources``, or with nothing to act on (a
///   spectrum given without ``flux_standard_deviation``). When only some of a material's
///   spectra have one, the entry is ``"flux spectrum (spectra without a sigma
///   only)"`` and ``spectra_without_flux_sigma`` gives the count. A rate
///   under a spectrum with a sigma that the flux draw cannot move is named
///   in ``flux_rates_without_terms``.
///
/// ``TransmutationResults.get_data_uncertainty_info`` lists every one of these
/// that applied to a material under ``not_perturbed``, along with any nuclide
/// whose evaluation carries no covariance, any unstable nuclide whose
/// half-life or decay energy has no stated sigma, and any whose stated
/// half-life or decay-energy sigma no draw can carry.
///
/// Args:
///     seed (int): Base seed. A given nuclide's perturbation in a given replica
///         is a pure function of ``(seed, replica, nuclide)``, so the same seed
///         reproduces the same answer regardless of replica count, iteration
///         order, or what else is in the material.
///     samples (int, optional): Fixed replica count. Leave as ``None`` (the
///         default) to let the solver add replicas, 64 at a time, until every
///         tracked standard deviation is known to ``convergence``. A number
///         here bounds cost or reproduces a specific run: exactly that many
///         replicas run, and the info still lists any standard deviation that
///         did not reach ``convergence``.
///     sources (list[str], optional): Which inputs to perturb. ``None`` (the
///         default) means every source this build implements. Restricting it is
///         how a run isolates one contribution, so that adding a source and
///         watching the inventory sigma grow is a measurement rather than a
///         guess.
///
///         Naming a source this build cannot perturb **raises**, rather than
///         being ignored. A source that has not landed yet must not look like
///         one that contributed nothing. ``DataUncertainty.available_sources()``
///         lists what there is.
///     attribution (bool): Also say where the uncertainty comes from, read
///         with ``TransmutationResults.get_uncertainty_breakdown``. Off by
///         default because it costs further solves: one ensemble per source,
///         each source alone, and one deterministic solve per contributor. It
///         changes none of the numbers the run otherwise reports.
///     convergence (float, optional): How well each standard deviation must
///         be known before the run stops: the standard error of the sample
///         standard deviation, relative to it, ``SE(sigma) / sigma``. ``None``
///         (the default) means 0.05.
///         The standard error allows for a heavy tail (it carries the sample
///         kurtosis), so a skewed output needs more replicas than a Gaussian
///         one, for which a target ``t`` needs about ``1 / (2 t^2) + 1``: 201
///         at 0.05. It is judged at every step, not only the last, on every
///         nuclide density within 1e-6 of the largest at that step and on the
///         total activity, decay heat and decay photon line rate, leaving out
///         any whose standard deviation is under 0.01% of its value. The
///         photon spectrum line by line and the contact dose are not judged,
///         as their dose quantity and build-up are chosen when they are read.
///         At least 128 replicas run whatever the target, since the kurtosis
///         is too noisy to trust on fewer, and at most 1024: a run that stops
///         there sets ``hit_cap`` in the info and lists every output, nuclide
///         and step that missed under ``unconverged``. Must be between 0 and 1.
///
/// Examples:
///     >>> results = iron.transmute(
///     ...     schedule=sched,
///     ...     data_uncertainty=yamc.DataUncertainty(seed=42),
///     ... )
///     >>> results.get_nuclide_density(iron.id, "Mn56", 1)
///     1.234e-08
///     >>> results.get_nuclide_uncertainty(iron.id, "Mn56", 1)
///     8.7e-10
#[gen_stub_pyclass]
// `from_py_object` because this is taken as an ARGUMENT to
// `Material.transmute`, so it has to convert back out of Python.
#[pyclass(name = "DataUncertainty", from_py_object)]
#[derive(Clone)]
pub struct PyDataUncertainty {
    pub inner: DataUncertainty,
    /// Whether `sources` was given, rather than left to mean every source
    /// the build implements. A caller that perturbs only some sources (a
    /// transport run perturbs cross sections) refuses an explicit request for
    /// the others but takes the default as everything it can do.
    pub sources_given: bool,
    /// Whether `convergence` was given, so a caller that runs a fixed replica
    /// count (a transport run) can refuse it rather than ignore it.
    pub convergence_given: bool,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyDataUncertainty {
    #[new]
    #[pyo3(signature = (seed = 1, samples = None, sources = None, attribution = false, convergence = None))]
    fn new(
        seed: u64,
        samples: Option<usize>,
        sources: Option<Vec<String>>,
        attribution: bool,
        convergence: Option<f64>,
    ) -> PyResult<Self> {
        if samples == Some(0) {
            return Err(PyValueError::new_err(
                "samples must be at least 1; pass samples=None to let the solver \
                 choose when the standard deviations are known to `convergence`",
            ));
        }
        let convergence_given = convergence.is_some();
        let convergence = convergence.unwrap_or(DEFAULT_CONVERGENCE);
        check_convergence(convergence).map_err(PyValueError::new_err)?;
        let sources_given = sources.is_some();
        let sources = match sources {
            None => Source::IMPLEMENTED.to_vec(),
            Some(names) => {
                if names.is_empty() {
                    return Err(PyValueError::new_err(
                        "sources must name at least one source; pass sources=None \
                         for every source this build implements",
                    ));
                }
                names
                    .iter()
                    .map(|n| Source::parse(n).map_err(PyValueError::new_err))
                    .collect::<PyResult<Vec<_>>>()?
            }
        };
        Ok(Self {
            inner: DataUncertainty {
                seed,
                samples,
                sources,
                attribution,
                convergence,
            },
            sources_given,
            convergence_given,
        })
    }

    /// The uncertainty sources this build can perturb.
    ///
    /// Returns:
    ///     list[str]: Names accepted by the ``sources`` argument.
    #[staticmethod]
    fn available_sources() -> Vec<String> {
        Source::IMPLEMENTED
            .iter()
            .map(|s| s.name().to_string())
            .collect()
    }

    #[getter]
    fn seed(&self) -> u64 {
        self.inner.seed
    }

    #[getter]
    fn samples(&self) -> Option<usize> {
        self.inner.samples
    }

    /// Whether the run also says where the uncertainty comes from.
    #[getter]
    fn attribution(&self) -> bool {
        self.inner.attribution
    }

    /// The target for each standard deviation's standard error, relative to
    /// it, that an adaptive run stops on.
    #[getter]
    fn convergence(&self) -> f64 {
        self.inner.convergence
    }

    #[getter]
    fn sources(&self) -> Vec<String> {
        self.inner
            .sources
            .iter()
            .map(|s| s.name().to_string())
            .collect()
    }

    fn __repr__(&self) -> String {
        let samples = match self.inner.samples {
            Some(n) => n.to_string(),
            None => "None".to_string(),
        };
        format!(
            "DataUncertainty(seed={}, samples={samples}, sources={:?}, convergence={})",
            self.inner.seed,
            self.sources(),
            self.inner.convergence,
        )
    }
}

/// A report of a data-uncertainty run as plain Python objects.
///
/// Plain ones rather than a class because it is a report, not an interface: a
/// caller prints it, logs it, or checks one key. `pythonize` keeps what JSON
/// would lose, the integer keys and an infinite sigma change.
pub fn report_to_python<'py>(
    py: Python<'py>,
    report: &impl serde::Serialize,
) -> PyResult<Bound<'py, PyAny>> {
    Ok(pythonize::pythonize(py, report)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use yani_transmute::uncertainty::Info;
    use yani_transmute::uncertainty_report::InfoReport;

    /// JSON has neither, so a report must not pass through it.
    #[test]
    fn an_infinite_change_and_integer_keys_reach_python() {
        let info = Info {
            worst_sigma_change: f64::INFINITY,
            unsupported_layouts: [(7, 2)].into(),
            ..Default::default()
        };
        Python::initialize();
        Python::attach(|py| {
            let report = report_to_python(py, &InfoReport(&info)).unwrap();
            let get = |key: &str| report.get_item(key).unwrap();
            let change: f64 = get("worst_sigma_change").extract().unwrap();
            assert_eq!(change, f64::INFINITY);
            let layouts = get("unsupported_layouts");
            assert_eq!(layouts.get_item(7).unwrap().extract::<usize>().unwrap(), 2);
        });
    }
}
