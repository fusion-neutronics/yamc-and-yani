//! Python bindings for the parametric tokamak plasma source and its shape.
//!
//! The shape's arguments make up a `TokamakShape`, passed to `tokamak_source` as
//! `shape`, as a `StellaratorShape` is to `stellarator_source`.

use std::collections::HashMap;

use crate::stub::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use yamc_source::distribution::check_finite;
use yamc_source::plasma::{neutron_source_density, Plasma, Profile, Reaction, TokamakShape};
use yamc_source::source::ParticleSource;

use crate::distribution::PyNeutronSource;

/// A float argument that may also be given as a sequence of floats, so the
/// profile helpers can be called on a single radius or on a whole array of
/// them for plotting.
pub(crate) enum FloatArg {
    Scalar(f64),
    Sequence(Vec<f64>),
}

impl FloatArg {
    pub(crate) fn extract(name: &str, ob: &Bound<'_, PyAny>) -> PyResult<Self> {
        if let Ok(value) = ob.extract::<f64>() {
            return Ok(Self::Scalar(value));
        }
        match ob.extract::<Vec<f64>>() {
            Ok(values) => Ok(Self::Sequence(values)),
            Err(_) => Err(PyErr::new::<PyTypeError, _>(format!(
                "{name} must be a float or a sequence of floats"
            ))),
        }
    }

    pub(crate) fn values(&self) -> &[f64] {
        match self {
            Self::Scalar(value) => std::slice::from_ref(value),
            Self::Sequence(values) => values,
        }
    }

    pub(crate) fn is_scalar(&self) -> bool {
        matches!(self, Self::Scalar(_))
    }
}

/// Return a float for a scalar input and a list for a sequence input.
pub(crate) fn shape_like(py: Python<'_>, scalar: bool, values: Vec<f64>) -> PyResult<Py<PyAny>> {
    if scalar {
        Ok(values[0].into_pyobject(py)?.into_any().unbind())
    } else {
        Ok(values.into_pyobject(py)?.into_any().unbind())
    }
}

/// Apply `f` elementwise, keeping the caller's scalar-or-sequence shape.
fn map_arg(
    py: Python<'_>,
    arg: &FloatArg,
    f: impl Fn(f64) -> Result<f64, String>,
) -> PyResult<Py<PyAny>> {
    let values = arg
        .values()
        .iter()
        .map(|value| f(*value))
        .collect::<Result<Vec<f64>, String>>()
        .map_err(value_error)?;
    shape_like(py, arg.is_scalar(), values)
}

/// Pair up two arguments elementwise, broadcasting a scalar against a
/// sequence. The result is a scalar only when both inputs are.
fn zip_args(
    first_name: &str,
    first: &FloatArg,
    second_name: &str,
    second: &FloatArg,
) -> PyResult<(Vec<(f64, f64)>, bool)> {
    let (left, right) = (first.values(), second.values());
    let length = left.len().max(right.len());
    if left.len() != length && !first.is_scalar() || right.len() != length && !second.is_scalar() {
        return Err(value_error(format!(
            "{first_name} and {second_name} must be the same length (got {} and {})",
            left.len(),
            right.len()
        )));
    }
    let pairs = (0..length)
        .map(|i| (left[i % left.len()], right[i % right.len()]))
        .collect();
    Ok((pairs, first.is_scalar() && second.is_scalar()))
}

pub(crate) fn value_error(error: impl std::fmt::Display) -> PyErr {
    PyErr::new::<PyValueError, _>(error.to_string())
}

pub(crate) fn parse_reaction(reaction: &str) -> PyResult<Reaction> {
    match reaction {
        "DD" => Ok(Reaction::DDn),
        "DT" => Ok(Reaction::DT),
        "TT" => Ok(Reaction::TT),
        other => Err(value_error(format!(
            "the fusing pair must be \"DD\", \"DT\" or \"TT\" (got {other:?})"
        ))),
    }
}

/// The name of the fusing pair of a reaction, as [`parse_reaction`] reads it.
pub(crate) fn reactants(reaction: Reaction) -> &'static str {
    match reaction {
        Reaction::DT => "DT",
        Reaction::DDn | Reaction::DDp => "DD",
        Reaction::TT => "TT",
    }
}

/// The fractions of the fuel ions that are deuterium and tritium.
pub(crate) fn parse_fuel(fuel: Option<HashMap<String, f64>>) -> PyResult<[f64; 2]> {
    let Some(fuel) = fuel else {
        return Ok([0.5, 0.5]);
    };
    if let Some(other) = fuel
        .keys()
        .find(|species| !["D", "T"].contains(&&***species))
    {
        return Err(value_error(format!(
            "fuel species must be \"D\" or \"T\" (got {other:?})"
        )));
    }
    let fractions = ["D", "T"].map(|species| fuel.get(species).copied().unwrap_or(0.0));
    let [d, t] = fractions;
    if fractions.iter().any(|f| !(0.0..=1.0).contains(f)) || (d + t - 1.0).abs() > 1.0e-9 {
        return Err(value_error(format!(
            "fuel fractions must each be from 0 to 1 and sum to 1 (got D: {d}, T: {t})"
        )));
    }
    Ok(fractions)
}

/// The profile of an ion density or temperature against normalised radius, from
/// arguments that are named `name` then `_centre`, `_pedestal` and so on.
#[allow(clippy::too_many_arguments)]
pub(crate) fn profile(
    name: &str,
    mode: &str,
    centre: f64,
    peaking_factor: f64,
    beta: f64,
    pedestal_radius: f64,
    pedestal: f64,
    separatrix: f64,
) -> PyResult<Profile> {
    let named = |error| value_error(format!("{name}_{error}"));
    // Made in every mode, so that an argument L mode has no use for is checked too
    let with_pedestal = Profile::pedestal(
        centre,
        peaking_factor,
        beta,
        pedestal_radius,
        pedestal,
        separatrix,
    )
    .map_err(named)?;
    match mode {
        "L" => Profile::parabolic(centre, peaking_factor).map_err(named),
        "H" | "A" => Ok(with_pedestal),
        other => Err(value_error(format!(
            "mode must be one of \"L\", \"H\" or \"A\" (got {other:?})"
        ))),
    }
}

/// `radius / minor_radius`, of a pedestal that must be inside the plasma.
fn normalised_pedestal(pedestal_radius: f64, minor_radius: f64) -> PyResult<f64> {
    if !(pedestal_radius > 0.0 && pedestal_radius < minor_radius) {
        return Err(value_error(format!(
            "pedestal_radius must be between 0 and the minor radius of {minor_radius} cm (got \
             {pedestal_radius} cm)"
        )));
    }
    Ok(pedestal_radius / minor_radius)
}

/// The values of a profile at the minor radii `r` (cm).
fn profile_at(
    py: Python<'_>,
    profile: Profile,
    r: &Bound<'_, PyAny>,
    minor_radius: f64,
) -> PyResult<Py<PyAny>> {
    let radii = FloatArg::extract("r", r)?;
    map_arg(py, &radii, |radius| {
        if !(0.0..=minor_radius).contains(&radius) {
            return Err(format!(
                "r must be between 0 and the minor radius of {minor_radius} cm (got {radius} cm)"
            ));
        }
        profile.at(radius / minor_radius).map_err(|e| e.to_string())
    })
}

/// The sources of a plasma as a list of `NeutronSource`.
pub(crate) fn neutron_sources(plasma: &Plasma) -> PyResult<Vec<PyNeutronSource>> {
    let sources = plasma.sources().map_err(value_error)?;
    Ok(sources
        .into_iter()
        .map(|source| PyNeutronSource {
            inner: ParticleSource::Neutron(source),
        })
        .collect())
}

/// A tokamak plasma shape: nested flux surfaces with elongation,
/// triangularity, a Shafranov shift and a vertical shift, in the parameterisation of Fausser et
/// al., Fus. Eng. Des. 87 (2012) 787.
///
/// The flux surface at normalised radius ``rho`` (0 on the magnetic axis, 1
/// on the plasma boundary) has minor radius ``a = rho * minor_radius``. At
/// poloidal angle ``theta`` it lies at
/// ``R = major_radius + a * cos(theta + triangularity * sin(theta)) + shift``
/// and ``Z = elongation * a * sin(theta) + vertical_shift``, where the Shafranov shift
/// ``shift = shafranov_factor * (1 - rho**2)`` moves the magnetic axis out by
/// ``shafranov_factor`` and falls to zero on the boundary.
///
/// This is the ``shape`` argument of ``tokamak_source``, as
/// ``StellaratorShape`` is for ``stellarator_source``.
///
/// Args:
///     major_radius: Plasma major radius (cm).
///     minor_radius: Plasma minor radius (cm), less than ``major_radius``.
///     elongation: Plasma elongation (dimensionless).
///     triangularity: Plasma triangularity (dimensionless), from -1 to 1.
///     shafranov_factor: Shafranov factor (cm), the outward radial shift of
///         the magnetic axis, less than half the minor radius either way.
///     vertical_shift: Height ``Z`` of the midplane of the plasma (cm).
///             Defaults to 0.
///
/// Raises:
///     ValueError: If a parameter is NaN or infinite (the message names it),
///         a radius or the elongation is not positive, the minor radius is
///         not less than the major radius, the triangularity is outside -1
///         to 1, or the Shafranov factor is half the minor radius or more.
///
/// Examples:
///     >>> import yamc
///     >>> shape = yamc.sources.TokamakShape(
///     ...     major_radius=906.0,
///     ...     minor_radius=292.258,
///     ...     elongation=1.557,
///     ...     triangularity=0.270,
///     ...     shafranov_factor=0.44789,
///     ... )
///     >>> r, z = shape.evaluate(1.0, 0.0)  # the outboard midplane
#[gen_stub_pyclass]
#[pyclass(name = "TokamakShape", frozen, from_py_object)]
#[derive(Clone)]
pub struct PyTokamakShape {
    pub inner: TokamakShape,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTokamakShape {
    #[new]
    #[pyo3(signature = (*, major_radius, minor_radius, elongation, triangularity, shafranov_factor, vertical_shift = 0.0))]
    fn new(
        major_radius: f64,
        minor_radius: f64,
        elongation: f64,
        triangularity: f64,
        shafranov_factor: f64,
        vertical_shift: f64,
    ) -> PyResult<Self> {
        let inner = TokamakShape::new(
            major_radius,
            minor_radius,
            elongation,
            triangularity,
            shafranov_factor,
            vertical_shift,
        )
        .map_err(value_error)?;
        Ok(Self { inner })
    }

    /// Plasma major radius (cm).
    #[getter]
    fn major_radius(&self) -> f64 {
        self.inner.major_radius()
    }

    /// Plasma minor radius (cm).
    #[getter]
    fn minor_radius(&self) -> f64 {
        self.inner.minor_radius()
    }

    /// Plasma elongation (dimensionless).
    #[getter]
    fn elongation(&self) -> f64 {
        self.inner.elongation()
    }

    /// Plasma triangularity (dimensionless).
    #[getter]
    fn triangularity(&self) -> f64 {
        self.inner.triangularity()
    }

    /// Shafranov factor (cm), the outward radial shift of the magnetic axis.
    #[getter]
    fn shafranov_factor(&self) -> f64 {
        self.inner.shafranov_factor()
    }

    /// Height of the midplane of the plasma (cm).
    #[getter]
    fn vertical_shift(&self) -> f64 {
        self.inner.vertical_shift()
    }

    /// Plasma volume (cm^3), inside the boundary ``rho = 1``.
    fn volume(&self) -> f64 {
        self.inner.volume()
    }

    /// Cylindrical ``(R, Z)`` in cm at flux coordinates ``(rho, theta)``.
    ///
    /// Either argument is a float or a sequence of floats; a scalar
    /// broadcasts against a sequence, so a whole flux surface or radial
    /// chord evaluates in one call.
    ///
    /// Args:
    ///     rho: Normalised radius, 0 on the magnetic axis and 1 on the
    ///         boundary.
    ///     theta: Poloidal angle (radians).
    ///
    /// Returns:
    ///     An ``(R, Z)`` tuple in cm, each a float or a list of floats.
    ///
    /// Raises:
    ///     ValueError: If ``rho`` is outside 0 to 1, ``theta`` is NaN or
    ///         infinite, or ``rho`` and ``theta`` are sequences of different
    ///         lengths.
    fn evaluate(
        &self,
        py: Python<'_>,
        rho: &Bound<'_, PyAny>,
        theta: &Bound<'_, PyAny>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let (pairs, scalar) = zip_args(
            "rho",
            &FloatArg::extract("rho", rho)?,
            "theta",
            &FloatArg::extract("theta", theta)?,
        )?;
        let (mut radii, mut heights) = (
            Vec::with_capacity(pairs.len()),
            Vec::with_capacity(pairs.len()),
        );
        for (rho, theta) in pairs {
            if !(0.0..=1.0).contains(&rho) {
                return Err(value_error(format!(
                    "rho must be between 0 and 1 (got {rho})"
                )));
            }
            check_finite("theta", theta).map_err(value_error)?;
            let (r, z) = self.inner.point(rho, theta);
            radii.push(r);
            heights.push(z);
        }
        Ok((
            shape_like(py, scalar, radii)?,
            shape_like(py, scalar, heights)?,
        ))
    }

    fn __repr__(&self) -> String {
        format!(
            "TokamakShape(major_radius={}, minor_radius={}, elongation={}, triangularity={}, \
             shafranov_factor={}, vertical_shift={})",
            self.inner.major_radius(),
            self.inner.minor_radius(),
            self.inner.elongation(),
            self.inner.triangularity(),
            self.inner.shafranov_factor(),
            self.inner.vertical_shift()
        )
    }
}

/// Build the neutron sources describing a parametric tokamak plasma.
///
/// The plasma is split into radial shells between flux surfaces. A shell
/// samples positions with the neutron source density at each radius times the
/// volume element of the shape, so neutrons are born along the flux surfaces,
/// and emits isotropically with the Ballabio spectrum at its emission-weighted
/// ion temperature. One source is returned per (shell, reaction), so D-D and
/// D-T neutrons keep their own spectra. Strengths are normalised to sum to 1;
/// the absolute neutron rate is set by the simulation, not here.
///
/// The shape and profile models are from Fausser et al., 'Tokamak D-T neutron
/// source models for different plasma physics confinement modes', Fus. Eng.
/// Des. 87 (2012) 787. The shape is given as one ``TokamakShape``, as
/// ``stellarator_source`` takes a ``StellaratorShape``.
///
/// The neutrons are from D-T, D-D and T-T fusion.
///
/// Args:
///     shape: The plasma shape.
///     mode: Confinement mode, one of 'L', 'H' or 'A'.
///     ion_density_centre: Ion density at the plasma centre (m^-3).
///     ion_density_peaking_factor: Ion density peaking factor (dimensionless).
///     ion_density_pedestal: Ion density at the pedestal (m^-3).
///     ion_density_separatrix: Ion density at the separatrix (m^-3).
///     ion_temperature_centre: Ion temperature at the plasma centre (eV).
///     ion_temperature_peaking_factor: Ion temperature peaking factor
///             (dimensionless, alpha_T in the reference).
///     ion_temperature_beta: Ion temperature beta exponent (dimensionless,
///             beta_T in the reference).
///     ion_temperature_pedestal: Ion temperature at the pedestal (eV).
///     ion_temperature_separatrix: Ion temperature at the separatrix (eV).
///     pedestal_radius: Minor radius at the pedestal (cm), less than the
///             shape's ``minor_radius``.
///     start_angle: Toroidal angle at which the plasma starts, in radians.
///             Defaults to 0.
///     rotation_angle: Toroidal extent of the plasma, in radians. Negative
///             extends the plasma the other way from ``start_angle``.
///             Defaults to a full torus.
///     fuel: Fuel species as keys ('D', 'T') and atom fractions as values,
///             which must sum to 1. Defaults to 50:50 D-T.
///
/// Returns:
///     list[NeutronSource]: One source per (radial shell, reaction), 200 shells
///             from the magnetic axis to the boundary.
///
/// Raises:
///     ValueError: If a parameter is NaN or infinite (the message names it),
///             the plasma parameters are inconsistent (for example a pedestal
///             radius beyond the shape's minor radius), the fuel is not D
///             and/or T, or the plasma is too cold to make neutrons.
///
/// Examples:
///     >>> import yamc
///     >>> shape = yamc.sources.TokamakShape(
///     ...     major_radius=906.0,
///     ...     minor_radius=292.258,
///     ...     elongation=1.557,
///     ...     triangularity=0.270,
///     ...     shafranov_factor=0.44789,
///     ... )
///     >>> sources = yamc.sources.tokamak_source(
///     ...     shape=shape,
///     ...     mode="H",
///     ...     ion_density_centre=1.09e20,
///     ...     ion_density_peaking_factor=1,
///     ...     ion_density_pedestal=1.09e20,
///     ...     ion_density_separatrix=3e19,
///     ...     ion_temperature_centre=45.9e3,
///     ...     ion_temperature_peaking_factor=8.06,
///     ...     ion_temperature_beta=6.0,
///     ...     ion_temperature_pedestal=6.09e3,
///     ...     ion_temperature_separatrix=0.1e3,
///     ...     pedestal_radius=0.8 * 292.258,
///     ... )
///     >>> model = yamc.Model(geometry, sources, tallies)  # doctest: +SKIP
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    name = "tokamak_source",
    signature = (
        *,
        shape,
        mode,
        ion_density_centre,
        ion_density_peaking_factor,
        ion_density_pedestal,
        ion_density_separatrix,
        ion_temperature_centre,
        ion_temperature_peaking_factor,
        ion_temperature_beta,
        ion_temperature_pedestal,
        ion_temperature_separatrix,
        pedestal_radius,
        start_angle = 0.0,
        rotation_angle = std::f64::consts::TAU,
        fuel = None,
    )
)]
pub fn py_tokamak_source(
    shape: PyTokamakShape,
    mode: &str,
    ion_density_centre: f64,
    ion_density_peaking_factor: f64,
    ion_density_pedestal: f64,
    ion_density_separatrix: f64,
    ion_temperature_centre: f64,
    ion_temperature_peaking_factor: f64,
    ion_temperature_beta: f64,
    ion_temperature_pedestal: f64,
    ion_temperature_separatrix: f64,
    pedestal_radius: f64,
    start_angle: f64,
    rotation_angle: f64,
    fuel: Option<HashMap<String, f64>>,
) -> PyResult<Vec<PyNeutronSource>> {
    let pedestal = normalised_pedestal(pedestal_radius, shape.inner.minor_radius())?;
    let [deuterium_fraction, tritium_fraction] = parse_fuel(fuel)?;
    neutron_sources(&Plasma {
        shape: shape.inner.into(),
        ion_density: profile(
            "ion_density",
            mode,
            ion_density_centre,
            ion_density_peaking_factor,
            2.0,
            pedestal,
            ion_density_pedestal,
            ion_density_separatrix,
        )?,
        ion_temperature: profile(
            "ion_temperature",
            mode,
            ion_temperature_centre,
            ion_temperature_peaking_factor,
            ion_temperature_beta,
            pedestal,
            ion_temperature_pedestal,
            ion_temperature_separatrix,
        )?,
        deuterium_fraction,
        tritium_fraction,
        start_angle,
        rotation_angle,
    })
}

/// Ion density of a tokamak plasma at a given minor radius.
///
/// The density depends only on the minor radius, so this is the profile the
/// parametric source is built from. Pass a float or a sequence of floats for
/// ``r``; the return keeps that shape.
///
/// Args:
///     mode: Confinement mode, one of 'L', 'H' or 'A'.
///     ion_density_centre: Ion density at the plasma centre (m^-3).
///     ion_density_peaking_factor: Ion density peaking factor (dimensionless).
///     ion_density_pedestal: Ion density at the pedestal (m^-3).
///     minor_radius: Plasma minor radius (cm).
///     pedestal_radius: Minor radius at the pedestal (cm).
///     ion_density_separatrix: Ion density at the separatrix (m^-3).
///     r: Local minor radius (cm), from 0 to ``minor_radius``.
///
/// Returns:
///     Ion density in m^-3, as a float or a list of floats.
///
/// Raises:
///     ValueError: If ``mode`` is not 'L', 'H' or 'A', or ``r`` falls outside
///             the plasma.
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    name = "tokamak_ion_density",
    signature = (
        *,
        mode,
        ion_density_centre,
        ion_density_peaking_factor,
        ion_density_pedestal,
        minor_radius,
        pedestal_radius,
        ion_density_separatrix,
        r,
    )
)]
pub fn py_tokamak_ion_density(
    py: Python<'_>,
    mode: &str,
    ion_density_centre: f64,
    ion_density_peaking_factor: f64,
    ion_density_pedestal: f64,
    minor_radius: f64,
    pedestal_radius: f64,
    ion_density_separatrix: f64,
    r: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    let density = profile(
        "ion_density",
        mode,
        ion_density_centre,
        ion_density_peaking_factor,
        2.0,
        normalised_pedestal(pedestal_radius, minor_radius)?,
        ion_density_pedestal,
        ion_density_separatrix,
    )?;
    profile_at(py, density, r, minor_radius)
}

/// Ion temperature of a tokamak plasma at a given minor radius.
///
/// The temperature depends only on the minor radius, so this is the profile
/// that sets the neutron spectrum across the plasma. Pass a float or a
/// sequence of floats for ``r``; the return keeps that shape.
///
/// Every temperature here is in eV.
///
/// Args:
///     r: Local minor radius (cm), from 0 to ``minor_radius``.
///     mode: Confinement mode, one of 'L', 'H' or 'A'.
///     pedestal_radius: Minor radius at the pedestal (cm).
///     ion_temperature_pedestal: Ion temperature at the pedestal (eV).
///     ion_temperature_centre: Ion temperature at the plasma centre (eV).
///     ion_temperature_beta: Ion temperature beta exponent (dimensionless).
///     ion_temperature_peaking_factor: Ion temperature peaking factor
///             (dimensionless).
///     ion_temperature_separatrix: Ion temperature at the separatrix (eV).
///     minor_radius: Plasma minor radius (cm).
///
/// Returns:
///     Ion temperature in eV, as a float or a list of floats.
///
/// Raises:
///     ValueError: If ``mode`` is not 'L', 'H' or 'A', or ``r`` falls outside
///             the plasma.
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(
    name = "tokamak_ion_temperature",
    signature = (
        *,
        r,
        mode,
        pedestal_radius,
        ion_temperature_pedestal,
        ion_temperature_centre,
        ion_temperature_beta,
        ion_temperature_peaking_factor,
        ion_temperature_separatrix,
        minor_radius,
    )
)]
pub fn py_tokamak_ion_temperature(
    py: Python<'_>,
    r: &Bound<'_, PyAny>,
    mode: &str,
    pedestal_radius: f64,
    ion_temperature_pedestal: f64,
    ion_temperature_centre: f64,
    ion_temperature_beta: f64,
    ion_temperature_peaking_factor: f64,
    ion_temperature_separatrix: f64,
    minor_radius: f64,
) -> PyResult<Py<PyAny>> {
    let temperature = profile(
        "ion_temperature",
        mode,
        ion_temperature_centre,
        ion_temperature_peaking_factor,
        ion_temperature_beta,
        normalised_pedestal(pedestal_radius, minor_radius)?,
        ion_temperature_pedestal,
        ion_temperature_separatrix,
    )?;
    profile_at(py, temperature, r, minor_radius)
}

/// Neutron source density of a fusing plasma.
///
/// Uses the Maxwellian-averaged reactivity of Bosch and Hale (Nucl. Fusion 32
/// (1992) 611) for D-T and D-D, which is fitted for ion temperatures from
/// 0.2 keV to 100 keV, and Hale's evaluation for T-T. Either numeric argument may be a
/// float or a sequence of floats, and a scalar broadcasts against a sequence.
///
/// Args:
///     ion_density: Density of reacting pairs (m^-6): ``n_D * n_T`` for D-T,
///             ``0.5 * n_D**2`` for D-D and ``0.5 * n_T**2`` for T-T.
///     ion_temperature: Ion temperature (eV).
///     reaction: The fusing pair, 'DD', 'DT' or 'TT'. 'DD' counts the
///             neutron-producing D(d,n)3He branch only, and 'TT' both
///             neutrons of T(t,2n)4He.
///
/// Returns:
///     Neutron source density in neutrons/s/m^3, as a float or a list of
///     floats.
///
/// Raises:
///     ValueError: If ``reaction`` is not one of those, or the ion temperature
///             is negative or too high for its fit.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(
    name = "tokamak_neutron_source_density",
    signature = (*, ion_density, ion_temperature, reaction = "DT")
)]
pub fn py_tokamak_neutron_source_density(
    py: Python<'_>,
    ion_density: &Bound<'_, PyAny>,
    ion_temperature: &Bound<'_, PyAny>,
    reaction: &str,
) -> PyResult<Py<PyAny>> {
    let reaction = parse_reaction(reaction)?;
    let (pairs, scalar) = zip_args(
        "ion_density",
        &FloatArg::extract("ion_density", ion_density)?,
        "ion_temperature",
        &FloatArg::extract("ion_temperature", ion_temperature)?,
    )?;
    let densities = pairs
        .into_iter()
        .map(|(pairs, temperature)| neutron_source_density(pairs, temperature, reaction))
        .collect::<Result<_, _>>()
        .map_err(value_error)?;
    shape_like(py, scalar, densities)
}
