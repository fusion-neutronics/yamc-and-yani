use crate::distribution::PyCylindricalRing;
use crate::distribution::{PyDiscrete, PyHistogram, PyNeutronPeak, PyNormal, PyTabular, PyUniform};
use crate::distribution::{PyIsotropic, PyMonodirectional};
use crate::stub::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3::prelude::*;
use pyo3::types::PyAny;
use yamc_source::distribution::angular::AngularDistribution;
use yamc_source::source::{
    ParticleSource, Source, SourceEnergyDistribution, SourceSpatialDistribution,
};

// Helper conversions between Python objects and the yamc-source types.
// Plain functions rather than `FromPyObject` / `IntoPyObject` impls, because
// the orphan rule blocks impls of foreign traits on foreign types, and those
// types live in `yamc-source`.

pub(crate) fn extract_angular_distribution(ob: &Bound<'_, PyAny>) -> PyResult<AngularDistribution> {
    if let Ok(mono) = ob.extract::<PyMonodirectional>() {
        Ok(mono.inner.clone())
    } else if let Ok(iso) = ob.extract::<PyIsotropic>() {
        Ok(iso.inner.clone())
    } else if let Ok([u, v, w]) = ob.extract::<[f64; 3]>() {
        AngularDistribution::new_monodirectional(u, v, w)
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "direction must be a vector (u, v, w) to beam along, sources.Isotropic() or \
             sources.Monodirectional(...)",
        ))
    }
}

pub(crate) fn angular_distribution_into_py(
    py: Python<'_>,
    d: AngularDistribution,
) -> PyResult<Py<PyAny>> {
    match d {
        AngularDistribution::Isotropic => {
            let obj = Py::new(py, PyIsotropic { inner: d })?;
            Ok(obj.into_any())
        }
        AngularDistribution::Monodirectional { .. } => {
            let obj = Py::new(py, PyMonodirectional { inner: d })?;
            Ok(obj.into_any())
        }
    }
}

pub(crate) fn extract_source_energy_distribution(
    ob: &Bound<'_, PyAny>,
) -> PyResult<SourceEnergyDistribution> {
    let distribution = if let Ok(discrete) = ob.extract::<PyDiscrete>() {
        SourceEnergyDistribution::Discrete(discrete.inner.clone())
    } else if let Ok(histogram) = ob.extract::<PyHistogram>() {
        SourceEnergyDistribution::Histogram(histogram.inner.clone())
    } else if let Ok(uniform) = ob.extract::<PyUniform>() {
        SourceEnergyDistribution::Uniform(uniform.inner.clone())
    } else if let Ok(normal) = ob.extract::<PyNormal>() {
        SourceEnergyDistribution::Normal(normal.inner.clone())
    } else if let Ok(peak) = ob.extract::<PyNeutronPeak>() {
        SourceEnergyDistribution::NeutronPeak(peak.inner)
    } else if let Ok(tabular) = ob.extract::<PyTabular>() {
        SourceEnergyDistribution::Tabular(tabular.inner)
    } else if let Ok(energy_val) = ob.extract::<f64>() {
        if !(energy_val > 0.0 && energy_val.is_finite()) {
            return Err(PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "energy must be a positive, finite number of eV (got {energy_val})"
            )));
        }
        yamc_source::distribution::energy::Discrete::new(vec![energy_val], vec![1.0])
            .map(SourceEnergyDistribution::Discrete)
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?
    } else {
        return Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "energy must be a number of eV, such as 14.06e6, or an energy distribution, such as sources.Histogram([1.0, 1e6, 20e6], [0.3, 0.7])",
        ));
    };
    distribution
        .check()
        .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
    Ok(distribution)
}

pub(crate) fn source_energy_distribution_into_py(
    py: Python<'_>,
    d: SourceEnergyDistribution,
) -> PyResult<Py<PyAny>> {
    match d {
        SourceEnergyDistribution::Discrete(d) => {
            let obj = Py::new(py, PyDiscrete { inner: d })?;
            Ok(obj.into_any())
        }
        SourceEnergyDistribution::Histogram(h) => {
            let obj = Py::new(py, PyHistogram { inner: h })?;
            Ok(obj.into_any())
        }
        SourceEnergyDistribution::Uniform(u) => {
            let obj = Py::new(py, PyUniform { inner: u })?;
            Ok(obj.into_any())
        }
        SourceEnergyDistribution::Normal(n) => {
            let obj = Py::new(py, PyNormal { inner: n })?;
            Ok(obj.into_any())
        }
        SourceEnergyDistribution::NeutronPeak(p) => {
            let obj = Py::new(py, PyNeutronPeak { inner: p })?;
            Ok(obj.into_any())
        }
        SourceEnergyDistribution::Tabular(t) => {
            let obj = Py::new(py, PyTabular { inner: t })?;
            Ok(obj.into_any())
        }
    }
}

pub(crate) fn extract_source_spatial_distribution(
    ob: &Bound<'_, PyAny>,
) -> PyResult<SourceSpatialDistribution> {
    if let Ok(cyl) = ob.extract::<PyCylindricalRing>() {
        Ok(SourceSpatialDistribution::CylindricalRing(Box::new(
            cyl.inner.clone(),
        )))
    } else if let Ok(m) = ob.extract::<crate::distribution::PyMeshDistribution>() {
        Ok(SourceSpatialDistribution::Mesh(Box::new(m.inner)))
    } else if let Ok(xyz) = ob.extract::<[f64; 3]>() {
        yamc_source::distribution::spatial::check_position("position", xyz)
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
        Ok(SourceSpatialDistribution::Point(
            yamc_source::distribution::spatial::Point::new(xyz),
        ))
    } else {
        Err(PyErr::new::<pyo3::exceptions::PyTypeError, _>(
            "position must be a tuple/list of 3 floats (x, y, z), a CylindricalRing or a MeshDistribution",
        ))
    }
}

pub(crate) fn source_spatial_distribution_into_py(
    py: Python<'_>,
    d: SourceSpatialDistribution,
) -> PyResult<Py<PyAny>> {
    match d {
        SourceSpatialDistribution::Point(p) => {
            // A fixed point is returned as a plain (x, y, z) list, matching the
            // tuple form accepted by `position=`.
            let pos = p.position().to_vec();
            Ok(pos.into_pyobject(py)?.into_any().unbind())
        }
        SourceSpatialDistribution::CylindricalRing(c) => {
            let obj = Py::new(py, PyCylindricalRing { inner: *c })?;
            Ok(obj.into_any())
        }
        SourceSpatialDistribution::FluxShell(s) => {
            let obj = Py::new(py, crate::distribution::PyFluxShell { inner: *s })?;
            Ok(obj.into_any())
        }
        SourceSpatialDistribution::Mesh(m) => {
            let obj = Py::new(py, crate::distribution::PyMeshDistribution { inner: *m })?;
            Ok(obj.into_any())
        }
    }
}

// ---------------------------------------------------------------------------
// Shared helpers to avoid duplicating code in NeutronSource / PhotonSource
// ---------------------------------------------------------------------------

fn source_repr(name: &str, src: &Source, strength: f64) -> String {
    let position_str = match &src.space {
        SourceSpatialDistribution::Point(p) => {
            let pos = p.position();
            format!("({}, {}, {})", pos[0], pos[1], pos[2])
        }
        SourceSpatialDistribution::CylindricalRing(c) => {
            let o = c.origin;
            format!("CylindricalRing(origin=[{}, {}, {}])", o[0], o[1], o[2])
        }
        SourceSpatialDistribution::FluxShell(s) => crate::distribution::flux_shell_repr(s),
        SourceSpatialDistribution::Mesh(m) => format!(
            "MeshDistribution({} of {} elements emitting)",
            m.num_emitting(),
            m.num_elements()
        ),
    };
    let energy_str = match &src.energy {
        SourceEnergyDistribution::Discrete(d) => {
            format!(
                "Discrete(energies={:?}, probabilities={:?})",
                d.energies(),
                d.probabilities()
            )
        }
        SourceEnergyDistribution::Histogram(h) => {
            format!(
                "Histogram(boundaries={:?}, probabilities={:?})",
                h.boundaries(),
                h.probabilities()
            )
        }
        SourceEnergyDistribution::Uniform(u) => {
            format!("Uniform(low={}, high={})", u.a(), u.b())
        }
        SourceEnergyDistribution::Tabular(t) => crate::distribution::tabular_repr(t),
        SourceEnergyDistribution::NeutronPeak(p) => crate::distribution::neutron_peak_repr(p),
        SourceEnergyDistribution::Normal(n) => {
            format!(
                "Normal(mean={}, standard_deviation={})",
                n.mean_val(),
                n.standard_deviation()
            )
        }
    };
    let strength_str = if (strength - 1.0).abs() > f64::EPSILON {
        format!(", strength={}", strength)
    } else {
        String::new()
    };
    format!(
        "{}(position={}, energy={}{})",
        name, position_str, energy_str, strength_str
    )
}

fn build_source(
    particle_type: yamc_particle::ParticleType,
    position: Option<SourceSpatialDistribution>,
    energy: Option<SourceEnergyDistribution>,
    direction: Option<AngularDistribution>,
    strength: Option<f64>,
) -> PyResult<Source> {
    // Apply the per-particle-type energy default (or fail-fast for photons,
    // which have no canonical default birth energy) in yamc-source.
    let mut src = Source::with_default_energy(particle_type, energy)
        .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
    if let Some(val) = position {
        src.space = val;
    }
    if let Some(val) = direction {
        src.angle = val;
    }
    if let Some(s) = strength {
        yamc_source::source::check_strength(s)
            .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
        src.strength = s;
    }
    Ok(src)
}

// ---------------------------------------------------------------------------
// NeutronSource / PhotonSource
//
// The two pyclasses expose an identical method set; they differ only in the
// Python class name, the `ParticleSource` variant their constructor builds,
// the `__repr__` label, and a couple of docstring examples. The macro below
// generates both from a single template so the shared logic lives in one
// place.
// ---------------------------------------------------------------------------

macro_rules! particle_source_pyclass {
    (
        $rust_name:ident,
        py_name = $py_name:literal,
        variant = $variant:ident,
        struct_doc = $struct_doc:literal,
        new_doc = $new_doc:literal,
    ) => {
        #[doc = $struct_doc]
        #[gen_stub_pyclass]
        #[pyclass(name = $py_name, from_py_object)]
        #[derive(Clone)]
        pub struct $rust_name {
            pub inner: ParticleSource,
        }

        #[gen_stub_pymethods]
        #[pymethods]
        impl $rust_name {
            #[doc = $new_doc]
            #[new]
            #[pyo3(signature = (*, position=None, energy=None, direction=None, strength=None))]
            pub fn new(
                position: Option<&Bound<'_, PyAny>>,
                energy: Option<&Bound<'_, PyAny>>,
                direction: Option<&Bound<'_, PyAny>>,
                strength: Option<f64>,
            ) -> PyResult<Self> {
                let position = position
                    .map(extract_source_spatial_distribution)
                    .transpose()?;
                let energy = energy.map(extract_source_energy_distribution).transpose()?;
                let direction = direction.map(extract_angular_distribution).transpose()?;
                Ok($rust_name {
                    inner: ParticleSource::$variant(build_source(
                        yamc_particle::ParticleType::$variant,
                        position,
                        energy,
                        direction,
                        strength,
                    )?),
                })
            }

            #[cfg(feature = "transport")]
            /// Sample a particle from the source.
            pub fn sample(&self) -> crate::particle::PyParticle {
                let mut rng = rand::rng();
                crate::particle::PyParticle {
                    inner: self.inner.sample(&mut rng),
                }
            }

            #[cfg(feature = "transport")]
            /// Sample ``n`` particles at once, returning their birth positions
            /// and energies.
            ///
            /// The compiled batch form of calling :meth:`sample` in a loop.
            ///
            /// Args:
            ///     n: Number of particles to sample.
            ///
            /// Returns:
            ///     A ``(positions, energies)`` tuple where ``positions`` is a
            ///     list of ``[x, y, z]`` (length ``n``) and ``energies`` is a
            ///     list of floats in eV (length ``n``).
            #[pyo3(signature = (n))]
            pub fn sample_n(
                &self,
                #[pyo3(from_py_with = crate::args::sample_count)] n: usize,
            ) -> (Vec<[f64; 3]>, Vec<f64>) {
                let mut rng = rand::rng();
                let mut positions = Vec::with_capacity(n);
                let mut energies = Vec::with_capacity(n);
                for _ in 0..n {
                    let p = self.inner.sample(&mut rng);
                    positions.push(p.position);
                    energies.push(p.energy);
                }
                (positions, energies)
            }

            #[cfg(feature = "transport")]
            /// Write sampled source points to a VTK-HDF file for ParaView,
            /// each with its ``energy`` in eV.
            ///
            /// :func:`yamc.sources.to_vtkhdf` writes the points of a list of
            /// sources.
            ///
            /// Args:
            ///     path: Output file path (recommended extension: ``.vtkhdf``).
            ///     samples: Number of points to sample.
            ///     length_unit: Unit of the written positions.
            #[pyo3(signature = (path, *, samples=1000, length_unit="cm"))]
            pub fn to_vtkhdf(
                &self,
                path: std::path::PathBuf,
                #[pyo3(from_py_with = crate::args::samples)] samples: usize,
                #[gen_stub(override_type(type_repr = "typing.Literal['mm', 'cm', 'm', 'km']"))]
                length_unit: &str,
            ) -> PyResult<()> {
                write_sources(
                    std::slice::from_ref(&self.inner),
                    &path,
                    samples,
                    length_unit,
                )
            }

            /// Spatial distribution describing where particles are sampled.
            /// Returns an ``(x, y, z)`` list for a fixed point, or the spatial
            /// distribution object.
            #[getter]
            pub fn position(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                source_spatial_distribution_into_py(
                    py,
                    self.inner
                        .source()
                        .expect("built from distributions")
                        .space
                        .clone(),
                )
            }

            /// Set the birth location: an ``(x, y, z)`` point in cm, a
            /// ``CylindricalRing`` or a ``MeshDistribution``.
            ///
            /// Raises:
            ///     ValueError: If a point has a NaN or infinite coordinate.
            ///         The position is then left as it was.
            #[setter(position)]
            pub fn set_position(&mut self, position: &Bound<'_, PyAny>) -> PyResult<()> {
                self.inner
                    .source_mut()
                    .expect("built from distributions")
                    .space = extract_source_spatial_distribution(position)?;
                Ok(())
            }

            /// Energy distribution describing source particle energies in eV.
            /// Returns a `Discrete`, `Uniform`, or `Normal` distribution.
            #[getter]
            pub fn energy(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                source_energy_distribution_into_py(
                    py,
                    self.inner
                        .source()
                        .expect("built from distributions")
                        .energy
                        .clone(),
                )
            }

            #[setter(energy)]
            pub fn set_energy(&mut self, energy: &Bound<'_, PyAny>) -> PyResult<()> {
                self.inner
                    .source_mut()
                    .expect("built from distributions")
                    .energy = extract_source_energy_distribution(energy)?;
                Ok(())
            }

            /// Angular distribution describing source particle directions.
            /// Returns an `Isotropic` or `Monodirectional` distribution.
            #[getter]
            pub fn direction(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
                angular_distribution_into_py(
                    py,
                    self.inner
                        .source()
                        .expect("built from distributions")
                        .angle
                        .clone(),
                )
            }

            #[setter(direction)]
            pub fn set_direction(&mut self, direction: &Bound<'_, PyAny>) -> PyResult<()> {
                self.inner
                    .source_mut()
                    .expect("built from distributions")
                    .angle = extract_angular_distribution(direction)?;
                Ok(())
            }

            /// Relative strength of this source for multi-source weighting.
            /// Default is 1.0; only meaningful when multiple sources are passed to a Model.
            #[getter]
            pub fn strength(&self) -> f64 {
                self.inner.strength()
            }

            /// Set the relative strength of this source.
            ///
            /// Raises:
            ///     ValueError: If the strength is NaN, infinite or negative. It
            ///         is then left as it was. Zero is allowed, and such a
            ///         source never emits.
            #[setter]
            pub fn set_strength(&mut self, value: f64) -> PyResult<()> {
                yamc_source::source::check_strength(value)
                    .map_err(PyErr::new::<pyo3::exceptions::PyValueError, _>)?;
                self.inner
                    .source_mut()
                    .expect("built from distributions")
                    .strength = value;
                Ok(())
            }

            #[gen_stub(skip)]
            fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<crate::pickle::Reduced<'py>> {
                let state = crate::pickle::to_state(&slf.borrow().inner)?;
                crate::pickle::reduce(slf.as_any(), "_from_state", &state)
            }

            #[gen_stub(skip)]
            #[staticmethod]
            fn _from_state(state: &[u8]) -> PyResult<Self> {
                Ok($rust_name {
                    inner: crate::pickle::from_state(state)?,
                })
            }

            pub fn __repr__(&self) -> String {
                source_repr(
                    $py_name,
                    self.inner.source().expect("built from distributions"),
                    self.inner.strength(),
                )
            }
        }
    };
}

particle_source_pyclass! {
    PyNeutronSource,
    py_name = "NeutronSource",
    variant = Neutron,
    struct_doc = " A neutron particle source with spatial, energy, and angular distributions.",
    new_doc = " Create a neutron source.\n\n Args:\n     position: Birth location. Pass a tuple/list ``(x, y, z)`` in cm for a fixed\n            point (recommended), or a spatial distribution object\n            (yamc.sources.CylindricalRing, yamc.sources.MeshDistribution) for finer control.\n            Defaults to the origin (0, 0, 0).\n     energy: Birth energy. Pass a float in eV for a single energy (recommended),\n            or an energy distribution (sources.Discrete, sources.Uniform, sources.Normal)\n            for a spectrum. Defaults to 14.06 MeV (D-T fusion).\n     direction: Angular distribution (e.g., sources.Isotropic()).\n            Defaults to Isotropic.\n     strength: Source strength for multi-source weighting. Defaults to 1.0.\n\n Returns:\n     NeutronSource: A neutron source.\n\n Raises:\n     ValueError: If ``position`` has a NaN or infinite coordinate, ``energy``\n         is a NaN or infinite number, or ``strength`` is NaN, infinite or\n         negative. The message names the parameter and its value.",
}

particle_source_pyclass! {
    PyPhotonSource,
    py_name = "PhotonSource",
    variant = Photon,
    struct_doc = " A photon particle source with spatial, energy, and angular distributions.",
    new_doc = " Create a photon source.\n\n Args:\n     position: Birth location. Pass a tuple/list ``(x, y, z)`` in cm for a fixed\n            point (recommended), or a spatial distribution object\n            (yamc.sources.CylindricalRing, yamc.sources.MeshDistribution) for finer control.\n            Defaults to the origin (0, 0, 0).\n     energy: Birth energy. Pass a float in eV for a single energy (recommended),\n            or an energy distribution (sources.Discrete, sources.Uniform, sources.Normal)\n            for a spectrum. Required: photons have no default birth energy, so\n            omitting this raises a ValueError.\n     direction: Angular distribution (e.g., sources.Isotropic()).\n            Defaults to Isotropic.\n     strength: Source strength for multi-source weighting. Defaults to 1.0.\n\n Returns:\n     PhotonSource: A photon source.\n\n Raises:\n     ValueError: If ``energy`` is omitted, ``position`` has a NaN or infinite\n         coordinate, ``energy`` is a NaN or infinite number, or ``strength`` is\n         NaN, infinite or negative. The message names the parameter and its\n         value.",
}

/// The sources a `sample_n` call draws from: one `NeutronSource` or
/// `PhotonSource`, or an iterable of them.
#[cfg(feature = "transport")]
fn extract_source_list(sources: &Bound<'_, PyAny>) -> PyResult<Vec<ParticleSource>> {
    let one = |item: &Bound<'_, PyAny>| -> Option<ParticleSource> {
        item.extract::<PyNeutronSource>()
            .map(|s| s.inner)
            .or_else(|_| item.extract::<PyPhotonSource>().map(|s| s.inner))
            .ok()
    };
    if let Some(source) = one(sources) {
        return Ok(vec![source]);
    }
    let not_sources = || {
        pyo3::exceptions::PyTypeError::new_err(
            "sources must be a NeutronSource, a PhotonSource, or a list of them",
        )
    };
    let list: Vec<ParticleSource> = sources
        .try_iter()
        .map_err(|_| not_sources())?
        .map(|item| one(&item?).ok_or_else(not_sources))
        .collect::<PyResult<_>>()?;
    if list.is_empty() {
        return Err(pyo3::exceptions::PyValueError::new_err(
            "sources must not be empty",
        ));
    }
    Ok(list)
}

/// Sample ``n`` particles from a list of sources, sharing them out by
/// strength as transport does.
///
/// Each particle comes from a source picked with probability proportional to
/// its ``strength``, so the points follow the emission: a parametric plasma
/// source from :func:`tokamak_source` (hundreds of sources, one per shell and
/// reaction) is denser where the plasma burns hottest, and its D-D fraction is
/// right. Sampling every source the same number of times would instead give
/// every shell the same weight. No transport runs.
///
/// Args:
///     sources: A ``NeutronSource`` or ``PhotonSource``, or a list of them.
///     n: Number of particles to sample, in all.
///     seed: Seed for a reproducible draw. Without one each call differs.
///
/// Returns:
///     A ``(positions, energies)`` tuple, as :meth:`NeutronSource.sample_n`
///     returns: ``positions`` is a list of ``[x, y, z]`` in cm and
///     ``energies`` a list of floats in eV, ``n`` of each.
///
/// Raises:
///     TypeError: If ``sources`` is not a source or a list of them.
///     ValueError: If the list is empty or its strengths add up to zero.
///
/// Examples:
///     >>> positions, energies = yamc.sources.sample_n(plasma, 40_000, seed=1)
#[cfg(feature = "transport")]
#[crate::stub::gen_stub_pyfunction]
#[pyfunction(name = "sample_n")]
#[pyo3(signature = (sources, n, seed=None))]
pub fn py_sample_n(
    #[gen_stub(override_type(
        type_repr = "NeutronSource | PhotonSource | typing.Sequence[NeutronSource | PhotonSource]"
    ))]
    sources: &Bound<'_, PyAny>,
    n: usize,
    seed: Option<u64>,
) -> PyResult<(Vec<[f64; 3]>, Vec<f64>)> {
    let sources = extract_source_list(sources)?;
    let (positions, energies, _) = yamc_source::source::sample_by_strength(&sources, n, seed)
        .map_err(pyo3::exceptions::PyValueError::new_err)?;
    Ok((positions, energies))
}

/// Write points sampled from a list of sources to a VTK-HDF file for ParaView.
///
/// The points are shared out by strength as :func:`sample_n` does, so the
/// cloud follows the emission. Each carries its ``energy`` in eV and
/// ``source_id``, the index of its source in the list.
///
/// Args:
///     sources: A ``NeutronSource`` or ``PhotonSource``, or a list of them.
///     path: Output file path (recommended extension: ``.vtkhdf``).
///     samples: Number of points, in all.
///     length_unit: Unit of the written positions.
///
/// Examples:
///     >>> yamc.sources.to_vtkhdf(plasma, "plasma.vtkhdf", samples=50_000)
#[cfg(feature = "transport")]
#[crate::stub::gen_stub_pyfunction]
#[pyfunction(name = "to_vtkhdf")]
#[pyo3(signature = (sources, path, *, samples=1000, length_unit="cm"))]
pub fn py_sources_to_vtkhdf(
    #[gen_stub(override_type(
        type_repr = "NeutronSource | PhotonSource | typing.Sequence[NeutronSource | PhotonSource]"
    ))]
    sources: &Bound<'_, PyAny>,
    path: std::path::PathBuf,
    #[pyo3(from_py_with = crate::args::samples)] samples: usize,
    #[gen_stub(override_type(type_repr = "typing.Literal['mm', 'cm', 'm', 'km']"))]
    length_unit: &str,
) -> PyResult<()> {
    write_sources(&extract_source_list(sources)?, &path, samples, length_unit)
}

#[cfg(feature = "transport")]
fn write_sources(
    sources: &[ParticleSource],
    path: &std::path::Path,
    samples: usize,
    length_unit: &str,
) -> PyResult<()> {
    yamc_vtkhdf::Block::source(sources, samples)
        .and_then(|points| yamc_vtkhdf::write_blocks(path, vec![points], length_unit))
        .map_err(crate::vtkhdf_error)
}
