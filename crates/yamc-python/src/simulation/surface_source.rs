//! `SurfaceSource`: the particles one run saved at a surface, as the source of
//! another.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Arc;
use yamc_particle::ParticleType;
use yamc_source::surface_source::SurfaceSource;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

/// The particles a run stopped at its ``record_surfaces``, as the source of a
/// second run.
///
/// It splits a deep problem in two. The first run stops every particle at its
/// first crossing of the surface; the second starts from there, over the whole
/// geometry. Each tally's answer is the sum of the two runs'. Particles that
/// come back through the surface are the second run's, so nothing is counted
/// twice wherever the surface is.
///
/// Get one from ``results.surface_source`` or ``SurfaceSource.from_arrow``. The
/// second run's tallies are per source particle of the first run, and each of
/// its histories starts every particle one history of the first run sent
/// through, so its standard errors hold the first run's noise too. It runs at
/// most ``source_particles`` histories, and all of them when no
/// ``total_particles`` is given; most cost nothing in a deep problem. Combine
/// the two runs' errors in quadrature (they are nearly independent, and
/// exactly so for a tally only one of them reaches).
///
/// Examples:
///     >>> first = model.simulate_transport(1_000_000, record_surfaces=surface)
///     >>> second = yamc.Model(
///     ...     geometry=geometry,
///     ...     source=first.surface_source.with_replays(10),
///     ...     tallies=[tally],
///     ... ).simulate_transport()
///     >>> mean = first[tally].mean + second[tally].mean
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "SurfaceSource", frozen, from_py_object)]
#[derive(Clone)]
pub struct PySurfaceSource {
    pub inner: Arc<SurfaceSource>,
}

impl From<SurfaceSource> for PySurfaceSource {
    fn from(inner: SurfaceSource) -> Self {
        Self {
            inner: Arc::new(inner),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PySurfaceSource {
    /// Source particles of the run that recorded it: the most histories a run
    /// of it may have.
    #[getter]
    fn source_particles(&self) -> u64 {
        self.inner.source_particles()
    }

    /// How many of them sent at least one particle through the surface: what
    /// the second run's statistics rest on.
    #[getter]
    fn contributing_histories(&self) -> usize {
        self.inner.contributing_histories()
    }

    /// Particles recorded.
    fn __len__(&self) -> usize {
        self.inner.particles().len()
    }

    /// Weight that crossed the surface for the first time, per source particle
    /// of the run that recorded it.
    #[getter]
    fn weight_per_source_particle(&self) -> f64 {
        self.inner.weight_per_source_particle()
    }

    /// Times a run starts each particle.
    #[getter]
    fn replays(&self) -> u32 {
        self.inner.replays()
    }

    /// The same particles, each started ``replays`` times by a run, on
    /// different random numbers and with that share of its weight. It lowers
    /// the noise the second run adds, not the first run's own, and the errors
    /// say so.
    ///
    /// Args:
    ///     replays: Times to start each particle, at least 1.
    fn with_replays(&self, replays: u32) -> PyResult<Self> {
        SurfaceSource::clone(&self.inner)
            .with_replays(replays)
            .map(Into::into)
            .map_err(PyValueError::new_err)
    }

    /// The same particles turned about the origin and then moved, for a second
    /// model built in another frame.
    ///
    /// Args:
    ///     rotation: Rotation matrix, as its three rows. Defaults to no
    ///         rotation.
    ///     translation: ``(x, y, z)`` in cm, added after the rotation.
    #[pyo3(signature = (rotation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], translation=[0.0, 0.0, 0.0]))]
    fn moved(&self, rotation: [[f64; 3]; 3], translation: [f64; 3]) -> PyResult<Self> {
        SurfaceSource::clone(&self.inner)
            .moved(rotation, translation)
            .map(Into::into)
            .map_err(PyValueError::new_err)
    }

    /// The particles as a dict of columns, for ``pandas.DataFrame``:
    /// ``history``, ``particle``, ``x``, ``y``, ``z`` (cm), ``u``, ``v``,
    /// ``w``, ``energy`` (eV) and ``weight``.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = self.inner.particles();
        let d = PyDict::new(py);
        d.set_item(
            "history",
            self.inner.iter().map(|(h, _)| h).collect::<Vec<_>>(),
        )?;
        let name = |t: ParticleType| match t {
            ParticleType::Photon => "photon",
            _ => "neutron",
        };
        d.set_item(
            "particle",
            p.iter().map(|p| name(p.particle_type)).collect::<Vec<_>>(),
        )?;
        for (i, (at, along)) in [("x", "u"), ("y", "v"), ("z", "w")].into_iter().enumerate() {
            d.set_item(at, p.iter().map(|p| p.position[i]).collect::<Vec<_>>())?;
            d.set_item(along, p.iter().map(|p| p.direction[i]).collect::<Vec<_>>())?;
        }
        d.set_item("energy", p.iter().map(|p| p.energy).collect::<Vec<_>>())?;
        d.set_item("weight", p.iter().map(|p| p.weight).collect::<Vec<_>>())?;
        Ok(d)
    }

    /// Save the particles to an Arrow IPC file, one row each, for
    /// ``from_arrow`` to load in another session.
    ///
    /// Args:
    ///     path (str | os.PathLike | None): Where to write.
    ///
    /// Returns:
    ///     bytes | None: The file's bytes when ``path`` is None.
    #[pyo3(signature = (path=None))]
    fn to_arrow(
        &self,
        py: Python<'_>,
        path: Option<std::path::PathBuf>,
    ) -> PyResult<Option<Py<pyo3::types::PyBytes>>> {
        let bytes =
            yamc::surface_source::to_arrow_bytes(&self.inner).map_err(PyValueError::new_err)?;
        yani_python::file_io::write_or_return(py, path, &bytes)
    }

    /// Load particles that ``to_arrow`` saved.
    ///
    /// Args:
    ///     source (str | os.PathLike | bytes): A file path, or the bytes
    ///         ``to_arrow()`` returned.
    #[classmethod]
    fn from_arrow(
        _cls: &Bound<'_, pyo3::types::PyType>,
        source: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let bytes = yani_python::file_io::read_source(source)?;
        yamc::surface_source::from_arrow_bytes(&bytes)
            .map(Into::into)
            .map_err(PyValueError::new_err)
    }

    #[gen_stub(skip)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<yani_python::pickle::Reduced<'py>> {
        let state = slf.call_method0("to_arrow")?;
        yani_python::pickle::reduce(slf.as_any(), "from_arrow", state.extract()?)
    }

    fn __repr__(&self) -> String {
        format!(
            "SurfaceSource(particles={}, contributing_histories={}, source_particles={}, \
             replays={})",
            self.inner.particles().len(),
            self.inner.contributing_histories(),
            self.inner.source_particles(),
            self.inner.replays()
        )
    }
}
