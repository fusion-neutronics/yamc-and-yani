use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::sync::Arc;
use yamc::surface_source::SurfaceSource;
use yamc_particle::ParticleType;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

/// The particles that entered a region in one run, as the source of another.
///
/// Comes from ``results.surface_source`` of a run made with
/// ``simulate_transport(capture_surface_source=region)``, or from a file with
/// ``SurfaceSource.from_arrow``. Pass it as a model's ``source``:
///
///     >>> results = model.simulate_transport(100_000, capture_surface_source=wall.above)
///     >>> results.surface_source.to_arrow("wall.arrow")
///     >>> beyond = yamc.Model(geometry, tallies, source=yamc.SurfaceSource.from_arrow("wall.arrow"))
///     >>> beyond.simulate_transport()
///
/// Results of that run are per source particle of the first run, and their
/// standard errors include the first run's statistics. Tallies are complete
/// only inside the region. A particle that leaves the region ends there, as
/// each of its returns was recorded too, unless the region starts at a vacuum
/// boundary of the first geometry: its particles were followed no further, so
/// the second run follows them everywhere.
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "SurfaceSource", frozen, from_py_object)]
#[derive(Clone)]
pub struct PySurfaceSource {
    pub inner: Arc<SurfaceSource>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PySurfaceSource {
    /// Load a surface source that ``to_arrow`` saved.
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
        let inner = SurfaceSource::from_arrow_bytes(&bytes).map_err(PyValueError::new_err)?;
        Ok(Self {
            inner: Arc::new(inner),
        })
    }

    /// Save to an Arrow IPC file at ``path``, or return the file's bytes when
    /// ``path`` is None.
    ///
    /// One row per particle, about 80 bytes each, readable with pyarrow or
    /// polars: ``history``, ``particle``, position ``x, y, z`` (cm), direction
    /// ``u, v, w``, ``energy`` (eV), ``weight`` and ``urr_random`` (the
    /// unresolved-resonance draw the particle holds, NaN for none).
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
        let bytes = self.inner.to_arrow_bytes().map_err(PyValueError::new_err)?;
        yani_python::file_io::write_or_return(py, path, &bytes)
    }

    /// Histories of the run that recorded the particles, which the results of
    /// a run started from them are per.
    #[getter]
    fn n_histories(&self) -> u64 {
        self.inner.histories()
    }

    /// Particles recorded.
    fn __len__(&self) -> usize {
        self.inner.crossings().len()
    }

    /// ``n`` recorded particles picked at random: their positions and
    /// energies.
    #[gen_stub(skip)]
    fn _sample_points(&self, n: usize) -> PyResult<(Vec<[f64; 3]>, Vec<f64>)> {
        if self.inner.crossings().is_empty() {
            return Err(PyValueError::new_err(
                "the surface source holds no particles",
            ));
        }
        let mut rng = rand::rng();
        Ok((0..n)
            .map(|_| self.inner.sample(&mut rng))
            .map(|p| (p.position, p.energy))
            .unzip())
    }

    #[gen_stub(skip)]
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<yani_python::pickle::Reduced<'py>> {
        let state = slf
            .get()
            .inner
            .to_arrow_bytes()
            .map_err(PyValueError::new_err)?;
        yani_python::pickle::reduce(slf.as_any(), "from_arrow", &state)
    }

    fn __repr__(&self) -> String {
        let count = |kind| {
            let all = self.inner.crossings().iter();
            all.filter(|c| c.particle == kind).count()
        };
        format!(
            "SurfaceSource(neutrons={}, photons={}, n_histories={})",
            count(ParticleType::Neutron),
            count(ParticleType::Photon),
            self.inner.histories()
        )
    }
}

/// The surface source `source` is, alone or as a list's one item; an error for
/// one among other sources.
pub(super) fn surface_source_of(source: &Bound<'_, PyAny>) -> PyResult<Option<Arc<SurfaceSource>>> {
    if let Ok(s) = source.extract::<PySurfaceSource>() {
        return Ok(Some(s.inner));
    }
    let Ok(items) = source.extract::<Vec<Bound<'_, PyAny>>>() else {
        return Ok(None);
    };
    let found = items
        .iter()
        .find_map(|i| i.extract::<PySurfaceSource>().ok());
    if found.is_some() && items.len() > 1 {
        return Err(PyValueError::new_err(
            "a SurfaceSource must be the model's only source: its histories are those of the \
             run that recorded it",
        ));
    }
    Ok(found.map(|s| s.inner))
}

/// The region of `capture_surface_source=`.
pub(super) fn capture_region(value: &Bound<'_, PyAny>) -> PyResult<yamc::geo::Region> {
    value
        .extract::<crate::geometry::PyRegion>()
        .map(|r| r.region)
        .map_err(|_| {
            PyTypeError::new_err(
                "capture_surface_source takes the region to record particles entering, such as \
                 surface.above (outside a sphere, or past a plane) or surface.below",
            )
        })
}
