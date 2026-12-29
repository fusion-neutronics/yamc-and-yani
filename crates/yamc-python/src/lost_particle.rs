use crate::simulation::{PyModel, PyTracks};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use yamc::util::lost_particle::LostParticle;
use yamc_particle::particle::ParticleType;
use yani_python::stub::{gen_stub_pyclass, gen_stub_pymethods};

/// A particle that was lost during transport due to a geometry gap.
///
/// Contains diagnostic information about the particle's state at the
/// time it was lost, including position, direction, energy, and the
/// last known cell and surface.
///
/// Examples:
///     >>> model.simulate_transport()
///     >>> for lp in model.lost_particles:
///     ...     print(f"Lost {lp.particle_type} at {lp.position}, E={lp.energy} eV")
///     ...     print(f"  Last cell: {lp.last_cell_name} (ID: {lp.last_cell_id})")
///     ...     print(f"  Surface crossed: {lp.surface_id}")
///     >>> model.lost_particles[0].track().to_vtkhdf("lost_particle.vtkhdf")
#[gen_stub_pyclass]
#[pyclass(module = "yamc._core", name = "LostParticle")]
pub struct PyLostParticle {
    inner: LostParticle,
    /// The model that lost it, which replays its history.
    model: Py<PyModel>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyLostParticle {
    /// Particle type ("neutron" or "photon").
    #[getter]
    fn particle_type(&self) -> String {
        match self.inner.particle_type {
            ParticleType::Neutron => "neutron".to_string(),
            ParticleType::Photon => "photon".to_string(),
        }
    }

    /// Position where the particle was lost [x, y, z] in cm.
    #[getter]
    fn position(&self) -> [f64; 3] {
        self.inner.position
    }

    /// Direction the particle was traveling [u, v, w].
    #[getter]
    fn direction(&self) -> [f64; 3] {
        self.inner.direction
    }

    /// Energy of the particle in eV.
    #[getter]
    fn energy(&self) -> f64 {
        self.inner.energy
    }

    /// Cell ID of the last cell the particle was in before getting lost.
    #[getter]
    fn last_cell_id(&self) -> Option<u32> {
        self.inner.last_cell_id
    }

    /// Name of the last cell the particle was in before getting lost.
    #[getter]
    fn last_cell_name(&self) -> Option<String> {
        self.inner.last_cell_name.clone()
    }

    /// Surface ID of the surface that was crossed when the particle got lost.
    #[getter]
    fn surface_id(&self) -> Option<usize> {
        self.inner.surface_id
    }

    /// Index of the source history it was lost in, as ``capture_tracks`` of
    /// ``simulate_transport`` counts them. ``None`` for a particle lost on the
    /// GPU, or among the photons of a shutdown dose or R2S run.
    #[getter]
    fn history(&self) -> Option<u64> {
        self.inner.history.as_ref().map(|h| h.index)
    }

    /// Seed of the run it was lost in; ``None`` where ``history`` is.
    #[getter]
    fn seed(&self) -> Option<u64> {
        self.inner.history.as_ref().map(|h| h.settings.seed)
    }

    /// Rerun the history it was lost in and return its tracks.
    ///
    /// Only that one history is transported. The model's tallies and lost
    /// particles are left as they are. The lost particle's own track runs
    /// from its birth to a ``"lost"`` event at ``position``; the history's
    /// other particles have tracks too.
    ///
    /// Raises:
    ///     ValueError: If ``history`` is ``None``, or if the model was changed
    ///         since the run and the history no longer loses the particle.
    ///
    /// Examples:
    ///     >>> tracks = model.lost_particles[0].track()
    ///     >>> tracks.to_vtkhdf("lost_particle.vtkhdf")
    fn track(&self, py: Python<'_>) -> PyResult<PyTracks> {
        let model = self.model.try_borrow(py)?;
        let (model, lost) = (&model.inner, &self.inner);
        py.detach(|| model.track_lost_particle(lost))
            .map(PyTracks::from)
            .map_err(PyValueError::new_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "LostParticle(type={}, pos=[{:.6e}, {:.6e}, {:.6e}], E={:.6e} eV)",
            match self.inner.particle_type {
                ParticleType::Neutron => "neutron",
                ParticleType::Photon => "photon",
            },
            self.inner.position[0],
            self.inner.position[1],
            self.inner.position[2],
            self.inner.energy
        )
    }
}

impl PyLostParticle {
    pub fn new(inner: LostParticle, model: Py<PyModel>) -> Self {
        Self { inner, model }
    }
}
