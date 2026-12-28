use crate::stub::{gen_stub_pyclass, gen_stub_pymethods};
use pyo3::prelude::*;
use rand::rng;
use yamc_nuclide::reaction_product::{AngleDistribution, AngleEnergyDistribution, ReactionProduct};

/// A product emitted by a nuclear reaction: particle type, emission mode,
/// decay rate, and the angle/energy distributions used to sample it.
#[gen_stub_pyclass]
#[pyclass(name = "ReactionProduct", from_py_object)]
#[derive(Clone, Debug)]
pub struct PyReactionProduct {
    pub inner: ReactionProduct,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyReactionProduct {
    fn __repr__(&self) -> String {
        format!(
            "ReactionProduct(particle='{}', emission_mode='{}', distributions={})",
            self.inner.particle,
            self.inner.emission_mode,
            self.inner.distribution.len()
        )
    }

    /// Draw the outgoing energy (eV) and scattering cosine of one particle
    /// emitted at `incoming_energy` (eV).
    ///
    /// Raises:
    ///     ValueError: For a product of two-body scattering, whose energy
    ///         follows from its angle: sample `angle_distribution` instead.
    fn sample(&self, incoming_energy: f64) -> PyResult<(f64, f64)> {
        let two_body = |d: &AngleEnergyDistribution| {
            matches!(
                d,
                AngleEnergyDistribution::UncorrelatedAngleEnergy { energy: None, .. }
            )
        };
        if self.inner.distribution.iter().any(two_body) {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "this product has no outgoing energy distribution: in two-body scattering \
                 the energy follows from the angle, so sample angle_distribution instead",
            ));
        }
        Ok(self.inner.sample(incoming_energy, &mut rng()))
    }

    /// Decay rate (1/s) of the precursors behind a delayed product, zero for a
    /// prompt one.
    #[getter]
    fn decay_rate(&self) -> f64 {
        self.inner.decay_rate
    }

    /// The particle emitted, "neutron" or "photon".
    #[getter]
    fn particle(&self) -> String {
        self.inner.particle.to_string()
    }

    /// "prompt" or "delayed".
    #[getter]
    fn emission_mode(&self) -> String {
        self.inner.emission_mode.clone()
    }

    /// The kind of each angle and energy distribution, of which a particle
    /// follows one.
    #[getter]
    fn distribution_types(&self) -> Vec<&'static str> {
        use AngleEnergyDistribution::*;
        self.inner
            .distribution
            .iter()
            .map(|d| match d {
                UncorrelatedAngleEnergy { .. } => "UncorrelatedAngleEnergy",
                KalbachMann { .. } => "KalbachMann",
                CorrelatedAngleEnergy { .. } => "CorrelatedAngleEnergy",
                Evaporation { .. } => "Evaporation",
                NBodyPhaseSpace { .. } => "NBodyPhaseSpace",
            })
            .collect()
    }

    /// The angle distribution of an UncorrelatedAngleEnergy product, None for
    /// any other.
    #[getter]
    fn angle_distribution(&self) -> Option<PyAngleDistribution> {
        match self.inner.distribution.first()? {
            AngleEnergyDistribution::UncorrelatedAngleEnergy { angle, .. } => {
                Some(PyAngleDistribution {
                    inner: angle.clone(),
                })
            }
            _ => None,
        }
    }
}

/// Energy-dependent secondary-angle distribution; `sample(energy)` draws a
/// scattering cosine (mu) for a given incoming energy.
#[gen_stub_pyclass]
#[pyclass(name = "AngleDistribution", from_py_object)]
#[derive(Clone)]
pub struct PyAngleDistribution {
    pub inner: AngleDistribution,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyAngleDistribution {
    fn __repr__(&self) -> String {
        format!(
            "AngleDistribution(energy_points={})",
            self.inner.energy.len()
        )
    }

    /// Sample scattering cosine (mu) for a given incoming energy
    fn sample(&self, incoming_energy: f64) -> f64 {
        let mut rng = rng();
        self.inner.sample(incoming_energy, &mut rng)
    }

    /// The incoming energies (eV) it is tabulated at.
    #[getter]
    fn energy(&self) -> Vec<f64> {
        self.inner.energy.clone()
    }
}
