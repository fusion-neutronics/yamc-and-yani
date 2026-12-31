//! Joint distributions of secondary particle angle and energy.
//!
//! A reaction product's angle and energy may be described independently
//! ([`UncorrelatedAngleEnergy`]), through the Kalbach-Mann systematics
//! ([`KalbachMann`]), as an angular distribution conditional on the outgoing
//! energy ([`CorrelatedAngleEnergy`]), or by N-body phase space kinematics
//! ([`NBodyPhaseSpace`]).
//!
//! These are the processed forms an ACE table holds. The ENDF equivalents live
//! in [`crate::mf::mf6`], which describes the file rather than interpreting it.

use crate::function::Tabulated1D;
use crate::mf::mf4::AngleDistribution;
use crate::mf::mf5::EnergyDistribution;
use crate::univariate::Univariate;

/// A distribution in secondary angle and energy.
#[derive(Debug, Clone, PartialEq)]
pub enum AngleEnergy {
    Uncorrelated(UncorrelatedAngleEnergy),
    KalbachMann(KalbachMann),
    Correlated(CorrelatedAngleEnergy),
    NBodyPhaseSpace(NBodyPhaseSpace),
}

/// Angle and energy sampled independently of each other.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct UncorrelatedAngleEnergy {
    /// The outgoing angle, when one is given here rather than in the AND block.
    pub angle: Option<AngleDistribution>,
    /// The outgoing energy.
    pub energy: Option<EnergyDistribution>,
}

/// Kalbach-Mann systematics.
///
/// The outgoing energy is tabulated, and the angular distribution at each
/// outgoing energy follows from a precompound fraction and a slope.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct KalbachMann {
    pub breakpoints: Vec<i32>,
    pub interpolation: Vec<i32>,
    /// Incident energies in eV.
    pub energy: Vec<f64>,
    /// The outgoing energy distribution at each incident energy.
    pub energy_out: Vec<Univariate>,
    /// The precompound fraction `r` against outgoing energy, one per incident
    /// energy.
    pub precompound: Vec<Tabulated1D>,
    /// The Kalbach-Chadwick slope `a`, likewise.
    pub slope: Vec<Tabulated1D>,
}

/// An angular distribution given for each outgoing energy.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CorrelatedAngleEnergy {
    pub breakpoints: Vec<i32>,
    pub interpolation: Vec<i32>,
    /// Incident energies in eV.
    pub energy: Vec<f64>,
    /// The outgoing energy distribution at each incident energy.
    pub energy_out: Vec<Univariate>,
    /// The scattering cosine for each pair of incident and outgoing energies.
    pub mu: Vec<Vec<Univariate>>,
}

/// N-body phase space kinematics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct NBodyPhaseSpace {
    /// Total mass of the product particles.
    pub total_mass: f64,
    pub n_particles: i64,
    /// Of the target nuclide.
    pub atomic_weight_ratio: f64,
    /// The reaction Q value in eV.
    pub q_value: f64,
}
