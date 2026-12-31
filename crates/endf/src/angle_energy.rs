//! Joint distributions of secondary particle angle and energy.
//!
//! A reaction product's angle and energy may be described independently
//! ([`UncorrelatedAngleEnergy`]), through the Kalbach-Mann systematics
//! ([`KalbachMann`]), as an angular distribution conditional on the outgoing
//! energy ([`CorrelatedAngleEnergy`]), or by N-body phase space kinematics
//! ([`NBodyPhaseSpace`]).
//!
//! These are the forms an ACE table holds, which [`crate::ace_blocks`] reads.

use crate::function::Tabulated1D;
use crate::univariate::{Tabular, Uniform, Univariate};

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

/// The distribution of the scattering cosine at one incident energy.
#[derive(Debug, Clone, PartialEq)]
pub enum AngleAtEnergy {
    /// A tabulated density with its cumulative distribution.
    Tabular(Tabular),
    /// The same at every cosine.
    Isotropic(Uniform),
}

/// The distribution of the scattering cosine against the incident energy.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AngleDistribution {
    /// Incident energies in eV. None when the angle is isotropic at all of
    /// them.
    pub energy: Vec<f64>,
    /// The distribution at each of those energies.
    pub mu: Vec<AngleAtEnergy>,
}

/// The distribution of the outgoing energy, by ACE law.
#[derive(Debug, Clone, PartialEq)]
pub enum EnergyDistribution {
    /// Law 2: a photon of one energy.
    DiscretePhoton {
        /// 2 for a primary photon, whose energy rises with the incident
        /// energy; 0 or 1 for one of fixed energy.
        primary_flag: i64,
        /// The photon energy if it is fixed, the binding energy if primary, in
        /// eV.
        energy: f64,
        /// Of the nuclide that emitted it.
        atomic_weight_ratio: f64,
    },
    /// Laws 3 and 33: inelastic scattering from one level.
    LevelInelastic {
        /// `(A + 1)/A * |Q|` in eV, the laboratory threshold.
        threshold: f64,
        /// `(A/(A + 1))^2`.
        mass_ratio: f64,
    },
    /// Law 4: a spectrum tabulated at each incident energy.
    ContinuousTabular {
        breakpoints: Vec<i32>,
        interpolation: Vec<i32>,
        /// Incident energies in eV.
        energy: Vec<f64>,
        /// The spectrum at each of them.
        energy_out: Vec<Univariate>,
    },
    /// Law 7: a Maxwell spectrum of temperature `theta`, up to the incident
    /// energy less `u`.
    MaxwellEnergy { u: f64, theta: Tabulated1D },
    /// Law 9: an evaporation spectrum of temperature `theta`, likewise.
    Evaporation { u: f64, theta: Tabulated1D },
    /// Law 11: a Watt spectrum of parameters `a` and `b`, likewise.
    WattEnergy {
        u: f64,
        a: Tabulated1D,
        b: Tabulated1D,
    },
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
