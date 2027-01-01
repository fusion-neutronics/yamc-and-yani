//! Neutron sources of a plasma made of nested flux surfaces, whatever its shape.
//!
//! The neutron source density `S` depends only on the flux surface, labelled by
//! `rho`: 0 on the magnetic axis and 1 on the boundary. The plasma is split into
//! radial shells, and each becomes one [`Source`] per reaction. Its positions
//! are a [`FluxShell`], which samples `S(rho)` times the plasma's own volume
//! element by rejection, and its energies the Ballabio spectrum at the shell's
//! emission-weighted ion temperature.

use std::f64::consts::TAU;
use std::sync::Arc;

use rand::{Rng, RngExt};
use serde::{Deserialize, Serialize};

use crate::distribution::angular::AngularDistribution;
use crate::distribution::check_finite;
use crate::distribution::energy::fusion_neutron_spectrum;
use crate::source::{Source, SourceEnergyDistribution, SourceSpatialDistribution};
use crate::stellarator::StellaratorShape;
use crate::tokamak::{
    fusion_reactions, neutron_source_density, toroidal_sector, FuelIon, PlasmaProfiles,
    TokamakShape,
};

/// Gauss-Legendre points per shell for the shell strength integrals.
pub(crate) const GAUSS: [(f64, f64); 4] = [
    (-0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
    (-0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
    (0.339_981_043_584_856_3, 0.652_145_154_862_546_1),
    (0.861_136_311_594_052_6, 0.347_854_845_137_453_9),
];

/// The shape of a plasma.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum PlasmaShape {
    Tokamak(TokamakShape),
    Stellarator(Arc<StellaratorShape>),
}

impl PlasmaShape {
    /// `R` and `Z` (cm) at `(rho, theta, phi)`, and the volume element there
    /// per `drho dtheta dphi` (cm^3).
    #[inline]
    fn point(&self, rho: f64, theta: f64, phi: f64) -> (f64, f64, f64) {
        match self {
            Self::Tokamak(shape) => shape.point_and_volume(rho, theta),
            Self::Stellarator(shape) => {
                let period = TAU / shape.num_field_periods() as f64;
                let p = shape.point(rho, theta, phi.rem_euclid(period));
                (p.r, p.z, p.jacobian().abs())
            }
        }
    }
}

/// `rho` bounds of shell `index` of `shells`.
pub(crate) fn shell_bounds(index: usize, shells: usize) -> (f64, f64) {
    (
        index as f64 / shells as f64,
        (index + 1) as f64 / shells as f64,
    )
}

/// The part of a plasma between two flux surfaces, sampled with the density
/// `S(rho)` times the volume element, `S` interpolated linearly between the
/// surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "FluxShellData")]
pub struct FluxShell {
    pub shape: PlasmaShape,
    /// Inner and outer `rho`.
    pub rho: [f64; 2],
    /// Emission density at the inner and outer surface (relative).
    pub emission: [f64; 2],
    /// Upper bound over the shell of `S(rho)` times the volume element over
    /// `rho`.
    pub majorant: f64,
    /// Toroidal sector `[low, high]` (radians) the shell is sampled in.
    pub sector: [f64; 2],
}

#[derive(Deserialize)]
struct FluxShellData {
    shape: PlasmaShape,
    rho: [f64; 2],
    emission: [f64; 2],
    majorant: f64,
    sector: [f64; 2],
}

impl TryFrom<FluxShellData> for FluxShell {
    type Error = String;

    fn try_from(d: FluxShellData) -> Result<Self, String> {
        let [lo, hi] = d.rho;
        if !(0.0 <= lo && lo < hi && hi <= 1.0) {
            return Err(format!(
                "FluxShell rho must satisfy 0 <= inner < outer <= 1 (got {lo}, {hi})"
            ));
        }
        for value in d.emission {
            check_finite("FluxShell emission", value)?;
            if value < 0.0 {
                return Err(format!(
                    "FluxShell emission must not be negative (got {value})"
                ));
            }
        }
        check_finite("FluxShell majorant", d.majorant)?;
        if d.majorant <= 0.0 {
            return Err(format!(
                "FluxShell majorant must be positive (got {})",
                d.majorant
            ));
        }
        let [low, high] = d.sector;
        toroidal_sector(low, high - low)?;
        Ok(Self {
            shape: d.shape,
            rho: d.rho,
            emission: d.emission,
            majorant: d.majorant,
            sector: d.sector,
        })
    }
}

impl FluxShell {
    /// Sample a position (cm). `rho` is proposed with density `~ rho` (the
    /// volume element vanishes linearly on the axis), theta and the toroidal
    /// angle uniformly over the sector, and accepted against the majorant.
    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> [f64; 3] {
        let [phi_lo, phi_hi] = self.sector;
        let [lo, hi] = self.rho;
        let (lo2, hi2) = (lo * lo, hi * hi);
        loop {
            let rho = (lo2 + rng.random::<f64>() * (hi2 - lo2)).sqrt();
            let theta = TAU * rng.random::<f64>();
            let phi = phi_lo + (phi_hi - phi_lo) * rng.random::<f64>();
            let (r, z, volume) = self.shape.point(rho, theta, phi);
            let t = (rho - lo) / (hi - lo);
            let emission = self.emission[0] + t * (self.emission[1] - self.emission[0]);
            // NaN when rho is exactly 0, which the comparison rejects.
            if rng.random::<f64>() * self.majorant < emission * volume / rho {
                let (s, c) = phi.sin_cos();
                return [r * c, r * s, z];
            }
        }
    }
}

/// One source per (radial shell, reaction) of a plasma, isotropic, with the
/// Ballabio spectrum at the shell's emission-weighted ion temperature.
/// Strengths are normalised to sum to 1. The profiles and fuel are taken as
/// checked.
///
/// `surface(rho)` gives two things about a flux surface: `dV/drho` over the
/// sector, and an upper bound over the surface, and up to the next one asked
/// for in the same shell, of the volume element over `rho`.
pub(crate) fn shell_sources(
    shape: &PlasmaShape,
    profiles: &PlasmaProfiles,
    fuel: &[(FuelIon, f64)],
    sector: [f64; 2],
    shell_count: usize,
    mut surface: impl FnMut(f64) -> (f64, f64),
) -> Result<Vec<Source>, String> {
    let reactions = fusion_reactions(fuel)?;
    let emission = |rho: f64, reactants, pair_factor: f64| {
        let density = profiles.ion_density(rho);
        neutron_source_density(
            pair_factor * density * density,
            profiles.ion_temperature(rho),
            reactants,
        )
    };

    // The angular integral and peak at each shell edge and Gauss point,
    // shared by every reaction.
    let mut shells = Vec::with_capacity(shell_count);
    for index in 0..shell_count {
        let (lo, hi) = shell_bounds(index, shell_count);
        let gauss: Vec<(f64, f64, f64)> = GAUSS
            .iter()
            .map(|(x, w)| {
                let rho = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x;
                let (volume_derivative, peak) = surface(rho);
                (rho, 0.5 * (hi - lo) * w * volume_derivative, peak)
            })
            .collect();
        let peak = [lo.max(1.0e-6), 0.5 * (lo + hi), hi]
            .iter()
            .map(|&rho| surface(rho).1)
            .chain(gauss.iter().map(|g| g.2))
            .fold(0.0, f64::max);
        shells.push((lo, hi, gauss, peak));
    }

    let mut raw = Vec::new();
    for (reactants, pair_factor) in &reactions {
        for (lo, hi, gauss, peak) in &shells {
            let (mut strength, mut weighted_temperature) = (0.0, 0.0);
            for &(rho, volume, _) in gauss {
                let weight = emission(rho, *reactants, *pair_factor) * volume;
                strength += weight;
                weighted_temperature += weight * profiles.ion_temperature(rho);
            }
            if strength <= 0.0 {
                continue;
            }
            let ends = [
                emission(*lo, *reactants, *pair_factor),
                emission(*hi, *reactants, *pair_factor),
            ];
            raw.push((
                *reactants,
                strength,
                weighted_temperature / strength,
                FluxShell {
                    shape: shape.clone(),
                    rho: [*lo, *hi],
                    emission: ends,
                    majorant: ends[0].max(ends[1]) * peak,
                    sector,
                },
            ));
        }
    }
    let total: f64 = raw.iter().map(|r| r.1).sum();
    if total <= 0.0 {
        return Err(
            "total neutron source density is zero: the ion temperatures or densities are \
             too low to produce fusion reactions"
                .to_string(),
        );
    }
    raw.into_iter()
        .filter(|r| r.3.majorant > 0.0)
        .map(|(reactants, strength, temperature, shell)| {
            Ok(Source {
                space: SourceSpatialDistribution::FluxShell(Box::new(shell)),
                angle: AngularDistribution::Isotropic,
                energy: SourceEnergyDistribution::Normal(fusion_neutron_spectrum(
                    temperature,
                    reactants,
                )?),
                strength: strength / total,
            })
        })
        .collect()
}
