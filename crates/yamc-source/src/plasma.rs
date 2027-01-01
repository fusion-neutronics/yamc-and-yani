//! Neutron sources of a tokamak or stellarator plasma.
//!
//! The plasma shapes, the physics of the emission and the sampling of it are in
//! [`fusion_neutron_utils`]. This turns a plasma into the sources of a model.

use fusion_neutron_utils::{
    mean_neutron_energy, neutron_rate_from_fusion_power, reactivity, relative_neutron_rates,
    NeutronEnergy, PlasmaSource,
};
pub use fusion_neutron_utils::{
    FluxShell, PlasmaShape, Profile, Reaction, StellaratorShape, TabulatedEnergy, TokamakShape,
};

use crate::distribution::angular::AngularDistribution;
use crate::distribution::energy::Normal;
use crate::source::{Source, SourceEnergyDistribution, SourceSpatialDistribution};

/// Radial shells a plasma is split into, each one source per reaction.
const TOKAMAK_SHELLS: usize = 200;
const STELLARATOR_SHELLS: usize = 50;

/// The highest ion temperature (eV) that the fits of the D-T and D-D reactivity
/// and spectra cover.
const MAX_ION_TEMPERATURE: f64 = 100.0e3;

/// A plasma made of nested flux surfaces.
#[derive(Debug, Clone, PartialEq)]
pub struct Plasma {
    pub shape: PlasmaShape,
    /// Ion density (m^-3) against `rho`, 0 on the magnetic axis and 1 on the
    /// boundary.
    pub ion_density: Profile,
    /// Ion temperature (eV) against `rho`.
    pub ion_temperature: Profile,
    /// Fractions of the fuel ions, which must sum to 1.
    pub deuterium_fraction: f64,
    pub tritium_fraction: f64,
    /// Toroidal angle at which the plasma sector starts (radians).
    pub start_angle: f64,
    /// Toroidal extent of the plasma sector (radians). Negative extends the
    /// sector the other way from `start_angle`.
    pub rotation_angle: f64,
}

impl Plasma {
    /// One isotropic source per (radial shell, reaction). Strengths are
    /// normalised to sum to 1, so the absolute neutron rate is set by the
    /// simulation's source rate, not here.
    pub fn sources(&self) -> Result<Vec<Source>, String> {
        let shells = match self.shape {
            PlasmaShape::Tokamak(_) => TOKAMAK_SHELLS,
            PlasmaShape::Stellarator(_) => STELLARATOR_SHELLS,
        };
        let at = |profile: &Profile, rho: f64| profile.at(rho).expect("rho of a shell is 0 to 1");
        let plasma = PlasmaSource::new(
            &self.shape,
            |rho| at(&self.ion_density, rho),
            |rho| at(&self.ion_temperature, rho),
            self.deuterium_fraction,
            self.tritium_fraction,
            [self.start_angle, self.rotation_angle],
            shells,
        )
        .map_err(|e| e.to_string())?;
        plasma
            .shells()
            .iter()
            .map(|source| {
                check_ion_temperature(source.ion_temperature)?;
                Ok(Source {
                    space: SourceSpatialDistribution::FluxShell(Box::new(source.shell.clone())),
                    angle: AngularDistribution::Isotropic,
                    energy: energy_distribution(source.energy.clone())?,
                    strength: source.neutron_rate / plasma.neutron_rate(),
                })
            })
            .collect()
    }
}

/// Neutrons per m^3 per second from a density of reacting pairs (m^-6) at an ion
/// temperature (eV). The pairs are `n_D n_T` for D-T, and half the square of the
/// density for two of the same ion.
pub fn neutron_source_density(
    pairs: f64,
    ion_temperature: f64,
    reaction: Reaction,
) -> Result<f64, String> {
    if ion_temperature == 0.0 {
        return Ok(0.0);
    }
    let reactivity = reactivity(ion_temperature, reaction, None).map_err(|e| e.to_string())?;
    Ok(pairs * reactivity * f64::from(reaction.neutrons()))
}

/// The energies (eV) of the neutrons from a fusion reaction in a plasma at an ion
/// temperature (eV): a Gaussian for D-T and D-D, a continuum for T-T.
pub fn fusion_neutron_spectrum(
    ion_temperature: f64,
    reaction: Reaction,
) -> Result<SourceEnergyDistribution, String> {
    check_ion_temperature(ion_temperature)?;
    let energy = NeutronEnergy::new(ion_temperature, reaction).map_err(|e| e.to_string())?;
    energy_distribution(energy)
}

/// Neutrons per second from a plasma that makes a fusion power (W), at one ion
/// temperature (eV), from the deuterium and tritium fractions of its fuel ions.
pub fn fusion_neutron_rate(
    fusion_power: f64,
    ion_temperature: f64,
    [deuterium, tritium]: [f64; 2],
) -> Result<f64, String> {
    check_ion_temperature(ion_temperature)?;
    neutron_rate_from_fusion_power(fusion_power, ion_temperature, deuterium, tritium, None)
        .map_err(|e| e.to_string())
}

/// Mean energy (eV) of all the neutrons from a plasma at one ion temperature
/// (eV), from the deuterium and tritium fractions of its fuel ions.
pub fn fusion_neutron_mean_energy(
    ion_temperature: f64,
    [deuterium, tritium]: [f64; 2],
) -> Result<f64, String> {
    check_ion_temperature(ion_temperature)?;
    mean_neutron_energy(ion_temperature, deuterium, tritium, None).map_err(|e| e.to_string())
}

/// The share of the neutrons that each reaction makes in a plasma at one ion
/// temperature (eV), from the deuterium and tritium fractions of its fuel ions.
pub fn fusion_neutron_fractions(
    ion_temperature: f64,
    [deuterium, tritium]: [f64; 2],
) -> Result<[(Reaction, f64); 3], String> {
    check_ion_temperature(ion_temperature)?;
    let [dt, ddn, _, tt] = relative_neutron_rates(ion_temperature, deuterium, tritium, None)
        .map_err(|e| e.to_string())?;
    Ok([(Reaction::DT, dt), (Reaction::DDn, ddn), (Reaction::TT, tt)])
}

fn energy_distribution(energy: NeutronEnergy) -> Result<SourceEnergyDistribution, String> {
    Ok(match energy {
        NeutronEnergy::Normal { mean, std_dev } => {
            SourceEnergyDistribution::Normal(Normal::new(mean, std_dev)?)
        }
        NeutronEnergy::Tabulated(table) => SourceEnergyDistribution::Tabular(table),
    })
}

fn check_ion_temperature(ion_temperature: f64) -> Result<(), String> {
    if ion_temperature > MAX_ION_TEMPERATURE {
        return Err(format!(
            "the ion temperature must be no more than 100 keV (got {ion_temperature} eV)"
        ));
    }
    Ok(())
}
