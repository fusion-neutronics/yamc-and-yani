//! Dose conversion coefficients from ICRP publications.
//!
//! Provides fluence-to-effective-dose conversion factors for neutrons and
//! photons based on ICRP Publication 74 and 116, fluence-to-ambient-dose-
//! equivalent H*(10) factors based on ICRP Publication 74, and committed
//! effective dose per becquerel ingested or inhaled from ICRP Publication 119.

mod dose;
mod intake;

pub use dose::{ambient_dose_coefficients, dose_coefficients, DoseDataSource, DoseGeometry, DoseParticle};
pub use intake::{intake_coefficient, intake_coefficients, intake_source, Intake, IntakeCoefficient, IntakeSource};
