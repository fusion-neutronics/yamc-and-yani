//! The decay quantity a unit measures, evaluated from an inventory.
//!
//! A unit is enough to say which quantity is meant: a becquerel unit is an
//! activity, a watt unit a decay heat, and a sievert or gray unit a contact
//! dose rate (effective dose and absorbed dose in air). `Gy` is J/kg, so a dose
//! rate in `Gy/h` has the dimensions of a decay heat per mass, which is why a
//! unit naming Gy or Sv is read as a dose before its dimensions are looked at.
//! A sievert unit followed by the route, as `"Sv ingested"` or `"mSv/kg
//! inhaled"`, is a committed dose from taking the inventory in
//! ([`crate::intake_dose`]).

use std::collections::HashMap;

use yamc_materials::material::Material;
use yani::ChainNuclide;
use yani_decay::DoseQuantity;

use crate::intake_dose::{intake_dose, intake_units, Intake};

/// What a unit measures, with the factor from the native unit (Bq, W, or the
/// dose quantity's own) to it for one material.
#[derive(Clone, Copy, Debug)]
pub struct Quantity {
    kind: Kind,
    scale: f64,
}

#[derive(Clone, Copy, Debug)]
enum Kind {
    Activity,
    DecayHeat,
    ContactDose(DoseQuantity),
    Intake(Intake),
}

impl Quantity {
    /// The quantity `units` measures for `material`. Fixed by the material's
    /// volume and mass density, which decay does not change.
    pub fn new(material: &Material, units: &str) -> Result<Self, String> {
        let (kind, scale) = if let Some((intake, unit)) = intake_units(units) {
            let quantity = format!("{} dose", intake.as_str());
            (
                Kind::Intake(intake),
                material.unit_scale("Sv", unit, &quantity)?,
            )
        } else if (units.contains("Gy") || units.contains("Sv"))
            && let Ok((dose, factor)) = DoseQuantity::from_units(units)
        {
            (Kind::ContactDose(dose), factor)
        } else if yamc_units::convert_extensive("Bq", units).is_ok() {
            (
                Kind::Activity,
                material.unit_scale("Bq", units, "activity")?,
            )
        } else if yamc_units::convert_extensive("W", units).is_ok() {
            (
                Kind::DecayHeat,
                material.unit_scale("W", units, "decay_heat")?,
            )
        } else {
            return Err(format!(
                "units {units:?} is not an activity (such as 'Bq', 'TBq', 'Ci', 'Bq/kg'), \
                 a decay heat (such as 'W', 'MeV/s', 'W/kg'), a contact dose rate \
                 (such as 'Gy/h', 'uSv/h') or an intake dose (such as 'Sv ingested', \
                 'mSv/kg inhaled')"
            ));
        };
        Ok(Quantity { kind, scale })
    }

    /// The quantity of inventory `n` (atoms/b-cm), by nuclide. Contact dose
    /// uses the tabulated build-up that `contact_dose` defaults to. An intake
    /// dose leaves out the nuclides ICRP gives no coefficient for, which
    /// [`crate::intake_dose::uncovered_summary`] reports.
    pub fn by_nuclide(
        &self,
        n: &HashMap<String, f64>,
        chain: &HashMap<String, ChainNuclide>,
    ) -> Result<HashMap<String, f64>, String> {
        Ok(match self.kind {
            Kind::Activity => yani_decay::activity_by_nuclide(n, self.scale, chain),
            Kind::DecayHeat => yani_decay::decay_heat_by_nuclide(n, self.scale, chain),
            Kind::ContactDose(q) => {
                let mut doses = yani_decay::contact_dose_by_nuclide(
                    n,
                    chain,
                    q,
                    yani_decay::BuildUp::Tabulated,
                )?;
                doses.values_mut().for_each(|d| *d *= self.scale);
                doses
            }
            Kind::Intake(intake) => intake_dose(n, self.scale, chain, intake).by_nuclide,
        })
    }

    /// The total of [`Quantity::by_nuclide`].
    pub fn total(
        &self,
        n: &HashMap<String, f64>,
        chain: &HashMap<String, ChainNuclide>,
    ) -> Result<f64, String> {
        Ok(self.by_nuclide(n, chain)?.values().sum())
    }
}
