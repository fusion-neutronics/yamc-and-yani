//! Committed effective dose from ingesting or inhaling an inventory.
//!
//! Each radionuclide's activity times its dose coefficient in Sv/Bq, summed.
//! The coefficients are ICRP Publication 72's for adult members of the public,
//! as ICRP Publication 119 compiles them, from the
//! `radiological-material-clearance-finder` crate. Where ICRP gives a nuclide
//! more than one (gut transfer factors, lung absorption types, chemical forms)
//! the largest is taken, so a form nobody knows does not understate the dose.
//!
//! ICRP gives no coefficient for any nuclide living under ten minutes, nor for
//! some that live longer. Those add nothing, and [`IntakeDose::uncovered`] says
//! how much of the activity that leaves out, which [`uncovered_summary`] turns
//! into a warning naming ICRP's table.

use std::collections::HashMap;

use radiological_material_clearance_finder as clearance;
pub use radiological_material_clearance_finder::Intake;
use yani::ChainNuclide;

/// An intake dose by nuclide, and the activity it could not count.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct IntakeDose {
    /// Committed effective dose by nuclide, in the unit `scale` gave.
    pub by_nuclide: HashMap<String, f64>,
    /// Each radionuclide ICRP gives no coefficient for, with its share of the
    /// activity, largest first.
    pub uncovered: Vec<(String, f64)>,
}

/// The committed effective dose from taking in inventory `n` (atoms/b-cm) by
/// `intake`. `scale` carries atoms/b-cm to the extent of the answer, as for
/// `yani_decay::activity_by_nuclide`, and the factor from Sv to its unit.
pub fn intake_dose(
    n: &HashMap<String, f64>,
    scale: f64,
    chain: &HashMap<String, ChainNuclide>,
    intake: Intake,
) -> IntakeDose {
    let activity = yani_decay::activity_by_nuclide(n, scale, chain);
    let total = yani_decay::total(&activity);
    let mut dose = IntakeDose::default();
    for (nuclide, a) in activity {
        match clearance::dose_coefficient(&nuclide, intake) {
            Some(c) => {
                dose.by_nuclide.insert(nuclide, a * c.sv_per_bq);
            }
            None => dose.uncovered.push((nuclide, a / total)),
        }
    }
    dose.uncovered
        .sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    dose
}

/// `units` with an intake named after it, as `"mSv/kg ingested"` or
/// `"Sv inhaled"`: the route and the unit before it. `None` for any other unit.
pub fn intake_units(units: &str) -> Option<(Intake, &str)> {
    let (unit, route) = units.trim().rsplit_once(char::is_whitespace)?;
    let intake = match route {
        "ingested" => Intake::Ingestion,
        "inhaled" => Intake::Inhalation,
        _ => return None,
    };
    Some((intake, unit.trim_end()))
}

/// The warning for the activity an intake dose leaves out because ICRP gives
/// its nuclides no coefficient, over `states` (atoms/b-cm): how many, the
/// largest by share of a state's activity, and the largest share of any
/// state's activity they hold together. `None` when that share is under
/// [`crate::data_gaps::GAP_WARN_SHARE`], unless `all` is set and any is left
/// out, which also names every one.
pub fn uncovered_summary<'a>(
    states: impl IntoIterator<Item = &'a HashMap<String, f64>>,
    chain: &HashMap<String, ChainNuclide>,
    intake: Intake,
    all: bool,
) -> Option<String> {
    let mut largest: HashMap<String, f64> = HashMap::new();
    let mut worst = 0.0f64;
    for n in states {
        let uncovered = intake_dose(n, 1.0, chain, intake).uncovered;
        worst = worst.max(uncovered.iter().map(|(_, s)| s).sum());
        for (nuclide, share) in uncovered {
            let l = largest.entry(nuclide).or_insert(0.0);
            *l = l.max(share);
        }
    }
    if largest.is_empty() || !(all || worst >= crate::data_gaps::GAP_WARN_SHARE) {
        return None;
    }
    let mut names: Vec<(String, f64)> = largest.into_iter().collect();
    names.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let n = names.len();
    let shown = if all {
        n
    } else {
        n.min(crate::data_gaps::SHOWN)
    };
    let listed: Vec<&str> = names[..shown]
        .iter()
        .map(|(name, _)| name.as_str())
        .collect();
    let more = if shown < n {
        format!(" and {} more", n - shown)
    } else {
        String::new()
    };
    let route = intake.as_str();
    let (s, their) = if n == 1 { ("", "its") } else { ("s", "their") };
    Some(format!(
        "ICRP gives no {route} dose coefficient for {n} radionuclide{s} in the inventory \
         ({}{more}), so the {route} dose leaves out {their} activity, at most {} of the \
         total. The coefficients are ICRP Publication 72's, as Publication 119 compiles \
         them, which cover no nuclide living under ten minutes and not every one that \
         lives longer",
        listed.join(", "),
        crate::data_gaps::percent(worst),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::LN_2;

    const CO60: f64 = 1.6634e8;
    const N16: f64 = 7.13;

    fn chain() -> HashMap<String, ChainNuclide> {
        [("Fe56", None), ("Co60", Some(CO60)), ("N16", Some(N16))]
            .into_iter()
            .map(|(name, half_life)| {
                let nuclide = ChainNuclide {
                    name: name.to_string(),
                    half_life,
                    half_life_uncertainty: None,
                    decay_energy: 0.0,
                    reactions: Default::default(),
                    decays: Vec::new(),
                    fission_yields: None,
                    sources: Default::default(),
                    decay_energy_uncertainty: None,
                    decay_evaluated: true,
                    excitation_energy: None,
                    level_index: None,
                    decay_energy_components: Default::default(),
                };
                (name.to_string(), nuclide)
            })
            .collect()
    }

    /// Steel with Co60 and N16 at these atom densities (atoms/b-cm).
    fn steel(co60: f64, n16: f64) -> HashMap<String, f64> {
        HashMap::from([
            ("Fe56".to_string(), 8.4e-2),
            ("Co60".to_string(), co60),
            ("N16".to_string(), n16),
        ])
    }

    /// N16 holding `share` of the activity of steel with Co60 at 1e-12.
    fn steel_with_n16_share(share: f64) -> HashMap<String, f64> {
        let co60 = 1e-12 / CO60;
        steel(1e-12, co60 * share / (1.0 - share) * N16)
    }

    fn close(a: f64, b: f64) -> bool {
        (a / b - 1.0).abs() < 1e-14
    }

    #[test]
    fn a_route_after_the_unit_names_an_intake_dose() {
        assert_eq!(
            intake_units("mSv/kg ingested"),
            Some((Intake::Ingestion, "mSv/kg"))
        );
        assert_eq!(
            intake_units(" Sv  inhaled "),
            Some((Intake::Inhalation, "Sv"))
        );
        for other in ["Sv", "uSv/h", "Bq/kg", "ingested", "Sv swallowed"] {
            assert_eq!(intake_units(other), None, "{other}");
        }
    }

    #[test]
    fn the_dose_is_activity_times_the_largest_coefficient() {
        let n = steel(1e-12, 0.0);
        let activity = 1e-12 * 1e24 * 2.0 * LN_2 / CO60;
        let swallowed = intake_dose(&n, 2.0, &chain(), Intake::Ingestion);
        assert_eq!(swallowed.by_nuclide.len(), 1);
        assert!(close(swallowed.by_nuclide["Co60"], activity * 3.4e-9));
        assert!(swallowed.uncovered.is_empty());
        // Co60 has two lung absorption types; type S, the larger, is taken.
        let breathed = intake_dose(&n, 2.0, &chain(), Intake::Inhalation);
        assert!(close(breathed.by_nuclide["Co60"], activity * 3.1e-8));
    }

    #[test]
    fn a_nuclide_icrp_gives_no_coefficient_adds_nothing_and_is_counted() {
        let dose = intake_dose(
            &steel_with_n16_share(0.25),
            1.0,
            &chain(),
            Intake::Ingestion,
        );
        assert_eq!(dose.by_nuclide.keys().collect::<Vec<_>>(), ["Co60"]);
        assert_eq!(dose.uncovered.len(), 1);
        assert_eq!(dose.uncovered[0].0, "N16");
        assert!(close(dose.uncovered[0].1, 0.25));
    }

    #[test]
    fn the_warning_blames_icrp_for_a_tenth_of_a_percent_or_more() {
        let (large, small) = (steel_with_n16_share(0.02), steel_with_n16_share(1e-4));
        let warning = uncovered_summary([&small, &large], &chain(), Intake::Inhalation, false);
        assert_eq!(
            warning.as_deref(),
            Some(
                "ICRP gives no inhalation dose coefficient for 1 radionuclide in the \
                 inventory (N16), so the inhalation dose leaves out its activity, at most \
                 2.0% of the total. The coefficients are ICRP Publication 72's, as \
                 Publication 119 compiles them, which cover no nuclide living under ten \
                 minutes and not every one that lives longer"
            )
        );
        let quiet = uncovered_summary([&small], &chain(), Intake::Inhalation, false);
        assert_eq!(quiet, None);
        let verbose = uncovered_summary([&small], &chain(), Intake::Inhalation, true);
        assert!(verbose.is_some_and(|w| w.contains("(N16)") && w.contains("1.00e-2%")));
        let covered = steel(1e-12, 0.0);
        assert_eq!(
            uncovered_summary([&covered], &chain(), Intake::Ingestion, true),
            None
        );
    }
}
