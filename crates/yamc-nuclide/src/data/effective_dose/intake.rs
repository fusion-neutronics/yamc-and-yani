//! Committed effective dose per becquerel an adult member of the public takes
//! in, by ingestion or by inhalation.
//!
//! The coefficients are those of ICRP Publication 72, as ICRP Publication 119
//! compiles them and the ICRP Publication 123 corrigenda correct them, read
//! from the publication by `scripts/gen_icrp119.py` into `icrp119.json`
//! ([`intake_source`] has the source and ICRP's copyright notice). ICRP gives
//! some nuclides several forms, gut transfer factors f1 for ingestion and lung
//! absorption types for inhalation, and an activated material's chemical form
//! is rarely known, so each nuclide takes the largest of its forms.
//! [`IntakeCoefficient::forms`] has them all.
//!
//! ```
//! use yamc_nuclide::data::effective_dose::{intake_coefficient, Intake};
//!
//! let co60 = intake_coefficient("Co60", Intake::Inhalation).unwrap();
//! assert_eq!((co60.sv_per_bq, co60.form.as_str()), (3.1e-8, "Type S"));
//! // ICRP 72 gives no coefficient for a nuclide this short lived.
//! assert!(intake_coefficient("N16", Intake::Ingestion).is_none());
//! ```

use std::collections::BTreeMap;
use std::sync::OnceLock;

const ICRP119_JSON: &str = include_str!("icrp119.json");

/// How a nuclide is taken into the body.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Intake {
    /// Swallowed.
    Ingestion,
    /// Breathed in, as particulates of 1 um activity median aerodynamic
    /// diameter.
    Inhalation,
}

impl Intake {
    /// `"ingestion"` or `"inhalation"`.
    pub fn as_str(self) -> &'static str {
        match self {
            Intake::Ingestion => "ingestion",
            Intake::Inhalation => "inhalation",
        }
    }
}

/// One nuclide's coefficient for one route of intake.
#[derive(Debug, Clone, PartialEq)]
pub struct IntakeCoefficient {
    /// Committed effective dose to age 70 per becquerel taken in, in Sv/Bq:
    /// the largest of `forms`.
    pub sv_per_bq: f64,
    /// The form `sv_per_bq` is the coefficient of, such as `"f1 0.3"` or
    /// `"Type S"`.
    pub form: String,
    /// Every form ICRP gives the nuclide by this route, with its coefficient.
    pub forms: Vec<(String, f64)>,
}

/// Where the coefficients come from.
#[derive(Debug, Clone, PartialEq, serde::Deserialize)]
pub struct IntakeSource {
    /// The publication and the tables read from it.
    pub source: String,
    /// Where the publication was downloaded from.
    pub url: String,
    /// The corrigenda applied to it.
    pub corrigenda_url: String,
    /// ICRP's copyright notice.
    pub copyright: String,
    /// The ISO date the publication was read.
    pub retrieved: String,
    /// What the coefficients are of, and how a nuclide's form is chosen.
    pub notes: String,
}

struct Coefficients {
    source: IntakeSource,
    ingestion: BTreeMap<String, IntakeCoefficient>,
    inhalation: BTreeMap<String, IntakeCoefficient>,
}

fn coefficients() -> &'static Coefficients {
    #[derive(serde::Deserialize)]
    struct Table {
        #[serde(flatten)]
        source: IntakeSource,
        ingestion: BTreeMap<String, BTreeMap<String, f64>>,
        inhalation: BTreeMap<String, BTreeMap<String, f64>>,
    }
    fn largest(rows: BTreeMap<String, BTreeMap<String, f64>>) -> BTreeMap<String, IntakeCoefficient> {
        rows.into_iter()
            .map(|(name, forms)| {
                let forms: Vec<(String, f64)> = forms.into_iter().collect();
                // The first of equal coefficients, so a tie reads the same
                // on every build.
                let (form, sv_per_bq) = forms
                    .iter()
                    .fold(&forms[0], |best, f| if f.1 > best.1 { f } else { best })
                    .clone();
                (name, IntakeCoefficient { sv_per_bq, form, forms })
            })
            .collect()
    }
    static TABLE: OnceLock<Coefficients> = OnceLock::new();
    TABLE.get_or_init(|| {
        // Compiled in and checked by the tests, so a failure here is a broken
        // build rather than anything a caller could recover from.
        let table: Table = serde_json::from_str(ICRP119_JSON)
            .unwrap_or_else(|e| panic!("embedded icrp119.json is not a valid table: {e}"));
        Coefficients {
            source: table.source,
            ingestion: largest(table.ingestion),
            inhalation: largest(table.inhalation),
        }
    })
}

/// The coefficient of a nuclide, named as yamc names it (`"Co60"`,
/// `"Ag108_m1"`), by one route of intake. `None` where ICRP gives it none, as
/// for every nuclide shorter lived than ten minutes.
pub fn intake_coefficient(nuclide: &str, intake: Intake) -> Option<&'static IntakeCoefficient> {
    intake_coefficients(intake).get(nuclide)
}

/// Every nuclide ICRP gives a coefficient by one route of intake, by name.
pub fn intake_coefficients(intake: Intake) -> &'static BTreeMap<String, IntakeCoefficient> {
    let table = coefficients();
    match intake {
        Intake::Ingestion => &table.ingestion,
        Intake::Inhalation => &table.inhalation,
    }
}

/// Where the coefficients of [`intake_coefficient`] come from.
pub fn intake_source() -> &'static IntakeSource {
    &coefficients().source
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values read off ICRP 119 by hand, and the forms they are of.
    #[test]
    fn spot_values_match_the_publication() {
        let cases = [
            ("H3", Intake::Ingestion, 4.2e-11, "f1 1, organically bound tritium"),
            ("H3", Intake::Inhalation, 2.6e-10, "Type S"),
            ("Co60", Intake::Ingestion, 3.4e-9, "f1 0.3"),
            ("Cs137", Intake::Ingestion, 1.3e-8, "f1 1"),
            ("Sr90", Intake::Inhalation, 1.6e-7, "Type S"),
            ("Pu239", Intake::Inhalation, 1.2e-4, "Type F"),
            ("Hg194", Intake::Ingestion, 5.1e-8, "f1 1"),
            ("Hg194", Intake::Inhalation, 1.4e-8, "Type F, f1 0.4"),
            ("Fe55", Intake::Inhalation, 7.7e-10, "Type F"),
            ("Ag108_m1", Intake::Ingestion, 2.3e-9, "f1 0.05"),
        ];
        for (name, intake, value, form) in cases {
            let c = intake_coefficient(name, intake).expect(name);
            assert_eq!((c.sv_per_bq, c.form.as_str()), (value, form), "{name} {intake:?}");
        }
        assert_eq!(intake_coefficients(Intake::Ingestion).len(), 737);
        assert_eq!(intake_coefficients(Intake::Inhalation).len(), 737);
    }

    /// The corrigenda's renames, and the isomers ICRP calls "m" that are the
    /// second excited state: keyed by half-life, not by letter.
    #[test]
    fn states_are_the_ones_the_half_lives_name() {
        let sv = |name, intake| intake_coefficient(name, intake).map(|c| c.sv_per_bq);
        // ICRP 123: the 2.9 y state is Rh-102m, the 207 d one Rh-102.
        assert_eq!(sv("Rh102_m1", Intake::Ingestion), Some(2.6e-9));
        assert_eq!(sv("Rh102", Intake::Ingestion), Some(1.2e-9));
        // The 8.1 h ground state; the observationally stable isomer has none.
        assert_eq!(sv("Ta180", Intake::Ingestion), Some(5.4e-11));
        assert_eq!(sv("Ta180_m1", Intake::Ingestion), None);
        assert!(sv("Nb98_m1", Intake::Ingestion).is_some());
        assert_eq!(sv("Nb98", Intake::Ingestion), None);
        // The 31 y Hf-178m is ENDF's second isomer; the 4 s first has none.
        assert_eq!(sv("Hf178_m2", Intake::Inhalation), Some(2.6e-7));
        assert_eq!(sv("Hf178_m1", Intake::Inhalation), None);
        assert!(sv("Ir192_m2", Intake::Ingestion).is_some());
        assert_eq!(sv("Ir192_m1", Intake::Ingestion), None);
    }

    #[test]
    fn every_coefficient_is_a_dose_under_a_yamc_name_with_both_routes() {
        let yamc_name = |name: &str| {
            let (nuclide, state) = name.split_once("_m").unwrap_or((name, "0"));
            let mass = nuclide.trim_start_matches(|c: char| c.is_ascii_alphabetic());
            let element = &nuclide[..nuclide.len() - mass.len()];
            (1..=2).contains(&element.len())
                && element.starts_with(|c: char| c.is_ascii_uppercase())
                && element[1..].chars().all(|c| c.is_ascii_lowercase())
                && mass.parse::<u16>().is_ok_and(|a| (1..300).contains(&a))
                && ["0", "1", "2"].contains(&state)
        };
        for intake in [Intake::Ingestion, Intake::Inhalation] {
            for (name, c) in intake_coefficients(intake) {
                assert!(yamc_name(name), "{name}");
                assert!(c.sv_per_bq > 0.0 && c.sv_per_bq < 1.0, "{name} {c:?}");
                assert!(c.forms.iter().all(|(_, v)| *v <= c.sv_per_bq), "{name}");
            }
        }
        let names = |i| intake_coefficients(i).keys().collect::<Vec<_>>();
        assert_eq!(names(Intake::Ingestion), names(Intake::Inhalation));
        let source = intake_source();
        assert!(source.source.contains("ICRP Publication 119"));
        assert!(source.copyright.contains("ICRP"));
    }
}
