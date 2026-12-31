//! File 1: what an evaluation is, the neutrons of a fission and its energy.
//!
//! ENDF-102 (2023), chapter 1. The names of the fields are the manual's.

use super::rows;
use crate::error::{Error, Result};
use crate::function::Tabulated1D;
use crate::header::Header;
use crate::records::Reader;

/// MT=451: what the evaluation is (section 1.1).
#[derive(Debug, Clone, PartialEq)]
pub struct Mf1Mt451 {
    pub header: Header,
    /// The target as text, such as `" 95-Am-244 "`. The first five of the text records
    /// are for titles: a file with fewer has no title and no description.
    pub zsymam: Option<String>,
    /// The text records after those.
    pub description: Vec<String>,
}

/// `mat` is the material the section is of.
pub fn parse_mf1_mt451(reader: &mut Reader, mat: i32) -> Result<Mf1Mt451> {
    let (header, texts) = Header::read(reader, mat)?;
    let mut text = Vec::new();
    for _ in 0..texts {
        text.push(reader.text_record()?.to_string());
    }
    let has_title = text.len() >= 5;
    Ok(Mf1Mt451 {
        header,
        zsymam: has_title.then(|| text[0].chars().take(11).collect()),
        description: if has_title { text.split_off(5) } else { vec![] },
    })
}

/// The mean number of neutrons of a fission against the energy of the neutron that
/// causes it.
#[derive(Debug, Clone, PartialEq)]
pub enum Nu {
    /// LNU=1: the coefficients of 1, E, E^2 and so on.
    Polynomial(Vec<f64>),
    /// LNU=2
    Tabulated(Tabulated1D),
}

/// MT=452 for all neutrons of a fission or MT=456 for the prompt ones (section 1.2).
#[derive(Debug, Clone, PartialEq)]
pub struct Mf1Mt452 {
    pub za: i64,
    pub awr: f64,
    pub nu: Nu,
}

pub fn parse_mf1_mt452(reader: &mut Reader) -> Result<Mf1Mt452> {
    let head = reader.head_record()?;
    let nu = match head.l2 {
        1 => Nu::Polynomial(reader.list_record()?.values),
        2 => Nu::Tabulated(reader.tab1_record()?.table),
        lnu => {
            return Err(Error::MalformedEndf {
                what: format!("neutrons per fission with LNU={lnu}, which is not 1 or 2"),
            });
        }
    };
    Ok(Mf1Mt452 {
        za: head.za,
        awr: head.awr,
        nu,
    })
}

/// The parts of the energy of a fission. The number of each in the format, IFC, counts
/// from 1.
pub const FISSION_ENERGY_COMPONENTS: [&str; 9] =
    ["EFR", "ENP", "END", "EGP", "EGD", "EB", "ENU", "ER", "ET"];

/// One of these parts, in eV against the energy of the incident neutron.
#[derive(Debug, Clone, PartialEq)]
pub enum FissionEnergyRelease {
    /// The coefficients of 1, E, E^2 and so on, each with its uncertainty.
    Polynomial(Vec<(f64, f64)>),
    /// LDRV is 1 if the table was derived from other parts of the evaluation.
    Tabulated { ldrv: i64, eifc: Tabulated1D },
}

/// MT=458: the energy of a fission (section 1.5).
#[derive(Debug, Clone, PartialEq)]
pub struct Mf1Mt458 {
    pub za: i64,
    pub awr: f64,
    /// 1 if any part is tabulated.
    pub lfc: i64,
    /// The order of the polynomials.
    pub nply: i64,
    /// In the order of [`FISSION_ENERGY_COMPONENTS`].
    pub components: [FissionEnergyRelease; 9],
}

impl Mf1Mt458 {
    /// The part with this name, such as `"EGP"` for the prompt photons.
    pub fn component(&self, name: &str) -> Option<&FissionEnergyRelease> {
        let mut named = FISSION_ENERGY_COMPONENTS.iter().zip(&self.components);
        named
            .find(|(known, _)| **known == name)
            .map(|named| named.1)
    }
}

pub fn parse_mf1_mt458(reader: &mut Reader) -> Result<Mf1Mt458> {
    let head = reader.head_record()?;
    let list = reader.list_record()?;
    // Each order of the polynomials has a row: a value and an uncertainty for each part.
    let orders: Vec<[f64; 18]> = rows(&list.values);
    let mut data = Mf1Mt458 {
        za: head.za,
        awr: head.awr,
        lfc: head.l2,
        nply: list.cont.l2,
        components: std::array::from_fn(|part| {
            let of_order = |order: &[f64; 18]| (order[2 * part], order[2 * part + 1]);
            FissionEnergyRelease::Polynomial(orders.iter().map(of_order).collect())
        }),
    };
    let tables = if data.lfc == 1 { head.n2 } else { 0 };
    for _ in 0..tables {
        let tab = reader.tab1_record()?;
        let part = usize::try_from(tab.l2 - 1).ok();
        let Some(part) = part.and_then(|part| data.components.get_mut(part)) else {
            return Err(Error::MalformedEndf {
                what: format!("a part of the energy of a fission with IFC={}", tab.l2),
            });
        };
        *part = FissionEnergyRelease::Tabulated {
            ldrv: tab.l1,
            eifc: tab.table,
        };
    }
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;

    const FIXTURE: &[u8] = include_bytes!("../../fixtures/n-095_Am_244.endf.xz");

    #[test]
    fn reads_what_an_evaluation_is() {
        let material = Material::from_str(&crate::testdata::text(FIXTURE)).unwrap();
        let info = material.mf1_mt451().expect("MF=1 MT=451 is present");
        assert_eq!((info.header.mat, info.header.za), (9552, 95244));
        assert_eq!(info.header.nsub, 10, "incident neutrons");
        assert_eq!(info.zsymam.as_deref(), Some(" 95-Am-244 "));
        assert!(!info.description.is_empty());
    }

    fn numbers(values: &[f64]) -> String {
        let line = |six: &[f64]| six.iter().map(|v| format!("{v:>11}")).collect::<String>() + "\n";
        values.chunks(6).map(line).collect()
    }

    /// A section with polynomials of first order, in which part IFC has a table too.
    fn energies(ifc: f64) -> Result<Mf1Mt458> {
        let coefficients: Vec<f64> = (0..36).map(f64::from).collect();
        let text = [
            numbers(&[92235.0, 233.0, 0.0, 1.0, 0.0, 1.0]),
            numbers(&[0.0, 0.0, 0.0, 1.0, 36.0, 18.0]),
            numbers(&coefficients),
            numbers(&[0.0, 0.0, 1.0, ifc, 1.0, 2.0]),
            numbers(&[2.0, 2.0]),
            numbers(&[1.0, 50.0, 3.0, 60.0]),
        ];
        parse_mf1_mt458(&mut Reader::new(&text.concat()))
    }

    #[test]
    fn a_part_of_the_energy_is_a_polynomial_or_a_table() {
        let read = energies(4.0).unwrap();
        assert_eq!((read.za, read.lfc, read.nply), (92235, 1, 1));
        let polynomial = |a, b| FissionEnergyRelease::Polynomial(vec![a, b]);
        assert_eq!(
            read.component("EFR"),
            Some(&polynomial((0.0, 1.0), (18.0, 19.0)))
        );
        assert_eq!(
            read.component("ET"),
            Some(&polynomial((16.0, 17.0), (34.0, 35.0)))
        );
        let Some(FissionEnergyRelease::Tabulated { ldrv: 1, eifc }) = read.component("EGP") else {
            panic!("no table: {:?}", read.component("EGP"));
        };
        assert_eq!(
            (&eifc.x[..], &eifc.y[..]),
            (&[1.0, 3.0][..], &[50.0, 60.0][..])
        );
        assert_eq!(read.component("EGQ"), None);
        for unknown in [0.0, 10.0] {
            let error = energies(unknown).unwrap_err().to_string();
            assert!(error.contains("IFC="), "{error}");
        }
    }

    #[test]
    fn neutrons_per_fission_are_a_polynomial_or_a_table() {
        let nu = |lnu: f64, rest: &[&[f64]]| {
            let head = numbers(&[92235.0, 233.0, 0.0, lnu, 0.0, 0.0]);
            let rest: String = rest.iter().map(|line| numbers(line)).collect();
            parse_mf1_mt452(&mut Reader::new(&(head + &rest))).map(|section| section.nu)
        };
        let list: [&[f64]; 2] = [&[0.0, 0.0, 0.0, 0.0, 2.0, 0.0], &[2.4, 0.1]];
        assert_eq!(nu(1.0, &list).unwrap(), Nu::Polynomial(vec![2.4, 0.1]));
        let table: [&[f64]; 3] = [
            &[0.0, 0.0, 0.0, 0.0, 1.0, 2.0],
            &[2.0, 2.0],
            &[1.0, 2.4, 3.0, 2.6],
        ];
        let Nu::Tabulated(read) = nu(2.0, &table).unwrap() else {
            panic!("LNU=2 is a table");
        };
        assert_eq!(
            (&read.x[..], &read.y[..]),
            (&[1.0, 3.0][..], &[2.4, 2.6][..])
        );
        assert!(nu(3.0, &table).unwrap_err().to_string().contains("LNU=3"));
    }
}
