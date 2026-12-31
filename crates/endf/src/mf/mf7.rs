//! File 7: the scattering of thermal neutrons by atoms that are bound.
//!
//! ENDF-102 (2023), chapter 7. The names of the fields are the manual's.

use super::rows;
use crate::error::{Error, Result};
use crate::function::{Tabulated1D, Tabulated2D};
use crate::records::Reader;

/// A function at one temperature or more: a table at the first, and for each of the
/// others its values at the same points.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct AtTemperatures {
    pub t: f64,
    pub s: Tabulated1D,
    pub others: Vec<OtherTemperature>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct OtherTemperature {
    pub t: f64,
    /// The interpolation law between the temperature before and this one.
    pub li: i64,
    pub s: Vec<f64>,
}

impl AtTemperatures {
    /// Reads one, and the second number of its first record: beta in a scattering law.
    fn read(reader: &mut Reader) -> Result<(f64, AtTemperatures)> {
        let first = reader.tab1_record()?;
        let other = |_| {
            let list = reader.list_record()?;
            Ok(OtherTemperature {
                t: list.cont.c1,
                li: list.cont.l1,
                s: list.values,
            })
        };
        let others = (0..first.l1).map(other).collect::<Result<_>>()?;
        let function = AtTemperatures {
            t: first.c1,
            s: first.table,
            others,
        };
        Ok((first.c2, function))
    }

    /// Every temperature, in the order of the file.
    pub fn temperatures(&self) -> Vec<f64> {
        let others = self.others.iter().map(|other| other.t);
        std::iter::once(self.t).chain(others).collect()
    }
}

/// MT=2: elastic scattering (sections 7.2 to 7.4).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf7Mt2 {
    pub za: i64,
    pub awr: f64,
    /// 1 for coherent, 2 for incoherent, 3 for both.
    pub lthr: i64,
    /// The sum S(E, T) of the structure factors up to energy E, in eV barn.
    pub coherent: Option<AtTemperatures>,
    pub incoherent: Option<IncoherentElastic>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct IncoherentElastic {
    /// The bound cross section in barns.
    pub sb: f64,
    /// The Debye-Waller integral over the mass, in 1/eV against temperature.
    pub w: Tabulated1D,
}

pub fn parse_mf7_mt2(reader: &mut Reader) -> Result<Mf7Mt2> {
    let head = reader.head_record()?;
    let mut data = Mf7Mt2 {
        za: head.za,
        awr: head.awr,
        lthr: head.l1,
        ..Default::default()
    };
    if matches!(data.lthr, 1 | 3) {
        data.coherent = Some(AtTemperatures::read(reader)?.1);
    }
    if matches!(data.lthr, 2 | 3) {
        let tab = reader.tab1_record()?;
        data.incoherent = Some(IncoherentElastic {
            sb: tab.c1,
            w: tab.table,
        });
    }
    Ok(data)
}

/// MT=4: inelastic scattering, by the law S(alpha, beta, T) (section 7.5).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf7Mt4 {
    pub za: i64,
    pub awr: f64,
    /// 1 if alpha and beta are in units of 0.0253 eV instead of kT.
    pub lat: i64,
    /// 1 if S has to be given for negative beta too.
    pub lasym: i64,
    /// 1 if the values are ln(S).
    pub lln: i64,
    /// Six numbers for each kind of atom, the principal one first.
    pub b: Vec<[f64; 6]>,
    /// How to interpolate between the values of beta.
    pub beta_int: Tabulated2D,
    /// S against alpha for each beta. None if the principal atom, like the others, has
    /// an analytic law.
    pub betas: Vec<(f64, AtTemperatures)>,
    /// The effective temperature against the temperature: of the principal atom, then of
    /// each other one that is treated in the short-collision-time approximation.
    pub teff: Vec<Tabulated1D>,
}

pub fn parse_mf7_mt4(reader: &mut Reader) -> Result<Mf7Mt4> {
    let head = reader.head_record()?;
    let list = reader.list_record()?;
    let mut data = Mf7Mt4 {
        za: head.za,
        awr: head.awr,
        lat: head.l2,
        lasym: head.n1,
        lln: list.cont.l1,
        b: rows(&list.values),
        ..Default::default()
    };
    let ns = list.cont.n2;
    let Some((principal, others)) = data.b.split_first().filter(|b| b.1.len() as i64 == ns) else {
        return Err(Error::MalformedEndf {
            what: format!(
                "MF=7 MT=4 has {} constants for its principal atom and {ns} others",
                list.values.len()
            ),
        });
    };
    if principal[0] > 0.0 {
        let betas = reader.tab2_record()?;
        data.beta_int = betas.table;
        data.betas = (0..betas.cont.n2)
            .map(|_| AtTemperatures::read(reader))
            .collect::<Result<_>>()?;
    }
    let in_approximation = others.iter().filter(|atom| atom[0] == 0.0).count();
    data.teff = (0..=in_approximation)
        .map(|_| Ok(reader.tab1_record()?.table))
        .collect::<Result<_>>()?;
    Ok(data)
}

/// MT=451: the atoms the file is about (section 7.6).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf7Mt451 {
    pub za: i64,
    pub awr: f64,
    pub elements: Vec<ThermalElement>,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct ThermalElement {
    /// The atoms of the element in the molecule or unit cell.
    pub nas: i64,
    pub isotopes: Vec<ThermalIsotope>,
}

#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ThermalIsotope {
    pub zai: f64,
    /// Which of its states it is in.
    pub lisi: f64,
    /// Its share of the atoms of the element.
    pub afi: f64,
    pub awri: f64,
    /// The free-atom scattering cross section in barns.
    pub sfi: f64,
}

pub fn parse_mf7_mt451(reader: &mut Reader) -> Result<Mf7Mt451> {
    let head = reader.head_record()?;
    let isotope = |[zai, lisi, afi, awri, sfi, _]: [f64; 6]| ThermalIsotope {
        zai,
        lisi,
        afi,
        awri,
        sfi,
    };
    let element = |_| {
        let list = reader.list_record()?;
        Ok(ThermalElement {
            nas: list.cont.l1,
            isotopes: rows(&list.values).into_iter().map(isotope).collect(),
        })
    };
    Ok(Mf7Mt451 {
        za: head.za,
        awr: head.awr,
        elements: (0..head.l1).map(element).collect::<Result<_>>()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(values: &[f64], integers: [i64; 4]) -> String {
        let [l1, l2, n1, n2] = integers;
        let head = format!("{:>11}{:>11}", values[0], values[1]);
        format!("{head}{l1:>11}{l2:>11}{n1:>11}{n2:>11}\n")
    }

    fn numbers(values: &[f64]) -> String {
        let line = |line: &[f64]| line.iter().map(|v| format!("{v:>11}")).collect::<String>();
        values.chunks(6).map(|six| line(six) + "\n").collect()
    }

    fn table(cont: [f64; 2], l1: i64, x: &[f64], y: &[f64]) -> String {
        let pairs: Vec<f64> = x.iter().zip(y).flat_map(|(&x, &y)| [x, y]).collect();
        let ranges = format!("{:>11}{:>11}\n", x.len(), 2);
        record(&cont, [l1, 0, 1, x.len() as i64]) + &ranges + &numbers(&pairs)
    }

    fn list(cont: [f64; 2], l1: i64, n2: i64, values: &[f64]) -> String {
        record(&cont, [l1, 0, values.len() as i64, n2]) + &numbers(values)
    }

    /// Water at two temperatures, with one beta: the oxygen has no law of its own, and an
    /// effective temperature only in the short-collision-time approximation (flag 0).
    fn water(oxygen: &[f64]) -> Result<Mf7Mt4> {
        let constants = [&[40.8, 197.6, 0.9992, 5.0, 0.0, 2.0], oxygen].concat();
        let text = [
            record(&[101.0, 0.9992], [0, 1, 0, 0]),
            list([0.0, 0.0], 0, 1, &constants),
            record(&[0.0, 0.0], [0, 0, 1, 1]),
            numbers(&[1.0, 4.0]),
            table([300.0, 0.5], 1, &[0.1, 0.2], &[3.0, 4.0]),
            list([350.0, 0.5], 4, 0, &[5.0, 6.0]),
            table([0.0, 0.0], 0, &[300.0, 350.0], &[1200.0, 1250.0]),
            table([0.0, 0.0], 0, &[300.0, 350.0], &[600.0, 650.0]),
        ];
        parse_mf7_mt4(&mut Reader::new(&text.concat()))
    }

    #[test]
    fn a_law_is_given_for_every_beta_and_temperature() {
        let law = water(&[0.0, 3.76, 15.86, 0.0, 0.0, 1.0]).unwrap();
        assert_eq!((law.lat, law.lasym, law.lln), (1, 0, 0));
        assert_eq!(law.b.len(), 2);
        assert_eq!(law.b[1], [0.0, 3.76, 15.86, 0.0, 0.0, 1.0]);
        assert_eq!(law.beta_int.interpolation, [4]);
        let [(beta, s)] = &law.betas[..] else {
            panic!("one beta, not {}", law.betas.len());
        };
        assert_eq!((*beta, s.temperatures()), (0.5, vec![300.0, 350.0]));
        assert_eq!((&s.s.x[..], &s.s.y[..]), (&[0.1, 0.2][..], &[3.0, 4.0][..]));
        assert_eq!((s.others[0].li, &s.others[0].s[..]), (4, &[5.0, 6.0][..]));
        let effective: Vec<f64> = law.teff.iter().map(|table| table.y[0]).collect();
        assert_eq!(effective, [1200.0, 600.0]);
    }

    #[test]
    fn only_the_approximation_has_an_effective_temperature() {
        for flag in [1.0, 2.0] {
            let law = water(&[flag, 3.76, 15.86, 0.0, 0.0, 1.0]).unwrap();
            assert_eq!(law.teff.len(), 1);
        }
    }

    #[test]
    fn every_atom_has_six_constants() {
        let error = water(&[]).unwrap_err().to_string();
        assert!(error.contains("6 constants"), "{error}");
    }
}
