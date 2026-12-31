//! Photons and electrons meeting an atom: files 23, 27 and 28.
//!
//! ENDF-102 (2023), the chapters of the same numbers. The names of the fields are
//! the manual's.

use super::rows;
use crate::error::{Error, Result};
use crate::function::Tabulated1D;
use crate::records::Reader;

/// File 23: a cross section in barns.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf23 {
    pub za: i64,
    pub awr: f64,
    /// For the ionization of a subshell, its binding energy and fluorescence yield in eV.
    pub epe: f64,
    pub efl: f64,
    pub sigma: Tabulated1D,
}

pub fn parse_mf23(reader: &mut Reader) -> Result<Mf23> {
    let head = reader.head_record()?;
    let tab = reader.tab1_record()?;
    Ok(Mf23 {
        za: head.za,
        awr: head.awr,
        epe: tab.c1,
        efl: tab.c2,
        sigma: tab.table,
    })
}

/// File 27: what the electrons of an atom do to the scattering of a photon. Against
/// momentum transfer the coherent form factor (MT=502) or the incoherent scattering
/// function (504), against energy the imaginary (505) or real (506) anomalous factor.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf27 {
    pub za: i64,
    pub awr: f64,
    pub z: f64,
    pub h: Tabulated1D,
}

pub fn parse_mf27(reader: &mut Reader) -> Result<Mf27> {
    let head = reader.head_record()?;
    let tab = reader.tab1_record()?;
    Ok(Mf27 {
        za: head.za,
        awr: head.awr,
        z: tab.c2,
        h: tab.table,
    })
}

/// The names of the subshells by their designator, which counts from 1.
pub const SUBSHELLS: [&str; 40] = [
    "",  //
    "K", //
    "L1", "L2", "L3", //
    "M1", "M2", "M3", "M4", "M5", //
    "N1", "N2", "N3", "N4", "N5", "N6", "N7", //
    "O1", "O2", "O3", "O4", "O5", "O6", "O7", "O8", "O9", //
    "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P8", "P9", "P10", "P11", //
    "Q1", "Q2", "Q3",
];

/// File 28: how an atom fills a hole in one of its subshells.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Mf28 {
    pub za: i64,
    pub awr: f64,
    pub subshells: Vec<Subshell>,
}

/// A subshell and what can fill a hole in it.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Subshell {
    /// Its designator, an index of [`SUBSHELLS`].
    pub subi: usize,
    /// Binding energy in eV.
    pub ebi: f64,
    /// The electrons in it when the atom is neutral.
    pub eln: f64,
    pub transitions: Vec<Transition>,
}

/// An electron of subshell `subj` fills the hole. The energy leaves with an X-ray, or
/// with an electron of `subk` if that is not zero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Transition {
    pub subj: usize,
    pub subk: usize,
    /// The energy of what leaves, in eV.
    pub etr: f64,
    /// The share of the holes that are filled this way.
    pub ftr: f64,
}

pub fn parse_mf28(reader: &mut Reader) -> Result<Mf28> {
    let head = reader.head_record()?;
    let subshells = (0..head.n1).map(|_| subshell(reader));
    Ok(Mf28 {
        za: head.za,
        awr: head.awr,
        subshells: subshells.collect::<Result<_>>()?,
    })
}

fn subshell(reader: &mut Reader) -> Result<Subshell> {
    let list = reader.list_record()?;
    let mut rows = rows(&list.values).into_iter();
    let [ebi, eln, ..]: [f64; 6] = rows.next().unwrap_or_default();
    let transition = |[subj, subk, etr, ftr, _, _]: [f64; 6]| {
        Ok(Transition {
            subj: designator(subj)?,
            subk: if subk == 0.0 { 0 } else { designator(subk)? },
            etr,
            ftr,
        })
    };
    Ok(Subshell {
        subi: designator(list.cont.c1)?,
        ebi,
        eln,
        transitions: rows.map(transition).collect::<Result<_>>()?,
    })
}

/// The manual has designators written as real numbers.
fn designator(value: f64) -> Result<usize> {
    let known = (1..SUBSHELLS.len()).find(|&known| known as f64 == value);
    known.ok_or_else(|| Error::MalformedEndf {
        what: format!("{value} is not the designator of a subshell"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::material::Material;

    const PHOTOAT_H: &[u8] = include_bytes!("../../fixtures/photoat-001_H_000.endf.xz");
    const ATOM_H: &[u8] = include_bytes!("../../fixtures/atom-001_H_000.endf.xz");

    #[test]
    fn reads_photo_atomic_cross_sections() {
        let m = Material::from_str(&crate::testdata::text(PHOTOAT_H)).unwrap();
        // MT=501 is the total photon interaction cross section.
        let total = m.mf23(501).expect("MF=23 MT=501 is present");
        assert_eq!(total.za, 1000, "photo-atomic data is per element, so A=0");
        assert!(!total.sigma.x.is_empty());
        assert!(total.sigma.x.windows(2).all(|w| w[1] >= w[0]));
        assert!(total.sigma.y.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn reads_the_incoherent_scattering_function() {
        let m = Material::from_str(&crate::testdata::text(PHOTOAT_H)).unwrap();
        // MT=502 coherent form factor, MT=504 incoherent scattering function.
        let sf = m.mf27(504).expect("MF=27 MT=504 is present");
        assert_eq!(sf.z, 1.0, "hydrogen");
        // The incoherent scattering function rises from 0 towards Z.
        assert!(sf.h.y.first().copied().unwrap() >= 0.0);
        assert!(sf.h.y.last().copied().unwrap() <= 1.0 + 1e-9);
    }

    #[test]
    fn reads_atomic_relaxation() {
        let m = Material::from_str(&crate::testdata::text(ATOM_H)).unwrap();
        let relax = m.mf28(533).expect("MF=28 MT=533 is present");
        // Hydrogen has only the K shell, and with one electron there is
        // nothing to relax from, so it lists no transitions.
        assert_eq!(relax.subshells.len(), 1);
        let k = &relax.subshells[0];
        assert_eq!(SUBSHELLS[k.subi], "K");
        assert_eq!(k.eln, 1.0, "one electron");
        assert!(k.ebi > 0.0, "binding energy");
        assert!(k.transitions.is_empty());
    }

    /// The example of section 28.3, carbon, cut to three of its transitions.
    #[test]
    fn a_hole_is_filled_by_an_x_ray_or_by_an_electron() {
        let section = |subj: &str| {
            [
                " 6.000000+3 11.9078164          0          0          2          0",
                " 1.000000+0 0.000000+0          0          0         24          3",
                " 2.910100+2 2.000000+0 0.000000+0 0.000000+0 0.000000+0 0.000000+0",
                " 5.000000+0 0.000000+0 2.820200+2 5.614880-4 0.000000+0 0.000000+0",
                " 3.000000+0 3.000000+0 2.558900+2 4.136090-1 0.000000+0 0.000000+0",
                &format!(" {subj} 6.000000+0 2.644700+2 2.710990-1 0.000000+0 0.000000+0"),
                " 3.000000+0 0.000000+0          0          0          6          0",
                " 1.756000+1 2.000000+0 0.000000+0 0.000000+0 0.000000+0 0.000000+0",
            ]
            .map(|line| format!("{line} 60028533\n"))
            .concat()
        };
        let carbon = parse_mf28(&mut Reader::new(&section("3.000000+0"))).unwrap();
        let to_k = |subj, subk, etr, ftr| Transition {
            subj,
            subk,
            etr,
            ftr,
        };
        assert_eq!(
            carbon.subshells,
            [
                Subshell {
                    subi: 1,
                    ebi: 291.01,
                    eln: 2.0,
                    transitions: vec![
                        to_k(5, 0, 282.02, 5.61488e-4),
                        to_k(3, 3, 255.89, 0.413609),
                        to_k(3, 6, 264.47, 0.271099),
                    ],
                },
                Subshell {
                    subi: 3,
                    ebi: 17.56,
                    eln: 2.0,
                    transitions: vec![],
                },
            ]
        );
        for unknown in ["0.000000+0", "4.000000+1", "2.500000+0", "-1.00000+0"] {
            let error = parse_mf28(&mut Reader::new(&section(unknown))).unwrap_err();
            assert!(error.to_string().contains("designator"), "{error}");
        }
    }

    /// Shell n has the orbitals l < n, each split by spin except for l = 0. The table
    /// has all of them up to P, and the first three of Q.
    #[test]
    fn a_shell_has_two_subshells_for_each_orbital_but_the_first() {
        let names = "KLMNOP".chars().enumerate().flat_map(|(shell, letter)| {
            (1..=2 * shell + 1).map(move |i| match shell {
                0 => letter.to_string(),
                _ => format!("{letter}{i}"),
            })
        });
        let names: Vec<String> = names.collect();
        assert_eq!(SUBSHELLS[1..=names.len()], names);
        assert_eq!(SUBSHELLS[names.len() + 1..], ["Q1", "Q2", "Q3"]);
    }
}
