//! The materials of an ENDF-6 file and their sections (ENDF-102 section 0.6.3).

use std::collections::BTreeMap;
use std::path::Path;
use std::str::Lines;

use crate::error::{Error, Result};
use crate::mf;
use crate::records::{field, integer, Reader};

/// A parsed section, one variant per MF/MT family.
///
/// [`Section::Unparsed`] covers the files with no parser. Their text is still
/// kept in [`Material::section_text`].
#[derive(Debug, Clone, PartialEq)]
pub enum Section {
    /// MF=1 MT=451, descriptive data and the section directory.
    Mf1Mt451(Box<mf::mf1::Mf1Mt451>),
    /// MF=1 MT=452 or MT=456, total or prompt neutrons per fission.
    Mf1Mt452(mf::mf1::Mf1Mt452),
    /// MF=1 MT=458, components of the fission energy release.
    Mf1Mt458(Box<mf::mf1::Mf1Mt458>),
    /// MF=2 MT=151, resonance parameters.
    Mf2(Box<mf::mf2::Mf2>),
    /// MF=3, reaction cross sections.
    Mf3(mf::mf3::Mf3),
    /// MF=6, energy-angle distributions of reaction products.
    Mf6(Box<mf::mf6::Mf6>),
    /// MF=7 MT=2, elastic thermal scattering.
    Mf7Mt2(Box<mf::mf7::Mf7Mt2>),
    /// MF=7 MT=4, incoherent inelastic thermal scattering.
    Mf7Mt4(Box<mf::mf7::Mf7Mt4>),
    /// MF=7 MT=451, thermal scattering general information.
    Mf7Mt451(Box<mf::mf7::Mf7Mt451>),
    /// MF=8, radioactive nuclide production.
    Mf8(Box<mf::mf8::Mf8>),
    /// MF=8 MT=454 or MT=459, fission product yields.
    Mf8Mt454(Box<mf::mf8::Mf8Mt454>),
    /// MF=8 MT=457, radioactive decay data.
    Mf8Mt457(Box<mf::mf8::Mf8Mt457>),
    /// MF=9 or MF=10, isomer multiplicities and production cross sections.
    Mf9Mf10(Box<mf::mf8::Mf9Mf10>),
    /// MF=23, photo-atomic and electro-atomic cross sections.
    Mf23(Box<mf::atomic::Mf23>),
    /// MF=27, atomic form factors and scattering functions.
    Mf27(Box<mf::atomic::Mf27>),
    /// MF=28, atomic relaxation data.
    Mf28(Box<mf::atomic::Mf28>),
    /// MF=31, covariances of the fission neutron multiplicity. The same
    /// format as MF=33.
    Mf31(Box<mf::covariance::Mf33>),
    /// MF=32 MT=151, covariances of resonance parameters.
    Mf32(Box<mf::mf32::Mf32>),
    /// MF=32 MT=151 in a representation the reader does not implement
    /// (single-level Breit-Wigner, Adler-Adler, an energy-dependent scattering
    /// radius covariance, ...), with what that is. The rest of the material
    /// is still read: the section is a covariance of MF=2, which nothing else
    /// depends on, so failing the material over it would lose the cross
    /// sections, the transmutation data and every other covariance with it.
    Mf32Unsupported {
        what: &'static str,
    },
    /// MF=33, covariances of neutron cross sections.
    Mf33(Box<mf::covariance::Mf33>),
    /// MF=34, covariances of angular distributions.
    Mf34(Box<mf::covariance::Mf34>),
    /// MF=35, covariances of energy distributions of secondary particles.
    Mf35(Box<mf::covariance::Mf35>),
    /// MF=40, covariances of radionuclide production.
    Mf40(Box<mf::covariance::Mf40>),
    Unparsed {
        mf: i32,
        mt: i32,
    },
}

/// An ENDF material: one evaluation, made up of (MF, MT) sections.
#[derive(Debug, Clone)]
pub struct Material {
    /// ENDF material number.
    pub mat: i32,
    /// Raw text of each section, keyed by (MF, MT), control columns included.
    pub section_text: BTreeMap<(i32, i32), String>,
    /// Parsed form of each section.
    pub section_data: BTreeMap<(i32, i32), Section>,
}

/// The material (MAT), file (MF) and section (MT) a line belongs to, from its columns 67 to
/// 75. A blank is zero. Anything else that is not a number is an error, so that a line out
/// of place is not taken for the end of a section.
fn control(line: &str) -> Result<(i32, i32, i32)> {
    let number = |start, end| i32::try_from(integer(field(line, start, end))?).ok();
    match (number(66, 70), number(70, 72), number(72, 75)) {
        (Some(mat), Some(mf), Some(mt)) => Ok((mat, mf, mt)),
        _ => Err(Error::BadControlField {
            line: line.to_string(),
        }),
    }
}

/// The lines of a tape, from which its materials are taken one after the other.
struct Tape<'a> {
    lines: Lines<'a>,
}

impl<'a> Tape<'a> {
    /// A tape starts with a line that names it (TPID), which not every evaluator writes in
    /// the right columns. JEFF-4.0's fission yields have no such line. Every material starts
    /// with its MF=1 MT=451, so a first line of that is a material's.
    fn new(text: &'a str) -> Self {
        let mut lines = text.lines();
        let first = lines.clone().next().map(control);
        if !matches!(first, Some(Ok((_, 1, 451)))) {
            lines.next();
        }
        Tape { lines }
    }

    /// The next material, or `None` at the end of the tape.
    fn material(&mut self) -> Result<Option<Material>> {
        let mut mat = None;
        let mut section_text = BTreeMap::new();
        // The section that is being read.
        let mut open: Option<((i32, i32, i32), String)> = None;
        for line in self.lines.by_ref() {
            let at = control(line)?;
            if let Some((_, text)) = open.as_mut().filter(|(of, _)| *of == at) {
                text.push_str(line);
                text.push('\n');
                continue;
            }
            if let Some(((_, mf, mt), text)) = open.take() {
                section_text.insert((mf, mt), text);
            }
            let (this, mf, mt) = at;
            match (this, mat) {
                // TEND, the end of the tape.
                (-1, _) => break,
                // MEND, the end of a material.
                (0, None) => {}
                (0, Some(mat)) => return Material::new(mat, section_text).map(Some),
                // SEND and FEND, the end of a section or file.
                _ if mf == 0 || mt == 0 => {}
                (this, Some(mat)) if this != mat => {
                    return Err(Error::MalformedEndf {
                        what: format!("MAT {this} starts before the MEND record of MAT {mat}"),
                    });
                }
                _ if section_text.contains_key(&(mf, mt)) => {
                    return Err(Error::MalformedEndf {
                        what: format!("MAT {this} has MF={mf} MT={mt} twice"),
                    });
                }
                _ => {
                    mat = Some(this);
                    open = Some((at, format!("{line}\n")));
                }
            }
        }
        match mat {
            None => Ok(None),
            Some(mat) => Err(Error::MalformedEndf {
                what: format!("the file ends inside MAT {mat}, which has no MEND record"),
            }),
        }
    }
}

fn no_material() -> Error {
    Error::NotEndf {
        what: "it holds no material".to_string(),
    }
}

/// The text of an ENDF file.
///
/// ENDF-6 is ASCII, but stray bytes from other encodings turn up in the
/// descriptions of some tapes: IRDFF-II's has a Windows-1252 dash in Zn68's.
/// A file that is not UTF-8 is read as Latin-1, one character per byte,
/// rather than refused over a comment. That is how the generation scripts
/// read such a tape to split it into one file per material, so the tape
/// reads as its split files do.
pub fn read_text(path: &Path) -> Result<String> {
    Ok(text_from_bytes(std::fs::read(path)?))
}

/// The text of a file's bytes, as [`read_text`] reads them.
pub(crate) fn text_from_bytes(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(text) => text,
        Err(not_utf8) => not_utf8.into_bytes().into_iter().map(char::from).collect(),
    }
}

impl Material {
    /// Parse the first material in `text`, skipping the TPID record that
    /// opens it, if it has one.
    ///
    /// Not `std::str::FromStr`: that trait's `Err` would have to be this
    /// crate's error type anyway.
    #[allow(clippy::should_implement_trait)]
    pub fn from_str(text: &str) -> Result<Material> {
        Tape::new(text).material()?.ok_or_else(no_material)
    }

    /// Parse the first material in a file. [`get_materials`] reads them all.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Material> {
        Material::from_str(&read_text(path.as_ref())?)
    }

    fn new(mat: i32, section_text: BTreeMap<(i32, i32), String>) -> Result<Material> {
        let section_data = section_text
            .iter()
            .map(|(&(mf, mt), text)| Ok(((mf, mt), parse_section(mat, mf, mt, text)?)))
            .collect::<Result<_>>()?;
        Ok(Material {
            mat,
            section_text,
            section_data,
        })
    }

    /// The (MF, MT) sections present, in ascending order.
    pub fn sections(&self) -> Vec<(i32, i32)> {
        self.section_text.keys().copied().collect()
    }

    pub fn contains(&self, mf: i32, mt: i32) -> bool {
        self.section_data.contains_key(&(mf, mt))
    }

    pub fn get(&self, mf: i32, mt: i32) -> Option<&Section> {
        self.section_data.get(&(mf, mt))
    }

    /// The MF=3 cross section for a reaction, if the material has one.
    pub fn mf3(&self, mt: i32) -> Option<&mf::mf3::Mf3> {
        match self.section_data.get(&(3, mt))? {
            Section::Mf3(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=6 product distributions for a reaction.
    pub fn mf6(&self, mt: i32) -> Option<&mf::mf6::Mf6> {
        match self.section_data.get(&(6, mt))? {
            Section::Mf6(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=8 radioactive production data for a reaction.
    pub fn mf8(&self, mt: i32) -> Option<&mf::mf8::Mf8> {
        match self.section_data.get(&(8, mt))? {
            Section::Mf8(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=8 MT=457 radioactive decay data.
    pub fn mf8_mt457(&self) -> Option<&mf::mf8::Mf8Mt457> {
        match self.section_data.get(&(8, 457))? {
            Section::Mf8Mt457(s) => Some(s),
            _ => None,
        }
    }

    /// Fission product yields: MT=454 independent, MT=459 cumulative.
    pub fn mf8_mt454(&self, mt: i32) -> Option<&mf::mf8::Mf8Mt454> {
        match self.section_data.get(&(8, mt))? {
            Section::Mf8Mt454(s) => Some(s),
            _ => None,
        }
    }

    /// MF=9 isomer multiplicities for a reaction.
    pub fn mf9(&self, mt: i32) -> Option<&mf::mf8::Mf9Mf10> {
        match self.section_data.get(&(9, mt))? {
            Section::Mf9Mf10(s) => Some(s),
            _ => None,
        }
    }

    /// MF=10 isomer production cross sections for a reaction.
    pub fn mf10(&self, mt: i32) -> Option<&mf::mf8::Mf9Mf10> {
        match self.section_data.get(&(10, mt))? {
            Section::Mf9Mf10(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=23 section for a reaction.
    pub fn mf23(&self, mt: i32) -> Option<&mf::atomic::Mf23> {
        match self.section_data.get(&(23, mt))? {
            Section::Mf23(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=27 section for a reaction.
    pub fn mf27(&self, mt: i32) -> Option<&mf::atomic::Mf27> {
        match self.section_data.get(&(27, mt))? {
            Section::Mf27(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=28 section for a reaction.
    pub fn mf28(&self, mt: i32) -> Option<&mf::atomic::Mf28> {
        match self.section_data.get(&(28, mt))? {
            Section::Mf28(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=7 MT=2 elastic thermal scattering.
    pub fn mf7_mt2(&self) -> Option<&mf::mf7::Mf7Mt2> {
        match self.section_data.get(&(7, 2))? {
            Section::Mf7Mt2(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=7 MT=4 incoherent inelastic scattering law.
    pub fn mf7_mt4(&self) -> Option<&mf::mf7::Mf7Mt4> {
        match self.section_data.get(&(7, 4))? {
            Section::Mf7Mt4(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=7 MT=451 list of the atoms a thermal scattering law describes.
    pub fn mf7_mt451(&self) -> Option<&mf::mf7::Mf7Mt451> {
        match self.section_data.get(&(7, 451))? {
            Section::Mf7Mt451(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=32 MT=151 resonance parameter covariances.
    pub fn mf32(&self) -> Option<&mf::mf32::Mf32> {
        match self.section_data.get(&(32, 151))? {
            Section::Mf32(s) => Some(s),
            _ => None,
        }
    }

    /// What the reader does not implement in MF=32 MT=151, when the section is
    /// present but could not be read; `None` when it was read or is absent.
    pub fn mf32_unsupported(&self) -> Option<&'static str> {
        match self.section_data.get(&(32, 151))? {
            Section::Mf32Unsupported { what } => Some(what),
            _ => None,
        }
    }

    /// The MF=31 covariance section for a fission multiplicity (MT=452, 455
    /// or 456), in MF=33's format.
    pub fn mf31(&self, mt: i32) -> Option<&mf::covariance::Mf33> {
        match self.section_data.get(&(31, mt))? {
            Section::Mf31(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=33 covariance section for a reaction.
    pub fn mf33(&self, mt: i32) -> Option<&mf::covariance::Mf33> {
        match self.section_data.get(&(33, mt))? {
            Section::Mf33(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=34 covariance section for a reaction.
    pub fn mf34(&self, mt: i32) -> Option<&mf::covariance::Mf34> {
        match self.section_data.get(&(34, mt))? {
            Section::Mf34(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=35 covariance section for a reaction's secondary energy
    /// distribution.
    pub fn mf35(&self, mt: i32) -> Option<&mf::covariance::Mf35> {
        match self.section_data.get(&(35, mt))? {
            Section::Mf35(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=40 covariance section for a reaction.
    pub fn mf40(&self, mt: i32) -> Option<&mf::covariance::Mf40> {
        match self.section_data.get(&(40, mt))? {
            Section::Mf40(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=2 MT=151 resonance parameters.
    pub fn mf2(&self) -> Option<&mf::mf2::Mf2> {
        match self.section_data.get(&(2, 151))? {
            Section::Mf2(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=1 MT=451 descriptive data, which every material carries.
    pub fn mf1_mt451(&self) -> Option<&mf::mf1::Mf1Mt451> {
        match self.section_data.get(&(1, 451))? {
            Section::Mf1Mt451(s) => Some(s),
            _ => None,
        }
    }

    /// The records that say what the evaluation is.
    pub fn header(&self) -> Option<&crate::Header> {
        Some(&self.mf1_mt451()?.header)
    }

    /// A neutron yield: MT=452 total, MT=456 prompt.
    pub fn mf1_mt452(&self, mt: i32) -> Option<&mf::mf1::Mf1Mt452> {
        match self.section_data.get(&(1, mt))? {
            Section::Mf1Mt452(s) => Some(s),
            _ => None,
        }
    }

    /// The MF=1 MT=458 fission energy release.
    pub fn mf1_mt458(&self) -> Option<&mf::mf1::Mf1Mt458> {
        match self.section_data.get(&(1, 458))? {
            Section::Mf1Mt458(s) => Some(s),
            _ => None,
        }
    }

    /// The sublibrary number (NSUB) from MT=451, which says what kind of
    /// evaluation this is: 10 incident-neutron, 4 radioactive decay, and so on.
    pub fn nsub(&self) -> Option<i64> {
        Some(self.header()?.nsub)
    }
}

/// Dispatch a section to its file's parser.
///
/// A file nothing uses stays [`Section::Unparsed`], with its text preserved.
fn parse_section(mat: i32, mf: i32, mt: i32, text: &str) -> Result<Section> {
    let mut r = Reader::new(text);
    Ok(match (mf, mt) {
        (1, 451) => Section::Mf1Mt451(Box::new(mf::mf1::parse_mf1_mt451(&mut r, mat)?)),
        (1, 452) | (1, 456) => Section::Mf1Mt452(mf::mf1::parse_mf1_mt452(&mut r)?),
        (1, 458) => Section::Mf1Mt458(Box::new(mf::mf1::parse_mf1_mt458(&mut r)?)),
        (2, 151) => Section::Mf2(Box::new(mf::mf2::parse_mf2(&mut r)?)),
        (3, _) => Section::Mf3(mf::mf3::parse_mf3(&mut r)?),
        (6, _) => Section::Mf6(Box::new(mf::mf6::parse_mf6(&mut r)?)),
        (7, 2) => Section::Mf7Mt2(Box::new(mf::mf7::parse_mf7_mt2(&mut r)?)),
        (7, 4) => Section::Mf7Mt4(Box::new(mf::mf7::parse_mf7_mt4(&mut r)?)),
        (7, 451) => Section::Mf7Mt451(Box::new(mf::mf7::parse_mf7_mt451(&mut r)?)),
        (8, 454) | (8, 459) => Section::Mf8Mt454(Box::new(mf::mf8::parse_mf8_mt454(&mut r)?)),
        (8, 457) => Section::Mf8Mt457(Box::new(mf::mf8::parse_mf8_mt457(&mut r)?)),
        (8, _) => Section::Mf8(Box::new(mf::mf8::parse_mf8(&mut r)?)),
        (9, _) | (10, _) => Section::Mf9Mf10(Box::new(mf::mf8::parse_mf9_mf10(&mut r)?)),
        (23, _) => Section::Mf23(Box::new(mf::atomic::parse_mf23(&mut r)?)),
        (27, _) => Section::Mf27(Box::new(mf::atomic::parse_mf27(&mut r)?)),
        (28, _) => Section::Mf28(Box::new(mf::atomic::parse_mf28(&mut r)?)),
        (31, _) => Section::Mf31(Box::new(mf::covariance::parse_mf33(&mut r)?)),
        (32, 151) => match mf::mf32::parse_mf32(&mut r) {
            Ok(s) => Section::Mf32(Box::new(s)),
            Err(Error::Unsupported { what }) => Section::Mf32Unsupported { what },
            Err(e) => return Err(e),
        },
        (33, _) => Section::Mf33(Box::new(mf::covariance::parse_mf33(&mut r)?)),
        (34, _) => Section::Mf34(Box::new(mf::covariance::parse_mf34(&mut r, mt as i64)?)),
        (35, _) => Section::Mf35(Box::new(mf::covariance::parse_mf35(&mut r)?)),
        (40, _) => Section::Mf40(Box::new(mf::covariance::parse_mf40(&mut r)?)),
        _ => Section::Unparsed { mf, mt },
    })
}

/// Read every material in an ENDF-6 file.
pub fn get_materials(path: impl AsRef<Path>) -> Result<Vec<Material>> {
    materials_from_str(&read_text(path.as_ref())?)
}

/// Read every material in the text of an ENDF-6 file.
pub fn materials_from_str(text: &str) -> Result<Vec<Material>> {
    let mut tape = Tape::new(text);
    let mut materials = Vec::new();
    while let Some(material) = tape.material()? {
        materials.push(material);
    }
    if materials.is_empty() {
        return Err(no_material());
    }
    Ok(materials)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &[u8] = include_bytes!("../fixtures/n-095_Am_244.endf.xz");

    #[test]
    fn reads_the_material_number() {
        let m = Material::from_str(&crate::testdata::text(FIXTURE)).unwrap();
        assert_eq!(m.mat, 9552);
    }

    #[test]
    fn finds_the_expected_sections() {
        let m = Material::from_str(&crate::testdata::text(FIXTURE)).unwrap();
        let sections = m.sections();
        // The evaluation opens with the descriptive MF=1/MT=451 section and
        // carries resonance parameters and cross sections.
        assert!(sections.contains(&(1, 451)));
        assert!(sections.contains(&(2, 151)));
        assert!(sections.contains(&(3, 1)));
        assert!(sections.contains(&(3, 2)));
        assert!(sections.contains(&(3, 18)));
        assert!(!sections.is_empty());
    }

    #[test]
    fn section_text_excludes_the_send_record() {
        let m = Material::from_str(&crate::testdata::text(FIXTURE)).unwrap();
        let text = &m.section_text[&(3, 1)];
        for line in text.lines() {
            let (_, mf, mt) = control(line).unwrap();
            assert_eq!(mf, 3);
            assert_ne!(mt, 0, "a SEND record leaked into the section body");
        }
    }

    #[test]
    fn every_section_is_dispatched() {
        let m = Material::from_str(&crate::testdata::text(FIXTURE)).unwrap();
        assert_eq!(m.section_text.len(), m.section_data.len());
    }

    #[test]
    fn reads_the_whole_file_as_one_material() {
        let materials = materials_from_str(&crate::testdata::text(FIXTURE)).unwrap();
        assert_eq!(materials.len(), 1);
        assert_eq!(materials[0].mat, 9552);
    }

    const IN116: [&[u8]; 3] = [
        include_bytes!("../fixtures/dec-049_In_116.endf.xz"),
        include_bytes!("../fixtures/dec-049_In_116m1.endf.xz"),
        include_bytes!("../fixtures/dec-049_In_116m2.endf.xz"),
    ];

    fn assert_same(read: &Material, alone: &Material) {
        assert_eq!(read.mat, alone.mat);
        assert_eq!(read.section_text, alone.section_text);
        assert_eq!(read.section_data, alone.section_data);
    }

    /// One-material files joined into a tape with no TPID, the shape of
    /// JEFF-4.0's fission yield tape: every material through its MEND, then
    /// one TEND.
    #[test]
    fn a_tape_with_no_tpid_reads_every_material_as_it_reads_alone() {
        let files = IN116.map(crate::testdata::text);
        let mut tape = String::new();
        for file in &files {
            for line in file.lines().skip(1) {
                if control(line).unwrap().0 == -1 {
                    break;
                }
                tape.push_str(line);
                tape.push('\n');
            }
        }
        tape.push_str(&format!("{:66}{:>4}{:>2}{:>3}{:>5}\n", "", -1, 0, 0, 0));

        let materials = materials_from_str(&tape).unwrap();
        assert_eq!(materials.len(), files.len());
        for (read, file) in materials.iter().zip(&files) {
            assert_same(read, &Material::from_str(file).unwrap());
        }
        assert_same(
            &Material::from_str(&tape).unwrap(),
            &Material::from_str(&files[0]).unwrap(),
        );
    }

    /// What makes a tape unreadable is said, not passed over: a file cut short, a section
    /// that is there twice, a material with no end, a number that is not one.
    #[test]
    fn a_broken_tape_is_refused() {
        let text = crate::testdata::text(IN116[0]);
        let line = |mat: i32, mf: i32, mt: i32| format!("{:66}{mat:>4}{mf:>2}{mt:>3}\n", "");
        let Material { mat, .. } = Material::from_str(&text).unwrap();
        let mend = text.find(&line(0, 0, 0)[60..75]).unwrap();
        let mend = text[..mend].rfind('\n').unwrap() + 1;
        let (body, end) = text.split_at(mend);
        let refused = |text: String| materials_from_str(&text).unwrap_err().to_string();

        for nothing in [
            "",
            "\n\n",
            "a tape\n",
            &(String::from("a tape\n") + &line(-1, 0, 0)),
        ] {
            assert!(refused(nothing.to_string()).contains("holds no material"));
        }
        assert!(refused(body.to_string()).contains("no MEND record"));
        assert!(refused(format!("{body}{}", line(-1, 0, 0))).contains("no MEND record"));
        let twice = format!("{body}{}{end}", line(mat, 8, 457));
        assert!(refused(twice).contains("MF=8 MT=457 twice"));
        let other = format!("{body}{}{end}", line(mat + 1, 1, 451));
        assert!(refused(other).contains("starts before the MEND record"));

        let head = text.match_indices('\n').nth(1).unwrap().0 + 1;
        let mut broken = text.clone();
        broken.replace_range(head..head + 11, " 1.0x0000+0");
        assert!(refused(broken).contains("\" 1.0x0000+0\" is not a number"));
    }

    /// A byte outside UTF-8 in a TEXT record, as IRDFF-II's tape has, is read
    /// as Latin-1 and the rest of the material as it reads without it.
    #[test]
    fn a_file_that_is_not_utf8_is_read_as_latin1() {
        let text = crate::testdata::text(IN116[0]);
        let mut lines: Vec<Vec<u8>> = text.lines().map(|l| l.as_bytes().to_vec()).collect();
        // A description line of MF=1/MT=451, blank at the column the stray
        // byte goes in and at column 66, so its control fields still read.
        let line = &mut lines[12];
        assert_eq!(&line[70..75], b" 1451");
        assert_eq!((line[40], line[65]), (b' ', b' '));
        line[40] = 0x96;
        let mut bytes = lines.join(&b'\n');
        bytes.push(b'\n');
        assert!(String::from_utf8(bytes.clone()).is_err());

        let path = std::env::temp_dir().join(format!("endf-latin1-{}.endf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let one = Material::from_file(&path);
        let all = get_materials(&path);
        std::fs::remove_file(&path).unwrap();

        let (one, all) = (one.unwrap(), all.unwrap());
        assert_eq!(all.len(), 1);
        assert_same(&all[0], &one);
        let clean = Material::from_str(&text).unwrap();
        assert_eq!(one.sections(), clean.sections());
        for (key, section) in &clean.section_data {
            if *key != (1, 451) {
                assert_eq!(&one.section_data[key], section, "{key:?}");
            }
        }
        let description = &one.mf1_mt451().unwrap().description;
        assert!(description.iter().any(|line| line.contains('\u{96}')));
    }

    /// UKDD-12's Ag119m, Bi198 and Y097 credit "CEA, Bruyères-le-Châtel" in
    /// Latin-1. Each of those bytes decodes to a character two bytes long, and
    /// counted in bytes the line's MAT, MF and MT moved right and stopped the
    /// read. Here the description fills its 66 columns, so any shift lands in
    /// the control fields.
    #[test]
    fn latin1_letters_do_not_move_the_control_fields() {
        let text = crate::testdata::text(IN116[0]);
        let mut lines: Vec<Vec<u8>> = text.lines().map(|l| l.as_bytes().to_vec()).collect();
        let line = &mut lines[12];
        assert_eq!(&line[70..75], b" 1451");
        let mut description = b"Converted by 0. BERSILLON and J. BLACHOT (CEA, Bruy".to_vec();
        description.extend_from_slice(b"\xe8res-le-Ch\xe2tel)");
        assert_eq!(description.len(), 66);
        line[..66].copy_from_slice(&description);
        let mut bytes = lines.join(&b'\n');
        bytes.push(b'\n');
        assert!(String::from_utf8(bytes.clone()).is_err());

        let path = std::env::temp_dir().join(format!("endf-bruyeres-{}.endf", std::process::id()));
        std::fs::write(&path, &bytes).unwrap();
        let read = Material::from_file(&path);
        std::fs::remove_file(&path).unwrap();

        let read = read.unwrap();
        let clean = Material::from_str(&text).unwrap();
        assert_eq!(read.mat, clean.mat);
        assert_eq!(read.sections(), clean.sections());
        let description = &read.mf1_mt451().unwrap().description;
        assert!(
            description
                .iter()
                .any(|line| line.contains("Bruyères-le-Châtel)")),
            "{description:?}"
        );
    }
}
